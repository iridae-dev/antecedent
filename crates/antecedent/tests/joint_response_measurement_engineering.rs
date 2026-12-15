//! Engineering tests of the surface `joint_response_measurement.rs` covers. `joint_response_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "bounded replicate indices and design sizes in a calibration fixture"
)]
#![allow(clippy::cast_precision_loss, reason = "bounded simulation sizes and small indices")]
#![allow(clippy::too_many_lines, reason = "each design keeps its complete setup together")]

mod common;
#[path = "../../../examples/rust/joint_panel_fixture.rs"]
mod fixture;

use antecedent::analysis::joint_panel::designs::{
    JointDesignSourceBinding, NativeJointDesignResult, PreparedNativeJointDesign,
    joint_design_world_identity,
};
use antecedent::analysis::joint_panel::selection::{
    PreparedRandomizedSelection, RandomizedCandidateGeneration, RandomizedSelectionPolicy,
};
use antecedent::analysis::joint_panel::{
    ChangeComponent, JointDesignProof, JointDesignResult, JointDesignWorldBinding,
    JointLawExperimentRequest, PanelExperimentEvidence, PanelExperimentMapping,
    PopulationReferenceBindings, PreparedJointDesign, ReferenceComponentBindings,
};
use antecedent_contract::bridge::*;
use antecedent_contract::evidence_ledger::*;
use antecedent_core::execution::CausalRng;
use antecedent_core::{
    AssumptionSet, Conditioning, ExecutionContext, GraphFamily, InferenceSelection, Intervention,
    InterventionSequence, InterventionWorld, ModelAssumptions, ObservationUnit, OutcomeQuantity,
    QuantityUnits, ScientificTarget, ScientificWorldId, SequencedIntervention, TargetForm,
    TargetPopulation, TemporalPolicy, TimeFrame, Value, VariableId, WorldAction, WorldBinding,
    WorldCollection,
};
use antecedent_design::scientific_source::ScientificConsumptionScope;
use antecedent_estimate::joint_design::compiled::{JointDesignInference, JointDesignRecipe};
use antecedent_estimate::joint_design::randomized::{
    JointRandomizedDesign, JointRandomizedUnit, RandomizedFinitePopulationPrior,
    RandomizedGaussianPrior,
};
use antecedent_estimate::joint_design::{switchback::*, synthetic::*};
use antecedent_kernels::standard_normal;
use common::measurement::grid_seed;

const LEVEL: f64 = 0.95;

// ---------------------------------------------------------------------------------------
// Native designs.
// ---------------------------------------------------------------------------------------

/// A design template, its Bayesian procedure and the prespecified contrast.
type Fixture = (JointDesignRecipe, JointDesignInference, Vec<f64>);

/// `repeats` independent sequences at each of the sixteen two-period schedules.
fn switchback_fixture(repeats: usize) -> Fixture {
    let schedules = (0..4).flat_map(|a| (0..4).map(move |b| vec![a, b])).collect::<Vec<_>>();
    let mut sequences = Vec::new();
    for _ in 0..repeats {
        for realized in 0..16 {
            sequences.push(antecedent_estimate::switchback::HistoryAssignment {
                schedules: schedules.clone(),
                probabilities: vec![1.0 / 16.0; 16],
                realized,
                outcomes: vec![0.0, 0.0],
            });
        }
    }
    let design = JointSwitchbackDesign {
        worlds: schedules.iter().enumerate().map(|(i, h)| (format!("h{i}"), h.clone())).collect(),
        carryover: 1,
        no_anticipation: "future assignments do not affect current outcomes".into(),
        finite_carryover: "response depends only on current and preceding joint arm".into(),
        sequence_isolation: "independently randomized noninterfering sequences".into(),
        population: "eligible terminal periods over these independent sequences".into(),
    };
    let prior = SwitchbackGaussianPrior {
        mean: vec![0.0; 16],
        variance: vec![100.0; 16],
        sequence_variance: vec![1.0; sequences.len()],
        sequence_rho: vec![0.0; sequences.len()],
        draws: 8000,
        seed: 445,
    };
    let mut contrast = vec![0.0; 16];
    contrast[..4].copy_from_slice(&[1.0, -1.0, -1.0, 1.0]);
    (
        JointDesignRecipe::Switchback { design, sequences },
        JointDesignInference::SwitchbackGaussian { prior },
        contrast,
    )
}

/// Three unaffected donors and two treated units; both rollouts start after `pre` periods
/// and are followed for two.
fn synthetic_rollout_fixture(pre: i64) -> Fixture {
    let (periods, intervention) = (pre + 2, pre + 1);
    let mut observations = Vec::new();
    for time in 1..=periods {
        let x = time as f64;
        let donors =
            [0.2 * x + (0.5 * x).sin(), 0.1 * x + (0.3 * x).cos(), 0.3 * x + (time % 5) as f64];
        for (j, outcome) in donors.iter().enumerate() {
            observations.push(JointSyntheticObservation {
                unit: format!("d{j}"),
                time,
                outcome: *outcome,
            });
        }
        for (index, effect) in [4.0, 8.0].iter().enumerate() {
            observations.push(JointSyntheticObservation {
                unit: format!("treated{index}"),
                time,
                outcome: donors.iter().sum::<f64>() / 3.0
                    + if time >= intervention { *effect } else { 0.0 },
            });
        }
    }
    let design = JointSyntheticDesign {
        worlds: (0..2)
            .map(|index| JointSyntheticWorld {
                key: format!("joint{index}"),
                treated_unit: format!("treated{index}"),
                intervention,
                donors: (0..3).map(|j| format!("d{j}")).collect(),
            })
            .collect(),
        counterfactual_model: "untreated response remains the preperiod simplex donor combination"
            .into(),
        donor_isolation: "all donors unaffected; no anticipation or interunit contamination".into(),
        population: format!(
            "each original treated-unit rollout, postperiod{intervention}:{periods}"
        ),
    };
    // The inverse-gamma prior mean 0.03 / (4 - 1) is the residual variance 0.1^2 the treated
    // rows are generated with: the declared prior is consistent with the data scale.
    let prior = JointSyntheticPrior {
        dirichlet_concentration: 10.0,
        variance_shape: 4.0,
        variance_scale: 0.03,
        ar1_rho: 0.0,
        burn_in: 2000,
        draws: 8000,
        seed: 448,
        independent_treated_residuals:
            "independent treated counterfactual errors conditional on observed donors".into(),
    };
    (
        JointDesignRecipe::SyntheticControl { design, observations },
        JointDesignInference::SyntheticBayesian { prior },
        vec![-1.0, 1.0],
    )
}

/// A two-arm geo census with population weights 1, 1, 2, 2, 3, 3, 4, 4, repeated.
fn weighted_geo_fixture(geos: usize) -> Fixture {
    let design = JointRandomizedDesign {
        worlds: vec!["reference".into(), "joint".into()],
        sampling_unit: "geo".into(),
        population: "original unequal weighted geo census".into(),
        consistency: "wholeprogram assignment within each geo".into(),
        between_unit_isolation: "no spillovers between independently randomized geos".into(),
    };
    let units = (0..geos)
        .map(|i| JointRandomizedUnit {
            id: format!("geo{i}"),
            arm: i % 2,
            probabilities: vec![0.5; 2],
            outcome: 0.0,
            population_weight: ((i % 8) / 2 + 1) as f64,
        })
        .collect();
    let prior = RandomizedFinitePopulationPrior {
        arm: RandomizedGaussianPrior {
            mean: vec![2.0, 5.0],
            variance: vec![4.0; 2],
            outcome_variance: vec![1.0; geos],
            draws: 1024,
            seed: 557,
        },
        heterogeneity_variance: vec![2.0; 2],
    };
    (
        JointDesignRecipe::Randomized { design, units },
        JointDesignInference::RandomizedFinitePopulationGaussian { prior },
        vec![-1.0, 1.0],
    )
}

// ---------------------------------------------------------------------------------------
// Held-out selection.
// ---------------------------------------------------------------------------------------

/// `n` training and `n` held-out units, each assigned one of three programs uniformly; the
/// second program's mean is `signal`, the others zero, with unit noise.
fn randomized_selection_data(
    seed: u64,
    n: usize,
    signal: f64,
) -> (Vec<JointRandomizedUnit>, Vec<JointRandomizedUnit>) {
    let mut rng = CausalRng::from_seed(seed);
    let mut units = |stage: &str| {
        (0..n)
            .map(|i| {
                let arm = (rng.next_u64() % 3) as usize;
                let noise = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt()
                    * (std::f64::consts::TAU * rng.next_f64()).cos();
                JointRandomizedUnit {
                    id: format!("{stage}:{i}"),
                    arm,
                    probabilities: vec![1.0 / 3.0; 3],
                    outcome: if arm == 1 { signal + noise } else { noise },
                    population_weight: 1.0,
                }
            })
            .collect::<Vec<_>>()
    };
    let training = units("train");
    let validation = units("validation");
    (training, validation)
}

/// The compiled selection of one data set: three programs of equal cost, two of which fit
/// the budget screen of the two best on training data.
fn randomized_selection(seed: u64, n: usize, signal: f64) -> PreparedRandomizedSelection {
    let (training, validation) = randomized_selection_data(seed, n, signal);
    PreparedRandomizedSelection::compile(
        JointRandomizedDesign {
            worlds: vec!["a".into(), "b".into(), "c".into()],
            sampling_unit: "independently sampled randomized cluster".into(),
            population: "common sampling frame".into(),
            consistency: "exact complete program and common outcome measure".into(),
            between_unit_isolation: "no interference across sampled clusters".into(),
        },
        training,
        validation,
        RandomizedSelectionPolicy {
            independent_sampling_frame: "IID clusters from the same predeclared frame".into(),
            utility_units: "outcome units".into(),
            benefit_multiplier: 1.0,
            utility_costs: vec![0.0; 3],
            resource_costs: vec![1.0; 3],
            budget: 2.0,
            generation: RandomizedCandidateGeneration::TrainingScreen { top_k: 2 },
        },
    )
    .expect("the selection compiles")
}

// ---------------------------------------------------------------------------------------
// Reference decomposition.
// ---------------------------------------------------------------------------------------

/// A sixteen-arm randomized experiment over exposure, saturation, mechanism and a baseline
/// stratum, `units` participants assigned uniformly with response noise of standard
/// deviation 0.2, compiled against static or two-period worlds and executed with the
/// Gaussian arm-mean posterior at the generating outcome variance.
fn reference_decomposition_design(
    temporal: bool,
    seed: u64,
    units: usize,
) -> (JointDesignResult, ReferenceComponentBindings) {
    const ARMS: usize = 16;
    let ctx = ExecutionContext::for_tests(311);
    let levels = |mask: usize| {
        [
            if mask & 1 == 0 { 1.0 } else { 4.0 },
            if mask & 2 == 0 { 1.0 } else { 2.0 },
            if mask & 4 == 0 { 1.0 } else { 3.0 },
            if mask & 8 == 0 { 0.0 } else { 1.0 },
        ]
    };
    let worlds = (0..ARMS)
        .map(|mask| {
            let values = levels(mask);
            let interventions = (0..4)
                .map(|j| Intervention::set(VariableId::from_raw(j as u32), Value::f64(values[j])))
                .collect::<Vec<_>>();
            let action = if temporal {
                WorldAction::schedule(
                    Intervention::Sequence(InterventionSequence::new(
                        (0..2)
                            .flat_map(|offset| {
                                interventions.iter().cloned().map(move |intervention| {
                                    SequencedIntervention::new(
                                        intervention,
                                        TemporalPolicy::pulse(offset),
                                    )
                                })
                            })
                            .collect::<Vec<_>>(),
                    )),
                    TemporalPolicy::sustained(0, 1),
                )
                .unwrap()
            } else {
                WorldAction::at_decision(interventions).unwrap()
            };
            let time = if temporal {
                TimeFrame::temporal(
                    2,
                    antecedent_core::HistoryWindow::max_lag(0),
                    antecedent_core::InitialLaw::named("shared-zero-history").unwrap(),
                )
                .unwrap()
            } else {
                TimeFrame::static_decision()
            };
            InterventionWorld::new(
                ScientificWorldId::from_raw(mask as u32),
                action,
                mask == 0,
                WorldBinding::new(
                    TargetPopulation::AllObserved,
                    ObservationUnit::new("independent participant").unwrap(),
                    OutcomeQuantity::mean(
                        VariableId::from_raw(4),
                        QuantityUnits::new("response").unwrap(),
                    )
                    .unwrap(),
                    Conditioning::unconditional(),
                )
                .unwrap(),
                time,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let design = JointRandomizedDesign {
        worlds: (0..ARMS).map(|arm| format!("parameter-arm-{arm}")).collect(),
        sampling_unit: "independent participant".into(),
        population: "randomized observed participant population".into(),
        consistency: "physical interventions jointly set dose A, saturation-control node S and \
                      mechanism-control node M; final response measured under each full program"
            .into(),
        between_unit_isolation: "participants have isolated responses".into(),
    };
    let mut rng = CausalRng::from_seed(seed);
    let sample = (0..units)
        .map(|unit| {
            let arm = (rng.next_u64() % ARMS as u64) as usize;
            let values = levels(arm);
            let noise = (-2.0 * rng.next_f64().max(f64::MIN_POSITIVE).ln()).sqrt()
                * (std::f64::consts::TAU * rng.next_f64()).cos();
            JointRandomizedUnit {
                id: format!("unit-{unit}"),
                arm,
                probabilities: vec![1.0 / ARMS as f64; ARMS],
                outcome: (1.0 + values[3]) * values[2] * values[0] / (values[0] + values[1])
                    + 0.2 * noise,
                population_weight: 1.0,
            }
        })
        .collect::<Vec<_>>();
    let proof = JointDesignProof {
        version: 1,
        source_binding: JointDesignSourceBinding::from_world(
            &worlds[0],
            "randomized observed participant population".into(),
        )
        .unwrap(),
        longitudinal_arms: vec![],
        recipe: JointDesignRecipe::Randomized { design, units: sample },
        worlds: worlds
            .iter()
            .enumerate()
            .map(|(arm, world)| JointDesignWorldBinding {
                key: format!("parameter-arm-{arm}"),
                world: arm as u32,
                target_identity: joint_design_world_identity(world).to_hex(),
            })
            .collect(),
    };
    let target = ScientificTarget::new(
        TargetForm::Worlds(WorldCollection::new(worlds).unwrap()),
        ModelAssumptions::new(GraphFamily::Unspecified, AssumptionSet::default()),
        InferenceSelection::Bayesian,
    );
    let prepared = PreparedJointDesign::compile(target, proof, &ctx).unwrap();
    let result = prepared
        .execute(
            JointDesignInference::RandomizedGaussian {
                prior: RandomizedGaussianPrior {
                    mean: vec![0.0; ARMS],
                    variance: vec![1e6; ARMS],
                    outcome_variance: vec![0.04; units],
                    draws: 2048,
                    seed: seed ^ 0x0025_A931,
                },
            },
            &ctx,
        )
        .unwrap();
    let bindings = ReferenceComponentBindings {
        exposure: vec![VariableId::from_raw(0)],
        saturation: vec![VariableId::from_raw(1)],
        mechanism: vec![VariableId::from_raw(2)],
        hybrids: std::array::from_fn(|mask| {
            ScientificWorldId::from_raw(((mask & 3) | ((mask & 8) >> 1)) as u32)
        }),
        order: [
            ChangeComponent::Exposure,
            ChangeComponent::Saturation,
            ChangeComponent::Population,
            ChangeComponent::Mechanism,
        ],
    };
    (result, bindings)
}

/// The population change the decomposition explains: the second baseline stratum moves
/// from 20% to 80% of the population, under a diagram whose only selection node is that
/// root baseline.
fn population_change(
    bindings: &ReferenceComponentBindings,
) -> (PopulationReferenceBindings, antecedent_graph::SelectionDiagram) {
    let mut graph = antecedent_graph::Admg::with_variables(5);
    for variable in 0..4 {
        graph
            .insert_directed(
                antecedent_graph::DenseNodeId::from_raw(variable),
                antecedent_graph::DenseNodeId::from_raw(4),
            )
            .unwrap();
    }
    let diagram =
        antecedent_graph::SelectionDiagram::try_new(graph, [VariableId::from_raw(3)]).unwrap();
    let population = PopulationReferenceBindings {
        baseline: VariableId::from_raw(3),
        strata: vec![0.0, 1.0],
        stratum_worlds: vec![
            bindings.hybrids,
            bindings.hybrids.map(|id| ScientificWorldId::from_raw(id.raw() + 8)),
        ],
        before_weights: vec![0.8, 0.2],
        after_weights: vec![0.2, 0.8],
        components: bindings.clone(),
    };
    (population, diagram)
}

// ---------------------------------------------------------------------------------------
// Experiment update.
// ---------------------------------------------------------------------------------------

/// The declared identity translation of an experimental sample mean to the target contrast.
fn experiment_bridge(target: &antecedent_contract::ScientificQuantity) -> BridgeContract {
    let mut experiment_quantity = target.clone();
    experiment_quantity.functional_id = "experimental_sample_mean".into();
    let setting = ExposureSetting {
        population_id: target.population_id.clone(),
        time_start: "program_period:23".into(),
        time_end: "program_period:23".into(),
        dose: 1.0,
        dose_units: "declared_joint_program".into(),
        duration: 1.0,
        duration_units: "panel_period".into(),
        exposure_regime: target.regime_id.clone(),
    };
    let bridge = BridgeContract {
        kind: BridgeKind::ParameterInterventionResponse,
        source: BridgeEndpoint {
            quantity: experiment_quantity,
            class: QuantityClass::ModelParameter,
        },
        target: BridgeEndpoint {
            quantity: target.clone(),
            class: QuantityClass::InterventionResponse,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: target.population_id.clone(),
            regime_id: target.regime_id.clone(),
        },
        mapping: BridgeMapping::Affine { intercept: 0.0, slope: 1.0 },
        assumptions: vec![BridgeAssumption {
            id: "declared_experiment_likelihood".into(),
            kind: AssumptionKind::ParameterInterpretation,
            statement: "The experimental Gaussian mean maps to this exact future joint-response \
                        contrast under frozen modular conditioning"
                .into(),
            evidence: Some("geo_experiment".into()),
        }],
        transport: None,
        mapping_uncertainty: Some(MappingUncertainty {
            id: "paired_mapping".into(),
            intercept_variance: 0.0,
            slope_variance: 0.0,
            intercept_slope_covariance: 0.0,
        }),
        source_dependence: Some(SourceMappingDependence::SlopeCovariance {
            covariance: 0.0,
            evidence: "retained_joint_slots".into(),
        }),
        estimand_bridge: Some(EstimandBridge {
            id: "exact_program_translation".into(),
            experiment_id: "geo_experiment".into(),
            experiment: setting.clone(),
            target: setting,
            recency_delta: 0.0,
            recency_units: "panel_period".into(),
            spend_delta: 0.0,
            spend_units: "declared_joint_program".into(),
        }),
    };
    bridge.check_support().unwrap();
    bridge
}

/// Posterior draws retained by the source fit of the experiment chain.
const CHAIN_DRAWS: usize = 2048;

/// One executed experiment chain.
#[allow(
    dead_code,
    reason = "a shape shared with joint_response_measurement.rs, whose tests use the rest"
)]
struct Chain {
    ctx: ExecutionContext,
    prepared: PreparedJointDesign,
    fit: JointDesignResult,
    updated: antecedent::analysis::joint_panel::JointLawExperimentResult,
    ledger: EvidenceLedger,
    coefficients: Vec<f64>,
    true_effect: f64,
}

/// One whole chain: four arm means drawn from the declared prior N(0, 4), `units`
/// participants randomized uniformly with unit noise, the Gaussian arm-mean posterior, an
/// independent experiment of eight observations of the target contrast with observation
/// variance 0.3, and the frozen importance update.
fn experiment_update_replicate(replicate: u64, units: usize) -> Chain {
    const DRAWS: usize = CHAIN_DRAWS;
    // The target contrast and its four whole-program worlds are the workflow fixture's.
    let panel = fixture::source(false);
    let template = fixture::request(
        &panel,
        false,
        antecedent_estimate::joint_panel::PanelInference::Frequentist { draws: 2 },
    );
    let TargetForm::Contrast(contrast) = template.target.form() else {
        panic!("the workflow fixture targets a contrast");
    };
    let worlds = contrast.worlds().worlds();
    let keys = (0..4).map(|i| format!("whole_program_{i}")).collect::<Vec<_>>();
    let ctx = ExecutionContext::for_tests(grid_seed(13_000 + replicate));
    let mut rng = ctx.rng.stream(0x5E1E_C710_0000 + replicate);
    let truth = (0..4).map(|_| 2.0 * standard_normal(&mut rng)).collect::<Vec<_>>();
    let sample = (0..units)
        .map(|i| {
            let arm = antecedent_kernels::sample_categorical(&mut rng, &[0.25; 4]).unwrap();
            JointRandomizedUnit {
                id: format!("original:{replicate}:{i}"),
                arm,
                probabilities: vec![0.25; 4],
                outcome: truth[arm] + standard_normal(&mut rng),
                population_weight: 1.0,
            }
        })
        .collect::<Vec<_>>();
    let source_binding = JointDesignSourceBinding::from_world(
        &worlds[0],
        "prespecified finite Gaussian arm-mean target population".into(),
    )
    .unwrap();
    let recipe = JointDesignRecipe::Randomized {
        design: JointRandomizedDesign {
            worlds: keys.clone(),
            sampling_unit: source_binding.sampling_unit.clone(),
            population: "prespecified finite Gaussian arm-mean target population".into(),
            consistency: "Each known arm code is the complete retained multichannel world program"
                .into(),
            between_unit_isolation:
                "Independent randomized clusters, no between-cluster interference".into(),
        },
        units: sample,
    };
    let proof = JointDesignProof {
        version: 1,
        recipe,
        source_binding,
        worlds: worlds
            .iter()
            .zip(&keys)
            .map(|(world, key)| JointDesignWorldBinding {
                key: key.clone(),
                world: world.id().raw(),
                target_identity: joint_design_world_identity(world).to_hex(),
            })
            .collect(),
        longitudinal_arms: vec![],
    };
    let prepared = PreparedJointDesign::compile(template.target.clone(), proof, &ctx).unwrap();
    let fit = prepared
        .execute(
            JointDesignInference::RandomizedGaussian {
                prior: RandomizedGaussianPrior {
                    mean: vec![0.0; 4],
                    variance: vec![4.0; 4],
                    outcome_variance: vec![1.0; units],
                    draws: DRAWS,
                    seed: 19_000 + replicate,
                },
            },
            &ctx,
        )
        .unwrap();
    let source = fit.posterior_source().unwrap();
    let quantity =
        antecedent::analysis::joint_panel::JointLawExperimentResult::quantity(&source).unwrap();
    let coefficients = worlds
        .iter()
        .map(|w| contrast.terms().iter().find(|t| t.world == w.id()).unwrap().coefficient)
        .collect::<Vec<_>>();
    let true_effect = truth.iter().zip(&coefficients).map(|(v, c)| v * c).sum::<f64>();
    let observed = true_effect + (0.3_f64 / 8.0).sqrt() * standard_normal(&mut rng);
    let mut ledger = EvidenceLedger::new();
    let model = ledger
        .add_source(
            SourceDeclaration::new(source.dependency_identity().to_hex(), SourceKind::FittedModel)
                .with_observations([ObservationId::from_key("original", &replicate.to_le_bytes())]),
        )
        .unwrap();
    let experiment = ledger
        .add_source(
            SourceDeclaration::new("independent_new_experiment", SourceKind::Experiment)
                .with_observations([ObservationId::from_key(
                    "new-experiment",
                    &replicate.to_le_bytes(),
                )]),
        )
        .unwrap();
    let mapping = ledger
        .add_source(
            SourceDeclaration::new("identity_translation_reference", SourceKind::FittedModel)
                .with_observations([ObservationId::from_key(
                    "identity-reference",
                    b"fixed-external-model",
                )]),
        )
        .unwrap();
    let request = JointLawExperimentRequest {
        bridge: experiment_bridge(&quantity),
        observed_mean: observed,
        observation_variance: 0.3,
        sample_size: 8,
        mapping: PanelExperimentMapping {
            dependency: source.dependency_identity(),
            intercepts: vec![0.0; DRAWS],
            slopes: vec![1.0; DRAWS],
        },
        evidence: PanelExperimentEvidence { model, experiment, mapping, prior_origins: vec![] },
    };
    let updated = fit.condition_experiment(request, &ledger, &ctx).unwrap();
    Chain { ctx, prepared, fit, updated, ledger, coefficients, true_effect }
}

// ---------------------------------------------------------------------------------------
// Known-value checks of each reading. These are not calibration simulations: each compares
// one reading with an interval computed here from the published law, and checks its key.
// ---------------------------------------------------------------------------------------

fn eight_unit_geo_result(ctx: &ExecutionContext) -> (NativeJointDesignResult, Vec<f64>) {
    let (mut recipe, _, contrast) = weighted_geo_fixture(8);
    let JointDesignRecipe::Randomized { units, .. } = &mut recipe else {
        unreachable!("randomized template")
    };
    for (unit, outcome) in units.iter_mut().zip([1.0, 3.0, 2.0, 5.0, 0.0, 4.0, 3.0, 6.0]) {
        unit.population_weight = 1.0;
        unit.outcome = outcome;
    }
    let prepared = PreparedNativeJointDesign::compile(recipe, ctx).unwrap();
    (prepared.execute(JointDesignInference::Frequentist, ctx).unwrap(), contrast)
}

fn switchback_history_result(
    repeats: usize,
    ctx: &ExecutionContext,
) -> (NativeJointDesignResult, Vec<f64>) {
    let (mut recipe, _, contrast) = switchback_fixture(repeats);
    let JointDesignRecipe::Switchback { sequences, .. } = &mut recipe else {
        unreachable!("switchback template")
    };
    for sequence in sequences.iter_mut() {
        let history = &sequence.schedules[sequence.realized];
        let (past, arm) = (history[0], history[1]);
        sequence.outcomes = vec![
            0.0,
            (2 * (arm & 1) + 3 * (arm >> 1) + 4 * (arm & 1) * (arm >> 1)) as f64
                + 1.5 * (past & 1) as f64
                + 2.0 * (past >> 1) as f64,
        ];
    }
    let prepared = PreparedNativeJointDesign::compile(recipe, ctx).unwrap();
    (prepared.execute(JointDesignInference::Frequentist, ctx).unwrap(), contrast)
}

/// The eight-unit geo experiment and the switchback below its measured support are
/// annotated as not calibrated; the annotation is read from the result, not from the
/// interval.
#[test]
fn native_contrast_reading_carries_its_calibration_annotation() {
    let ctx = ExecutionContext::for_tests(901);
    // Four units per program is below the 32 the equal-weight interval was measured at.
    let (result, contrast) = eight_unit_geo_result(&ctx);
    let reading = result.contrast_interval_reading(&contrast, LEVEL).unwrap();
    assert_ne!(reading.calibration.status.as_str(), "calibrated");
    // A switchback below 32 sequences per requested history is not calibrated.
    let (result, contrast) = switchback_history_result(4, &ctx);
    let reading = result.contrast_interval_reading(&contrast, LEVEL).unwrap();
    assert_ne!(reading.calibration.status.as_str(), "calibrated");
    use antecedent::analysis::joint_law_composed_basis::{composed_basis, resolve, slot};
    use antecedent_contract::PropagationDependence;
    let basis = composed_basis(
        "contrast|aligned_joint_law|estimate,estimate|horizons=1,2",
        "aligned_joint_law",
        &PropagationDependence::AlignedJointLaw,
        "horizon_block_bootstrap_fixed_b",
        80,
    );
    let read = slot(&basis);
    assert_eq!(read.status.as_str(), "not_measured");
    assert_eq!(read.record_id, None);
    assert_eq!(
        resolve(&basis),
        antecedent::analysis::joint_law_composed_basis::Resolution::NoRecord
    );
    let mut heavy = basis.clone();
    heavy.unidentified_mass = 1.0;
    assert_eq!(resolve(&heavy), resolve(&basis));
    assert_eq!(slot(&heavy).status.as_str(), "not_measured");
    let past = composed_basis(
        "contrast|aligned_joint_law|estimate,estimate|horizons=1,2",
        "aligned_joint_law",
        &PropagationDependence::AlignedJointLaw,
        "horizon_block_bootstrap_fixed_b",
        100_000,
    );
    assert_eq!(slot(&past).status.as_str(), "not_measured");
    assert_ne!(slot(&past).status.as_str(), "calibrated");
}

/// The synthetic posterior is keyed by whether the declared prior mean of the residual
/// variance is within a factor of two of the pre-period fit error, and a joint 95%
/// conformal region over two rollouts is refused below 39 pre-periods.
#[test]
fn synthetic_readings_check_the_declared_prior_and_the_pre_period_count() {
    use antecedent_estimate::joint_design::compiled::JointNativeDesignLaw;
    let ctx = ExecutionContext::for_tests(902);
    let (mut recipe, bayesian, contrast) = synthetic_rollout_fixture(14);
    let JointDesignRecipe::SyntheticControl { observations, .. } = &mut recipe else {
        unreachable!("synthetic template")
    };
    for (row, observation) in observations.iter_mut().enumerate() {
        if observation.unit.starts_with("treated") {
            observation.outcome += 0.1 * (1.7 * row as f64).sin();
        }
    }
    let prepared = PreparedNativeJointDesign::compile(recipe, &ctx).unwrap();
    let point = prepared.execute(JointDesignInference::Frequentist, &ctx).unwrap();
    let JointNativeDesignLaw::SyntheticPoint(points) = point.law() else {
        panic!("the frequentist synthetic law is a point fit");
    };
    let fit_error =
        points.iter().map(|p| p.preperiod_rmse.powi(2)).sum::<f64>() / points.len() as f64;
    assert!(fit_error > 0.0);
    let JointDesignInference::SyntheticBayesian { prior } = bayesian else {
        unreachable!("synthetic posterior")
    };
    for (ratio, support) in [
        (1.0, "variance_prior_within_2x_preperiod_error"),
        (4.0, "variance_prior_outside_2x_preperiod_error"),
    ] {
        let mut declared = prior.clone();
        declared.variance_scale = ratio * fit_error * (declared.variance_shape - 1.0);
        let result = prepared
            .execute(JointDesignInference::SyntheticBayesian { prior: declared }, &ctx)
            .unwrap();
        let reading = result.contrast_interval_reading(&contrast, LEVEL).unwrap();
        assert!(reading.bounds[0] < reading.bounds[1]);
        assert_eq!(&*reading.basis.interval_method, "equal_tailed_posterior");
        assert_eq!(&*reading.basis.dependence, support);
        assert_eq!(reading.basis.row_count, 14);
        assert_eq!(reading.basis.posterior_draws, Some(8000));
        assert_ne!(reading.calibration.status.as_str(), "calibrated");
    }
    let conformal = prepared
        .execute(
            JointDesignInference::SyntheticConformal {
                joint_level: LEVEL,
                residual_exchangeability: "exchangeable treated residuals across periods".into(),
            },
            &ctx,
        )
        .and_then(|result| result.contrast_interval_reading(&contrast, LEVEL));
    assert!(conformal.is_err(), "fourteen pre-periods cannot resolve a joint 95% region");
}

/// A selected-value reading at a 50% level is annotated as not calibrated: no record is
/// measured there.
#[test]
fn selected_value_reading_carries_its_calibration_annotation() {
    let ctx = ExecutionContext::for_tests(903);
    let result = randomized_selection(7, 240, 0.2).execute(10, 0.01, &ctx).unwrap();
    assert_ne!(
        result.selected_value_reading(0.5).unwrap().calibration.status.as_str(),
        "calibrated"
    );
    use antecedent::analysis::joint_law_composed_basis::{composed_basis, slot};
    use antecedent_contract::PropagationDependence;
    let basis = composed_basis(
        "selected",
        "route",
        &PropagationDependence::DeclaredIndependent,
        "none",
        240,
    );
    let read = slot(&basis);
    assert_eq!(read.status.as_str(), "not_measured");
    assert_eq!(read.record_id, None);
    let mut heavy = basis;
    heavy.unidentified_mass = 1.0;
    assert_eq!(slot(&heavy).status.as_str(), "not_measured");
    assert_ne!(slot(&heavy).status.as_str(), "calibrated");
}

/// A region at a joint 50% level is annotated as not calibrated: no record is measured
/// there.
#[test]
fn population_reference_region_carries_its_calibration_annotation() {
    let ctx = ExecutionContext::for_tests(904);
    let (posterior, bindings) = reference_decomposition_design(false, 0x0028_F100, 512);
    let (population, diagram) = population_change(&bindings);
    let scope = ScientificConsumptionScope::IdentifiedCausal;
    let decomposition =
        posterior.decompose_population_reference(&population, &diagram, scope, &ctx).unwrap();
    assert_ne!(
        posterior
            .population_reference_region(&decomposition, 0.5)
            .unwrap()
            .calibration
            .status
            .as_str(),
        "calibrated"
    );
    use antecedent::analysis::joint_law_composed_basis::{composed_basis, resolve};
    use antecedent_contract::PropagationDependence;
    let basis = composed_basis(
        "contrast|aligned_joint_law|estimate,estimate|horizons=1,2",
        "aligned_joint_law",
        &PropagationDependence::AlignedJointLaw,
        "horizon_block_bootstrap_fixed_b",
        512,
    );
    assert_eq!(
        resolve(&basis),
        antecedent::analysis::joint_law_composed_basis::Resolution::NoRecord
    );
    let mut heavy = basis;
    heavy.unidentified_mass = 1.0;
    assert_eq!(
        resolve(&heavy),
        antecedent::analysis::joint_law_composed_basis::Resolution::NoRecord
    );
}

/// An updated contrast reading at a 50% level is annotated as not calibrated: no record is
/// measured there.
#[test]
fn updated_contrast_reading_carries_its_calibration_annotation() {
    let chain = experiment_update_replicate(3, 64);
    assert_ne!(
        chain
            .fit
            .updated_contrast_reading(&chain.updated, &chain.ledger, &chain.coefficients, 0.5)
            .unwrap()
            .calibration
            .status
            .as_str(),
        "calibrated"
    );
    use antecedent::analysis::joint_law_composed_basis::{composed_basis, resolve};
    use antecedent_contract::PropagationDependence;
    let basis = composed_basis(
        "contrast|aligned_joint_law|estimate,estimate|horizons=1,2",
        "aligned_joint_law",
        &PropagationDependence::AlignedJointLaw,
        "none",
        64,
    );
    assert_eq!(
        resolve(&basis),
        antecedent::analysis::joint_law_composed_basis::Resolution::NoRecord
    );
    let scaled = composed_basis(
        "contrast|aligned_joint_law|estimate,estimate|horizons=1,2",
        "aligned_joint_law",
        &PropagationDependence::AlignedJointLaw,
        "none",
        64_000,
    );
    assert_eq!(resolve(&scaled), resolve(&basis));
}
