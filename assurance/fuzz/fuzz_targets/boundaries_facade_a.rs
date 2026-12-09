//! Fuzz the operation boundaries of the facade's compiled programs, preference and decision
//! compilers, joint-panel contracts and execution helpers (first half). The first byte selects
//! one boundary; the remainder is decoded as the JSON or CBOR artifact, the request or the
//! bounded fields that boundary consumes.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::claim_decision_programs::IdentifiedSetCarrier;
use antecedent::analysis::composition_verification::{
    consume_composition_verification_artifact, library_transported_node,
    library_transported_standing, registry_record_attests, registry_record_identity,
    support_label_premise, unresolved_registry_calibrations,
};
use antecedent::analysis::count_fitted_observation::CountFittedObservation;
use antecedent::analysis::cyclic_action_world_decision::consume_cyclic_action_world_decision;
use antecedent::analysis::cyclic_component_composition::{
    consume_bounded_component_posterior_decision, consume_joint_component_posterior_decision,
    consume_joint_vector_component_posterior_decision,
};
use antecedent::analysis::design_planning_programs::compile_graph_identification;
use antecedent::analysis::events::EventForecastRequest;
use antecedent::analysis::input_decision_programs::compile_finite_enumeration_baseline;
use antecedent::analysis::joint_panel::designs::replay_joint_design_artifact;
use antecedent::analysis::joint_panel::{
    LocalRatioGaussianRegularization, NativeExperimentBinding, PanelExperimentMapping,
    PanelJointCombination, PanelJointSensitivity,
};
use antecedent::analysis::preference_decision::{
    CrossStudyCovariance, DemandedQuantity, RowProvenance, SharedEvidence, UnitKey,
};
use antecedent::analysis::{DecisionCompileRequest, ExactStudyIdentities};
use antecedent::planner::lowered::CarrierDemand;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, ScientificWorldId, SemanticDigest, Value, VariableId};
use antecedent_design::inverse_query::{Comparison, EnumeratedForwardValue};
use antecedent_estimate::DistributionAtom;
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_io::measured_inference::count_fitted_interval::CountFittedIntervalArtifactWire;
use antecedent_validate::PlaceboMode;
use libfuzzer_sys::fuzz_target;

/// A cursor over the fuzz bytes; every read past the end yields zero.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn byte(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&byte, rest)) => {
                self.0 = rest;
                byte
            }
            None => 0,
        }
    }

    fn digest(&mut self) -> SemanticDigest {
        let mut bytes = [0u8; 32];
        for slot in &mut bytes {
            *slot = self.byte();
        }
        SemanticDigest::from_bytes(bytes)
    }

    fn text(&mut self) -> String {
        let len = usize::from(self.byte() % 6);
        (0..len).map(|_| char::from(b'a' + self.byte() % 26)).collect()
    }

    fn real(&mut self) -> f64 {
        f64::from(i16::from_le_bytes([self.byte(), self.byte()])) / 64.0
    }

    fn rest(&self) -> &[u8] {
        self.0
    }
}

fn quantity(r: &mut Reader) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: r.text(),
        variable_name: r.text(),
        role: QuantityRole::Outcome,
        units: r.text(),
        population_id: r.text(),
        regime_id: r.text(),
        horizon: u32::from(r.byte() % 4),
        functional_id: r.text(),
        conditioning: Vec::new(),
        transform_id: r.text(),
    }
}

fn composition(r: &mut Reader) {
    let _ = consume_composition_verification_artifact(r.rest(), None);
    let label = r.text();
    let record = registry_record_identity(&label);
    let _ = registry_record_attests(&record);
    let _ = support_label_premise(&label);
    let coordinates: Vec<String> = (0..r.byte() % 3).map(|_| r.text()).collect();
    let _ = library_transported_standing(&label, &coordinates);
    let node = library_transported_node(
        &r.text(),
        &r.text(),
        &r.text(),
        &r.text(),
        &label,
        coordinates.clone(),
    );
    let mut graph = antecedent_contract::composition_verification::CompositionGraph::new();
    let _ = graph.add_node(node);
    let _ = unresolved_registry_calibrations(&graph);
}

fn graph_identification(r: &mut Reader, ctx: &ExecutionContext) {
    let nodes = u32::from(r.byte() % 5) + 2;
    let mut graph = Admg::with_variables(nodes);
    for _ in 0..r.byte() % 8 {
        let from = DenseNodeId::from_raw(u32::from(r.byte()) % nodes);
        let to = DenseNodeId::from_raw(u32::from(r.byte()) % nodes);
        if r.byte().is_multiple_of(4) {
            let _ = graph.insert_bidirected(from, to);
        } else {
            let _ = graph.insert_directed(from, to);
        }
    }
    let treatment = VariableId::from_raw(u32::from(r.byte()) % nodes);
    let outcome = VariableId::from_raw(u32::from(r.byte()) % nodes);
    let _ = compile_graph_identification(graph, treatment, outcome, ctx);
}

fn preference_evidence(r: &mut Reader) {
    let covariance: Vec<f64> = (0..r.byte() % 5).map(|_| r.real()).collect();
    let shared = SharedEvidence {
        draws: usize::from(r.byte()),
        seed: u64::from(r.byte()),
        cross: vec![CrossStudyCovariance {
            first: usize::from(r.byte() % 3),
            second: usize::from(r.byte() % 3),
            covariance,
        }],
    };
    let _ = shared.clone();
    let namespace = r.text();
    let _ = UnitKey::column(VariableId::from_raw(u32::from(r.byte() % 4)), &namespace);
    let labels: Vec<String> = (0..r.byte() % 4).map(|_| r.text()).collect();
    let _ = UnitKey::canonical_labels(&namespace, labels);
    let rows: Vec<u64> = (0..r.byte() % 4).map(|_| u64::from(r.byte())).collect();
    let table = r.text();
    let _ = RowProvenance::new(&table, Some(rows));
    let demanded = DemandedQuantity {
        quantity: quantity(r),
        source: usize::from(r.byte() % 3),
        read_by: vec![(r.text(), r.text())],
    };
    let _ = demanded.clone();
}

fn joint_panel_records(r: &mut Reader) {
    let _ = PanelExperimentMapping {
        dependency: r.digest(),
        intercepts: (0..r.byte() % 4).map(|_| r.real()).collect(),
        slopes: (0..r.byte() % 4).map(|_| r.real()).collect(),
    };
    let _ = PanelJointCombination {
        prior_mean: r.real(),
        posterior_mean: r.real(),
        prior_variance: r.real(),
        posterior_variance: r.real(),
    };
    let _ = PanelJointSensitivity {
        enumerated_minimum: r.real(),
        enumerated_maximum: r.real(),
        nominal: r.real(),
        settings: usize::from(r.byte()),
    };
    let _ = antecedent::analysis::joint_panel::JointPanelWorldSupport {
        world: ScientificWorldId::from_raw(u32::from(r.byte())),
        matched_groups: (0..r.byte() % 3).map(|_| r.text()).collect(),
        identified: r.byte().is_multiple_of(2),
        reason: r.text(),
    };
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    let mut r = Reader(rest);
    match selector % 27 {
        0 => {
            let carrier = IdentifiedSetCarrier::from_utilities(Vec::new());
            let _ = carrier.actions().len();
        }
        1 => {}
        2 => {}
        3 => {
            if let Ok(wire) = serde_json::from_slice::<CountFittedIntervalArtifactWire>(r.rest())
                && let Ok(observation) = CountFittedObservation::from_source(wire)
            {
                let level = f64::from(r.byte()) / 255.0;
                if let Ok(compiled) = Study::compile_count_fitted_interval(observation, level) {
                    let _ = compiled.plan_view();
                    let _ = compiled.execute(&ctx);
                }
            }
        }
        4 => {}
        5 => {}
        6 => {}
        7 => {}
        8 => composition(&mut r),
        9 => {
            let program = r.digest();
            let _ = consume_cyclic_action_world_decision(r.rest(), program, &ctx);
        }
        10 => {
            let program = r.digest();
            let body = r.rest();
            let _ = consume_joint_component_posterior_decision(body, program, &ctx);
            let _ = consume_joint_vector_component_posterior_decision(body, program, &ctx);
            let _ = consume_bounded_component_posterior_decision(body, program, &ctx);
        }
        11 => graph_identification(&mut r, &ctx),
        12 => {}
        13 => {
            if let Ok(request) = serde_json::from_slice::<EventForecastRequest>(r.rest()) {
                let _ = Study::prepare_event_forecast(request, None, &ctx);
            }
        }
        14 => {
            assert_eq!(
                serde_json::from_slice::<ExactStudyIdentities>(r.rest()).is_ok(),
                serde_json::from_slice::<ExactStudyIdentities>(r.rest()).is_ok()
            );
        }
        15 | 16 => preference_evidence(&mut r),
        17 => {
            let carrier = [
                CarrierDemand::Mean,
                CarrierDemand::ParameterPosterior,
                CarrierDemand::OutcomeLaw,
                CarrierDemand::PredictiveLaw,
                CarrierDemand::IdentifiedSet,
                CarrierDemand::DecisionDraws,
            ][usize::from(r.byte()) % 6];
            let _ = DecisionCompileRequest::new(carrier).with_contract_identity(r.text());
        }
        18 => {
            let _ = PlaceboMode::default();
        }
        19 => {
            let _ = DistributionAtom {
                outcomes: Arc::from(Vec::<(VariableId, Value)>::new()),
                conditioning: Arc::from(Vec::<(VariableId, Value)>::new()),
                probability: f64::from(r.byte()) / 255.0,
            };
        }
        20 => {
            let points: Vec<EnumeratedForwardValue> = (0..r.byte() % 4)
                .map(|index| EnumeratedForwardValue {
                    id: format!("a{index}"),
                    value: if r.byte() % 4 == 0 { None } else { Some(r.real()) },
                    supported: r.byte() % 2 == 0,
                })
                .collect();
            let comparison =
                if r.byte() % 2 == 0 { Comparison::AtLeast } else { Comparison::AtMost };
            let (target, tolerance) = (r.real(), r.real().abs());
            let _ =
                compile_finite_enumeration_baseline(points, target, comparison, tolerance, &ctx);
        }
        21 => joint_panel_records(&mut r),
        22 => {
            let _ = replay_joint_design_artifact(r.rest(), &ctx);
        }
        23 | 24 => joint_panel_records(&mut r),
        25 => {
            assert_eq!(
                serde_json::from_slice::<LocalRatioGaussianRegularization>(r.rest()).is_ok(),
                serde_json::from_slice::<LocalRatioGaussianRegularization>(r.rest()).is_ok()
            );
        }
        _ => {
            assert_eq!(
                serde_json::from_slice::<NativeExperimentBinding>(r.rest()).is_ok(),
                serde_json::from_slice::<NativeExperimentBinding>(r.rest()).is_ok()
            );
        }
    }
});
