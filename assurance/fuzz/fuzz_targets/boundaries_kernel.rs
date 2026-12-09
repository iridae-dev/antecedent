//! Fuzz the operation boundaries of the contract, core, design and io-core crates. The first byte
//! selects one boundary; the remainder drives the declaration, graph, identity or wire it
//! builds or decodes.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]
#![allow(deprecated, reason = "the direct entries are the surfaces under test")]

#[path = "../common/invariants.rs"]
mod invariants;

use std::collections::BTreeMap;

use antecedent_contract::adaptive_design::{
    ChoiceDesignContract, ChoiceDesignDeclaration, ChoiceRespondent, procedure_cells,
};
use antecedent_contract::bridge::bridged_claim_id;
use antecedent_contract::claim::{ClaimOperation, SharedEvidenceRef, claim_compatibility};
use antecedent_contract::composition_verification::{
    CompositionGraph, CompositionNode, DependencyKind, NodeKind, ObservedEffect, Revalidation,
    revalidate,
};
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, ObservationId, SourceDeclaration, SourceKind,
};
use antecedent_contract::interface_contract::{
    ComponentConnection, CyclicComponentDeclaration, check_composition_with_cyclic_components,
    check_composition_with_ledger, disjoint_requirements_without_ledger,
};
use antecedent_contract::transform::{TransformIntent, TransformationReport, intent_effects};
use antecedent_core::canonical_encode::CanonicalEncode;
use antecedent_core::{CanonicalWriter, SemanticDigest, VariableId};
use antecedent_design::decision_evidence::{
    Exposure, JointExperimentSpec, OutcomeComponent, adjustment_verdicts, compile_joint_experiment,
};
use antecedent_design::evidence_plan::plan_calibration;
use antecedent_design::obligation_adapters::{assumption_obligations, try_assumption_obligations};
use antecedent_design::temporal_policy_transport::TimeInvariance;
use antecedent_design::transported_bridge::BridgeSelectionDiagram;
use antecedent_design::transported_policy::{
    ActionUtility, MechanismStatus, ModelMechanism, SelectionDiagram, TargetUtility,
    UtilityProvenance,
};
use antecedent_io_core::bound_identity::{
    BoundIdentity, ExpectedIdentity, IdentitySlot, bind, facet_digest,
};
use antecedent_io_core::identity::{
    IdentityNodeWire, canonical_label_order, canonical_pair, schema_aligned, sort_identity_pairs,
};
use antecedent_io_core::observation_query_artifact::ObservationQueryWire;
use antecedent_io_core::propagation_chain_record::{
    PropagationChainDraftWire, PropagationChainRecordWire, propagation_chain_draft_identity,
    propagation_chain_identity,
};
use antecedent_io_core::staleness_artifact::StalenessBaselineWire;
use antecedent_io_core::temporal_recalc_artifact::TemporalRecalcArtifactWire;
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
        f64::from(self.byte()) / 16.0
    }

    fn rest(&self) -> &[u8] {
        self.0
    }
}

const NODE_KINDS: [NodeKind; 12] = [
    NodeKind::CohortSource,
    NodeKind::Data,
    NodeKind::MeasurementModel,
    NodeKind::MechanismComposition,
    NodeKind::Bridge,
    NodeKind::LedgerResult,
    NodeKind::TransportedResult,
    NodeKind::Decision,
    NodeKind::ExternalProvider,
    NodeKind::SelectionDiagram,
    NodeKind::TargetPopulation,
    NodeKind::Claim,
];

const DEPENDENCY_KINDS: [DependencyKind; 7] = [
    DependencyKind::Data,
    DependencyKind::Evidence,
    DependencyKind::ModelVersion,
    DependencyKind::Support,
    DependencyKind::ProviderTrust,
    DependencyKind::Calibration,
    DependencyKind::StructuralDerivation,
];

fn build_graph(r: &mut Reader) -> CompositionGraph {
    let mut graph = CompositionGraph::new();
    for index in 0..r.byte() % 5 {
        let kind = NODE_KINDS[usize::from(r.byte()) % NODE_KINDS.len()];
        let identity = r.digest();
        let _ = graph.add_node(CompositionNode::new(format!("n{index}"), kind, identity));
    }
    for _ in 0..r.byte() % 6 {
        let downstream = format!("n{}", r.byte() % 5);
        let upstream = format!("n{}", r.byte() % 5);
        let kind = DEPENDENCY_KINDS[usize::from(r.byte()) % DEPENDENCY_KINDS.len()];
        let _ = graph.add_edge(&downstream, &upstream, kind);
    }
    graph
}

fn choice_contract(r: &mut Reader) {
    let cells = procedure_cells();
    let cell = cells[usize::from(r.byte()) % cells.len()];
    let options = usize::from(r.byte() % 3) + 2;
    let respondents = (0..r.byte() % 4)
        .map(|index| ChoiceRespondent {
            id: format!("r{index}"),
            counts: (0..options).map(|_| u32::from(r.byte() % 3)).collect(),
        })
        .collect();
    let declaration = ChoiceDesignDeclaration {
        label: r.text(),
        cell,
        option_labels: (0..options).map(|index| format!("o{index}")).collect(),
        meaning: r.text(),
        population: r.text(),
        respondents,
        initial_prior: (0..options).map(|_| r.real() + 0.5).collect(),
        retained_sources: Vec::new(),
        looks: None,
        stopping_rule: None,
    };
    if let Ok(mut contract) = ChoiceDesignContract::new(declaration) {
        let stored = r.text();
        let _ = contract.accepts_identity_hex(&stored);
        let _ = contract.ensure_current();
        let _ = contract.respondents_at(usize::from(r.byte() % 4));
        let label = r.text();
        let reason = r.text();
        let _ = contract.withdraw_retained_source(&label, &reason);
    }
}

fn claim_boundary(r: &mut Reader) {
    let operation = match r.byte() % 5 {
        0 => ClaimOperation::Compare,
        1 => ClaimOperation::Contrast,
        2 => ClaimOperation::Aggregate,
        3 => ClaimOperation::Retarget,
        _ => ClaimOperation::Pool,
    };
    let alignment = r.text();
    let _ = claim_compatibility(&[], operation, Some(alignment.as_str()));
    let (left, right) = (r.digest(), r.digest());
    let _ = SharedEvidenceRef::forwarded_duplicate(left, right);
    let _ = bridged_claim_id(left, right);
}

fn revalidation(r: &mut Reader) {
    let previous = build_graph(r);
    let current = build_graph(r);
    let mut effects = BTreeMap::new();
    for _ in 0..3 {
        let key = format!("n{}", r.byte() % 5);
        let class = match r.byte() % 3 {
            0 => Revalidation::StillValid,
            1 => Revalidation::Recompute,
            _ => Revalidation::Withdrawn,
        };
        if let Some(effect) = ObservedEffect::from_revalidation(class, "fuzz") {
            effects.insert(key, effect);
        }
    }
    let _ = current.validate();
    let _ = current.topological_order();
    let _ = current.identity();
    if let Ok(result) = revalidate(&previous, &current, &effects) {
        let _ = result.previous_identity();
        let _ = result.current_identity();
        let _ = result.identity();
        let _ = result.claim("n0");
        let _ = result.removed().len();
    }
}

fn ledger_source(r: &mut Reader) {
    let kinds = [
        SourceKind::ObservationSet,
        SourceKind::Experiment,
        SourceKind::Prior,
        SourceKind::FittedModel,
        SourceKind::ExternalClaim,
    ];
    let mut ledger = EvidenceLedger::new();
    for _ in 0..r.byte() % 4 {
        let kind = kinds[usize::from(r.byte()) % kinds.len()];
        let _ = kind.is_model_or_claim();
        let label = r.text();
        let domain = r.text();
        let rows: Vec<ObservationId> =
            (0..r.byte() % 4).map(|_| ObservationId::from_key(&domain, &[r.byte()])).collect();
        let _ = ledger.add_source(SourceDeclaration::new(label, kind).with_observations(rows));
    }
}

fn interface_composition(r: &mut Reader) {
    let connections: Vec<ComponentConnection> = (0..r.byte() % 4)
        .map(|_| ComponentConnection::new(r.text(), r.text(), r.text(), r.text()))
        .collect();
    let cyclic: Vec<CyclicComponentDeclaration> = (0..r.byte() % 3)
        .map(|_| CyclicComponentDeclaration {
            component: r.text(),
            program: r.digest(),
            cyclic_solution: r.digest(),
        })
        .collect();
    let _ = check_composition_with_cyclic_components(&[], &connections, &cyclic, None);
    let _ = check_composition_with_ledger(&[], &connections, &EvidenceLedger::new());
    let _ = disjoint_requirements_without_ledger(&[]);
}

fn transformation(r: &mut Reader) {
    let intents = [
        TransformIntent::DisplayPrecision,
        TransformIntent::CompatibleDataReplace,
        TransformIntent::Retarget,
        TransformIntent::FilterDisplay,
        TransformIntent::FilterPopulation,
        TransformIntent::NewConditionalQuery,
        TransformIntent::ChangeGraph,
        TransformIntent::ChangePrior,
        TransformIntent::ChangePhysicalPolicy,
        TransformIntent::AverageUnweightedClass,
    ];
    let first = intents[usize::from(r.byte()) % intents.len()];
    let second = intents[usize::from(r.byte()) % intents.len()];
    let report = |intent: TransformIntent| {
        TransformationReport::new(
            intent,
            Vec::<antecedent_core::IdentityRef>::new(),
            intent_effects(intent).iter().cloned(),
            Vec::<antecedent_contract::ObligationRecord>::new(),
        )
    };
    let composed = report(first).compose(&report(second));
    let _ = composed.binds_program(r.digest());
    let _ = report(first).refused_on_handle(r.text());
}

fn canonical_stream(r: &mut Reader) {
    let mut writer = CanonicalWriter::new("fuzz");
    for _ in 0..r.byte() % 6 {
        match r.byte() % 5 {
            0 => {
                VariableId::from_raw(u32::from(r.byte())).encode(&mut writer);
            }
            1 => {
                let words: Vec<u64> = (0..r.byte() % 5).map(|_| u64::from(r.byte())).collect();
                writer.words(&words);
            }
            2 => {
                let texts: Vec<String> = (0..r.byte() % 4).map(|_| r.text()).collect();
                writer.texts(&texts);
            }
            3 => {
                writer.text(&r.text());
            }
            _ => {
                let payload: Vec<u8> = (0..r.byte() % 9).map(|_| r.byte()).collect();
                writer.bytes(&payload);
            }
        }
    }
    invariants::checked_hex(&writer.finish_hex());
}

fn joint_experiment(r: &mut Reader) {
    let design = ["cluster", "complete", "other"][usize::from(r.byte()) % 3];
    let outcomes = (0..r.byte() % 3)
        .map(|index| OutcomeComponent {
            name: format!("y{}", index + r.byte() % 2),
            variable_id: r.text(),
            units: r.text(),
        })
        .collect();
    let spec = JointExperimentSpec {
        outcomes,
        assignment_design: design.to_owned(),
        population_id: r.text(),
        treated_regime_id: r.text(),
        control_regime_id: r.text(),
        horizon: u32::from(r.byte() % 4),
        adjustments: Vec::new(),
        exposure: Exposure::NoBetweenUnitInterference { assumption_id: r.text() },
    };
    let _ = adjustment_verdicts(design);
    let _ = compile_joint_experiment(spec);
}

fn mechanisms(r: &mut Reader) -> Vec<(ModelMechanism, MechanismStatus)> {
    (0..r.byte() % 5)
        .map(|_| {
            let action = usize::from(r.byte() % 3);
            let mechanism = match r.byte() % 4 {
                0 => ModelMechanism::InitialState,
                1 => ModelMechanism::Transition { action },
                2 => ModelMechanism::Observation { action },
                _ => ModelMechanism::Utility,
            };
            let status = if r.byte().is_multiple_of(2) {
                MechanismStatus::Invariant
            } else {
                MechanismStatus::Shifted
            };
            (mechanism, status)
        })
        .collect()
}

fn transported_policy_identities(r: &mut Reader) {
    let _ = plan_calibration();
    let _ = assumption_obligations(&[]);
    let _ = try_assumption_obligations(&[]);
    let diagram = SelectionDiagram {
        source_population: r.text(),
        target_population: r.text(),
        mechanisms: mechanisms(r),
    };
    invariants::checked_hex(&diagram.identity_hex());
    let invariance = TimeInvariance {
        source_period: r.text(),
        target_period: r.text(),
        horizon: usize::from(r.byte() % 5),
        mechanisms: mechanisms(r),
    };
    invariants::checked_hex(&invariance.identity_hex());
    let utility = TargetUtility {
        provenance: UtilityProvenance { source: r.text(), digest: r.text() },
        terminal: (0..r.byte() % 4).map(|_| r.real()).collect(),
        actions: (0..r.byte() % 3)
            .map(|_| ActionUtility {
                cost: r.real(),
                immediate: (0..r.byte() % 4).map(|_| r.real()).collect(),
                delayed: None,
            })
            .collect(),
    };
    invariants::checked_hex(&utility.identity_hex());
}

fn bridge_diagram(r: &mut Reader) {
    let diagram = BridgeSelectionDiagram {
        source_population: r.text(),
        target_population: r.text(),
        selection_targets: (0..r.byte() % 5).map(|_| r.text()).collect(),
    };
    invariants::checked_hex(&diagram.identity_hex());
}

fn bound_identity(r: &mut Reader) {
    let slot = IdentitySlot::ALL[usize::from(r.byte()) % IdentitySlot::ALL.len()];
    let required = IdentitySlot::ALL[usize::from(r.byte()) % IdentitySlot::ALL.len()];
    let mut bound = BoundIdentity::claim(r.digest());
    bound.slot = slot;
    let _ = facet_digest(&bound);
    let expected = if r.byte().is_multiple_of(2) {
        Some(ExpectedIdentity::artifact(r.digest()))
    } else {
        None
    };
    let _ = bind(required, &bound, expected.as_ref());
}

fn graph_identity(r: &mut Reader) {
    let count = usize::from(r.byte() % 8);
    let labels: Vec<IdentityNodeWire> = (0..count)
        .map(|_| match r.byte() % 3 {
            0 => IdentityNodeWire::Static { variable: u32::from(r.byte() % 8) },
            1 => IdentityNodeWire::Lagged {
                variable: u32::from(r.byte() % 8),
                lag: u32::from(r.byte() % 3),
            },
            _ => IdentityNodeWire::Context { variable: u32::from(r.byte() % 8), environment: None },
        })
        .collect();
    let _ = schema_aligned(&labels);
    let mut order: Vec<usize> = (0..count).collect();
    let mut position = vec![0u32; count];
    let _ = canonical_label_order(&labels, &mut order, &mut position);
    let span = u32::try_from(count.max(1)).unwrap_or(1);
    let pairs: Vec<(u32, u32)> = (0..r.byte() % 8)
        .map(|_| (u32::from(r.byte()) % span, u32::from(r.byte()) % span))
        .collect();
    for &pair in &pairs {
        let _ = canonical_pair(&position, pair, r.byte().is_multiple_of(2));
    }
    let mut scratch = vec![(0, 0); pairs.len()];
    let mut sorted = vec![(0, 0); pairs.len()];
    let mut counts = vec![0; count.max(1) + 1];
    sort_identity_pairs(&pairs, &mut scratch, &mut sorted, &mut counts);
}

fn wire_artifacts(selector: u8, bytes: &[u8]) {
    match selector {
        0 => {
            if let Ok(query) = serde_json::from_slice::<ObservationQueryWire>(bytes) {
                let _ = query.needs_composed_model();
                let _ = query.is_general();
                let _ = query.is_joint_measured();
                let _ = query.is_dependent_measured();
            }
        }
        1 => {
            if let Ok(record) = serde_json::from_slice::<PropagationChainRecordWire>(bytes) {
                let _ = propagation_chain_identity(&record);
            }
        }
        2 => {
            if let Ok(draft) = serde_json::from_slice::<PropagationChainDraftWire>(bytes) {
                let _ = propagation_chain_draft_identity(&draft);
            }
        }
        3 => {
            if let Ok(baseline) = serde_json::from_slice::<StalenessBaselineWire>(bytes) {
                let _ = baseline.expected_seal();
                let _ = baseline.expected_features();
            }
        }
        _ => {
            if let Ok(artifact) = serde_json::from_slice::<TemporalRecalcArtifactWire>(bytes) {
                let _ = artifact.premises_digest_v1();
                let _ = artifact.premises_digest_verifies();
                let _ = artifact.matches_reports(&[], 0.0);
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    let mut r = Reader(rest);
    match selector % 23 {
        0 => choice_contract(&mut r),
        1 | 2 => claim_boundary(&mut r),
        3 | 4 => revalidation(&mut r),
        5 => ledger_source(&mut r),
        6 => interface_composition(&mut r),
        7 => transformation(&mut r),
        8 | 9 => canonical_stream(&mut r),
        10 => joint_experiment(&mut r),
        11..=13 => transported_policy_identities(&mut r),
        14 => bridge_diagram(&mut r),
        15 => bound_identity(&mut r),
        16 | 17 => graph_identity(&mut r),
        wire => wire_artifacts(wire - 18, r.rest()),
    }
});
