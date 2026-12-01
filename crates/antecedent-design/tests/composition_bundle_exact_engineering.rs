//! Engineering tests of the surface `composition_bundle_exact.rs` covers. `composition_bundle_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_design::composition_bundle::{
    BundleConsumer, BundleLimits, BundleNode, BundleStage, ClaimLabel, CompositionBundle,
    ConsumedBundle, FACT_LAW, FACT_REQUIRES_LAW, FACT_SNAPSHOT, NodeFailure, NodeKind, NodeStatus,
    NodeVerifier, ProviderOrData, SuppliedSources, UpstreamNode, VerifiedNode,
};

/// Reads `law=<x>;snap=<y>;requires=<z>;v=<n>` from the node's own bytes.
struct TextVerifier(NodeKind);

impl NodeVerifier for TextVerifier {
    fn kind(&self) -> NodeKind {
        self.0
    }

    fn verify(
        &self,
        _node_id: &str,
        bytes: &[u8],
        _upstream: &[UpstreamNode<'_>],
    ) -> Result<VerifiedNode, NodeFailure> {
        let text = std::str::from_utf8(bytes).map_err(|_| NodeFailure {
            stage: BundleStage::TamperedQuantity,
            reason: "not text".into(),
        })?;
        let mut facts = BTreeMap::new();
        let mut values = Vec::new();
        for part in text.split(';') {
            let (key, value) = part.split_once('=').unwrap();
            match key {
                "law" => drop(facts.insert(FACT_LAW.to_owned(), value.to_owned())),
                "snap" => drop(facts.insert(FACT_SNAPSHOT.to_owned(), value.to_owned())),
                "requires" => drop(facts.insert(FACT_REQUIRES_LAW.to_owned(), value.to_owned())),
                "v" => values.push(("v".to_owned(), value.parse::<f64>().unwrap())),
                _ => {}
            }
        }
        Ok(VerifiedNode { identity: text.to_owned(), facts, values })
    }
}

fn node(id: &str, kind: NodeKind, text: &str) -> BundleNode {
    BundleNode::embedded(id, kind, text, text.as_bytes().to_vec())
}

fn bundle(mean_a: &str) -> CompositionBundle {
    let nodes = vec![
        BundleNode::reference(
            "snapshot",
            NodeKind::CausalContract,
            "program-1",
            ProviderOrData::Data { snapshot_id: "S1".into(), digest: "d1".into() },
        )
        .with_fact(FACT_SNAPSHOT, "S1"),
        node("meanA", NodeKind::ExternalClaim, mean_a),
        node("jointB", NodeKind::Distribution, "law=joint_draw;snap=S1;v=5"),
        node("jointC", NodeKind::Distribution, "law=joint_draw;snap=S2;v=7"),
        node("r_mean", NodeKind::DecisionResult, "snap=S1;v=1"),
        node("r_mix", NodeKind::DecisionResult, "snap=S1;v=2"),
        node("r_joint", NodeKind::DecisionResult, "requires=joint_draw;snap=S1;v=3"),
        node("r_strict", NodeKind::DecisionResult, "requires=joint_draw;snap=S1;v=4"),
        node("r_bad", NodeKind::DecisionResult, "snap=S1;v=6"),
    ];
    let edges: Vec<(String, String)> = [
        ("snapshot", "meanA"),
        ("snapshot", "jointB"),
        ("snapshot", "jointC"),
        ("meanA", "r_mean"),
        ("meanA", "r_mix"),
        ("jointB", "r_mix"),
        ("jointB", "r_joint"),
        ("meanA", "r_strict"),
        ("jointB", "r_strict"),
        ("jointC", "r_bad"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
    .collect();
    CompositionBundle::new(nodes, &edges, &BundleLimits::default()).unwrap()
}

fn consume(bundle: &CompositionBundle, supplied: &SuppliedSources) -> ConsumedBundle {
    let consumer = BundleConsumer::new()
        .register(Box::new(TextVerifier(NodeKind::ExternalClaim)))
        .register(Box::new(TextVerifier(NodeKind::Distribution)))
        .register(Box::new(TextVerifier(NodeKind::DecisionResult)));
    let limits = BundleLimits::default();
    let bytes = bundle.to_bytes("composed", &limits).unwrap();
    consumer.consume(&bytes, &limits, bundle.identity(), supplied).unwrap()
}

const MEAN_A: &str = "law=mean_only;snap=S1;v=3";

#[test]
fn an_unsupplied_snapshot_reference_is_unresolved_but_does_not_fail_its_descendants() {
    let consumed = consume(&bundle(MEAN_A), &SuppliedSources::default());
    assert!(matches!(
        consumed.node("snapshot").unwrap().status,
        NodeStatus::ReferenceUnresolved { .. }
    ));
    assert_eq!(consumed.node("meanA").unwrap().status, NodeStatus::Verified);
    assert_eq!(consumed.node("r_joint").unwrap().claim_label, Some(ClaimLabel::JointDraw));
    // A wrong digest for the supplied snapshot fails the reference itself.
    let wrong = consume(&bundle(MEAN_A), &SuppliedSources::default().with_data("S1", "other"));
    assert!(matches!(
        wrong.node("snapshot").unwrap().status,
        NodeStatus::Failed { stage: BundleStage::GraphOrSnapshotMismatch, .. }
    ));
}

#[test]
fn changing_one_component_changes_the_digest_of_exactly_itself_and_its_descendants() {
    let before = bundle(MEAN_A);
    let after = bundle("law=mean_only;snap=S1;v=4");
    let ids = [
        "snapshot", "meanA", "jointB", "jointC", "r_mean", "r_mix", "r_joint", "r_strict", "r_bad",
    ];
    let changed: Vec<&str> = ids
        .into_iter()
        .filter(|id| before.chain_digest(id).unwrap() != after.chain_digest(id).unwrap())
        .collect();
    assert_eq!(changed, vec!["meanA", "r_mean", "r_mix", "r_strict"]);
    assert_ne!(before.identity(), after.identity());
}
