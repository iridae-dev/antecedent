//! Engineering tests of the surface `composition_provenance_exact.rs` covers. `composition_provenance_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_contract::{CompositionLink, CompositionStage as S, ProvenanceChain};

type Row = (&'static str, S, Vec<&'static str>);

fn chain(contract: &'static str) -> (ProvenanceChain, Vec<&'static str>) {
    let rows: Vec<Row> = vec![
        (contract, S::CausalContract, vec![]),
        ("data:snapshot-1", S::Data, vec![contract]),
        ("provider:lab/curve@v1", S::ExternalProvider, vec!["data:snapshot-1"]),
        ("distribution:d1", S::DistributionArtifact, vec![]),
        ("transform:joint", S::Transformation, vec!["distribution:d1"]),
        ("decision:u1", S::DecisionContract, vec![contract]),
        ("data:other", S::Data, vec![]),
        ("claim", S::Claim, vec!["transform:joint", "decision:u1"]),
    ];
    let ids = rows.iter().map(|r| r.0).collect();
    let links = rows
        .iter()
        .map(|(id, stage, parents)| CompositionLink {
            id: (*id).to_owned(),
            stage: *stage,
            parents: parents.iter().map(|p| (*p).to_owned()).collect(),
            declared_parent_digests: None,
        })
        .collect();
    (ProvenanceChain::new(links).unwrap(), ids)
}

/// The lineage of the claim is exactly its ancestors: the transformation, the distribution, the
/// decision contract and the contract behind it. The data snapshot, the provider and the
/// unrelated link are not behind the claim.
#[test]
fn the_lineage_of_the_claim_is_exactly_its_hand_derived_ancestors() {
    let (chain, _) = chain("contract:c");
    let lineage: BTreeSet<&str> =
        chain.lineage("claim").unwrap().iter().map(|l| l.id.as_str()).collect();
    assert_eq!(
        lineage,
        BTreeSet::from([
            "claim",
            "transform:joint",
            "distribution:d1",
            "decision:u1",
            "contract:c"
        ])
    );
    let stages: BTreeSet<S> = chain.stages_behind("claim").unwrap().into_iter().collect();
    assert_eq!(
        stages,
        BTreeSet::from([
            S::Claim,
            S::Transformation,
            S::DistributionArtifact,
            S::DecisionContract,
            S::CausalContract
        ])
    );
}
