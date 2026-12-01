//! Engineering tests of the surface `propagation_chain_known_truth.rs` covers. `propagation_chain_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::propagation_chain::PropagationChain;
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind,
};
use antecedent_core::ExecutionContext;
use antecedent_io::propagation_chain_record::{
    ChainCoefficientWire, ChainOpWire, ChainStageWire,
    STATUS_CURRENT,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

#[cfg(feature = "evidence-trace")]
fn chain_publications() -> Option<usize> {
    let path = std::env::var_os(antecedent::support::TRACE_ENV)?;
    let current = std::thread::current();
    let name = current.name().unwrap();
    Some(
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter(|line| {
                let fields = line.split('\t').collect::<Vec<_>>();
                fields.first() == Some(&"route")
                    && fields.get(2..6)
                        == Some(
                            &[
                                name,
                                "PropagationChain",
                                "capability",
                                "composition.propagation_chain",
                            ][..],
                        )
            })
            .count(),
    )
}

#[test]
fn refused_authority_reconciliation_publishes_no_partial_withdrawal() {
    use antecedent::analysis::propagation_chain::{FamilyDependence, FamilyEstimate, family_table};
    use antecedent_contract::evidence_ledger::{
        EvidenceLedger, ObservationId, SourceDeclaration, SourceKind,
    };

    let mut ledger = EvidenceLedger::new();
    let mut source =
        |name: &str| {
            ledger
                .add_source(SourceDeclaration::new(name, SourceKind::Experiment).with_observations(
                    [ObservationId::from_key("authority-replay", name.as_bytes())],
                ))
                .unwrap()
        };
    let x = source("x");
    let absent = source("absent");
    let mut family = family_table(
        "authority",
        &[
            FamilyEstimate::new("x", 1.0, 0.5, LawMeaning::Posterior).with_authority(x),
            FamilyEstimate::new("absent", 2.0, 0.5, LawMeaning::Posterior).with_authority(absent),
        ],
        &FamilyDependence::LedgerOverlap,
        Some(&ledger),
        64,
        5,
    )
    .unwrap();
    family.sources.retain(|source| source.id == "x");
    let chain = PropagationChain::seal(
        family.draft(
            ChainReading::Spread,
            "output",
            vec![ChainStageWire::new(
                "output",
                StageKind::Transport,
                &["x"],
                ChainOpWire::affine(
                    ChainCoefficientWire::fixed(1.0),
                    ChainCoefficientWire::fixed(0.0),
                ),
            )],
        ),
        &ctx(),
    )
    .unwrap();
    ledger.withdraw_source(x, "withdrawn").unwrap();
    ledger.withdraw_source(absent, "withdrawn").unwrap();
    #[cfg(feature = "evidence-trace")]
    let before = chain_publications();
    assert!(family.authority.apply(&chain, &ledger, &ctx()).is_err());
    assert_eq!(chain.stage("output").unwrap().status, STATUS_CURRENT);
    #[cfg(feature = "evidence-trace")]
    assert_eq!(chain_publications(), before);
}
