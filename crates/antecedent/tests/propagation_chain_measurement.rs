//! The chain values match the declared algebra.
//!
//! Independent two-point laws on `{0, 2}` have product mean `1`. The enclosure
//! of `2 e - c` for `e` in `[0, 1]` and `c` in `[0.1, 0.4]` is `[-0.4, 1.9]`.
//! Sampling draws `{1, 2, 3}` plus a bias in `[0, 1]` average to `[2, 3]`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::propagation_chain::{
    PropagationChain, compile_propagation_chain, independent_product_table,
};
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind, TableConstruction,
};
use antecedent_core::ExecutionContext;
use antecedent_io::propagation_chain_record::{
    ChainOpWire, ChainSourceWire, ChainStageWire, PropagationChainRecordWire,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn execute(draft: PropagationChainRecordWire, ctx: &ExecutionContext) -> PropagationChain {
    compile_propagation_chain(draft, ctx).unwrap().execute(ctx).unwrap()
}

fn product_mean(ctx: &ExecutionContext) -> f64 {
    let table = independent_product_table(&[vec![0.0, 2.0], vec![0.0, 2.0]], Some(16)).unwrap();
    let chain = execute(
        PropagationChain::draft(
            TableConstruction::IndependentProduct,
            ChainReading::Spread,
            "product",
            vec![
                ChainSourceWire::draws("x", LawMeaning::Posterior, "product-table", &table[0]),
                ChainSourceWire::draws("y", LawMeaning::Posterior, "product-table", &table[1]),
            ],
            vec![ChainStageWire::new(
                "product",
                StageKind::DerivedQuantity,
                &["x", "y"],
                ChainOpWire::binary("product"),
            )],
        ),
        ctx,
    );
    chain.answer().unwrap().value("mean").unwrap()
}

fn enclosure(ctx: &ExecutionContext) -> [f64; 2] {
    let chain = execute(
        PropagationChain::draft(
            TableConstruction::JointDraws,
            ChainReading::Enclosure,
            "net",
            vec![
                ChainSourceWire::interval("effect", 0.0, 1.0),
                ChainSourceWire::interval("cost", 0.1, 0.4),
                ChainSourceWire::point("rate", 2.0),
            ],
            vec![
                ChainStageWire::new(
                    "scaled",
                    StageKind::Transport,
                    &["effect", "rate"],
                    ChainOpWire::binary("product"),
                ),
                ChainStageWire::new(
                    "net",
                    StageKind::DerivedQuantity,
                    &["scaled", "cost"],
                    ChainOpWire::binary("difference"),
                ),
            ],
        ),
        ctx,
    );
    let net = chain.stage("net").unwrap();
    [net.value("lower").unwrap(), net.value("upper").unwrap()]
}

fn envelope(ctx: &ExecutionContext) -> [f64; 2] {
    let chain = execute(
        PropagationChain::draft(
            TableConstruction::JointDraws,
            ChainReading::AssumptionEnvelope,
            "answer",
            vec![
                ChainSourceWire::draws("estimate", LawMeaning::Sampling, "table", &[1.0, 2.0, 3.0]),
                ChainSourceWire::interval("bias", 0.0, 1.0),
            ],
            vec![ChainStageWire::new(
                "answer",
                StageKind::DerivedQuantity,
                &["estimate", "bias"],
                ChainOpWire::binary("sum"),
            )],
        )
        .with_output_quantity(ScientificQuantityWire {
            version: 1,
            variable_id: "study.estimate_plus_bias".into(),
            variable_name: "Estimate plus bias".into(),
            role: "outcome".into(),
            units: "points".into(),
            population_id: "target".into(),
            regime_id: "observed".into(),
            horizon: 1,
            functional_id: "mean".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }),
        ctx,
    );
    let answer = chain.answer().unwrap();
    [answer.value("lower").unwrap(), answer.value("upper").unwrap()]
}

#[doc = "antecedent-measurement-group 2144 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.propagation_chain composition.propagation_chain.values.1 cov.chain_values.not_applicable.frequentist.none.l95.chain_values_match_the_hand_algebra.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn chain_values_match_the_hand_algebra() {
    let ctx = ExecutionContext::for_tests(5);
    let bounds = enclosure(&ctx);
    let ends = envelope(&ctx);
    let got = vec![product_mean(&ctx), bounds[0], bounds[1], ends[0], ends[1]];
    let want = [1.0, -0.4, 1.9, 2.0, 3.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "chain_values_match_the_hand_algebra",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "propagation_chain.propagation_chain")
    .for_product("composition.propagation_chain.values.1");
    tally.bind_validation(
        &Construction {
            query: "ChainValues".into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some("capability\tpropagation_chain.propagation_chain".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
