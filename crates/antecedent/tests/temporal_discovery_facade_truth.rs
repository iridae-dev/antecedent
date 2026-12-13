//! Facade truth for the discovered temporal class envelope: the compiled
//! `antecedent::analysis::compiled_discovered_temporal_transport::CompiledDiscoveredTemporalClassTransport::compile` route searches a planted lagged process,
//! reads the class at a declared horizon and estimates over it.
//!
//! Planted process (three binary series, one step per row): `x_t` is a fair coin;
//! `z_t` is a two-state chain whose transition is population specific (the declared selection
//! target): `P(z_t = 1) = 0.2 + 0.5 z_{t-1}` in the source and `0.6 - 0.4 z_{t-1}` in the
//! target; `P(y_t = 1) = 0.1 + 0.4 x_{t-1} + 0.3 z_{t-1} + 0.1 x_{t-1} z_{t-1}` in both. The
//! transported response `E*[y_t | do(x_{t-1} = a)]` is identified by adjusting for `z_{t-1}`
//! with its target law, so it is `(1 - pi) p(a, 0) + pi p(a, 1)` with the target chain's
//! stationary `pi = 0.6 / 1.4`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    reason = "a deterministic generator draws uniforms from 53 random bits"
)]

use std::sync::Arc;

use antecedent::analysis::compiled_discovered_temporal_transport::{
    DiscoveredTemporalClassStage, DiscoveredTemporalClassTransportRequest,
};
use antecedent::analysis::compiled_discovered_transport::DiscoveredClassEvidence;
use antecedent::analysis::discovered_transport::EnvelopeStatus;
use antecedent::analysis::discovered_transport_estimate::AnswerKind;
use antecedent::analysis::discovered_transport_temporal::{LaggedEdge, TemporalHorizon};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_discovery::selective::{CiTestSpec, TemporalAlgorithm, TemporalDiscoveryContract};

const SEED: u64 = 1;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// `P(y_t = 1 | x_{t-1} = x, z_{t-1} = z)`.
fn p_y(x: f64, z: f64) -> f64 {
    0.1 + 0.4 * x + 0.3 * z + 0.1 * x * z
}

/// The planted process as a series (`v0 = x`, `v1 = y`, `v2 = z`) and as a time-ordered table.
fn lagged(steps: usize, target: bool, seed: u64) -> (TimeSeriesData, TabularData) {
    let mut draws = Lcg(seed);
    let (mut xs, mut ys, mut zs) = (vec![0.0], vec![0.0], vec![0.0]);
    for t in 1..steps {
        let pz = if target { 0.6 - 0.4 * zs[t - 1] } else { 0.2 + 0.5 * zs[t - 1] };
        zs.push(f64::from(u8::from(draws.uniform() < pz)));
        xs.push(f64::from(u8::from(draws.uniform() < 0.5)));
        ys.push(f64::from(u8::from(draws.uniform() < p_y(xs[t - 1], zs[t - 1]))));
    }
    let columns = [("v0", xs.as_slice()), ("v1", ys.as_slice()), ("v2", zs.as_slice())];
    (
        TimeSeriesData::from_f64_columns(columns, 1_000_000_000).unwrap(),
        TabularData::from_f64_columns(columns).unwrap(),
    )
}

fn query() -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(1),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "clinic",
        [v(0)],
    )
}

/// The compiled temporal class route on the planted process (20 000 source steps searched by
/// PCMCI+ with partial correlation, horizon one step, `z` the selection target). Asserted
/// against the planted structure: the enumeration is complete, every member contains the
/// planted lagged edges `x -1-> y`, `z -1-> y` and `z -1-> z`, and every member is identified
/// with one formula. Asserted against the hand-computed transported response: each level of the
/// point answer is within 0.02 of `(1 - pi) p(a, 0) + pi p(a, 1)`, `pi = 0.6 / 1.4` the target
/// chain's stationary law (at 20 000 steps each level's standard error is about 0.004, so 0.02
/// is five of them).
#[test]
fn compiled_temporal_class_envelope_certifies_the_planted_structure_and_transports_its_response() {
    on_large_stack(|| {
        let (series, source) = lagged(20_000, false, 41);
        let (_, target) = lagged(20_000, true, 42);
        let contract = TemporalDiscoveryContract::new(
            TemporalAlgorithm::PcmciPlus,
            vec![v(0), v(1), v(2)],
            CiTestSpec::named("parcorr"),
            SEED,
        );
        let mut evidence = DiscoveredClassEvidence::new(source, target);
        evidence.bootstrap_replicates = 40;
        let request = DiscoveredTemporalClassTransportRequest::new(
            contract,
            series,
            TemporalHorizon { horizon_steps: 1, history: None },
            vec![v(2)],
            query(),
            DiscoveredTemporalClassStage::Estimate { evidence },
        )
        .with_member_bound(64);
        let run = antecedent::analysis::compiled_discovered_temporal_transport::CompiledDiscoveredTemporalClassTransport::compile(request, &ctx())
            .unwrap()
            .execute(&ctx())
            .unwrap();
        antecedent::evidence_unit!("capability", "temporal.discovered_temporal_class_envelope");

        let Ok(report) = &run.transport else {
            panic!("the planted class is transportable at the horizon");
        };
        let envelope = report.envelope();
        assert!(envelope.enumeration_complete());
        assert!(!envelope.members().is_empty());
        let planted = [
            LaggedEdge { from: v(0), to: v(1), lag: 1 },
            LaggedEdge { from: v(2), to: v(1), lag: 1 },
            LaggedEdge { from: v(2), to: v(2), lag: 1 },
        ];
        for member in envelope.members() {
            for edge in &planted {
                assert!(
                    member.directed_edges.contains(edge),
                    "a member lacks the planted edge {edge:?}: {:?}",
                    member.directed_edges
                );
            }
        }
        assert_eq!(envelope.status(), EnvelopeStatus::IdentifiedInEveryMember);
        assert_eq!(envelope.identified_members(), envelope.members().len());
        assert!(envelope.formulas_agree());

        let Some(Ok(estimate)) = &run.estimate else {
            panic!("the estimate stage estimates over the identified class");
        };
        let answer = estimate.answer();
        assert_eq!(answer.kind, AnswerKind::Point);
        let pi = 0.6 / 1.4;
        assert_eq!(answer.levels.len(), 2);
        for (level, a) in answer.levels.iter().zip([0.0, 1.0]) {
            let truth = (1.0 - pi) * p_y(a, 0.0) + pi * p_y(a, 1.0);
            assert!((level.low - truth).abs() < 0.02, "level {a}: {} vs {truth}", level.low);
        }
    });
}
