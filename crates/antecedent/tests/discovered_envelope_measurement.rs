//! The compiled class envelope against the enumerated Markov equivalence classes.
//!
//! A d-separation oracle makes PC return the CPDAG of a known structure, so the class the
//! compiled `DiscoveredClassTransport` route reads is fixed by construction. The chain
//! `0 - 1 - 2` has exactly the three collider-free orientations `0 -> 1 -> 2`, `0 <- 1 -> 2` and
//! `0 <- 1 <- 2`; the collider `0 -> 2 <- 1` is compelled, so its class is the one member. The
//! members are enumerated here by hand from the two conditions that define the class (the
//! skeleton and no new collider), not by the library's graph code.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(clippy::cast_precision_loss, reason = "small enumeration counts and row indices")]

mod common;

use std::sync::Arc;

use antecedent::analysis::compiled_discovered_transport::{
    DiscoveredClassStage, DiscoveredClassTransportRequest,
};
use antecedent::analysis::discovered_transport::{
    DiscoveredTransportReport, EnvelopeStatus, MemberVerdict, formula_kind,
    transport_discovered_structure_with_context,
};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
use antecedent_stats::{
    CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
    PreparedCiTest, StatsError,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const SEED: u64 = 4_417;
const UNIT: &str = "structural.discovered_transport_envelope";
const CLASS_UNIT: &str = "design_based.discovered_class_transport";

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

// -- d-separation oracle (independent of the library's graphs) -----------------------------------

fn d_separated(parents: &[Vec<usize>], x: usize, y: usize, z: &[usize]) -> bool {
    let n = parents.len();
    let mut ancestral = vec![false; n];
    let mut stack: Vec<usize> = vec![x, y];
    stack.extend_from_slice(z);
    for &s in &stack {
        ancestral[s] = true;
    }
    while let Some(node) = stack.pop() {
        for &p in &parents[node] {
            if !ancestral[p] {
                ancestral[p] = true;
                stack.push(p);
            }
        }
    }
    let mut adj = vec![vec![false; n]; n];
    for node in 0..n {
        if !ancestral[node] {
            continue;
        }
        for &p in &parents[node] {
            adj[node][p] = true;
            adj[p][node] = true;
            for &q in &parents[node] {
                if p != q {
                    adj[p][q] = true;
                    adj[q][p] = true;
                }
            }
        }
    }
    let mut seen = vec![false; n];
    let mut frontier = vec![x];
    seen[x] = true;
    while let Some(node) = frontier.pop() {
        if node == y {
            return false;
        }
        for u in 0..n {
            if adj[node][u] && ancestral[u] && !seen[u] && !z.contains(&u) {
                seen[u] = true;
                frontier.push(u);
            }
        }
    }
    true
}

struct DsepOracle {
    parents: Vec<Vec<usize>>,
}

impl ConditionalIndependenceTest for DsepOracle {
    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        _workspace: &mut CiWorkspace,
        _ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let results = request
            .queries
            .iter()
            .map(|q| {
                let z = &request.z_flat[q.z_start..q.z_start + q.z_len];
                let separated = d_separated(&self.parents, q.x, q.y, z);
                CiResult {
                    statistic: if separated { 0.0 } else { 1.0 },
                    p_value: if separated { 1.0 } else { 0.0 },
                    df: 0.0,
                    ci: None,
                }
            })
            .collect();
        Ok(CiBatchResult { results })
    }
}

/// Named columns of constant values: the oracle ignores them.
fn rows(n_vars: usize, n: usize) -> TabularData {
    let columns: Vec<(String, Vec<f64>)> = (0..n_vars)
        .map(|i| (format!("v{i}"), (0..n).map(|r| ((r * (i + 3)) % 7) as f64).collect()))
        .collect();
    TabularData::from_f64_columns(columns.iter().map(|(n, c)| (n.as_str(), c.as_slice()))).unwrap()
}

fn contract(label: &str, parents: Vec<Vec<usize>>) -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..3).map(VariableId::from_raw).collect(),
        CiTestSpec::declared(label, Arc::new(DsepOracle { parents })),
        SEED,
    );
    contract.fdr = None;
    contract
}

/// `E[outcome | do(v0)]` from an experiment on `v0`, trial to clinic.
fn query() -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(2),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "clinic",
        [v(0)],
    )
}

fn has_member<'a>(
    report: &'a DiscoveredTransportReport,
    edges: &[(u32, u32)],
) -> Option<&'a MemberVerdict> {
    let want: Vec<(VariableId, VariableId)> = edges.iter().map(|&(p, c)| (v(p), v(c))).collect();
    report
        .envelope()
        .members()
        .iter()
        .find(|member| member.directed_edges == want)
        .map(|member| &member.verdict)
}

fn identified_kind(verdict: Option<&MemberVerdict>) -> &'static str {
    match verdict {
        Some(MemberVerdict::Identified { formula, .. }) => formula_kind(formula),
        _ => "absent_or_not_identified",
    }
}

/// The indicator vector of the class envelope's facts against the hand enumeration.
fn class_facts(
    chain: &DiscoveredTransportReport,
    collider: &DiscoveredTransportReport,
) -> (Vec<f64>, Vec<f64>) {
    let chain_env = chain.envelope();
    let collider_env = collider.envelope();
    // Hand enumeration. Chain: skeleton 0-1, 1-2, no collider at 1, so the orientations of the
    // two edges are the four pairs minus the collider 0 -> 1 <- 2: three DAGs. The compelled
    // collider has one member.
    let flag = |value: bool| f64::from(u8::from(value));
    let got = vec![
        chain_env.members().len() as f64,
        flag(has_member(chain, &[(0, 1), (1, 2)]).is_some()),
        flag(has_member(chain, &[(1, 0), (1, 2)]).is_some()),
        flag(has_member(chain, &[(1, 0), (2, 1)]).is_some()),
        flag(has_member(chain, &[(0, 1), (2, 1)]).is_some()),
        flag(chain_env.enumeration_complete()),
        flag(chain_env.status() == EnvelopeStatus::IdentifiedInEveryMember),
        flag(chain_env.formulas_agree()),
        flag(identified_kind(has_member(chain, &[(0, 1), (1, 2)])) == "recursive_factorization"),
        flag(identified_kind(has_member(chain, &[(1, 0), (2, 1)])) == "direct"),
        collider_env.members().len() as f64,
        flag(has_member(collider, &[(0, 2), (1, 2)]).is_some()),
        flag(collider_env.formulas_agree()),
        flag(identified_kind(has_member(collider, &[(0, 2), (1, 2)])) == "standardize"),
    ];
    let want = vec![3.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    (got, want)
}

/// The two oracle classes, each as the report of `read`.
fn read_both(
    read: impl Fn(&antecedent_discovery::selective::DiscoveryOutcome) -> DiscoveredTransportReport,
) -> (Vec<f64>, Vec<f64>) {
    let outcome = |contract: StaticDiscoveryContract| {
        let request = DiscoveredClassTransportRequest::new(
            contract,
            rows(3, 60),
            vec![v(1)],
            query(),
            DiscoveredClassStage::Envelope,
        )
        .with_member_bound(64);
        antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport::compile(request, &ctx()).unwrap().execute(&ctx()).unwrap()
    };
    let chain = outcome(contract("dsep:chain3", vec![vec![], vec![0], vec![1]]));
    let collider = outcome(contract("dsep:collider3", vec![vec![], vec![], vec![0, 1]]));
    class_facts(&read(&chain.outcome), &read(&collider.outcome))
}

fn score(unit: &'static str, test: &'static str, got: &[f64], want: &[f64]) {
    assert_eq!(got, want, "{test}: the class envelope departs from the enumerated class");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product("transport.cpdag_class_envelope.members.1");
    tally.bind_validation(
        &Construction {
            query: "ClassEnvelope".into(),
            graph_class: "Cpdag".into(),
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
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: 60,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got.to_vec(), got == want);
    tally.assert_exact_fixture("equals_the_enumerated_class");
}

/// The compiled `DiscoveredClassTransport` route's envelope stage: its transport report holds
/// the enumerated class.
#[doc = "antecedent-measurement-group 2573 once"]
#[doc = "antecedent-measurement-assay capability:design_based.discovered_class_transport transport.cpdag_class_envelope.members.1 cov.class_envelope.cpdag.frequentist.none.l95.compiled_class_route_envelope_is_the_enumerated_markov_class.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compiled_class_route_envelope_is_the_enumerated_markov_class() {
    antecedent::evidence_unit!("capability", "design_based.discovered_class_transport");
    let handle = antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(|| {
            let outcome = |contract: StaticDiscoveryContract| {
                let request = DiscoveredClassTransportRequest::new(
                    contract,
                    rows(3, 60),
                    vec![v(1)],
                    query(),
                    DiscoveredClassStage::Envelope,
                )
                .with_member_bound(64);
                antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport::compile(request, &ctx())
                    .unwrap()
                    .execute(&ctx())
                    .unwrap()
                    .transport
                    .unwrap()
            };
            let chain = outcome(contract("dsep:chain3", vec![vec![], vec![0], vec![1]]));
            let collider = outcome(contract("dsep:collider3", vec![vec![], vec![], vec![0, 1]]));
            class_facts(&chain, &collider)
        })
        .unwrap();
    let (got, want) = handle.join().unwrap();
    score(CLASS_UNIT, "compiled_class_route_envelope_is_the_enumerated_markov_class", &got, &want);
}

/// The envelope route's own entry, `transport_discovered_structure_with_context`, read on the
/// discovery outcome a compiled search returned; outside a dispatch it enters the envelope
/// family as its own program.
#[doc = "antecedent-measurement-group 2565 once"]
#[doc = "antecedent-measurement-assay capability:structural.discovered_transport_envelope transport.cpdag_class_envelope.members.1 cov.class_envelope.cpdag.frequentist.none.l95.compiled_class_envelope_is_the_enumerated_markov_class.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compiled_class_envelope_is_the_enumerated_markov_class() {
    antecedent::evidence_unit!("capability", "structural.discovered_transport_envelope");
    let handle = antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(|| {
            read_both(|outcome| {
                transport_discovered_structure_with_context(outcome, &[v(1)], &query(), 64, &ctx())
                    .unwrap()
            })
        })
        .unwrap();
    let (got, want) = handle.join().unwrap();
    score(UNIT, "compiled_class_envelope_is_the_enumerated_markov_class", &got, &want);
}
