//! Fixed chain-recovery posterior.
//!
//! The ordered-response SCM is enumerated directly: `P(X1 = 1) = 0.37`,
//! `P(X2 = 1 | X1) = (0.2, 0.7)`, head response `0.65`, and a dependent tail.
//! A concentration of `1e-8` updates the pattern table. The recovery of that
//! posterior mean stays at the enumerated joint.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::collections::BTreeMap;

use antecedent::analysis::posterior_point;
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_estimate::posterior_mean::{DirichletNamespace, PosteriorRequest};
use antecedent_estimate::{ChainPatternLaw, evaluate_chain_recovery};
use antecedent_graph::{Admg, NodeRef};
use antecedent_identify::{
    ChainPartial, ChainRecoveryDecision, ChainRecoveryPlan, ChainRecoveryQuery,
    decide_chain_recovery,
};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;
const IDS: [u32; 6] = [0, 1, 2, 3, 4, 5];

fn scm() -> (ChainPatternLaw, [[f64; 2]; 2]) {
    let mut both = [[0.0; 2]; 2];
    let mut only = [[0.0; 2]; 2];
    let mut neither = 0.0;
    let mut truth = [[0.0; 2]; 2];
    for cell in 0..16_usize {
        let x = [(cell >> 3) & 1, (cell >> 2) & 1];
        let r = [(cell >> 1) & 1, cell & 1];
        let p_x1 = if x[0] == 1 { 0.37 } else { 0.63 };
        let p_x2_one = if x[0] == 1 { 0.7 } else { 0.2 };
        let p_x2 = if x[1] == 1 { p_x2_one } else { 1.0 - p_x2_one };
        let p_head = if r[0] == 1 { 0.65 } else { 0.35 };
        let tail_one = [[0.4, 0.55], [0.3, 0.8]][r[0]][x[0]];
        let p_tail = if r[1] == 1 { tail_one } else { 1.0 - tail_one };
        let mass = p_x1 * p_x2 * p_head * p_tail;
        truth[x[0]][x[1]] += mass;
        match (r[0], r[1]) {
            (1, 1) => both[x[0]][x[1]] += mass,
            (1, 0) => only[0][x[0]] += mass,
            (0, 1) => only[1][x[1]] += mass,
            _ => neither += mass,
        }
    }
    (ChainPatternLaw::new(both, only[0], only[1], neither).unwrap(), truth)
}

fn pattern_cells(law: &ChainPatternLaw) -> Vec<f64> {
    law.both()
        .iter()
        .flatten()
        .copied()
        .chain(law.only_first().iter().copied())
        .chain(law.only_second().iter().copied())
        .chain(std::iter::once(law.neither()))
        .collect()
}

fn pattern_from(cells: &[f64]) -> ChainPatternLaw {
    ChainPatternLaw::new(
        [[cells[0], cells[1]], [cells[2], cells[3]]],
        [cells[4], cells[5]],
        [cells[6], cells[7]],
        cells[8],
    )
    .unwrap()
}

fn plan() -> ChainRecoveryPlan {
    let mut graph = Admg::empty();
    let mut dense = BTreeMap::new();
    for raw in IDS {
        let id = graph.add_node(NodeRef::Static(VariableId::from_raw(raw))).unwrap();
        dense.insert(raw, id);
    }
    let [x1, x2, r1, r2, p1, p2] = IDS;
    for (from, to) in [(x1, x2), (x1, p1), (r1, p1), (x2, p2), (r2, p2), (r1, r2), (x1, r2)] {
        graph.insert_directed(dense[&from], dense[&to]).unwrap();
    }
    let variable = VariableId::from_raw;
    let query = ChainRecoveryQuery {
        first: ChainPartial { variable: variable(x1), response: variable(r1), proxy: variable(p1) },
        second: ChainPartial {
            variable: variable(x2),
            response: variable(r2),
            proxy: variable(p2),
        },
    };
    match decide_chain_recovery(&graph, &query, &ExecutionContext::for_tests(1)).unwrap() {
        ChainRecoveryDecision::Recovered(plan) => *plan,
        ChainRecoveryDecision::NonRecoverable(_) => panic!("expected a recovery plan"),
    }
}

#[doc = "antecedent-measurement-group 2021 once"]
#[doc = "antecedent-measurement-assay capability:design_based.chain_observation_recovery_bayesian recovery.chain_observation.bayesian.point.1 cov.chain_recovery.not_applicable.frequentist.none.l95.chain_recovery_posterior_matches_the_fixture.v2_validation_not_applicable.enumerated"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn chain_recovery_posterior_matches_the_fixture() {
    let (observed, truth) = scm();
    let recovery = plan();
    let frequentist = evaluate_chain_recovery(&recovery, &observed).unwrap();
    for (x1, row) in truth.iter().enumerate() {
        for (x2, cell) in row.iter().enumerate() {
            let got = frequentist.cells()[x1][x2];
            assert!((got - cell).abs() < 1e-12, "enumerated recovery {got} vs {cell}");
        }
    }
    let test = "chain_recovery_posterior_matches_the_fixture";
    let unit = "design_based.chain_observation_recovery_bayesian";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "dependent_ordered_response", interval: "none" },
        LEVEL,
    )
    .labelled("enumerated")
    .measures("capability", unit)
    .for_product("recovery.chain_observation.bayesian.point.1");
    let construction = Construction {
        query: "ChainRecovery".into(),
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
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 16,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let cells = pattern_cells(&observed);
    for returned in map_replicates(1, |_| -> Vec<f64> {
        let mean = posterior_point::dirichlet_mean(
            &cells,
            PosteriorRequest::IndependentNormal { scale: 1e-8 },
            DirichletNamespace::ChainRecovery,
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
        let recovered = evaluate_chain_recovery(&recovery, &pattern_from(&mean)).unwrap();
        let mut values = Vec::new();
        for row in recovered.cells() {
            values.extend(row);
        }
        values
    }) {
        let matched = returned.len() == 4
            && (0..2).all(|x1| {
                (0..2).all(|x2| {
                    let got = returned[x1 * 2 + x2];
                    let want: f64 = truth[x1][x2];
                    (got - want).abs() <= 1e-5
                })
            });
        assert!(matched, "enumerated: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}
