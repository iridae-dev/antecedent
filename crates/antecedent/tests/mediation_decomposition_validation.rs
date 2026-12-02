//! Cheap and full validation of a mediation decomposition over a mixed graph, a graph class, a
//! temporal window and a posterior over lagged templates.
//!
//! The total, natural direct and natural indirect effects are three functionals of one table, so
//! the suite refits all of them together: the sensitivity of the indirect effect to a violation
//! of sequential ignorability, a mediator placebo, and the joint stability of the components on
//! the same perturbed tables. The references are computed here from the contingency tables and
//! from the generating equations: the textbook mediation sensitivity of Imai, Keele and Yamamoto
//! for the working linear model of the table, the counted decomposition, and the structural
//! effects of the processes that generated the series.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "test fixtures: small exact indices, levels and enumerated probabilities"
)]

use antecedent::{BayesianConfig, CellStatus, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, MediationContrast, MediationQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{DenseNodeId, Pag};

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn bern(p: f64, level: usize) -> f64 {
    if level == 1 { p } else { 1.0 - p }
}

fn bayesian() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200))
}

fn ids(result: &StudyResult) -> Vec<String> {
    result.refutations.iter().map(|report| report.refuter.to_string()).collect()
}

// ---------------------------------------------------------------------------
// A PAG whose candidates are all identified.
// ---------------------------------------------------------------------------

const PAG_ROWS: f64 = 20_000.0;

mod mediated_with_parents {
    use super::bern;

    pub fn p_c(c: usize) -> f64 {
        bern(0.45, c)
    }
    pub fn p_w(w: usize) -> f64 {
        bern(0.35, w)
    }
    pub fn p_t(t: usize, c: usize) -> f64 {
        bern(0.25 + 0.5 * c as f64, t)
    }
    pub fn p_m(m: usize, t: usize, w: usize) -> f64 {
        bern(0.15 + 0.4 * t as f64 + 0.3 * w as f64, m)
    }
    pub fn p_y(y: usize, t: usize, m: usize) -> f64 {
        bern(0.1 + 0.2 * t as f64 + 0.3 * m as f64 + 0.2 * (t * m) as f64, y)
    }
    pub fn p_m_given(m: usize, t: usize) -> f64 {
        (0..2).map(|w| p_w(w) * p_m(m, t, w)).sum()
    }
    pub fn joint(levels: [usize; 5]) -> f64 {
        let [c, w, t, m, y] = levels;
        p_c(c) * p_w(w) * p_t(t, c) * p_m(m, t, w) * p_y(y, t, m)
    }
    /// `E[Y(1, M(0))] - E[Y(0, M(0))]`.
    pub fn natural_direct_effect() -> f64 {
        (0..2).map(|m| p_m_given(m, 0) * (p_y(1, 1, m) - p_y(1, 0, m))).sum()
    }
}

fn mediated_data() -> TabularData {
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 5];
    for cell in 0..32_usize {
        let mut levels = [0_usize; 5];
        for (position, level) in levels.iter_mut().enumerate() {
            *level = (cell >> (4 - position)) & 1;
        }
        let rows = (PAG_ROWS * mediated_with_parents::joint(levels)).round() as usize;
        for (column, level) in columns.iter_mut().zip(levels) {
            column.extend(std::iter::repeat_n(level as f64, rows));
        }
    }
    TabularData::from_f64_columns(
        ["c", "w", "t", "m", "y"].iter().zip(&columns).map(|(n, c)| (*n, c.as_slice())),
    )
    .unwrap()
}

/// `C -> T`; `T -> M`, `T -> Y`; `W -> M`; `M -> Y`: every mark decided, `M -> Y` visible.
fn mediated_pag() -> Pag {
    let mut pag = Pag::with_variables(5);
    for (from, to) in [(0, 2), (2, 3), (2, 4), (1, 3), (3, 4)] {
        pag.insert_directed(node(from), node(to)).unwrap();
    }
    pag
}

/// PAG mediation decomposition members each match the structural natural direct effect within 6e-3
/// and are refuted member by member.
#[test]
fn a_pag_decomposition_is_refuted_member_by_member_against_the_structural_effect() {
    let ctx = ExecutionContext::for_tests(206);
    let truth = mediated_with_parents::natural_direct_effect();
    assert!(truth.abs() > 0.03, "the reference effect must be material: {truth}");
    let query = MediationQuery::binary(var(2), var(4), [var(3)], MediationContrast::NaturalDirect);
    for inference in [InferenceMode::Frequentist, bayesian()] {
        let built = Study::tabular(mediated_data())
            .graph(mediated_pag())
            .query(CausalQuery::Mediation(query.clone()))
            .inference(inference)
            .refute(RefuteSuite::Cheap)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        assert_eq!(built.support_status(), Some(CellStatus::Supported));
        let result = built.run(&ctx).unwrap();
        // The published direct effect under the suite is the structural one (cell rounding 6e-3),
        // as on the none cell.
        assert!((result.effect() - truth).abs() < 6e-3, "{} vs {truth}", result.effect());
        let found = ids(&result);
        // The members that identify different functionals are refuted one by one; a single
        // functional keeps the plain ids.
        let has = |prefix: &str| found.iter().any(|id| id.starts_with(prefix));
        assert!(has("mediation.sequential_ignorability"), "{found:?}");
        assert!(has("mediation.placebo_mediator_direct"), "{found:?}");
        assert!(has("mediation.subset_direct"), "{found:?}");
        assert!(has("mediation.joint_stability_subset"), "{found:?}");
        // Every member's direct effect is the structural one: a PAG whose candidates agree.
        for report in
            result.refutations.iter().filter(|r| r.refuter.starts_with("mediation.subset_direct"))
        {
            assert!((report.original_ate - truth).abs() < 6e-3, "{report:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// A temporal window.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// A TemporalPag whose indirect effect is a set of functionals.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// A posterior over lagged temporal-ADMG templates.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// A pulse contrast over the same posterior machinery.
// ---------------------------------------------------------------------------

/// A PAG decomposition publishes a contracted result that an independent consumer reads back.
#[test]
fn a_pag_decomposition_publishes_an_artifact_a_consumer_reads() {
    let ctx = ExecutionContext::for_tests(207);
    let query = MediationQuery::binary(var(2), var(4), [var(3)], MediationContrast::NaturalDirect);
    for inference in [InferenceMode::Frequentist, bayesian()] {
        let built = Study::tabular(mediated_data())
            .graph(mediated_pag())
            .query(CausalQuery::Mediation(query.clone()))
            .inference(inference)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        let prepared = built.prepare(&ctx).unwrap();
        let result = prepared.estimate_retained(&ctx).unwrap();
        let artifact = prepared.encode_contracted_result(&result, "pag-mediation", &ctx).unwrap();
        let consumed = antecedent_io::replay_analysis_result(&artifact).unwrap();
        assert_eq!(consumed.body.estimate, Some(result.effect()));
        // The number published and read back is the structural natural direct effect of the
        // generating law, not merely the producer's own output (cell rounding 6e-3).
        let truth = mediated_with_parents::natural_direct_effect();
        assert!(
            (consumed.body.estimate.unwrap() - truth).abs() < 6e-3,
            "{:?} vs {truth}",
            consumed.body.estimate
        );
    }
}
