//! Engineering tests of the surface `measurement_temporal.rs` covers. `measurement_temporal.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::{AcceptedGraph, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, MediationContrast, MediationQuery, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_estimate::{CircularBlockFamily, TemporalMediationUncertainty};
use common::fixtures::{self, mediation_cpdag_two, mediation_series};
use common::measurement_bind::constructions;

const N: usize = 160;

fn mediation_query(contrast: MediationContrast) -> CausalQuery {
    CausalQuery::Mediation(
        MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            contrast,
        )
        .with_horizons(vec![1])
        .unwrap(),
    )
}

fn mediated_query() -> CausalQuery {
    mediation_query(MediationContrast::Mediated)
}

/// The executed study beside its result: [`bind_all`] reads the construction
/// from the study's own contract, so a record cannot describe another one.
fn run(
    data: TimeSeriesData,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    run_contrast(data, MediationContrast::Mediated, accepted, suite, seed)
}

fn run_contrast(
    data: TimeSeriesData,
    contrast: MediationContrast,
    accepted: bool,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let builder = Study::series(data);
    let builder = if accepted {
        builder.graph(AcceptedGraph::temporal_cpdag(mediation_cpdag_two()).ok()?)
    } else {
        builder.graph(mediation_cpdag_two())
    };
    let study = builder.query(mediation_query(contrast)).refute(suite).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// `(effect, block SE)` of the single class slice.
fn slice_effect(result: &StudyResult) -> Option<(f64, f64)> {
    let slice = result.mediation_grid()?.slices.first()?;
    match slice.uncertainty {
        TemporalMediationUncertainty::FrequentistBlockBootstrap { requested: Some(se), .. } => {
            Some((slice.estimate.effect.ate, se))
        }
        _ => None,
    }
}

/// The class slice's interval is the `TemporalDag` route's interval on the
/// completions' shared design: same point, same circular-block SE.
#[test]
fn temporal_cpdag_mediation_slice_interval_is_the_shared_design_interval() {
    let data = mediation_series(N, fixtures::MED_KAPPA, 11);
    let (_, class) = run(data.clone(), false, RefuteSuite::None, 3).unwrap();
    let (effect, se) = slice_effect(&class).expect("block interval on the class slice");
    let dag = Study::series(data)
        .graph(fixtures::mediation_dag())
        .query(mediated_query())
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(3))
        .unwrap();
    // That the shared contrast is near the path-product truth, and its block interval covers it,
    // is measured by group 570 (`temporal_cpdag_mediation_frequentist_unconfounded_nominal_coverage`)
    // in `measurement_temporal.rs`.
    assert!(se.is_finite() && se > 0.0 && effect.is_finite(), "{effect} +- {se}");
    assert_eq!(effect, dag.estimate().as_effect().unwrap().ate, "same contrast");
    assert_eq!(
        Some(se),
        dag.estimate().as_effect().unwrap().se_bootstrap(),
        "same circular-block SE"
    );
}

/// The shared contrast is the class result's **own** estimate, so the reported
/// interval is the mediation circular-block SE a consumer can read, and the
/// identified set stays beside it. A class whose completion enumeration was
/// capped is not one contrast and keeps the unbanded set.
#[test]
fn temporal_cpdag_mediation_class_reports_the_circular_block_interval() {
    let data = mediation_series(N, fixtures::MED_KAPPA, 11);
    let (study, result) = run(data.clone(), false, RefuteSuite::None, 3).unwrap();
    let (effect, se) = slice_effect(&result).expect("block interval on the class slice");
    assert_eq!(
        result.estimate().as_effect().unwrap().ate,
        effect,
        "the shared contrast is the result's estimate"
    );
    assert_eq!(
        result.estimate().as_effect().unwrap().se_bootstrap(),
        Some(se),
        "under the shared circular-block SE"
    );
    assert_eq!(
        result.estimate().as_effect().unwrap().uncertainty.block.family,
        Some(CircularBlockFamily::Mediation),
        "keyed to the mediation block family"
    );
    assert!(result.mediation().is_some(), "the mediation record travels with the scalar");
    let contract = study.inspect().expect("inspect");
    let methods: Vec<String> = constructions(&contract, &result)
        .into_iter()
        .map(|(construction, _, _)| construction.interval_method)
        .collect();
    assert_eq!(methods, ["circular_block_se"], "the class publishes a readable interval");
    let set =
        result.mediation_grid().expect("grid").slices[0].identified_set.expect("identified set");
    assert_eq!((set.lower, set.upper), (effect, effect), "the set is that one contrast");

    // Capped enumeration: the examined completions are not the whole class, so
    // no single contrast is published and the set stays unbanded.
    let capped_study = Study::series(data)
        .graph(mediation_cpdag_two())
        .query(mediated_query())
        .refute(RefuteSuite::None)
        .max_completions(1)
        .build()
        .unwrap();
    let capped = capped_study.run(&ExecutionContext::for_tests(3)).unwrap();
    assert!(
        capped.estimate().as_effect().unwrap().ate.is_nan(),
        "a capped class publishes no scalar"
    );
    assert!(capped.mediation().is_none());
    let capped_contract = capped_study.inspect().expect("inspect");
    let capped_methods: Vec<String> = constructions(&capped_contract, &capped)
        .into_iter()
        .map(|(construction, _, _)| construction.interval_method)
        .collect();
    assert_eq!(capped_methods, ["none"], "a capped class reports no interval");
    assert!(
        capped
            .structural_response
            .as_ref()
            .is_some_and(|structural| structural.identified_set.is_some()),
        "the unbanded identified set is still reported"
    );
}
