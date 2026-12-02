//! The recipe-driven matrix harness: every support-matrix coordinate the compiler has a recipe
//! for, run through the study builder against known truth, once per admissible estimator.
//!
//! The cases are derived, never listed. [`run`] walks [`antecedent::support::axis_product`] for
//! one query, keeps each coordinate [`antecedent::support::recipe`] lowers, and runs every
//! estimator the recipe admits on the known-truth fixture registered for the coordinate's query
//! and graph class ([`fixtures::FIXTURES`]). A new recipe is a new case on the next run; a
//! recipe whose query and graph class have no fixture, or whose fixture has no design for one of
//! its estimators, fails the run by name: that is a producer gap, never a skip.
//!
//! Each case asserts, beyond the fixture's own known-truth check:
//!
//! * the result names the coordinate's matrix unit, so the study ran the coordinate's route
//!   (query, graph class, structure, inference and validation as the fixture built them), or a
//!   construction of exactly that coordinate when the recipe's estimator is reached only through
//!   one (a declared premise or a data modality), which the case then declares instead;
//! * execution dispatched a lowered program;
//! * the estimator ran, on a structure that selects one (a graph posterior's executor fixes the
//!   per-atom estimator its recipe names);
//! * the validation suite's contract: `none` runs no refuter; `cheap` and `full` run the suite
//!   (refuters, or for a Bayesian coordinate refuters or predictive checks), every report is
//!   stamped by the compiled execution that produced it, and a failed report says why.
//!
//! A case that passes declares its unit with `evidence_unit!`. `scripts/producer_closure.py`
//! derives the same coverage statically (fixture keys times recipes, per shard test), so a matrix
//! unit's producer is found in source.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code, reason = "each shard binary reaches a different part of the harness")]

pub mod fixtures;

use std::panic::AssertUnwindSafe;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use antecedent::analysis::StudyBuilder;
use antecedent::support::{
    SupportCell, SupportGraphClass, SupportInference, SupportQuery, SupportStructure,
    SupportValidation, UnitRef, axis_product, recipe,
};
use antecedent::{EstimatorId, RefuteSuite, StudyResult};
use antecedent_core::ExecutionContext;

/// One coordinate with one admissible estimator of its recipe.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub cell: SupportCell,
    pub estimator: EstimatorId,
}

impl Case {
    /// `Query/Graph/structure/inference/validation estimator`.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{} {}", self.unit_id(), self.estimator.as_str())
    }

    /// The matrix unit's record id.
    #[must_use]
    pub fn unit_id(&self) -> String {
        UnitRef::Matrix(self.cell).record_id()
    }

    #[must_use]
    pub fn query(&self) -> SupportQuery {
        self.cell.query
    }

    #[must_use]
    pub fn graph_class(&self) -> SupportGraphClass {
        self.cell.graph_class
    }

    #[must_use]
    pub fn structure(&self) -> SupportStructure {
        self.cell.structure
    }

    #[must_use]
    pub fn accepted(&self) -> bool {
        self.cell.structure == SupportStructure::Accepted
    }

    #[must_use]
    pub fn graph_posterior(&self) -> bool {
        self.cell.structure == SupportStructure::GraphPosterior
    }

    #[must_use]
    pub fn bayesian(&self) -> bool {
        self.cell.inference == SupportInference::Bayesian
    }

    #[must_use]
    pub fn suite(&self) -> RefuteSuite {
        match self.cell.validation {
            SupportValidation::None => RefuteSuite::None,
            SupportValidation::Cheap => RefuteSuite::Cheap,
            SupportValidation::Full => RefuteSuite::Full,
            other => panic!("validation axis {other:?} has no refuter suite"),
        }
    }

    /// A fixture that has no design for this case's estimator: the harness reports it as a
    /// producer gap.
    #[must_use]
    pub fn no_design(&self) -> String {
        format!(
            "{}: the fixture has no design for estimator {}",
            self.unit_id(),
            self.estimator.as_str()
        )
    }
}

/// The known-truth check of one run; panics (an `assert!`) when the result is wrong.
pub type Check = Box<dyn FnOnce(&Case, &StudyResult) + Send>;

/// What a fixture builds for a case: the study (data, structure, query, estimator, inference
/// and any route options; the harness sets the validation suite) and the known-truth check.
pub struct Run {
    pub builder: StudyBuilder,
    pub seed: u64,
    pub check: Check,
}

impl Run {
    pub fn new(
        builder: StudyBuilder,
        seed: u64,
        check: impl FnOnce(&Case, &StudyResult) + Send + 'static,
    ) -> Self {
        Self { builder, seed, check: Box::new(check) }
    }
}

/// What one shard test found.
#[derive(Default)]
struct Outcome {
    recipes: usize,
    cases: usize,
    missing: Vec<String>,
    failures: Vec<String>,
}

/// Every recipe of `query` with its admissible estimators, in axis-product order.
#[must_use]
pub fn cases(query: SupportQuery) -> Vec<(SupportCell, Vec<EstimatorId>)> {
    axis_product()
        .filter(|cell| cell.query == query)
        .filter_map(|cell| recipe(cell).ok().map(|found| (cell, found.estimators().to_vec())))
        .collect()
}

/// Run every recipe of `query` against its fixture; fail once, listing every coordinate without a
/// fixture and every case that did not hold.
pub fn run(query: SupportQuery) {
    let started = Instant::now();
    let recipes = cases(query);
    let mut outcome = Outcome { recipes: recipes.len(), ..Outcome::default() };
    let mut work = Vec::new();
    for (cell, estimators) in &recipes {
        match fixtures::fixture_for(*cell) {
            Ok(fixture) => {
                work.extend(
                    estimators.iter().map(|&estimator| (fixture, Case { cell: *cell, estimator })),
                );
            }
            Err(why) => outcome.missing.push(why),
        }
    }
    outcome.cases = work.len();
    outcome.failures = parallel(&work, |(fixture, case)| run_case(fixture, case));
    eprintln!(
        "matrix harness {}: {} recipes, {} cases, {} without a fixture, {} failed, {:.1}s",
        query.as_str(),
        outcome.recipes,
        outcome.cases,
        outcome.missing.len(),
        outcome.failures.len(),
        started.elapsed().as_secs_f64()
    );
    assert!(outcome.recipes > 0, "{}: the compiler has no recipe for this query", query.as_str());
    let mut report = String::new();
    if !outcome.missing.is_empty() {
        outcome.missing.sort();
        outcome.missing.dedup();
        report.push_str(&format!(
            "{} recipe(s) of {} have no known-truth fixture (producer gap):\n{}\n",
            outcome.missing.len(),
            query.as_str(),
            outcome.missing.join("\n")
        ));
    }
    if !outcome.failures.is_empty() {
        report.push_str(&format!(
            "{} of {} case(s) of {} did not hold:\n{}\n",
            outcome.failures.len(),
            outcome.cases,
            query.as_str(),
            outcome.failures.join("\n")
        ));
    }
    assert!(report.is_empty(), "{report}");
}

/// One case: build, run, check the unit, the dispatch, the estimator, the known truth and the
/// validation contract; declare the unit when everything held.
fn run_case(fixture: &fixtures::Fixture, case: &Case) -> Option<String> {
    let label = case.label();
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let Run { builder, seed, check } = match (fixture.prepare)(case) {
            Ok(run) => run,
            Err(why) => panic!("{why}"),
        };
        let ctx = ExecutionContext::for_tests(seed);
        let study = builder.refute(case.suite()).build().unwrap_or_else(|e| panic!("build: {e}"));
        let result = study.run(&ctx).unwrap_or_else(|e| panic!("run: {e}"));
        drop(study);
        // The coordinate's matrix unit, or a construction of exactly that coordinate when the
        // recipe's estimator is reached only through one (a declared premise, a data modality).
        let unit = match result.unit() {
            Some(UnitRef::Matrix(cell)) if *cell == case.cell => UnitRef::Matrix(case.cell),
            Some(unit @ UnitRef::Construction { cell, .. }) if *cell == case.cell => unit.clone(),
            other => panic!(
                "the result names {other:?}, not the coordinate's unit (the fixture built another \
                 route)"
            ),
        };
        assert!(
            result.lowered_program_identity().is_some(),
            "execution dispatched no lowered program"
        );
        if !case.graph_posterior() {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(case.estimator.as_str()),
                "the recipe's estimator did not run"
            );
        }
        check(case, &result);
        validation_contract(case, &result);
        unit
    }));
    match outcome {
        Ok(UnitRef::Construction { cell, key }) => {
            antecedent::evidence_unit!(
                "construction",
                &UnitRef::Construction { cell, key }.record_id()
            );
            None
        }
        Ok(_) => {
            antecedent::evidence_unit!("matrix", &case.unit_id());
            None
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| "non-string panic".to_owned());
            Some(format!("{label}: {message}"))
        }
    }
}

/// The validation suite's contract on a result.
pub fn validation_contract(case: &Case, result: &StudyResult) {
    match case.suite() {
        RefuteSuite::None => {
            assert!(result.refutations.is_empty(), "validation none ran refuters");
        }
        _ => {
            if case.bayesian() {
                assert!(
                    !result.refutations.is_empty() || !result.predictive_checks.is_empty(),
                    "validation {:?} ran no refuter or predictive check",
                    case.suite()
                );
            } else {
                assert!(
                    !result.refutations.is_empty(),
                    "validation {:?} ran no refuter",
                    case.suite()
                );
            }
            for report in &result.refutations {
                assert!(
                    report.produced_by.is_some(),
                    "refuter {} is not stamped by the compiled execution",
                    report.refuter
                );
                assert!(
                    report.passed || report.failure_condition.is_some(),
                    "refuter {} failed without saying why",
                    report.refuter
                );
            }
        }
    }
}

/// `run` over `cases` on scoped worker threads named after the calling test (so the evidence
/// trace attributes their work to it), each with a stack deep enough for class envelopes in
/// debug builds; the failures in input order.
fn parallel<T: Sync>(cases: &[T], run: impl Fn(&T) -> Option<String> + Sync) -> Vec<String> {
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<String>>> = cases.iter().map(|_| Mutex::new(None)).collect();
    let workers =
        std::thread::available_parallelism().map_or(1, usize::from).min(cases.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            antecedent::support::caller_thread()
                .stack_size(32 * 1024 * 1024)
                .spawn_scoped(scope, || {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(case) = cases.get(index) else { break };
                        let failure = run(case);
                        *slots[index].lock().unwrap() = failure;
                    }
                })
                .unwrap();
        }
    });
    slots.into_iter().filter_map(|slot| slot.into_inner().unwrap()).collect()
}
