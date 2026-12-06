//! Bind facade executions to record-keyed coverage tallies.
//!
//! The construction a coverage record describes is read from the runtime's
//! own calibration match key ([`StudyResult::calibration_bases`]), the same
//! key [`StudyResult::claim`] matches against the registry. A test therefore
//! cannot record a construction the facade does not report under that key.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    dead_code,
    reason = "each integration test binary includes this module and uses a subset of it"
)]

use antecedent::{CausalContract, PreparedStudy, Study, StudyResult};

use super::measurement::{Construction, CoverageTally, ScopeFacts, TRACE_ENV};

const _: () = {
    let (ours, facade) = (TRACE_ENV.as_bytes(), antecedent::support::TRACE_ENV.as_bytes());
    assert!(ours.len() == facade.len(), "the harness traces to the facade's variable");
    let mut i = 0;
    while i < ours.len() {
        assert!(ours[i] == facade[i], "the harness traces to the facade's variable");
        i += 1;
    }
};

/// Every reported interval's construction and scope facts, primary first.
///
/// # Panics
///
/// When the result's structural masses do not conserve.
#[must_use]
pub fn constructions(
    contract: &CausalContract,
    result: &StudyResult,
) -> Vec<(Construction, ScopeFacts, &'static str)> {
    result
        .calibration_bases(contract)
        .expect("calibration bases")
        .into_iter()
        .map(|basis| {
            let key = basis.key;
            (
                Construction {
                    query: key.query,
                    graph_class: key.graph_class,
                    structure: key.structure,
                    modality: key.modality,
                    inference: key.inference,
                    estimator: key.estimator,
                    interval_method: key.interval_method,
                    se_kind: key.se_kind,
                    dependence: key.dependence,
                    posterior: key.posterior,
                    functional: key.functional,
                    identification: key.identification,
                    reported_level: key.level,
                    unit: result
                        .unit()
                        .filter(|_| {
                            result.support_status()
                                == Some(antecedent::support::CellStatus::Supported)
                        })
                        .map(|unit| format!("{}\t{}", unit.kind(), unit.record_id())),
                },
                ScopeFacts {
                    row_count: basis.scope.row_count,
                    replicates_ok: basis.scope.replicates_ok,
                    posterior_draws: basis.scope.posterior_draws,
                    unidentified_mass: basis.scope.unidentified_mass,
                },
                match key.validation.as_str() {
                    "none" => "none",
                    "cheap" => "cheap",
                    "full" => "full",
                    "not_applicable" => "not_applicable",
                    _ => "unknown",
                },
            )
        })
        .collect()
}

/// The graphless publisher is stamped on the returned result. The separate
/// matrix support status can be absent on a graphless execution.
pub fn graphless_publisher(result: &StudyResult) -> Option<String> {
    result
        .unit()
        .filter(|unit| unit.kind() == "graphless")
        .map(|unit| format!("{}\t{}", unit.kind(), unit.record_id()))
}

/// Keep the publisher only when the assay scores that exact returned interval and its full
/// runtime basis. A projection can still describe historical scores without an owner.
pub fn keep_exact_publisher(
    reported: &[(Construction, ScopeFacts, &'static str)],
    (mut scored, scope, validation): (Construction, ScopeFacts, &'static str),
    published_bounds: bool,
) -> (Construction, ScopeFacts, &'static str) {
    scored.unit = None;
    if published_bounds && !matches!(scored.interval_method.as_str(), "" | "none") {
        let mut matching = reported.iter().filter(|(base, facts, mode)| {
            let unowned = Construction { unit: None, ..base.clone() };
            base.reported_level.to_bits() == scored.reported_level.to_bits()
                && unowned == scored
                && *facts == scope
                && *mode == validation
        });
        if let Some((base, _, _)) = matching.next()
            && matching.next().is_none()
        {
            scored.unit.clone_from(&base.unit);
        }
    }
    (scored, scope, validation)
}

/// Bind `result`, executed from `contract`'s program, to `tally`: the
/// reported interval whose method the tally's [`super::measurement::RecordKey`] declared.
///
/// # Panics
///
/// When the execution reported no interval of that method.
pub fn bind_contract(tally: &mut CoverageTally, contract: &CausalContract, result: &StudyResult) {
    bind_reported(tally, &constructions(contract, result));
}

/// Bind compact runtime metadata after the large study and posterior have been dropped.
pub fn bind_reported(
    tally: &mut CoverageTally,
    reported: &[(Construction, ScopeFacts, &'static str)],
) {
    let wanted = tally.record_interval().expect("bind needs a record-keyed tally");
    let (construction, scope, validation) = reported
        .iter()
        .find(|(construction, _, _)| construction.interval_method == wanted)
        .unwrap_or_else(|| {
            let methods: Vec<_> =
                reported.iter().map(|(construction, _, _)| &construction.interval_method).collect();
            panic!("the execution reported no {wanted} interval (it reported {methods:?})")
        });
    tally.bind_validation(construction, *scope, validation);
}

/// [`bind_contract`] for a result of [`Study::run`] on `study`.
///
/// # Panics
///
/// When inspection fails or the interval was not reported.
pub fn bind(tally: &mut CoverageTally, study: &Study, result: &StudyResult) {
    let contract = study.inspect().expect("inspect");
    bind_contract(tally, &contract, result);
}

/// [`bind_contract`] for a result of [`PreparedStudy::estimate`].
///
/// # Panics
///
/// When the contract cannot be built or the interval was not reported.
pub fn bind_prepared(tally: &mut CoverageTally, prepared: &PreparedStudy, result: &StudyResult) {
    let contract = prepared.contract_for_result(result).expect("execution contract");
    bind_contract(tally, &contract, result);
}

/// Bind the same execution to several tallies (e.g. one test scoring two
/// levels of the same interval).
pub fn bind_all(tallies: &mut [&mut CoverageTally], study: &Study, result: &StudyResult) {
    let contract = study.inspect().expect("inspect");
    for tally in tallies {
        bind_contract(tally, &contract, result);
    }
}
