//! Public support-matrix lookup.
//!
//! A coordinate's compile recipe ([`recipe`]) decides what it can be: a coordinate whose recipe
//! refusal is a typed impossibility is n/a ([`SupportRefusal::NotApplicable`]); a coordinate
//! that denotes and has no honest recipe is refused with its refusal's text
//! (`contract/reason_details.toml`, family `support_recipe`); a coordinate with a recipe is
//! supported once its records are current, and refused before. The runtime rows and their
//! evidence standing are generated from the recipes and the records.
//!
//! Geometric [`classify`] keys on the five-tuple cell. [`classify_estimator`]
//! additionally requires the concrete [`EstimatorId`](crate::EstimatorId) to be one the cell's
//! recipe admits (`SupportedCell::estimators`), so an estimator whose declared target does not
//! cover the coordinate cannot inherit the cell's support.
//!
//! # Module boundary
//!
//! The tree is built so the matrix can later move to its own crate:
//!
//! - `cell`, `matrix`, `matrix_data` and `axis` depend only on lower-level
//!   facade types ([`crate::GraphClass`], [`crate::AcceptedGraph`],
//!   [`crate::CausalError`], [`crate::EstimatorId`]) and classify plain axis
//!   strings. None of them names `analysis::*`.
//! - `bridge` is the narrow interface used by `analysis`: it maps a
//!   [`CausalQuery`](antecedent_core::CausalQuery), an
//!   [`InferenceMode`](crate::InferenceMode) and a
//!   [`RefuteSuite`](crate::RefuteSuite) onto axis strings and holds the
//!   declared-off-axis allow-list. It is the only file here that depends on
//!   `analysis`, and it stays in the facade on extraction.
//!
//! What remains before it can be a crate of its own: `GraphClass`,
//! `AcceptedGraph` and `EstimatorId` must live below it (they are facade
//! types today), and `CausalError::Support` embeds [`SupportRefusal`], so the
//! refusal type has to move with the matrix while `CausalError` stays above it
//! and converts. The generated `data/matrix_admission.rs`, `data/recipe_refusals.rs` and
//! `data/support_matrix.json` move with `matrix_data`.

mod axis;
mod bridge;
mod calibration;
mod cell;
mod construction;
mod gate;
mod matrix;
mod matrix_data;
#[doc(hidden)]
pub mod raw_native;
mod recipe;
mod statements;
mod surface_entries;
mod trace;
#[allow(dead_code, reason = "each compiled route is bound to its unit as it adopts the decision")]
pub(crate) mod unit;
pub(crate) mod units_generated;

pub use calibration::{
    ComposedError, ComposedErrorReason, DesignMembership, ErrorBound, ErrorTreatment,
    MeasuredGridPoint, Measurement, MeasurementCurrency, MeasurementKind, NOT_MEASURED,
    NotMeasuredReason, PerformanceEvidence, ProductMeasurement, TrailEntry, unit_calibration,
    unit_measurement, unit_performance_evidence,
};
pub(crate) use calibration::{
    capability_calibration, capability_measurement, measurement_of, publication_measurement,
    route_calibration, route_measurement,
};
#[doc(hidden)]
pub use construction::{AxisScope, CellScope, Construction, ConstructionCheck};
pub(crate) use gate::construction_status;
pub(crate) use matrix::is_declared_candidate;
#[doc(hidden)]
pub use raw_native::{RAW_PRODUCT_UNITS, RawNativeEvidence};
pub(crate) use recipe::route_for_data;
pub use recipe::{Recipe, RecipeRefusal, axis_product, recipe};
pub(crate) use statements::statement;
#[doc(hidden)]
pub use surface_entries::unit_release_refusals;
pub(crate) use trace::DeferredPublications;
pub(crate) use trace::executed as trace_executed;
pub(crate) use trace::interval_reported as trace_interval;
#[cfg(feature = "evidence-trace")]
pub(crate) use trace::no_product_reported as trace_no_product;
#[cfg(feature = "evidence-trace")]
pub(crate) use trace::output_produced as trace_output;
#[cfg(feature = "evidence-trace")]
pub(crate) use trace::outside_graphless_scope as trace_outside_graphless_scope;
pub(crate) use trace::route_ran as trace_route;
#[cfg(feature = "evidence-trace")]
pub(crate) use trace::unit_returned as trace_unit_returned;
pub use trace::{TRACE_ENV, binary_name, caller_thread, declare_unit};
pub(crate) use unit::release_record_refusals;
pub use unit::{UnitId, UnitRef};

#[cfg(test)]
mod graphless_tests;
#[cfg(test)]
mod tests;

#[doc(hidden)]
pub use crate::analysis::lowering::GraphlessRoute;
pub use antecedent_io::graphless_support::{
    GraphlessAssignmentSupport, GraphlessSupportKey, GraphlessSupportStatus, classify_graphless,
    graphless_missing_evidence,
};

pub use axis::query_axis_name;
pub(crate) use axis::{effective_graph_class, matrix_graph_class};
pub(crate) use bridge::validation_axis;
pub use bridge::{
    is_declared_off_axis, refuse_undeclared_off_axis, support_cell, support_cell_named,
    support_cell_named_for_data,
};
pub use cell::{
    CellStatus, IntoGraphInput, StructureSource, SupportCell, SupportGraphClass, SupportInference,
    SupportQuery, SupportRefusal, SupportStructure, SupportValidation,
};
pub(crate) use gate::{capability_release_supported, capability_supported};
pub(crate) use matrix::{
    UNSUPPORTED as UNSUPPORTED_CELL, recipe_detail_of_text, recipe_refusal_error,
    release_missing_evidence, retarget_permitted,
};
pub use matrix::{
    cell_coordinate, classify, classify_estimator, refuse_if_not_applicable,
    refuse_if_not_applicable_in, refused_message, support_cell_from_coordinate, supported_cells,
    supported_estimators, supported_neighbors, supported_route_estimator,
};

/// Every compiled route that runs under a capability unit, with that unit: the program families
/// (`program_families!`) and the route cells marked `in capability` and string-carrying routes,
/// each under the unit derived from its route and family.
/// Data-free; backs the generated unit lists.
#[doc(hidden)]
pub fn capability_route_units() -> impl Iterator<Item = (&'static str, &'static str)> {
    crate::analysis::lowering::capability_route_units()
}

/// Every compiled route that runs under a capability unit, with the canonical unit id derived
/// from its lowered program's route and family, and the unit its registry row names today.
/// Data-free; backs the generated unit identity table.
#[doc(hidden)]
pub fn capability_route_identities() -> impl Iterator<Item = (&'static str, String, &'static str)> {
    crate::analysis::lowering::capability_route_identities()
}

/// The estimators reached only through a construction (never as a coordinate's own route), by
/// wire id, with the construction key their results name. Data-free; backs the generated
/// construction units.
#[doc(hidden)]
#[must_use]
pub fn construction_estimators() -> Vec<(&'static str, &'static str)> {
    crate::strategy_table::EstimatorId::ALL
        .iter()
        .filter_map(|estimator| {
            crate::strategy_table::construction_selection(*estimator)
                .map(|selection| (estimator.as_str(), selection.construction.key()))
        })
        .collect()
}

/// Every construction unit the compiler lowers: for each coordinate with a recipe, the
/// constructions its builder attaches to it (`<cell>#<key>`), by each construction's own scope
/// and estimator. Data-free; backs the generated construction units.
#[doc(hidden)]
#[must_use]
pub fn construction_units() -> Vec<String> {
    let mut units = Vec::new();
    for cell in axis_product() {
        let Ok(found) = recipe(cell) else { continue };
        for key in crate::analysis::construction_keys(cell, found.estimators()) {
            units.push(UnitRef::Construction { cell, key }.record_id());
        }
    }
    units
}

/// The coordinates with a compile recipe that `construction` applies to: the cells of its
/// construction units, in axis order. A construction check loops over these.
#[doc(hidden)]
#[must_use]
pub fn construction_cells(construction: Construction) -> Vec<SupportCell> {
    axis_product()
        .filter(|cell| {
            recipe(*cell).is_ok_and(|found| {
                crate::analysis::construction_keys(*cell, found.estimators())
                    .contains(&construction.key())
            })
        })
        .collect()
}

/// The graphless route of one published output: the route the study's lowered program
/// selected whose key `output` accepts. `None` when the plan carries no program or the
/// program selected no such route; execution never names a route of its own.
#[must_use]
pub(crate) fn selected_route(
    physical: &crate::planner::PhysicalExecutionPlan,
    output: impl Fn(GraphlessSupportKey<'static>) -> bool,
) -> Option<GraphlessRoute> {
    physical.lowered()?.graphless_route(output)
}

/// Whether a route publishes a posterior: its claim is a posterior's quantiles or interval.
#[must_use]
pub(crate) fn is_posterior_route(key: GraphlessSupportKey<'_>) -> bool {
    key.inference_claim.contains("posterior")
}

/// Whether this build admits `route` on its standing and `observed` meets its thresholds,
/// the resampling thresholds included when `resampled` is given.
fn route_admits(
    route: GraphlessRoute,
    observed: GraphlessAssignmentSupport,
    resampled: Option<antecedent_io::graphless_support::GraphlessResampleSupport>,
) -> bool {
    let thresholds = route.thresholds();
    antecedent_io::graphless_support::graphless_standing_admits(route.key())
        && thresholds.admits(observed)
        && resampled.is_none_or(|resampled| thresholds.admits_resampling(resampled))
}

/// The execute-side graphless support handshake: return [`CellStatus::Supported`] when the
/// selected `route` admits `observed`, and `None` otherwise. Every checked-execution
/// operation shares this, so the per-site scaffold is only the observed support.
#[must_use]
pub(crate) fn support_if_graphless(
    route: GraphlessRoute,
    observed: GraphlessAssignmentSupport,
) -> Option<CellStatus> {
    let supported = route_admits(route, observed, None);
    trace::executed(
        &graphless_unit(route),
        if supported { &CellStatus::Supported } else { &CellStatus::NotSupported },
    );
    supported.then_some(CellStatus::Supported)
}

/// [`support_if_graphless`] answering with the supported unit, for a result to stamp.
#[must_use]
pub(crate) fn graphless_supported_unit(
    route: GraphlessRoute,
    observed: GraphlessAssignmentSupport,
) -> Option<UnitRef> {
    support_if_graphless(route, observed).map(|_| graphless_unit(route))
}

/// Whether the selected `route` admits `observed` and `resampled`, recorded in the evidence
/// trace as a decision about the route.
#[must_use]
pub(crate) fn admits_resampled(
    route: GraphlessRoute,
    observed: GraphlessAssignmentSupport,
    resampled: antecedent_io::graphless_support::GraphlessResampleSupport,
) -> bool {
    let admitted = route_admits(route, observed, Some(resampled));
    trace::executed(
        &graphless_unit(route),
        if admitted { &CellStatus::Supported } else { &CellStatus::NotSupported },
    );
    admitted
}

/// [`admits_resampled`] answering with the route's unit, for a result to stamp.
#[must_use]
pub(crate) fn admitted_resampled_unit(
    route: GraphlessRoute,
    observed: GraphlessAssignmentSupport,
    resampled: antecedent_io::graphless_support::GraphlessResampleSupport,
) -> Option<UnitRef> {
    admits_resampled(route, observed, resampled).then(|| graphless_unit(route))
}

/// The graphless route a rollout section was decided under, recorded in the evidence trace as
/// a decision about that route; the route's unit when the lowered program selected the route
/// and it admits the section.
#[must_use]
pub(crate) fn rollout_row_unit(
    physical: &crate::planner::PhysicalExecutionPlan,
    decision: Option<antecedent_io::analysis_result_artifact::rollout_support::RolloutRowDecision>,
) -> Option<UnitRef> {
    let decision = decision?;
    let route = selected_route(physical, |key| {
        key.family == decision.family
            && key.design == decision.design
            && key.method == decision.method
            && key.inference_claim == decision.inference_claim
    })?;
    let unit = graphless_unit(route);
    trace::executed(
        &unit,
        if decision.admitted { &CellStatus::Supported } else { &CellStatus::NotSupported },
    );
    decision.admitted.then_some(unit)
}

/// The unit of a graphless route: its key.
#[must_use]
pub(crate) fn graphless_unit(route: GraphlessRoute) -> UnitRef {
    let key = route.key();
    UnitRef::Graphless {
        family: key.family.to_owned(),
        design: key.design.to_owned(),
        method: key.method.to_owned(),
        inference_claim: key.inference_claim.to_owned(),
    }
}
