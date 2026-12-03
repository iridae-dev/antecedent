//! Identifier and estimator ids, their defaults, and the compatibility rules between
//! estimands and estimators.
//!
//! [`EstimatorId`] and [`IdentifierId`] name the strategies a study may select; the tables here
//! decide which pairs are valid for a query. Studies, plans and [`crate::StudyResult`] use
//! these tables; select a strategy through the study builder rather than calling them.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod dispatch;
mod ids;
mod targets;
#[cfg(test)]
mod workspace_tests;

pub(crate) use dispatch::attach_bootstrap_to_point;
#[allow(deprecated, reason = "the deprecated direct entry stays reachable at its 3.0.0 path")]
pub use dispatch::attach_static_bootstrap;
pub use dispatch::{StaticEstimateInput, StaticEstimateWorkspaces};
// The raw static estimate and identification entries run without a lowered program or a
// contract; only the compiled paths inside the crate reach them.
#[cfg(test)]
pub(crate) use dispatch::identify_static;
pub(crate) use dispatch::{
    check_class_search_stop, class_identifier_in_context, estimate_provenance_step,
    estimate_static_effect, estimate_static_effect_streamed, identify_admg,
    identify_admg_derivative, identify_admg_level_from, identify_admg_query,
    identify_conditional_static_in_context, identify_cpdag, identify_cpdag_distribution_in_context,
    identify_cpdag_in_context, identify_cpdag_path_specific_in_context,
    identify_cpdag_response_in_context, identify_pag, identify_pag_distribution_in_context,
    identify_pag_in_context, identify_pag_path_specific_in_context,
    identify_pag_response_in_context, identify_provenance_step, identify_static_query,
    identify_static_query_in_context, identify_static_query_with_rd,
    identify_temporal_cpdag_configured, identify_temporal_pag_configured, not_identified_admg,
    streams_static_effect,
};
pub use ids::{
    DEFAULT_ADMG_ESTIMATOR_ID, DEFAULT_ADMG_IDENTIFIER_ID, DEFAULT_CONDITIONAL_ESTIMATOR_ID,
    DEFAULT_CONDITIONAL_IDENTIFIER_ID, DEFAULT_DISTRIBUTION_ESTIMATOR_ID,
    DEFAULT_DISTRIBUTION_IDENTIFIER_ID, DEFAULT_ESTIMATOR_ID, DEFAULT_IDENTIFIER_ID,
    DEFAULT_PAG_ESTIMATOR_ID, DEFAULT_PAG_IDENTIFIER_ID, DEFAULT_PATH_ESTIMATOR_ID,
    DEFAULT_PATH_IDENTIFIER_ID, DEFAULT_RESPONSE_ESTIMATOR_ID, DEFAULT_RESPONSE_IDENTIFIER_ID,
    EstimatorId, IdentifierId, UnknownStrategy, estimand_compatible_with_estimator,
    identification_status_acceptable, require_identified, select_claim, select_estimand,
    validate_class_response_pair, validate_distribution_pair, validate_path_specific_pair,
    validate_response_pair, validate_static_pair,
};
pub(crate) use ids::{ImputedData, MissingCompatibility};
use ids::{estimator_data, identifier_data};
pub(crate) use targets::construction_selection;
pub use targets::{
    DesignTarget, EstimatorTarget, GraphScope, InferenceTarget, PolicyShape, RandomizedShape,
    ResponseShape, ScientificRefusal, Site, TemporalAccept, TemporalDesignShape,
    TemporalPolicyShape, ValidationTarget, estimator_targets, estimator_targets_cell,
    estimator_validation, inference_mismatch,
};
