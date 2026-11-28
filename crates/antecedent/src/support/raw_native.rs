//! Exact point and decision products returned by the deprecated Rust native bindings.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use super::unit::{SupportKey, UnitId};
use super::{CellStatus, PerformanceEvidence, unit_performance_evidence};

macro_rules! raw_products {
    ($($variant:ident => $id:literal, $operation:literal;)+) => {
        /// A raw Rust result, with its own capability and evidence obligations.
        #[derive(Clone, Copy)]
        pub enum RawNativeProduct {
            $(#[doc = $operation] $variant,)+
        }

        impl RawNativeProduct {
            /// Exact Rust-owned inventory coordinate.
            #[must_use]
            pub const fn record_id(self) -> &'static str {
                match self { $(Self::$variant => $id,)+ }
            }
        }
    };
}

raw_products! {
    DifferenceInDifferences => "raw_native.difference_in_differences", "antecedent-estimate::four_cell_did::FourCellDid::finish";
    GroupTimeAtt => "raw_native.group_time_att", "antecedent-estimate::staggered_event_study::group_time_att";
    NetworkInterference => "raw_native.estimate_network_interference", "antecedent-estimate::interference::estimate_interference_with_context";
    SaturationInterference => "raw_native.estimate_saturation_interference", "antecedent-estimate::interference_saturation::estimate_saturation_interference";
    ObservationalExposure => "raw_native.estimate_observational_network_exposure", "antecedent-estimate::interference_observational::estimate_observational_exposure";
    SurvivalIpcw => "raw_native.randomized_survival_ipcw", "antecedent-stats::survival::randomized_survival_ipcw_summary::survival";
    CumulativeIncidenceIpcw => "raw_native.randomized_cumulative_incidence_ipcw", "antecedent-stats::survival::randomized_survival_ipcw_summary::cumulative_incidence";
    BinaryPolicyDr => "raw_native.evaluate_binary_policy_doubly_robust", "antecedent-estimate::policy_value::evaluate_policy_value_scores";
    RegimeValue => "raw_native.evaluate_longitudinal_regime_value", "antecedent-stats::longitudinal_regime::evaluate_regime_value";
    SequentialGFormula => "raw_native.evaluate_sequential_gformula", "antecedent-stats::longitudinal_regime::evaluate_g_formula_value";
    SequentialDr => "raw_native.evaluate_sequential_doubly_robust", "antecedent-stats::longitudinal_regime::evaluate_sequential_dr_value";
    Switchback => "raw_native.estimate_switchback_effect", "antecedent-estimate::switchback::switchback_itt";
    Cuped => "raw_native.estimate_cuped_effect", "antecedent-estimate::randomized_scores::cuped_ht_effect";
    Ancova => "raw_native.estimate_ancova_effect", "antecedent-estimate::ancova::fit_ancova";
    ExactBernoulliTest => "raw_native.exact_randomization_test", "antecedent-estimate::randomized_scores::bernoulli_exact_randomization_test";
}

impl RawNativeProduct {
    /// Publish exactly the finished point or decision. Only raw Rust emitters call this.
    #[doc(hidden)]
    #[must_use]
    pub fn returned(self) -> RawNativeEvidence {
        let decision = super::unit::decide(&SupportKey::Unit(UnitId::new(self.record_id())));
        super::trace_interval(&decision.unit, "none");
        super::trace::unit_returned(&decision.unit);
        RawNativeEvidence {
            id: self.record_id(),
            supported: decision.status == CellStatus::Supported,
            missing: decision.missing_evidence,
            interval: antecedent_io_core::calibration::NO_INTERVAL_REPORTED,
            assays: antecedent_io_core::unit_calibration::performance_assays(
                "capability",
                self.record_id(),
            ),
            performance: match unit_performance_evidence(&decision.unit) {
                PerformanceEvidence::NotApplicable => PerformanceEvidence::Owed,
                state => state,
            },
        }
    }
}

/// Evidence available at the same native return boundary as the numerical product.
#[doc(hidden)]
pub struct RawNativeEvidence {
    /// Exact Rust-owned inventory coordinate.
    pub id: &'static str,
    /// Whether this exact unit has independently earned scientific support.
    pub supported: bool,
    /// The listed missing evidence for this exact unit.
    pub missing: Vec<&'static str>,
    /// Interval calibration, separately from the point or decision assay.
    pub interval: &'static str,
    /// Standing of the point or decision assay.
    pub performance: PerformanceEvidence,
    /// Currency of each identified assay of this concrete native product.
    pub assays: Option<&'static std::collections::BTreeMap<String, PerformanceEvidence>>,
}
