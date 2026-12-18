//! Prepared execution of a multi-source limited-experiment (`TR^mz`) formula.
//!
//! Preparation freezes one checked, catalog-bound derivation and compiles one
//! evaluation plan per request. Estimation evaluates those plans and never
//! searches again; request 0 is the baseline of every point contrast. Refresh
//! replaces laws only for the snapshots the frozen catalog binds, so the proof
//! is unchanged; evidence under another snapshot, regime or catalog needs a new
//! decision and a new preparation.
//!
//! An estimate on counted laws returns the point and the nominal pointwise joint
//! percentile-bootstrap interval of `antecedent_estimate::mz_transport_bootstrap_interval`
//! (seeded from the execution, so a consumer recomputes it bit for bit), with the
//! calibration slot of the multi-source coverage records. Calibration annotates the
//! interval and never withholds it; an interval is withheld only for a data or
//! dependence reason (undeclared or unsupported sampling dependence).
use super::StudyBuilder;
use super::transport_common::{compile_plans, err, estimate_err, eval_err, evaluate_plans};
use crate::support::unit::UnitId;
use antecedent_core::{ExecutionContext, SearchLimits, TheoremScope};
use antecedent_expr::{
    Assignment, ExactDistribution, ExactEvaluationLimits, ExactEvaluationPlan, ExactTransportData,
};
use antecedent_identify::BoundMzTransportFunctional;
use antecedent_io::IoError;
use antecedent_io::mz_transport_artifact::{
    MzContrastWire, MzTransportArtifactInput, MzTransportArtifactWire, MzTransportConsumeLimits,
    MzUncertaintyWire, mz_point_contrasts,
};
use antecedent_io_core::calibration::{
    CONSTRUCTION_NOT_MEASURED, CalibrationBasisWire, CalibrationKeyWire, CalibrationScopeWire,
    NO_INTERVAL_REPORTED, capability_interval_slot,
};
use antecedent_io_core::contract_section::CalibrationSlotWire;

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "mz-transport";

/// Bootstrap replicates of the multi-source interval (the measured independent-study design).
pub const MZ_INTERVAL_REPLICATES: u32 = 999;
/// Nominal level of the multi-source interval.
pub const MZ_INTERVAL_LEVEL: f64 = 0.95;
const MZ_POINT_UNIT: UnitId = UnitId::new("design_based.mz_transport_point");
const MZ_EMPIRICAL_UNIT: UnitId = UnitId::new("design_based.mz_transport_empirical");

/// Calibration slot of the interval of `uncertainty` over `data` under `functional`.
fn interval_calibration(
    functional: &BoundMzTransportFunctional,
    data: &ExactTransportData,
    uncertainty: &MzUncertaintyWire,
) -> CalibrationSlotWire {
    if !uncertainty.available() {
        return CalibrationSlotWire::not_measured(NO_INTERVAL_REPORTED);
    }
    let shared = {
        let cited = functional.cited_regimes();
        let catalog = functional.catalog();
        cited.iter().enumerate().any(|(i, a)| {
            cited[i + 1..]
                .iter()
                .any(|b| catalog.shared_data(*a, *b) == antecedent_core::SharedData::SameDataset)
        })
    };
    let rows = data
        .laws()
        .iter()
        .filter_map(|law| law.empirical_counts().map(|counts| counts.iter().sum::<u64>()))
        .min()
        .unwrap_or(0);
    capability_interval_slot(
        MZ_EMPIRICAL_UNIT.as_str(),
        &mz_interval_basis(
            shared,
            rows,
            uncertainty.coverage_target.unwrap_or(MZ_INTERVAL_LEVEL),
            uncertainty.replicates_ok,
        ),
    )
}

/// Calibration match key and scope of the multi-source bootstrap interval: units shared
/// between cited regimes, the smallest source's rows, the level and the replicates that ran.
fn mz_interval_basis(
    shared: bool,
    rows: u64,
    level: f64,
    replicates_ok: u32,
) -> CalibrationBasisWire {
    CalibrationBasisWire {
        key: CalibrationKeyWire {
            validation: "not_applicable".into(),
            query: "ClassicalTransport".into(),
            graph_class: "Admg".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: "transport.mz_joint_bootstrap".into(),
            interval_method: "percentile_bootstrap".into(),
            se_kind: "percentile".into(),
            dependence: if shared { "shared_units" } else { "iid" }.into(),
            posterior: String::new(),
            functional: "target_interventional_mean".into(),
            level,
            identification: "point".into(),
        },
        scope: CalibrationScopeWire {
            row_count: rows,
            replicates_ok: Some(replicates_ok),
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
    }
}

/// A catalog-bound mz functional: its checked derivation record, its query, its regime-bound
/// arena and root, its catalog and the regimes its leaves cite.
fn functional_identity(functional: &BoundMzTransportFunctional) -> [u8; 32] {
    use super::admg_conditional_transport::{ArenaIdentity, CatalogIdentity};
    use crate::analysis::supplied_identity::{Declaration, Wire};
    let derivation = functional.derivation();
    let cited: Vec<u64> =
        functional.cited_regimes().iter().map(|regime| u64::from(regime.raw())).collect();
    let mut declaration = Declaration::new("antecedent.transport.mz_functional.v1");
    declaration
        .field("record", &Wire(&derivation.to_record()))
        .field(
            "query",
            &Wire(&antecedent_io::transport_query_wire::MzTransportQueryWire::from_query(
                derivation.query(),
            )),
        )
        .field("arena", &ArenaIdentity(functional.arena()))
        .field("root", &u64::from(functional.root().raw()))
        .field("catalog", &CatalogIdentity(functional.catalog()))
        .field("cited_regimes", &cited);
    declaration.finish()
}

/// The question of one execution under the family `tag`: the graph, the functional, the data,
/// the requests in order and the evaluation budget.
fn mz_question(
    tag: &str,
    graph: &antecedent_graph::Admg,
    functional: [u8; 32],
    data: [u8; 32],
    requests: &[Assignment],
    limits: ExactEvaluationLimits,
) -> [u8; 32] {
    use super::admg_conditional_transport::{LimitsIdentity, RequestsIdentity};
    use crate::analysis::supplied_identity::{Declaration, Digest};
    let mut declaration = Declaration::new(tag);
    declaration
        .field("graph", graph)
        .field("functional", &Digest(functional))
        .field("data", &Digest(data))
        .field("requests", &RequestsIdentity(requests))
        .field("limits", &LimitsIdentity(limits));
    declaration.finish()
}

/// A prepared mz formula: frozen proof, bound catalog, laws and compiled plans.
#[derive(Clone, Debug)]
pub struct PreparedMzTransport {
    graph: antecedent_graph::Admg,
    functional: BoundMzTransportFunctional,
    search: SearchLimits,
    data: ExactTransportData,
    requests: Vec<Assignment>,
    limits: ExactEvaluationLimits,
    /// One compiled plan per request, in request order.
    plans: Vec<ExactEvaluationPlan>,
    /// Every retained law carries empirical counts; a refresh keeps that contract.
    empirical: bool,
}

/// One execution: the point of every request, the point contrasts against
/// request 0, and the interval bookkeeping.
#[derive(Clone, Debug)]
pub struct MzTransportResult {
    distributions: Vec<ExactDistribution>,
    contrasts: Vec<MzContrastWire>,
    uncertainty: MzUncertaintyWire,
    calibration: CalibrationSlotWire,
    publication_unit: Option<UnitId>,
}

impl MzTransportResult {
    /// The Rust unit that produced a live result. Replayed artifacts have no publisher.
    #[must_use]
    pub fn publication_unit(&self) -> Option<&'static str> {
        self.publication_unit.map(UnitId::as_str)
    }

    /// The point distribution of request 0.
    #[must_use]
    pub fn distribution(&self) -> &ExactDistribution {
        &self.distributions[0]
    }

    /// The point distribution of every request, in request order.
    #[must_use]
    pub fn distributions(&self) -> &[ExactDistribution] {
        &self.distributions
    }

    /// Point contrasts of every outcome mean, each request against request 0.
    #[must_use]
    pub fn contrasts(&self) -> &[MzContrastWire] {
        &self.contrasts
    }

    /// Interval bookkeeping: the nominal pointwise intervals of counted laws, or the
    /// stable reason one is withheld (a data or dependence reason).
    #[must_use]
    pub const fn uncertainty(&self) -> &MzUncertaintyWire {
        &self.uncertainty
    }

    /// Calibration of the reported interval: `calibrated` inside a current coverage
    /// record's measured scope, otherwise the status that names why not
    /// (`not_measured` when no interval is reported).
    #[deprecated(since = "3.1.0", note = "use measurement()")]
    #[must_use]
    pub const fn calibration(&self) -> &CalibrationSlotWire {
        &self.calibration
    }

    /// What the measurement records say about the products of the unit this ran under; a replayed artifact has no publisher and states so.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::publication_measurement(self.publication_unit)
    }

    /// Export this result with its checked proof, bindings, laws and bookkeeping.
    ///
    /// # Errors
    /// The premises do not encode or the bookkeeping does not check.
    pub fn export(
        &self,
        prepared: &PreparedMzTransport,
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, IoError> {
        self.export_named(prepared, &[], ctx)
    }

    /// [`Self::export`], binding the name of every graph coordinate into the
    /// artifact's verified identity, so a consumer can refuse relabelled names.
    ///
    /// # Errors
    /// As [`Self::export`], or names that do not cover the graph.
    pub fn export_named(
        &self,
        prepared: &PreparedMzTransport,
        variable_names: &[String],
        ctx: &ExecutionContext,
    ) -> Result<Vec<u8>, IoError> {
        if self.distributions.len() != prepared.plans.len()
            || self
                .distributions
                .iter()
                .zip(&prepared.plans)
                .any(|(distribution, plan)| !plan.shares_output_layout(distribution))
        {
            return Err(err("mz-transport result was not produced by this preparation"));
        }
        MzTransportArtifactWire::checked(
            MzTransportArtifactInput {
                graph: &prepared.graph,
                functional: &prepared.functional,
                search: prepared.search,
                data: &prepared.data,
                requests: &prepared.requests,
                limits: prepared.limits,
                variable_names,
                results: &self.distributions,
                uncertainty: self.uncertainty.clone(),
            },
            ctx,
        )?
        .export()
        .and_then(|bytes| crate::analysis::family_container::wrap(FAMILY_KIND, &bytes))
    }
}

/// Independently consume an mz artifact: re-decide, re-bind, recompute every
/// point and contrast and recheck the bookkeeping (a carried interval is recomputed
/// bit for bit from its seed), without fetching data or providers.
///
/// # Errors
/// Any reconstruction or replay failure.
pub fn consume_mz_transport_artifact(
    bytes: &[u8],
    limits: MzTransportConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<MzTransportResult, IoError> {
    let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
    let consumed = MzTransportArtifactWire::consume_with_limits(bytes, limits, ctx)?;
    let calibration = CalibrationSlotWire::not_measured(if consumed.wire.uncertainty.available() {
        CONSTRUCTION_NOT_MEASURED
    } else {
        NO_INTERVAL_REPORTED
    });
    Ok(MzTransportResult {
        distributions: consumed.distributions,
        contrasts: consumed.contrasts,
        uncertainty: consumed.wire.uncertainty,
        calibration,
        publication_unit: None,
    })
}

impl StudyBuilder {
    /// Prepare exact-law evaluation of a checked mz functional for `requests`
    /// (request 0 is the contrast baseline). `search` records the limits it was
    /// decided under, so a consumer can refuse larger ones.
    ///
    /// # Errors
    /// No request, a functional that was not decided on `graph`, or laws,
    /// requests or resources that do not compile.
    pub fn mz_transport(
        graph: antecedent_graph::Admg,
        functional: BoundMzTransportFunctional,
        search: SearchLimits,
        data: ExactTransportData,
        requests: Vec<Assignment>,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedMzTransport, IoError> {
        if requests.is_empty() {
            return Err(err("prepare at least one target request"));
        }
        let rebound = antecedent_identify::bind_mz_transport_catalog(
            &graph,
            functional.derivation(),
            functional.catalog(),
        )
        .map_err(|error| match error {
            // The functional is already a checked derivation: it fails to rebind
            // only against a graph it was not decided on.
            antecedent_identify::IdentificationError::InvalidDerivation { .. } => graph_mismatch(),
            other => antecedent_io::mz_transport_artifact::mz_identification_error(other),
        })?;
        if rebound.root() != functional.root() || rebound.arena() != functional.arena() {
            return Err(graph_mismatch());
        }
        let plans = compile(&functional, &data, &requests, limits, ctx)?;
        Ok(PreparedMzTransport {
            graph,
            functional,
            search,
            data,
            requests,
            limits,
            plans,
            empirical: false,
        })
    }

    /// Prepare an empirical plug-in evaluation; every law must carry counts.
    ///
    /// # Errors
    /// A law without counts, or any [`Self::mz_transport`] failure.
    pub fn mz_transport_empirical(
        graph: antecedent_graph::Admg,
        functional: BoundMzTransportFunctional,
        search: SearchLimits,
        data: ExactTransportData,
        requests: Vec<Assignment>,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedMzTransport, IoError> {
        require_counts(&data)?;
        let mut prepared =
            Self::mz_transport(graph, functional, search, data, requests, limits, ctx)?;
        prepared.empirical = true;
        Ok(prepared)
    }
}

/// The refusal of preparing a functional that was decided on another graph.
fn graph_mismatch() -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("invalid_argument"),
        message:
            "mz_transport.functional_graph_mismatch: the functional was not decided on this graph"
                .into(),
    }
}

fn compile(
    functional: &BoundMzTransportFunctional,
    data: &ExactTransportData,
    requests: &[Assignment],
    limits: ExactEvaluationLimits,
    ctx: &ExecutionContext,
) -> Result<Vec<ExactEvaluationPlan>, IoError> {
    compile_plans(requests, |request| {
        antecedent_estimate::prepare_exact_mz_transport(
            functional,
            data.clone(),
            request.clone(),
            limits,
            ctx,
        )
        .map(ExactEvaluationPlan::with_distinct_output_layout)
        .map_err(|e| eval_err(&e))
    })
}

fn require_counts(data: &ExactTransportData) -> Result<(), IoError> {
    if data.laws().iter().any(|law| law.empirical_counts().is_none()) {
        return Err(IoError::Refused {
            code: antecedent_core::reason_code!("transport_missing_provider"),
            message: "mz_transport.empirical_counts_required: every law of an empirical preparation carries counts".into(),
        });
    }
    Ok(())
}

impl PreparedMzTransport {
    /// The bounded theorem scope of this route.
    #[must_use]
    pub fn theorem_scope(&self) -> TheoremScope {
        TheoremScope::mz_transportability()
    }

    /// Evaluate every retained plan and the point contrasts. Exact laws are
    /// point-only. Counted laws also return the nominal pointwise joint
    /// percentile-bootstrap interval (seeded by the execution's master seed) with its
    /// calibration slot; the interval is withheld only for a data or dependence reason,
    /// which the bookkeeping names.
    ///
    /// # Errors
    /// Cancellation or an evaluation refusal.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<MzTransportResult, IoError> {
        if self.data.laws().iter().all(|law| law.empirical_counts().is_some()) {
            return self.estimate_empirical(ctx);
        }
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::MzTransportPoint,
            "PreparedMzTransport::estimate",
            self.question("antecedent.mz_transport.estimate.v2"),
        )
        .map_err(publication_refusal)?;
        publication.finish(self.evaluate(MZ_POINT_UNIT, &scoped))
    }

    fn question(&self, tag: &str) -> [u8; 32] {
        mz_question(
            tag,
            &self.graph,
            functional_identity(&self.functional),
            super::admg_conditional_transport::data_identity(&self.data),
            &self.requests,
            self.limits,
        )
    }

    fn estimate_empirical(&self, ctx: &ExecutionContext) -> Result<MzTransportResult, IoError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::MzTransportEmpirical,
            "PreparedMzTransport::estimate",
            self.question("antecedent.mz_transport.estimate_empirical.v2"),
        )
        .map_err(publication_refusal)?;
        let result = self.evaluate(MZ_EMPIRICAL_UNIT, &scoped)?;
        if result.uncertainty.available() {
            publication.returned_interval(antecedent_estimate::PERCENTILE_BOOTSTRAP);
        } else {
            publication.returned();
        }
        Ok(result)
    }

    fn evaluate(&self, unit: UnitId, ctx: &ExecutionContext) -> Result<MzTransportResult, IoError> {
        let distributions = evaluate_plans("mz-transport estimate", &self.plans, ctx, |plan| {
            plan.evaluate(ctx).map_err(|e| eval_err(&e))
        })?;
        let contrasts = mz_point_contrasts(&distributions)?;
        let uncertainty = if unit == MZ_POINT_UNIT {
            MzUncertaintyWire::point_only()
        } else {
            let seed = ctx.rng.master_seed();
            let mut replay = ctx.clone();
            replay.rng = antecedent_core::RngFactory::from_seed(seed);
            let run = antecedent_estimate::mz_transport_bootstrap_interval(
                &self.functional,
                &self.data,
                &self.requests,
                self.limits,
                MZ_INTERVAL_REPLICATES,
                MZ_INTERVAL_LEVEL,
                &replay,
            )
            .map_err(estimate_err)?;
            MzUncertaintyWire::from_bootstrap(&run, MZ_INTERVAL_REPLICATES, MZ_INTERVAL_LEVEL, seed)
        };
        let calibration = interval_calibration(&self.functional, &self.data, &uncertainty);
        Ok(MzTransportResult {
            distributions,
            contrasts,
            uncertainty,
            calibration,
            publication_unit: Some(unit),
        })
    }

    /// Replace the laws for the snapshots the frozen catalog binds and recompile.
    /// The proof, bindings and requests are unchanged; laws under any other
    /// snapshot or regime are refused, which forces a new preparation.
    ///
    /// # Errors
    /// A law that does not match the frozen catalog, missing counts on an
    /// empirical preparation, or cancellation.
    pub fn refresh(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "mz-transport refresh").map_err(estimate_err)?;
        if self.empirical {
            require_counts(&data)?;
        }
        let plans = compile(&self.functional, &data, &self.requests, self.limits, ctx)?;
        Ok(Self { data, plans, ..self.clone() })
    }

    /// Rebind finite supported requests and laws to the same checked proof and catalog.
    /// # Errors
    /// Missing factors, incompatible snapshots/worlds, support or numerical limits.
    pub(crate) fn refresh_requests(
        &self,
        data: ExactTransportData,
        requests: Vec<Assignment>,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "mz-transport request refresh")
            .map_err(estimate_err)?;
        if self.empirical {
            require_counts(&data)?;
        }
        let plans = compile(&self.functional, &data, &requests, limits, ctx)?;
        Ok(Self { data, requests, limits, plans, ..self.clone() })
    }

    /// The frozen, catalog-bound functional.
    #[must_use]
    pub const fn functional(&self) -> &BoundMzTransportFunctional {
        &self.functional
    }

    /// Retained laws.
    #[must_use]
    pub const fn data(&self) -> &ExactTransportData {
        &self.data
    }

    /// Retained requests; request 0 is the contrast baseline.
    #[must_use]
    pub fn requests(&self) -> &[Assignment] {
        &self.requests
    }

    /// The compiled evaluation plan of every request, in request order.
    #[must_use]
    pub fn plans(&self) -> &[ExactEvaluationPlan] {
        &self.plans
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
fn publication_refusal(error: antecedent_core::support_gate::NotSupported) -> IoError {
    IoError::Refused { code: error.code(), message: error.to_string() }
}

#[cfg(test)]
mod standing_tests {
    use super::*;
    use antecedent_io_core::calibration::rederive_calibration;
    use antecedent_io_core::contract_section::CalibrationStatus;

    #[test]
    fn site_mz_slot_is_keyed_by_the_route_and_set_only_by_records() {
        for shared in [false, true] {
            let basis = mz_interval_basis(shared, 900, MZ_INTERVAL_LEVEL, MZ_INTERVAL_REPLICATES);
            assert_eq!(basis.key.query, "ClassicalTransport");
            assert_eq!(basis.key.estimator, "transport.mz_joint_bootstrap");
            assert_eq!(basis.key.interval_method, "percentile_bootstrap");
            assert_eq!(basis.key.dependence, if shared { "shared_units" } else { "iid" });
            assert_eq!(basis.key.identification, "point");
            assert_eq!(basis.scope.replicates_ok, Some(MZ_INTERVAL_REPLICATES));
            let slot = antecedent_io::calibration::calibration_slot(&basis);
            assert_eq!(slot.basis.as_ref(), Some(&basis));
            let again = rederive_calibration(&slot);
            assert_eq!(again.status, slot.status);
            assert_eq!(again.record_id, slot.record_id);
            if slot.status == CalibrationStatus::Calibrated {
                assert!(slot.record_id.is_some());
            }
        }
        // Shared units are a different construction: no record crosses the dependence.
        assert_ne!(
            mz_interval_basis(true, 900, MZ_INTERVAL_LEVEL, 999).key,
            mz_interval_basis(false, 900, MZ_INTERVAL_LEVEL, 999).key
        );
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_core::{Value, VariableId};

    fn request(value: f64) -> Assignment {
        Assignment::from_pairs([(VariableId::from_raw(0), Value::Float64(value))])
    }

    #[test]
    fn the_mz_question_reads_every_input() {
        let graph = antecedent_graph::Admg::with_variables(2);
        let limits = ExactEvaluationLimits { operations: 1_000, depth: 8 };
        let tag = "antecedent.mz_transport.estimate.v2";
        let base = mz_question(tag, &graph, [1; 32], [2; 32], &[request(1.0)], limits);
        assert_eq!(base, mz_question(tag, &graph, [1; 32], [2; 32], &[request(1.0)], limits));
        assert_ne!(base, mz_question(tag, &graph, [9; 32], [2; 32], &[request(1.0)], limits));
        assert_ne!(base, mz_question(tag, &graph, [1; 32], [9; 32], &[request(1.0)], limits));
        assert_ne!(base, mz_question(tag, &graph, [1; 32], [2; 32], &[request(2.0)], limits));
        assert_ne!(
            base,
            mz_question(
                tag,
                &graph,
                [1; 32],
                [2; 32],
                &[request(1.0)],
                ExactEvaluationLimits { operations: 1_000, depth: 9 }
            )
        );
        assert_ne!(
            base,
            mz_question(
                "antecedent.mz_transport.estimate_empirical.v2",
                &graph,
                [1; 32],
                [2; 32],
                &[request(1.0)],
                limits
            )
        );
        assert_ne!(
            base,
            mz_question(
                tag,
                &antecedent_graph::Admg::with_variables(3),
                [1; 32],
                [2; 32],
                &[request(1.0)],
                limits
            )
        );
    }
}
