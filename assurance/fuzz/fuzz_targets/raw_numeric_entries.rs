//! Fuzz the entry points whose inputs are plain numeric slices, flags and counts. The first byte
//! picks one entry; the remainder is decoded into bounded vectors and scalars for it. Byte-form
//! entries receive the remainder directly.
//!
//! Results with a cheap contractual invariant are asserted through `invariants`; the other
//! discarded results carry none, so for them this target checks the absence of panics and undefined
//! behaviour only.
#![no_main]
#![allow(deprecated)]

#[path = "../common/invariants.rs"]
mod invariants;

use antecedent::Study;
use antecedent::analysis::kernel_programs::z_transport::CompiledZTransport;
use antecedent::analysis::{
    predictive_assessment, published_randomized_quantile_on_grid, sample_split_effect,
    sample_split_parent_set_effect,
};
use antecedent::decision_evidence;
use antecedent::estimate::{
    ancova, conditional_odds_ratio, factorial_bernoulli, longitudinal_regime, measurement,
    policy_value, randomized_neyman, randomized_scores, raw_contrast, staggered_event_study,
    switchback,
};
use antecedent::validate::{self, target_native};
use antecedent_core::ExecutionContext;
use antecedent_io::adaptive_inference_result_artifact::AdaptiveInferenceResultArtifact;
use antecedent_io::choice_inference_result_artifact::ChoiceInferenceResultArtifact;
use antecedent_io::measured_inference::cohort_interval::CohortIntervalArtifactWire;
use antecedent_io::measured_inference::count_fitted_interval::CountFittedIntervalArtifactWire;
use antecedent_io_core::PropagationChainRecordWire;
use libfuzzer_sys::fuzz_target;

/// Bounded decoder over the fuzz bytes. Reads past the end yield zeros.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn u8(&mut self) -> u8 {
        let b = self.bytes.get(self.at).copied().unwrap_or(0);
        self.at += 1;
        b
    }

    fn bool(&mut self) -> bool {
        self.u8() & 1 == 1
    }

    /// A length in `0..=max`.
    fn len(&mut self, max: usize) -> usize {
        usize::from(self.u8()) % (max + 1)
    }

    /// A finite value in a modest range, with an occasional non-finite or zero value.
    fn f64(&mut self) -> f64 {
        let tag = self.u8();
        let raw = i16::from_le_bytes([self.u8(), self.u8()]);
        match tag % 24 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => 1.0,
            _ => f64::from(raw) / 64.0,
        }
    }

    /// A probability-like value in `[0, 1]`, with occasional boundary values.
    fn unit(&mut self) -> f64 {
        match self.u8() % 16 {
            0 => 0.0,
            1 => 1.0,
            _ => f64::from(self.u8()) / 255.0,
        }
    }

    fn f64s(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.f64()).collect()
    }

    fn units(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.unit()).collect()
    }

    fn bools(&mut self, n: usize) -> Vec<bool> {
        (0..n).map(|_| self.bool()).collect()
    }

    /// Zero/one values.
    fn flags(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| f64::from(u8::from(self.bool()))).collect()
    }

    fn indices(&mut self, n: usize, below: usize) -> Vec<usize> {
        (0..n).map(|_| usize::from(self.u8()) % below.max(1)).collect()
    }

    fn labels(&mut self, n: usize, kinds: u8) -> Vec<String> {
        (0..n).map(|_| format!("g{}", self.u8() % kinds.max(1))).collect()
    }

    fn small_i64s(&mut self, n: usize, kinds: u8) -> Vec<i64> {
        (0..n).map(|_| i64::from(self.u8() % kinds.max(1))).collect()
    }

    /// Several equal-length numeric columns.
    fn columns(&mut self, rows: usize, count: usize) -> Vec<Vec<f64>> {
        (0..count).map(|_| self.f64s(rows)).collect()
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&which, rest)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    let mut r = Reader::new(rest);
    match which % 38 {
        0 => {
            invariants::checked(sample_split_effect::measure_source(rest, &ctx));
        }
        1 => {
            invariants::checked(sample_split_parent_set_effect::measure_source(rest, &ctx));
        }
        2 => {
            invariants::checked(AdaptiveInferenceResultArtifact::measure_interval(rest, &ctx));
        }
        3 => {
            invariants::checked(ChoiceInferenceResultArtifact::measure_interval(rest, &ctx));
        }
        4 => {
            invariants::checked(CohortIntervalArtifactWire::measure(rest, &ctx));
        }
        5 => {
            invariants::checked(CountFittedIntervalArtifactWire::measure(rest));
        }
        6 => {
            if let Ok(draft) = serde_json::from_slice::<PropagationChainRecordWire>(rest) {
                let _ = PropagationChainRecordWire::seal(draft, &ctx);
            }
        }
        7 => {
            let reference = {
                let n = r.len(48);
                r.f64s(n)
            };
            let comparison = {
                let n = r.len(48);
                r.f64s(n)
            };
            let bins = r.len(24);
            let drift = predictive_assessment::distribution_drift_diagnostic(
                &reference,
                &comparison,
                bins,
                &ctx,
            );
            if let Ok(drift) = &drift {
                assert_eq!(drift.reference_cases, reference.len());
                assert_eq!(drift.comparison_cases, comparison.len());
            }
            invariants::checked(drift);
        }
        8 => {
            let probability = r.f64();
            let outcome = r.bool();
            invariants::checked_unit_score(&predictive_assessment::proper_score_brier(
                probability,
                outcome,
                &ctx,
            ));
        }
        9 => {
            let (mean, sd, y) = (r.f64(), r.f64(), r.f64());
            invariants::checked_score_is_number(
                &predictive_assessment::proper_score_crps_gaussian(mean, sd, y, &ctx),
            );
        }
        10 => {
            let (mean, sd, y) = (r.f64(), r.f64(), r.f64());
            invariants::checked_score_is_number(&predictive_assessment::proper_score_log_gaussian(
                mean, sd, y, &ctx,
            ));
        }
        11 => {
            let dimension = r.len(4);
            let atoms = {
                let n = r.len(32);
                r.f64s(n)
            };
            let weights = {
                let n = r.len(8);
                r.units(n)
            };
            let y = {
                let n = r.len(4);
                r.f64s(n)
            };
            let _ =
                predictive_assessment::proper_score_energy(&atoms, &weights, dimension, &y, &ctx);
        }
        12 => {
            let n = r.len(48);
            let outcome = r.f64s(n);
            let treated = r.bools(n);
            let thresholds = {
                let n = r.len(8);
                r.f64s(n)
            };
            let tau = r.unit();
            let _ =
                published_randomized_quantile_on_grid(&outcome, &treated, &thresholds, tau, &ctx);
        }
        13 => {
            let n = r.len(32);
            let outcome_totals = r.f64s(n);
            let pretreatment_totals = r.f64s(n);
            let cluster_sizes = r.indices(n, 16);
            let coefficient = r.f64();
            let _ = decision_evidence::centered_fixed_cuped_totals(
                &outcome_totals,
                &pretreatment_totals,
                &cluster_sizes,
                coefficient,
            );
        }
        14 => {
            let n = r.len(32);
            let count = r.len(4);
            let columns = r.columns(n, count);
            let views: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            let assigned = r.bools(n);
            let outcome_rows = r.len(32);
            let _ =
                decision_evidence::complete_cluster_joint_contrast(&views, &assigned, outcome_rows);
        }
        15 => {
            let n = r.len(48);
            let outcome = r.f64s(n);
            let assignment = r.bools(n);
            let count = r.len(4);
            let columns = r.columns(n, count);
            let views: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
            invariants::checked(ancova::fit_ancova(&outcome, &assignment, &views));
        }
        16 => {
            let n = r.len(48);
            let stratum = r.labels(n, 6);
            let case = r.flags(n);
            let exposed = r.flags(n);
            invariants::checked(conditional_odds_ratio(&stratum, &case, &exposed, &ctx));
        }
        17 => {
            let n = r.len(48);
            let outcome = r.f64s(n);
            let factor_a = r.bools(n);
            let factor_b = r.bools(n);
            let probability_a = r.units(n);
            let probability_b = r.units(n);
            invariants::checked(factorial_bernoulli::estimate_factorial_2x2(
                &outcome,
                &factor_a,
                &factor_b,
                &probability_a,
                &probability_b,
            ));
        }
        18 => {
            let subjects = r.len(8);
            let periods = r.len(4);
            let n = subjects * periods;
            let predictions = r.f64s(n);
            let actions = r.bools(n);
            let treatment_probability = r.units(n);
            let censoring_probability = r.units(n);
            let minimum_probability = r.unit();
            invariants::checked(longitudinal_regime::evaluate_g_formula_value(
                &predictions,
                &actions,
                &treatment_probability,
                &censoring_probability,
                subjects,
                periods,
                minimum_probability,
            ));
        }
        19 => {
            let n = r.len(32);
            let points = r.f64s(n);
            let variances = r.f64s(n);
            let naive = if r.bool() { Some(r.f64()) } else { None };
            invariants::checked(measurement::pool_measured_effect(&points, &variances, naive));
        }
        20 => {
            let n = r.len(48);
            let bin_count = r.len(12);
            let outcome = r.f64s(n);
            let assignment = r.bools(n);
            let score_bin = r.indices(n, bin_count + 1);
            let propensity = r.units(n);
            invariants::checked(policy_value::uplift_by_score_bin(
                &outcome,
                &assignment,
                &score_bin,
                &propensity,
                bin_count,
            ));
        }
        21 => {
            let n = r.len(48);
            let outcome = r.f64s(n);
            let assignment = r.bools(n);
            let blocks = r.labels(n, 5);
            invariants::checked(randomized_neyman::stratified_neyman_effect(
                &outcome,
                &assignment,
                &blocks,
            ));
        }
        22 => {
            let n = r.len(14);
            let outcome = r.f64s(n);
            let assignment = r.bools(n);
            let propensity = r.units(n);
            invariants::checked(randomized_scores::bernoulli_exact_randomization_test(
                &outcome,
                &assignment,
                &propensity,
            ));
        }
        23 => {
            let n = r.len(48);
            let outcome = r.f64s(n);
            let covariate = r.f64s(n);
            let assignment = r.bools(n);
            let propensity = r.units(n);
            let _ =
                randomized_scores::cuped_ht_effect(&outcome, &covariate, &assignment, &propensity);
        }
        24 => {
            let n = r.len(48);
            let outcome = r.f64s(n);
            let treatment = r.flags(n);
            let _ = raw_contrast(&outcome, &treatment, &ctx);
        }
        25 => {
            let n = r.len(48);
            let outcomes = r.f64s(n);
            let subjects = r.labels(n, 8);
            let periods = r.small_i64s(n, 6);
            let cohorts = r.small_i64s(n, 6);
            let clusters = r.labels(n, 4);
            let _ = staggered_event_study::group_time_att(
                &outcomes, &subjects, &periods, &cohorts, &clusters,
            );
        }
        26 => {
            let n = r.len(48);
            let outcomes = r.f64s(n);
            let assignment = r.bools(n);
            let probabilities = r.units(n);
            let ids = r.labels(n, 6);
            let sequence_ids: Vec<&str> = ids.iter().map(String::as_str).collect();
            let _ =
                switchback::switchback_itt(&outcomes, &assignment, &probabilities, &sequence_ids);
        }
        27 => {
            let (r2dxj, r2yxj, kd, ky) = (r.unit(), r.unit(), r.f64(), r.f64());
            let _ = validate::benchmark_bound(r2dxj, r2yxj, kd, ky);
        }
        28 => {
            let n = r.len(48);
            let outcome = r.f64s(n);
            let treatment = r.f64s(n);
            let count = r.len(4);
            let covariates = r.columns(n, count);
            let _ = validate::linear_adjustment_fit(&outcome, &treatment, &covariates);
        }
        29 => {
            let n = r.len(48);
            let treatment = r.f64s(n);
            let mediator = r.f64s(n);
            let outcome = r.f64s(n);
            let count = r.len(3);
            let covariates = r.columns(n, count);
            let _ =
                validate::mediation_components_fit(&treatment, &mediator, &outcome, &covariates);
        }
        30 => {
            let n = r.len(48);
            let treatment = r.f64s(n);
            let mediator = r.f64s(n);
            let outcome = r.f64s(n);
            let count = r.len(3);
            let covariates = r.columns(n, count);
            let _ = validate::mediation_paths_fit(&treatment, &mediator, &outcome, &covariates);
        }
        31 => {
            let n = r.len(48);
            let treatment = r.f64s(n);
            let mediator = r.f64s(n);
            let outcome = r.f64s(n);
            let count = r.len(3);
            let covariates = r.columns(n, count);
            let _ =
                validate::mediation_sensitivity_fit(&treatment, &mediator, &outcome, &covariates);
        }
        32 => {
            let n = r.len(48);
            let outcome = r.f64s(n);
            let count = r.len(4);
            let exposures = r.columns(n, count);
            let weights = r.f64s(n);
            let _ = validate::msm_parameter_fit(&outcome, &exposures, &weights);
        }
        33 => {
            let (a, b, c) = (r.f64(), r.f64(), r.f64());
            let points = {
                let n = r.len(8);
                r.f64s(n)
            };
            let (step, tolerance, slope_floor) = (r.f64(), r.f64(), r.f64());
            let _ = target_native::local_linearity(
                |x| Ok(a * x * x + b * x + c),
                &points,
                step,
                tolerance,
                slope_floor,
            );
        }
        _ => z_transport_components(which, &mut r, &ctx),
    }
});

/// Build one checked z-transport fixture whose laws are factorised from the supplied
/// probabilities, compile it, and combine two of them through the component entry points.
fn z_transport_components(which: u8, r: &mut Reader<'_>, ctx: &ExecutionContext) {
    use antecedent_core::{
        DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
        EvidenceRegime, InterventionAssignment as CoreAssignment, RegimeBinding, RegimeId,
        RegimeKind, SamplingDesign, Value, VariableCoordinate, VariableDomain, VariableId,
    };
    use antecedent_expr::{
        Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
        InterventionAssignment, LawTolerance,
    };
    use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
    use antecedent_identify::{
        SidLimits, ZTransportQuery, ZTransportResult as Identified, bind_z_transport_catalog,
        identify_z_transport,
    };
    use std::sync::Arc;

    let build = |r: &mut Reader<'_>| -> Option<CompiledZTransport> {
        let mut graph = Admg::with_variables(4);
        for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).ok()?;
        }
        for (a, b) in [(0, 3), (1, 3), (1, 2)] {
            graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).ok()?;
        }
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).ok()?;
        let (w, z, x, y) = (
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            VariableId::from_raw(2),
            VariableId::from_raw(3),
        );
        let query = ZTransportQuery {
            outcomes: Arc::from([y]),
            treatments: Arc::from([x]),
            controllable: Arc::from([z]),
            experiment_assignment: Arc::from([CoreAssignment {
                variable: z,
                value: Value::Bool(false),
            }]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let Identified::Identified(proof) =
            identify_z_transport(&diagram, &query, SidLimits::default(), ctx).ok()?
        else {
            return None;
        };
        let coordinates = [w, z, x, y].map(|variable| VariableCoordinate {
            variable,
            domain: VariableDomain::Binary,
            unit: None,
        });
        let environments =
            vec![Environment::try_new("source", coordinates, Arc::<[VariableId]>::from([])).ok()?];
        let measured: Arc<[VariableId]> = Arc::from([w, z, x, y]);
        let mut regimes = Vec::new();
        for level in [false, true] {
            regimes.push(
                EvidenceRegime::try_new(
                    RegimeId::from_raw(u32::from(level)),
                    RegimeKind::Experimental,
                    EvidenceKind::Available,
                    [z],
                    [CoreAssignment { variable: z, value: Value::Bool(level) }],
                    Arc::clone(&measured),
                    "source",
                    DistributionAvailability::Joint,
                )
                .ok()?,
            );
        }
        let bindings = [false, true].map(|level| RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(u32::from(level)),
            snapshot_identity: Arc::from(format!("do-z-{}", u8::from(level))),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        });
        let catalog = EvidenceCatalog::try_new(environments, regimes, bindings, None).ok()?;
        let functional = bind_z_transport_catalog(&diagram, &query, &proof, &catalog).ok()?;
        let pw = f64::from(r.u8().clamp(1, 254)) / 255.0;
        let px = f64::from(r.u8().clamp(1, 254)) / 255.0;
        let py = f64::from(r.u8().clamp(1, 254)) / 255.0;
        let mut probabilities = Vec::with_capacity(8);
        for wv in [false, true] {
            for xv in [false, true] {
                for yv in [false, true] {
                    probabilities.push(
                        (if wv { pw } else { 1.0 - pw })
                            * (if xv { px } else { 1.0 - px })
                            * (if yv == xv { py } else { 1.0 - py }),
                    );
                }
            }
        }
        let law = ExactDiscreteLaw::try_new(
            "source",
            RegimeId::from_raw(0),
            [InterventionAssignment::concrete(z, Value::Bool(false))],
            [w, x, y].map(|variable| DiscreteAxis {
                variable,
                values: Arc::from([Value::Bool(false), Value::Bool(true)]),
            }),
            probabilities,
            "do-z-0",
            LawTolerance::default(),
        )
        .ok()?;
        let data = ExactTransportData::try_new([law], 128).ok()?;
        let request = Assignment::from_pairs([(x, Value::Bool(false))]);
        Study::compile_z_transport(
            diagram,
            functional,
            data,
            request,
            ExactEvaluationLimits::default(),
            ctx,
        )
        .ok()
    };

    let Some(left) = build(r) else {
        return;
    };
    let Some(right) = build(r) else {
        return;
    };
    let max_atoms = r.len(64);
    if which.is_multiple_of(2) {
        let _ = CompiledZTransport::estimate_independent_components(&left, &right, max_atoms, ctx);
        let _ = antecedent::PreparedZTransport::estimate_independent_components(
            left.prepared(),
            right.prepared(),
            max_atoms,
            ctx,
        );
    } else {
        let _ = CompiledZTransport::estimate_intervention_factorized_components(
            &left, &right, max_atoms, ctx,
        );
        let _ = antecedent::PreparedZTransport::estimate_intervention_factorized_components(
            left.prepared(),
            right.prepared(),
            max_atoms,
            ctx,
        );
    }
}
