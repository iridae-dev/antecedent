//! Engineering tests of the surface `sample_split_parent_set_effect_calibration.rs` covers. `sample_split_parent_set_effect_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "bounded simulation sizes and small indices"
)]

mod common;

use std::collections::{BTreeMap, BTreeSet};

use antecedent::analysis::sample_split_effect::LEVEL;
use antecedent::analysis::sample_split_parent_set_effect::{
    Knowledge, ParentSetOptions, Transformation, estimate_parent_set_effect_with_knowledge,
};
use antecedent_core::{CalibrationBasis, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_io::IoError;
use common::calibration::{Construction, CoverageTally, ScopeFacts, grid_n, stream_seed};
use common::sparse_scm::{Scm, Topology, Variant};

const BASE_ROWS: usize = 2000;
/// The prespecified intervention of a log-linear study: multiply the treatment by `e`.
const LOG_SHIFT: f64 = 1.0;
/// Rows of the intervention simulations that give the truth.
const TRUTH_ROWS: usize = 2_000;

/// Explicit replay of a previously measured version-one source. Ordinary measurements exercise
/// the current facade; legacy replay executes the real original producer and retains its keys.
fn protocol_version() -> u32 {
    static VERSION: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VERSION.get_or_init(|| {
        let raw =
            std::env::var("ANTECEDENT_PARENT_PROTOCOL_VERSION").unwrap_or_else(|_| "2".into());
        raw.parse::<u32>()
            .ok()
            .filter(|version| matches!(version, 1 | 2))
            .unwrap_or_else(|| panic!("ANTECEDENT_PARENT_PROTOCOL_VERSION={raw}: want 1 or 2"))
    })
}

/// Which background knowledge a design asserts.
#[allow(
    dead_code,
    reason = "a shape shared with sample_split_parent_set_effect_calibration.rs, whose tests use the rest"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Regime {
    None,
    Required,
    Forbidden,
    Tiers,
    /// A declared maximum degree of three, on a degree-three family.
    ParentLimits,
}

/// One validated configuration.
#[derive(Clone, Copy)]
struct Design {
    transformation: Transformation,
    variables: usize,
    topology: Topology,
    regime: Regime,
}

impl Design {
    const fn degree(self) -> u32 {
        match self.regime {
            Regime::ParentLimits => 3,
            _ => 4,
        }
    }
}

fn bound(basis: &CalibrationBasis) -> (Construction, ScopeFacts) {
    (
        Construction {
            query: basis.query.to_string(),
            graph_class: basis.graph_class.to_string(),
            structure: basis.structure.to_string(),
            modality: basis.modality.to_string(),
            inference: basis.inference.to_string(),
            estimator: basis.estimator.to_string(),
            interval_method: basis.interval_method.to_string(),
            se_kind: basis.se_kind.to_string(),
            dependence: basis.dependence.to_string(),
            posterior: basis.posterior.to_string(),
            functional: basis.functional.to_string(),
            identification: basis.identification.to_string(),
            reported_level: basis.level,
            unit: None,
        },
        ScopeFacts {
            row_count: basis.row_count,
            replicates_ok: basis.replicates_ok,
            posterior_draws: basis.posterior_draws,
            unidentified_mass: basis.unidentified_mass,
        },
    )
}

/// One replicate's report: the interval, the truth, its key, and how the discovered class
/// compares with the true graph. `None` when no interval was reported.
#[allow(
    dead_code,
    reason = "a shape shared with sample_split_parent_set_effect_calibration.rs, whose tests use the rest"
)]
struct Scored {
    interval: (f64, f64),
    truth: f64,
    construction: (Construction, ScopeFacts),
    parents_recovered: bool,
    /// `(true positives, reported, true)` of the undirected skeleton.
    skeleton: (u32, u32, u32),
    /// `(correctly directed, reported directed, true edges)`.
    orientation: (u32, u32, u32),
}

/// One replicate: the scored report, or the registered refusal detail that withheld it.
type Replicate = Result<Scored, String>;

fn knowledge_of(scm: &Scm, regime: Regime) -> Option<Knowledge> {
    let columns = |pairs: Vec<(usize, usize)>| -> Vec<(u32, u32)> {
        pairs.into_iter().map(|(a, b)| (a as u32, b as u32)).collect()
    };
    match regime {
        Regime::None | Regime::ParentLimits => None,
        Regime::Required => {
            Some(Knowledge { required: columns(scm.required_links()), ..Knowledge::default() })
        }
        Regime::Forbidden => {
            Some(Knowledge { forbidden: columns(scm.forbidden_links()), ..Knowledge::default() })
        }
        Regime::Tiers => Some(Knowledge {
            tiers: scm
                .tiers()
                .into_iter()
                .map(|tier| tier.into_iter().map(|v| v as u32).collect())
                .collect(),
            ..Knowledge::default()
        }),
    }
}

fn unordered(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

#[allow(
    clippy::too_many_lines,
    reason = "keep one complete discovery, admission, estimation and recovery audit together per replicate"
)]
fn replicate(design: Design, variant: Variant, skewed: bool, rep: u64) -> Replicate {
    let variables = design.variables;
    let seed = stream_seed(0x5E7_0017 + variables as u64, rep);
    let scm = Scm::with_degree(
        design.topology,
        variables,
        stream_seed(seed, 1),
        variant,
        design.degree() as usize,
    );
    let rows = grid_n(BASE_ROWS);
    let log = design.transformation == Transformation::LogLinear;
    let columns = match (log, skewed) {
        (true, _) => scm.simulate_log_linear(rows, stream_seed(seed, 2)),
        (false, true) => scm.simulate_skewed(rows, stream_seed(seed, 2)),
        (false, false) => scm.simulate(rows, stream_seed(seed, 2)),
    };
    let data = TabularData::from_f64_columns(
        scm.names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .expect("table");
    let options = if log {
        ParentSetOptions::log_linear(design.degree(), LOG_SHIFT)
    } else {
        ParentSetOptions::linear(design.degree())
    };
    let ctx = ExecutionContext::for_tests(seed);
    let (reported, basis, parents, directed, unresolved) = if protocol_version() == 1 {
        use antecedent_io::measured_inference::split_parent_set_effect::{
            ParentSetEffectSource, run,
        };
        let mut source = ParentSetEffectSource::new(
            scm.names.clone(),
            columns,
            scm.treatment as u32,
            scm.outcome as u32,
            stream_seed(seed, 3),
            ctx.rng.master_seed(),
            options.transformation,
            options.max_degree,
            options.log_shift,
        );
        source.version = 1;
        source.knowledge = knowledge_of(&scm, design.regime);
        run(&source, &ctx).map(|execution| {
            let basis = execution.keyed_basis_for(design.topology.name());
            (
                execution.reported,
                basis,
                execution.neighbourhood.parents,
                execution.neighbourhood.directed,
                execution.neighbourhood.unresolved,
            )
        })
    } else {
        estimate_parent_set_effect_with_knowledge(
            &data,
            VariableId::from_raw(scm.treatment as u32),
            VariableId::from_raw(scm.outcome as u32),
            options,
            knowledge_of(&scm, design.regime),
            stream_seed(seed, 3),
            &ctx,
        )
        .map(|estimate| {
            (
                estimate.reported().clone(),
                estimate.keyed_basis_for(design.topology.name()),
                estimate.treatment_parents().to_vec(),
                estimate.directed_edges().to_vec(),
                estimate.unresolved_edges().to_vec(),
            )
        })
    }
    .map_err(|error| match error {
        IoError::Refused { message, .. } => {
            message.split_once(": ").map_or(message.clone(), |(detail, _)| detail.to_owned())
        }
        other => format!("error: {other}"),
    })?;
    let mut true_parents: Vec<u32> = scm.treatment_parents().iter().map(|&p| p as u32).collect();
    true_parents.sort_unstable();
    // Truth by simulating the intervention, independently of the estimator.
    let truth_seed = stream_seed(seed, 4);
    let truth = if log {
        scm.simulated_mean_ratio(LOG_SHIFT, TRUTH_ROWS, truth_seed)
    } else {
        scm.simulated_total_effect(TRUTH_ROWS, truth_seed)
    };
    let true_edges: BTreeSet<(u32, u32)> =
        scm.edges().into_iter().map(|(a, b)| (a as u32, b as u32)).collect();
    let true_skeleton: BTreeSet<(u32, u32)> =
        true_edges.iter().map(|&(a, b)| unordered(a, b)).collect();
    let directed: BTreeSet<(u32, u32)> = directed.into_iter().collect();
    let found_skeleton: BTreeSet<(u32, u32)> = directed
        .iter()
        .map(|&(a, b)| unordered(a, b))
        .chain(unresolved.iter().map(|e| unordered(e.a, e.b)))
        .collect();
    let count = |n: usize| n as u32;
    Ok(Scored {
        interval: (reported.lower, reported.upper),
        truth,
        construction: bound(&basis),
        parents_recovered: parents == true_parents,
        skeleton: (
            count(found_skeleton.intersection(&true_skeleton).count()),
            count(found_skeleton.len()),
            count(true_skeleton.len()),
        ),
        orientation: (
            count(directed.intersection(&true_edges).count()),
            count(directed.len()),
            count(true_edges.len()),
        ),
    })
}

fn ratio(numerator: u32, denominator: u32) -> f64 {
    f64::from(numerator) / f64::from(denominator.max(1))
}

/// What a design publishes about its replicates: the reporting denominator, every refusal
/// reason with its count, the median width, and the parent and graph recovery.
struct Summary {
    replicates: u32,
    reported: u32,
    refusals: BTreeMap<String, u32>,
    median_width: f64,
    coverage: f64,
    parents_recovered: f64,
    /// `(precision, recall)` of the discovered skeleton against the true graph.
    skeleton: (f64, f64),
    /// `(precision, recall)` of the discovered orientations against the true edges.
    orientation: (f64, f64),
}

impl Summary {}

/// Tally `runs` into the [`Summary`] a design publishes, and persist its tallies.
fn summarize(test: &str, runs: &[Replicate]) -> Summary {
    let mut reported = CoverageTally::new(format!("{test} reported"), LEVEL);
    let mut coverage = CoverageTally::new(format!("{test} covered"), LEVEL);
    let mut recovery = CoverageTally::new(format!("{test} parents"), LEVEL);
    let mut widths = Vec::new();
    let mut refusals: BTreeMap<String, u32> = BTreeMap::new();
    let (mut skeleton, mut orientation) = ((0, 0, 0), (0, 0, 0));
    for run in runs {
        match run {
            Ok(scored) => {
                reported.record(Some((0.0, 1.0)), 0.5);
                recovery.record(scored.parents_recovered.then_some((0.0, 1.0)), 0.5);
                coverage.record(Some(scored.interval), scored.truth);
                widths.push(scored.interval.1 - scored.interval.0);
                skeleton = (
                    skeleton.0 + scored.skeleton.0,
                    skeleton.1 + scored.skeleton.1,
                    skeleton.2 + scored.skeleton.2,
                );
                orientation = (
                    orientation.0 + scored.orientation.0,
                    orientation.1 + scored.orientation.1,
                    orientation.2 + scored.orientation.2,
                );
            }
            Err(detail) => {
                reported.record(None, 0.5);
                recovery.record(None, 0.5);
                *refusals.entry(detail.clone()).or_default() += 1;
            }
        }
    }
    reported.persist();
    coverage.persist();
    recovery.persist();
    widths.sort_by(f64::total_cmp);
    Summary {
        replicates: reported.attempts(),
        reported: reported.covered(),
        refusals,
        median_width: widths.get(widths.len() / 2).copied().unwrap_or(f64::NAN),
        coverage: ratio(coverage.covered(), coverage.attempts()),
        parents_recovered: ratio(recovery.covered(), recovery.attempts()),
        skeleton: (ratio(skeleton.0, skeleton.1), ratio(skeleton.0, skeleton.2)),
        orientation: (ratio(orientation.0, orientation.1), ratio(orientation.0, orientation.2)),
    }
}

const fn design(
    transformation: Transformation,
    variables: usize,
    topology: Topology,
    regime: Regime,
) -> Design {
    Design { transformation, variables, topology, regime }
}

/// A design publishes, for every cell it runs, the denominator of its replicates, the reason of
/// every refusal, the median width of the reported intervals and the parent and graph recovery.
/// A few replicates of one linear and one log-linear cell show each is accounted for and well
/// formed: reported plus refused equals the replicates, every refusal names a registered detail,
/// and the widths and recovery shares are finite and in range.
#[test]
fn discovery_validation_publishes_denominators_refusals_widths_and_recovery() {
    const REPLICATES: u32 = 4;
    for transformation in [Transformation::Linear, Transformation::LogLinear] {
        let cell = design(transformation, 10, Topology::HubConfoundedMultiPath, Regime::None);
        let runs: Vec<Replicate> = (0..u64::from(REPLICATES))
            .map(|rep| replicate(cell, Variant::Supported, false, rep))
            .collect();
        let summary = summarize("discovery_validation_publication_check", &runs);
        assert_eq!(summary.replicates, REPLICATES, "the denominator is every replicate");
        assert_eq!(
            summary.reported + summary.refusals.values().sum::<u32>(),
            REPLICATES,
            "every replicate is either reported or refused with a stated reason: {:?}",
            summary.refusals
        );
        assert!(summary.refusals.keys().all(|detail| !detail.is_empty()));
        for share in [
            summary.parents_recovered,
            summary.skeleton.0,
            summary.skeleton.1,
            summary.orientation.0,
            summary.orientation.1,
        ] {
            assert!((0.0..=1.0).contains(&share), "recovery share {share} is a proportion");
        }
        if summary.reported > 0 {
            assert!(summary.median_width.is_finite() && summary.median_width > 0.0);
            assert!((0.0..=1.0).contains(&summary.coverage));
        } else {
            assert!(summary.median_width.is_nan(), "no reported interval has no width");
        }
    }
}
