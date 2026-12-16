//! Companion to run.py. Column transfer, fixture setup and result conversion are untimed.
// SPDX-License-Identifier: MIT OR Apache-2.0
use std::io::{self, Read, Write};
use std::time::Instant;

use antecedent::analysis::{declared_law, nowcast};
use antecedent::discovery::{DiscoverParams, StaticDiscoverParams};
use antecedent::discovery_defaults::resolve_ci;
use antecedent::inference::{BetaBinomialPosterior, BetaHyperparameters};
use antecedent::{
    DiscoveredStructure, DiscoverySpec, RefuteSuite, SimulationOutcome, Study, StudyResult,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, Intervention, Lag, MediationContrast,
    MediationQuery, ObservationAssumption, SimulateQuery, SimulationTarget, SurvivalFunctional,
    SurvivalQuery, Value, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_estimate::DmlAte;
use antecedent_graph::{Dag, DenseNodeId, TemporalDag, ensure_lagged};
use serde_json::{Value as Json, json};

const NAMES: [&str; 3] = ["a", "b", "c"];
const ALPHA: f64 = 0.001;
fn id(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn read_bytes(input: &mut impl Read, len: usize) -> Vec<u8> {
    let mut buffer = vec![0; len];
    input.read_exact(&mut buffer).unwrap();
    buffer
}

// The driver sends one byte per requested call. Retain the output through the clock
// read. Return the first full result and verify identical seeded replays locally.
fn serve<T>(input: &mut impl Read, mut call: impl FnMut(bool) -> T, encode: impl Fn(&T) -> Json) {
    let mut first = None;
    let mut out = io::stdout().lock();
    let mut mode = [0];
    while input.read_exact(&mut mode).is_ok() {
        let start = Instant::now();
        let value = std::hint::black_box(call(mode[0] == b'P'));
        let ns = start.elapsed().as_nanos();
        let result = encode(&value);
        if let Some(expected) = &first {
            assert_eq!(expected, &result, "non-reproducible output");
            writeln!(out, "{ns}").unwrap();
        } else {
            writeln!(out, "{ns} {result}").unwrap();
            first = Some(result);
        }
        out.flush().unwrap();
    }
}

// A retained execution must actually run each time. Do not cache the StudyResult.
fn serve_study(
    input: &mut impl Read,
    study: Study,
    ctx: &ExecutionContext,
    encode: impl Fn(&StudyResult) -> Json,
) {
    let start = Instant::now();
    let prepared = study.prepare(ctx).unwrap();
    ready("study", start.elapsed().as_nanos());
    serve(
        input,
        |retained| {
            if retained {
                prepared.estimate_retained(ctx).unwrap()
            } else {
                study.prepare(ctx).unwrap().estimate_retained(ctx).unwrap()
            }
        },
        encode,
    );
}

fn ready(kind: &str, ns: u128) {
    let mut out = io::stdout().lock();
    writeln!(out, "five-v1 {kind} {ns}").unwrap();
    out.flush().unwrap();
}

fn table(names: [&str; 3], cols: &[Vec<f64>]) -> TabularData {
    TabularData::from_f64_columns(names.into_iter().zip(cols.iter().map(Vec::as_slice))).unwrap()
}
fn dag(edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(3);
    for &(a, b) in edges {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph
}

fn discovery_result(structure: &DiscoveredStructure) -> Json {
    let edge = |a: DenseNodeId, b: DenseNodeId, left, right| {
        json!({
            "source":NAMES[a.as_usize()],"target":NAMES[b.as_usize()],
            "at_source":format!("{left:?}").to_lowercase(),"at_target":format!("{right:?}").to_lowercase()
        })
    };
    let links = match structure {
        DiscoveredStructure::StaticCpdag(r) => {
            return Json::Array(
                r.evidence
                    .graph
                    .edges()
                    .into_iter()
                    .map(|e| edge(e.a, e.b, e.at_a, e.at_b))
                    .collect(),
            );
        }
        DiscoveredStructure::StaticPag(r) => {
            let mut edges = Vec::new();
            for index in 0..3 {
                let a = DenseNodeId::from_raw(index);
                for (b, left, right) in r.evidence.graph.neighbors(a) {
                    if b.raw() > index {
                        edges.push(edge(a, b, left, right));
                    }
                }
            }
            return Json::Array(edges);
        }
        DiscoveredStructure::TemporalDag(r) => &r.evidence.links,
        DiscoveredStructure::StaticDag(r) => &r.evidence.links,
        _ => panic!("unexpected structure"),
    };
    Json::Array(
        links
            .iter()
            .map(|e| {
                json!({"source":NAMES[e.link.source.as_usize()],
        "target":NAMES[e.link.target.as_usize()],"source_lag":e.link.source_lag.raw()})
            })
            .collect(),
    )
}

fn main() {
    assert!(!cfg!(debug_assertions), "use --release");
    let args: Vec<_> = std::env::args().collect();
    let case = args[1].as_str();
    let n: usize = args[2].parse().unwrap();
    let seed: u64 = args[3].parse().unwrap();
    let mut input = io::stdin().lock();
    let extra = read_bytes(&mut input, args[4].parse().unwrap());
    let count: usize = args[5].parse().unwrap();
    let cols: Vec<Vec<f64>> = (0..count)
        .map(|_| {
            read_bytes(&mut input, n * 8)
                .chunks_exact(8)
                .map(|x| f64::from_le_bytes(x.try_into().unwrap()))
                .collect()
        })
        .collect();
    assert_eq!(read_bytes(&mut input, 1), b"H");
    let mut ctx = ExecutionContext::production(seed, 1);
    ctx.cache_policy = antecedent_core::CachePolicy::enabled(Some(4_000_000));
    let ids = [id(0), id(1), id(2)];
    match case {
        "pc" | "fci" | "ges" | "lingam" | "pcmci" => {
            let ci = resolve_ci("parcorr", None).unwrap();
            let (builder, spec) = if case == "pcmci" {
                let series = TimeSeriesData::from_f64_columns(
                    NAMES.into_iter().zip(cols.iter().map(Vec::as_slice)),
                    1,
                )
                .unwrap();
                (
                    Study::series(series),
                    DiscoverySpec::pcmci(
                        DiscoverParams {
                            max_lag: 1,
                            alpha: ALPHA,
                            fdr: None,
                            ci,
                            multi_dataset: Default::default(),
                            max_cond_size: 2,
                            knowledge: Default::default(),
                        },
                        "parcorr",
                    ),
                )
            } else {
                let params = StaticDiscoverParams {
                    alpha: if case == "lingam" { 0.05 } else { ALPHA },
                    max_cond_size: if case == "lingam" { 8 } else { 2 },
                    fdr: None,
                    ci,
                    screen_pc: false,
                    max_subset: None,
                    knowledge: Default::default(),
                };
                let spec = match case {
                    "pc" => DiscoverySpec::pc(params, "parcorr"),
                    "ges" => DiscoverySpec::ges(params, "parcorr"),
                    "fci" => DiscoverySpec::fci(params, "parcorr"),
                    _ => DiscoverySpec::lingam(params, 0.05, "parcorr"),
                };
                (Study::tabular(table(NAMES, &cols)), spec)
            };
            let study = builder.discovery(spec, ids).build().unwrap();
            serve_study(&mut input, study, &ctx, |r| {
                discovery_result(&r.discovery().unwrap().structure)
            });
        }
        "intervention" | "counterfactual" => {
            let data = table(NAMES, &cols);
            let graph = dag(&[(0, 1), (1, 2)]);
            let fitted = antecedent::gcm::fit_gcm_in(graph.clone(), &data, &ctx).unwrap();
            let program =
                antecedent::MechanismProgram::standard().with_prefit(fitted.into(), &data);
            let interventions = [Intervention::set(id(0), Value::f64(1.0))].into();
            let target = if case == "intervention" {
                SimulationTarget::InterventionalSample { interventions, draws: n, seed }
            } else {
                SimulationTarget::Counterfactual { interventions, outcomes: ids.into() }
            };
            let study = Study::tabular(data)
                .graph(graph)
                .mechanisms(program)
                .query(CausalQuery::Simulate(SimulateQuery::new(target)))
                .build()
                .unwrap();
            serve_study(&mut input, study, &ctx, |r| match &r.simulation().unwrap().outcome {
                SimulationOutcome::Sample(batch) => json!([
                    batch.column(0).unwrap(),
                    batch.column(1).unwrap(),
                    batch.column(2).unwrap()
                ]),
                SimulationOutcome::Counterfactual(result) => json!(
                    (0..3)
                        .map(|j| {
                            let dense = DenseNodeId::from_raw(j);
                            (0..n).map(|i| result.get(0, dense, i)).collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                ),
                _ => panic!("unexpected simulation result"),
            });
        }
        "adjustment" | "aipw" => {
            let data = table(["z", "t", "y"], &cols);
            let graph = dag(&[(0, 1), (0, 2), (1, 2)]);
            let builder = Study::tabular(data)
                .graph(graph)
                .query(AverageEffectQuery::binary_ate(id(1), id(2)))
                .refute(RefuteSuite::None);
            let builder = if case == "aipw" {
                let learner = antecedent_learn::LearnerSpec::parse("ridge").unwrap();
                builder.estimator(DmlAte::new().with_learner(learner).with_folds(4))
            } else {
                builder.bootstrap_replicates(0)
            };
            serve_study(&mut input, builder.build().unwrap(), &ctx, |r| json!(r.effect()));
        }
        "survival" => {
            let data = table(["time", "event", "arm"], &cols);
            let query = CausalQuery::Survival(SurvivalQuery {
                duration: id(0),
                event: id(1),
                treatment: id(2),
                tau: 30.,
                delayed_entry: None,
                stratified_censoring: None,
                known_censoring: None,
                observation_assumption: ObservationAssumption::IndependentGiven([].into()),
                functional: SurvivalFunctional::SurvivalAndRmst,
            });
            serve_study(
                &mut input,
                Study::tabular(data).query(query).build().unwrap(),
                &ctx,
                |r| {
                    let s = r.survival().unwrap();
                    json!({"times":s.times.as_ref(),"control_survival":s.control.as_ref(),
                    "treated_survival":s.treated.as_ref(),"rmst_control":s.rmst_control,"rmst_treated":s.rmst_treated})
                },
            );
        }
        "mediation" => {
            let series = TimeSeriesData::from_f64_columns(
                ["t", "m", "y"].into_iter().zip(cols.iter().map(Vec::as_slice)),
                1,
            )
            .unwrap();
            let mut graph = TemporalDag::empty();
            let t = ensure_lagged(&mut graph, id(0), Lag::from_raw(1)).unwrap();
            let m = ensure_lagged(&mut graph, id(1), Lag::CONTEMPORANEOUS).unwrap();
            let y = ensure_lagged(&mut graph, id(2), Lag::CONTEMPORANEOUS).unwrap();
            graph.insert_directed(t, m).unwrap();
            graph.insert_directed(m, y).unwrap();
            let q = CausalQuery::Mediation(
                MediationQuery::binary(id(0), id(2), [id(1)], MediationContrast::Mediated)
                    .with_horizons(vec![1])
                    .unwrap(),
            );
            serve_study(
                &mut input,
                Study::series(series)
                    .graph(graph)
                    .query(q)
                    .refute(RefuteSuite::None)
                    .bootstrap_replicates(0)
                    .build()
                    .unwrap(),
                &ctx,
                |r| {
                    let m = r.mediation().unwrap();
                    json!({"total":m.total,"direct":m.direct,"mediated":m.mediated})
                },
            );
        }
        "posterior" => {
            ready("operation", 0);
            let trials = u64::try_from(n).unwrap();
            serve(
                &mut input,
                |_| {
                    let p = BetaBinomialPosterior::new(
                        BetaHyperparameters { alpha: 2., beta: 3. },
                        trials / 3,
                        trials,
                    )
                    .unwrap();
                    let (lo, hi) = p.credible_interval(0.9).unwrap();
                    let pmf =
                        (0..=32).map(|j| p.predictive_pmf(32, j).unwrap()).collect::<Vec<_>>();
                    (
                        p.mean(),
                        lo,
                        hi,
                        pmf,
                        p.variance(),
                        p.log_marginal_likelihood(),
                        p.predictive_mean(32),
                        p.predictive_variance(32),
                    )
                },
                |r| json!({"mean":r.0,"lower":r.1,"upper":r.2,"pmf":r.3}),
            );
        }
        "conformal" => {
            ready("operation", 0);
            let wire = String::from_utf8(extra).unwrap();
            serve(
                &mut input,
                |_| declared_law::conformal_gaussian(&wire, &cols[0], 0.1, &ctx).unwrap(),
                Clone::clone,
            );
        }
        "forecast" => {
            let bottom = vec!["a".to_owned(), "b".to_owned()];
            let terms = bottom
                .iter()
                .map(|name| nowcast::StructureTerm { bottom: name.clone(), weight: 1. })
                .collect();
            let plan = nowcast::ReconciliationDeclaration {
                bottom,
                aggregates: vec![nowcast::StructureRow { name: "total".into(), terms }],
                covariance: nowcast::ErrorCovarianceDeclaration::Identity,
                draws: n,
                seed,
            };
            let start = Instant::now();
            let result = nowcast::consume_in(&extra, &ctx).unwrap();
            ready("nowcast", start.elapsed().as_nanos());
            serve(
                &mut input,
                |retained| {
                    let fresh;
                    let source = if retained {
                        &result
                    } else {
                        fresh = nowcast::consume_in(&extra, &ctx).unwrap();
                        &fresh
                    };
                    nowcast::reconcile_nowcast(source, &plan, &ctx).unwrap()
                },
                |r| json!(r.draws().values()),
            );
        }
        _ => panic!("unknown case"),
    }
}
