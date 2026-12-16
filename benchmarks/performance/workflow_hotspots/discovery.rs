// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::discovery::{BackgroundKnowledge, StaticDiscoverParams};
use antecedent::discovery_defaults::resolve_ci;
use antecedent::{CompiledExecution, DiscoveredStructure, DiscoverySpec, Study};
use antecedent_core::{CausalRng, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use std::sync::Arc;
fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}
fn three() -> Vec<VariableId> {
    vec![v(0), v(1), v(2)]
}
fn chain_table(n: usize, seed: u64) -> TabularData {
    let mut rng = CausalRng::from_seed(seed);
    let mut uniform = || 2.0 * rng.next_f64() - 1.0;
    let (mut z, mut t, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let zi = uniform();
        let ti = 0.8 * zi + uniform();
        let yi = 1.5 * ti + 0.6 * zi + uniform();
        z.push(zi);
        t.push(ti);
        y.push(yi);
    }
    TabularData::from_f64_columns([("z", z.as_slice()), ("t", t.as_slice()), ("y", y.as_slice())])
        .unwrap()
}
fn static_params() -> StaticDiscoverParams {
    StaticDiscoverParams {
        alpha: 0.05,
        max_cond_size: 2,
        fdr: None,
        ci: resolve_ci("parcorr", None).unwrap(),
        screen_pc: false,
        max_subset: None,
        knowledge: BackgroundKnowledge::default(),
    }
}
fn static_study(data: &TabularData, spec: DiscoverySpec) -> Study {
    Study::tabular(data.clone()).discovery(spec, three()).build().unwrap()
}

fn main() {
    let ctx = ExecutionContext::for_tests(73);
    for n in [1000, 10000] {
        let data = chain_table(n, 3);
        for (name, spec) in [
            ("pc", DiscoverySpec::pc(static_params(), "parcorr")),
            ("fci", DiscoverySpec::fci(static_params(), "parcorr")),
        ] {
            let study = static_study(&data, spec);
            let prepared = Arc::new(study.prepare(&ctx).unwrap());
            let fresh = || CompiledExecution::run(&study, &ctx).unwrap();
            let retained = || CompiledExecution::run_prepared(Arc::clone(&prepared), &ctx).unwrap();
            let signature = |run: CompiledExecution| {
                let result = run.result().discovery().unwrap();
                macro_rules! describe {
                    ($r:expr) => {{
                        let mut sets: Vec<_> =
                            $r.sepsets.iter().map(|e| format!("{e:?}")).collect();
                        sets.sort();
                        format!(
                            "{:?} {:?} {sets:?} {:?}",
                            $r.evidence.graph, $r.evidence.links, $r.review
                        )
                    }};
                }
                let evidence = match &result.structure {
                    DiscoveredStructure::StaticCpdag(r) => describe!(r),
                    DiscoveredStructure::StaticPag(r) => describe!(r),
                    _ => panic!("unexpected graph class"),
                };
                (
                    evidence,
                    run.lowered_identity(),
                    run.accept(false, &ctx).is_ok(),
                    run.accept(true, &ctx).is_ok(),
                )
            };
            let expected = signature(fresh());
            for _ in 0..2 {
                let actual = retained();
                assert!(std::ptr::eq(actual.prepared(), prepared.as_ref()));
                assert_eq!(signature(actual), expected);
            }
            let mut times = [Vec::new(), Vec::new()];
            for i in 0..31 {
                for j in [i % 2, 1 - i % 2] {
                    let start = std::time::Instant::now();
                    let run = if j == 0 { fresh() } else { retained() };
                    times[j].push(start.elapsed().as_nanos());
                    std::hint::black_box(run);
                }
            }
            for t in &mut times {
                t.sort_unstable();
            }
            let [a, b] = times.map(|t| t[15] as f64 / 1000.);
            println!("| {name}-{n} | {a:.2} | {b:.2} | {:.2}× |", a / b);
        }
    }
}
