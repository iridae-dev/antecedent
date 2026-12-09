//! Engineering tests of the surface `compiled_twins_selective_and_observed.rs` covers. `compiled_twins_selective_and_observed.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "integration test with deterministic fixtures and bitwise comparisons"
)]

use antecedent::analysis::selective_discovery::{
    CiTestSpec, StaticAlgorithm, StaticDiscoveryContract, StaticSelectiveDiscovery,
    TemporalAlgorithm, TemporalDiscoveryContract, TemporalSelectiveDiscovery,
};
use antecedent::discovery::{BayesianDiscoverParams, StaticDiscoverParams};
use antecedent::discovery_defaults::resolve_ci;
use antecedent::{CompiledExecution, DiscoveredStructure, DiscoverySpec, Study};
use antecedent_core::{CausalRng, ExecutionContext, VariableId};
use antecedent_data::{SamplingRegularity, TabularData, TimeIndex, TimeSeriesData};
use antecedent_discovery::BackgroundKnowledge;

const SEED: u64 = 0x5E1E_C7ED;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

fn vars(n: u32) -> Vec<VariableId> {
    (0..n).map(VariableId::from_raw).collect()
}

fn on_large_stack(body: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

fn normal(rng: &mut CausalRng) -> f64 {
    let u1 = rng.next_f64().max(1e-12);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// `a -> c <- b`, `c -> d`.
fn collider_table(n: usize, seed: u64) -> TabularData {
    let mut rng = CausalRng::from_seed(seed);
    let (mut a, mut b, mut c, mut d) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let (x, y) = (normal(&mut rng), normal(&mut rng));
        let z = 0.8 * x + 0.8 * y + 0.6 * normal(&mut rng);
        a.push(x);
        b.push(y);
        c.push(z);
        d.push(0.9 * z + 0.5 * normal(&mut rng));
    }
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("c", c.as_slice()),
        ("d", d.as_slice()),
    ])
    .unwrap()
}

fn lag1_series(n: usize, seed: u64) -> TimeSeriesData {
    let mut rng = CausalRng::from_seed(seed);
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = normal(&mut rng);
        y[t] = 0.8 * x[t - 1] + 0.2 * normal(&mut rng);
    }
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    TimeSeriesData::try_new(
        data.storage().clone(),
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

fn selective(
    execution: &CompiledExecution,
) -> antecedent::analysis::selective_discovery::SelectiveSearchResult {
    let Some(DiscoveredStructure::Selective(found)) =
        execution.result().discovery().map(|payload| payload.structure.clone())
    else {
        panic!("a selective search returns its selective outcome");
    };
    *found
}

#[test]
fn a_compiled_temporal_selective_search_is_the_adapter() {
    on_large_stack(|| {
        let series = lag1_series(240, 11);
        let contract = TemporalDiscoveryContract::new(
            TemporalAlgorithm::PcmciPlus,
            vars(2),
            CiTestSpec::named("parcorr"),
            SEED,
        );
        let spec = DiscoverySpec::selective_temporal(contract.clone()).unwrap();
        let study = Study::series(series.clone()).discovery(spec, vars(2)).build().unwrap();
        let compiled = selective(&CompiledExecution::run(&study, &ctx()).unwrap());

        let mut adapter = TemporalSelectiveDiscovery::new();
        let report = adapter.run_kernel(&contract, &series, &ctx()).unwrap();
        let direct = adapter.outcome().unwrap();
        assert_eq!(compiled.outcome.result_identity, direct.result_identity);
        assert_eq!(format!("{:?}", compiled.outcome.structure), format!("{:?}", direct.structure));
        assert_eq!(format!("{:?}", compiled.report), format!("{report:?}"));
    });
}

#[test]
fn a_selective_search_refuses_other_variables_and_only_a_selective_search_resumes() {
    on_large_stack(|| {
        let data = collider_table(120, 13);
        let contract = StaticDiscoveryContract::new(
            StaticAlgorithm::Pc,
            vars(4),
            CiTestSpec::named("parcorr"),
            SEED,
        );
        let mut adapter = StaticSelectiveDiscovery::new();
        adapter.run_kernel(&contract, &data, &ctx()).unwrap();
        let state = adapter.export_state().unwrap();

        let plain = DiscoverySpec::pc(
            StaticDiscoverParams {
                alpha: 0.05,
                max_cond_size: 2,
                fdr: None,
                ci: resolve_ci("parcorr", None).unwrap(),
                screen_pc: false,
                max_subset: None,
                knowledge: BackgroundKnowledge::default(),
            },
            "parcorr",
        );
        assert!(plain.resuming(state).is_err(), "only a selective search resumes");

        let spec = DiscoverySpec::selective_static(contract).unwrap();
        let reordered = vec![
            VariableId::from_raw(1),
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            VariableId::from_raw(3),
        ];
        let study = Study::tabular(data).discovery(spec, reordered).build().unwrap();
        let error = CompiledExecution::run(&study, &ctx()).unwrap_err();
        assert!(error.to_string().contains("invalid_argument"), "{error}");
    });
}

/// Three columns, the last missing on every fifth row.
fn partially_observed(n: usize, seed: u64) -> TabularData {
    let mut rng = CausalRng::from_seed(seed);
    let (mut x, mut z, mut y) = (vec![], vec![], vec![]);
    for row in 0..n {
        let xi = normal(&mut rng);
        let zi = 0.7 * xi + normal(&mut rng);
        let yi = 0.6 * zi + normal(&mut rng);
        x.push(xi);
        z.push(zi);
        y.push(if row % 5 == 4 { f64::NAN } else { yi });
    }
    TabularData::from_f64_columns([("x", x.as_slice()), ("z", z.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

#[test]
fn a_draw_limit_on_another_search_is_refused() {
    on_large_stack(|| {
        let data = partially_observed(40, 19);
        let spec = DiscoverySpec::exact_dag_marginals(BayesianDiscoverParams::default())
            .with_observed_marginal_draws(256);
        let study = Study::tabular(data).discovery(spec, vars(3)).build().unwrap();
        let error = CompiledExecution::run(&study, &ctx()).unwrap_err();
        assert!(error.to_string().contains("invalid_argument"), "{error}");
    });
}
