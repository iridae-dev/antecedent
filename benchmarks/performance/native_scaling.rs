//! Focused, independently checked scaling sweeps of the kernels that support the tutorial routes.
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::measurement_record::ResourceProbe;
use antecedent_core::{CausalRng, KernelPolicy};
use antecedent_graph::{Dag, DenseNodeId, GraphWorkspace};
use antecedent_kernels::native_probe::{CountingAllocator, NativeProbe, set_counting};
use antecedent_kernels::{
    BitMaskView, F64VectorView, ParCorrMode, ParCorrQuery, ParCorrWorkspace,
    accumulate_contingency, gather, partial_correlation_batch, portable, standardize_inplace,
};
use antecedent_stats::{DenseLinearAlgebra, FaerBackend, LeastSquaresWorkspace, form_xtx};
use std::hint::black_box;
use std::io::{BufWriter, Write, stdout};
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const REPEATS: usize = 7;

/// One sweep family, writing its measurement rows to a buffered standard output.
type Sweep = fn(&mut BufWriter<std::io::Stdout>);

fn sample<T>(out: &mut impl Write, operation: &str, config: &str, mut run: impl FnMut() -> T) {
    drop(black_box(run()));
    let start = Instant::now();
    for _ in 0..3 {
        drop(black_box(run()));
    }
    let estimate = (start.elapsed().as_nanos() / 3).max(1);
    let iterations = usize::try_from((250_000 / estimate).clamp(1, 2048))
        .expect("the iteration count is clamped to 2048");
    write!(out, "{operation},{config},{iterations}").unwrap();
    for _ in 0..REPEATS {
        let start = Instant::now();
        for _ in 0..iterations {
            drop(black_box(run()));
        }
        let elapsed = start.elapsed().as_nanos();
        write!(out, ",{elapsed}").unwrap();
    }
    set_counting(true);
    NativeProbe.begin_window();
    let before = NativeProbe.allocation();
    let result = black_box(run());
    let after = NativeProbe.allocation();
    drop(result);
    set_counting(false);
    let calls = after.map_or(0, |a| a.count) - before.map_or(0, |a| a.count);
    let bytes = after.map_or(0, |a| a.total_bytes) - before.map_or(0, |a| a.total_bytes);
    let peak =
        after.map_or(0, |a| a.peak_live_bytes).saturating_sub(before.map_or(0, |a| a.live_bytes));
    writeln!(out, ",{calls},{bytes},{peak}").unwrap();
}

/// A draw below `bound`, taken from one `next_u64` call.
fn below(rng: &mut CausalRng, bound: usize) -> usize {
    let bound = u64::try_from(bound).expect("the bound fits in u64");
    usize::try_from(rng.next_u64() % bound).expect("a remainder below a usize bound fits usize")
}

fn near(value: f64, expected: f64) {
    assert!((value - expected).abs() <= 1e-8 * (1.0 + expected.abs()), "{value} != {expected}");
}

fn gather_sweep(out: &mut impl Write) {
    let mut rng = CausalRng::from_seed(22);
    for n in [256, 1024, 4096, 16_384, 65_536, 262_144, 1_048_576, 4_194_304, 8_388_608] {
        let source: Vec<_> = (0..n * 2).map(|i| i as f64 * 0.25).collect();
        for divisor in [1, 8, 64] {
            let count = n / divisor;
            for pattern in ["ascending", "shuffled", "hot_subset"] {
                let mut indices: Vec<_> = (0..count).map(|j| j * divisor).collect();
                match pattern {
                    "shuffled" => {
                        for i in (1..count).rev() {
                            indices.swap(i, below(&mut rng, i + 1));
                        }
                    }
                    "hot_subset" => {
                        for j in &mut indices {
                            *j = below(&mut rng, 256);
                        }
                    }
                    _ => {}
                }
                let mut values = vec![0.0; count];
                for stride in [1, 2] {
                    let view = F64VectorView::strided(&source, n, stride).unwrap();
                    for name in if stride == 1 {
                        &["optimized", "scalar"][..]
                    } else {
                        &["strided_fallback"]
                    } {
                        let policy = if *name == "scalar" {
                            KernelPolicy::scalar_only()
                        } else {
                            KernelPolicy::default_policy()
                        };
                        gather(&policy, view, &indices, &mut values).unwrap();
                        assert!(
                            values
                                .iter()
                                .zip(&indices)
                                .all(|(&x, &i)| x.to_bits() == source[i * stride].to_bits())
                        );
                        let config = format!(
                            "source_values={n};output_values={count};pattern={pattern};stride={stride};impl={name}"
                        );
                        sample(out, "gather", &config, || {
                            gather(
                                black_box(&policy),
                                black_box(view),
                                black_box(&indices),
                                black_box(&mut values),
                            )
                            .unwrap();
                        });
                    }
                }
            }
        }
    }
}

fn reductions(out: &mut impl Write) {
    let policy = KernelPolicy::default_policy();
    for n in [32, 64, 128, 256, 512, 1024, 4096, 16_384, 65_536, 262_144, 1_048_576] {
        let x: Vec<_> = (0..n).map(|i| (i % 89) as f64 * 0.25).collect();
        let mut buf = x.clone();
        let moments = standardize_inplace(&policy, &mut buf, 1e-12);
        near(moments.0, x.iter().sum::<f64>() / n as f64);
        near(buf.iter().sum::<f64>() / n as f64, 0.0);
        near(buf.iter().map(|x| x * x).sum::<f64>() / (n - 1) as f64, 1.0);
        sample(out, "standardize_and_reset", &format!("rows={n}"), || {
            buf.copy_from_slice(black_box(&x));
            standardize_inplace(black_box(&policy), black_box(&mut buf), 1e-12)
        });
        for kind in ["uniform", "varying", "mostly_zero"] {
            let w: Vec<_> = (0..n)
                .map(|i| match kind {
                    "uniform" => 1.0,
                    "varying" => ((i % 23) + 1) as f64 * 0.125,
                    _ => {
                        if i % 8 == 0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                })
                .collect();
            let expected: f64 = (0..n).map(|i| x[i] * w[i]).sum();
            near(portable::weighted_sum(&x, &w).unwrap(), expected);
            sample(out, "weighted_sum", &format!("rows={n};weights={kind}"), || {
                portable::weighted_sum(black_box(&x), black_box(&w)).unwrap()
            });
        }
    }

    for n in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536] {
        let x: Vec<_> = (0..n).map(|i| ((i * 13) % 103) as f64 * 0.5).collect();
        let mut distances = vec![0.0; n * n];
        portable::pairwise_l1_fill(&x, &mut distances).unwrap();
        assert!(
            distances
                .iter()
                .enumerate()
                .all(|(i, v)| v.to_bits() == (x[i / n] - x[i % n]).abs().to_bits())
        );
        sample(out, "pairwise_l1", &format!("rows={n};output_cells={}", n * n), || {
            portable::pairwise_l1_fill(black_box(&x), black_box(&mut distances)).unwrap();
        });
    }
}

fn covariance_sweep(out: &mut impl Write) {
    for n in [64, 128, 256, 1024, 4096, 16_384, 65_536, 131_072, 262_144, 1_048_576] {
        let x_values: Vec<_> = (0..n * 2).map(|i| ((i * 7) % 193) as f64 / 191.0).collect();
        let y_values: Vec<_> = (0..n * 3).map(|i| ((i * 17 + 3) % 191) as f64 / 193.0).collect();
        for (sx, sy) in [(1, 1), (2, 1), (2, 3)] {
            let x = F64VectorView::strided(&x_values, n, sx).unwrap();
            let y = F64VectorView::strided(&y_values, n, sy).unwrap();
            for pattern in ["no_mask", "all_valid", "every_eighth_missing", "blocked_half_missing"]
            {
                let mut bytes = vec![0u8; n.div_ceil(8)];
                let mut sums = (0.0, 0.0, 0.0, 0usize);
                for i in 0..n {
                    let present = match pattern {
                        "every_eighth_missing" => i % 8 != 0,
                        "blocked_half_missing" => (i / 32) % 2 == 0,
                        _ => true,
                    };
                    if present {
                        bytes[i / 8] |= 1 << (i % 8);
                        let a = x_values[i * sx];
                        let b = y_values[i * sy];
                        sums.0 += a;
                        sums.1 += b;
                        sums.2 += a * b;
                        sums.3 += 1;
                    }
                }
                let mask = (pattern != "no_mask").then(|| BitMaskView::new(&bytes, n).unwrap());
                let valid = sums.3 as f64;
                let expected = sums.2 / valid - (sums.0 / valid) * (sums.1 / valid);
                near(portable::masked_covariance(x, y, mask).unwrap().unwrap(), expected);
                sample(
                    out,
                    "covariance",
                    &format!("rows={n};stride_x={sx};stride_y={sy};mask={pattern}"),
                    || {
                        portable::masked_covariance(black_box(x), black_box(y), black_box(mask))
                            .unwrap()
                    },
                );
            }
        }
    }
}

fn contingency_sweep(out: &mut impl Write) {
    let policy = KernelPolicy::default_policy();
    let mut rng = CausalRng::from_seed(23);
    for n in [64, 128, 256, 512, 1024, 4096, 16_384, 32_768, 65_536, 262_144] {
        for (nx, ny) in [(2, 2), (3, 5), (8, 8), (16, 4), (16, 16), (32, 32), (64, 64)] {
            for kind in ["balanced", "heavy_first_cell", "diagonal"] {
                let mut x = Vec::with_capacity(n);
                let mut y = Vec::with_capacity(n);
                let mut expected = vec![0.0; nx * ny];
                let mut table = vec![0.0; nx * ny];
                for i in 0..n {
                    let a = if kind == "heavy_first_cell" && i % 16 != 0 {
                        0
                    } else {
                        below(&mut rng, nx)
                    };
                    let b = match kind {
                        "heavy_first_cell" if i % 16 != 0 => 0,
                        "diagonal" => a % ny,
                        _ => below(&mut rng, ny),
                    };
                    x.push(u32::try_from(a).expect("a level index fits u32"));
                    y.push(u32::try_from(b).expect("a level index fits u32"));
                    expected[a * ny + b] += 1.0;
                }
                accumulate_contingency(&policy, &x, &y, &mut table, ny).unwrap();
                assert_eq!(table, expected);
                sample(
                    out,
                    "contingency_and_reset",
                    &format!("rows={n};x_levels={nx};y_levels={ny};occupancy={kind}"),
                    || {
                        table.fill(0.0);
                        accumulate_contingency(
                            black_box(&policy),
                            black_box(&x),
                            black_box(&y),
                            black_box(&mut table),
                            ny,
                        )
                        .unwrap();
                    },
                );
            }
        }
    }
}

fn partial_correlation_sweep(out: &mut impl Write) {
    let mut rng = CausalRng::from_seed(24);
    for n in [256, 384, 512, 768, 1024, 2048, 4096, 8192] {
        let signal: Vec<_> = (0..n).map(|_| rng.next_f64() - 0.5).collect();
        let mut matrix = vec![signal.clone()];
        for _ in 0..4 {
            matrix.push(signal.iter().map(|&x| 0.5 * x + rng.next_f64() - 0.5).collect());
        }
        for _ in 0..12 {
            matrix.push((0..n).map(|_| rng.next_f64() - 0.5).collect());
        }
        let columns: Vec<_> = matrix.iter().map(Vec::as_slice).collect();
        for z_len in [0, 1, 3, 6] {
            for batch in [1, 4, 16, 64, 128] {
                let mut z = vec![];
                let queries: Vec<_> = (0..batch)
                    .map(|i| {
                        let z_start = z.len();
                        z.extend((0..z_len).map(|j| 5 + (i + j) % 12));
                        ParCorrQuery { x: 0, y: 1 + i % 4, z_start, z_len }
                    })
                    .collect();
                for (mode, name) in
                    [(ParCorrMode::Native, "native"), (ParCorrMode::Portable, "portable")]
                {
                    let mut workspace = ParCorrWorkspace::default();
                    let mut result = vec![None; batch];
                    partial_correlation_batch(
                        &columns,
                        &queries,
                        &z,
                        &mut result,
                        &mut workspace,
                        mode,
                    )
                    .unwrap();
                    assert!(
                        result
                            .iter()
                            .all(|v| v.is_some_and(|r| (r - 1.0 / 5.0_f64.sqrt()).abs() < 0.23))
                    );
                    for reuse in [true, false] {
                        let buffer = if reuse { "reused" } else { "fresh" };
                        let config = format!(
                            "rows={n};conditioners={z_len};batch={batch};impl={name};workspace={buffer}"
                        );
                        sample(out, "partial_correlation", &config, || {
                            let mut fresh;
                            let ws = if reuse {
                                &mut workspace
                            } else {
                                fresh = ParCorrWorkspace::default();
                                &mut fresh
                            };
                            partial_correlation_batch(
                                black_box(&columns),
                                black_box(&queries),
                                black_box(&z),
                                black_box(&mut result),
                                black_box(ws),
                                mode,
                            )
                            .unwrap();
                        });
                    }
                }
            }
        }
    }
}

fn linear_algebra(out: &mut impl Write) {
    let mut rng = CausalRng::from_seed(25);
    for rows in [128, 256, 512, 1024, 2048, 4096, 8192, 16_384] {
        for cols in [2, 4, 8, 12, 16, 24, 32] {
            let x: Vec<_> = (0..rows * cols).map(|_| rng.next_f64() - 0.5).collect();
            let y: Vec<_> = (0..rows)
                .map(|i| (0..cols).map(|c| x[c * rows + i] * (c as f64 + 1.0) / cols as f64).sum())
                .collect();
            let mut gram = vec![0.0; cols * cols];
            form_xtx(&x, rows, cols, &mut gram);
            near(gram[0], x[..rows].iter().map(|v| v * v).sum());
            near(
                gram[cols - 1],
                x[..rows].iter().zip(&x[(cols - 1) * rows..]).map(|(a, b)| a * b).sum(),
            );

            let shape = format!("rows={rows};columns={cols}");
            sample(out, "gram_xtx", &shape, || {
                form_xtx(black_box(&x), rows, cols, black_box(&mut gram));
            });
            let mut workspace = LeastSquaresWorkspace::default();
            let fit = FaerBackend.least_squares(&x, rows, cols, &y, &mut workspace).unwrap();
            near(fit.rss, 0.0);
            for reuse in [true, false] {
                let buffer = if reuse { "reused" } else { "fresh" };
                sample(out, "least_squares_qr", &format!("{shape};workspace={buffer}"), || {
                    let mut fresh;
                    let ws = if reuse {
                        &mut workspace
                    } else {
                        fresh = LeastSquaresWorkspace::default();
                        &mut fresh
                    };
                    FaerBackend
                        .least_squares(black_box(&x), rows, cols, black_box(&y), black_box(ws))
                        .unwrap()
                });
            }
        }
    }
}

fn reachability(out: &mut impl Write) {
    for nodes in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192] {
        for fanout in [1, 2, 4, 8] {
            let mut dag = Dag::with_variables(nodes);
            let id = DenseNodeId::from_raw;
            // Last node is isolated so misses exercise every reachable portion of the graph.
            for from in 0..nodes - 1 {
                for to in from + 1..=(from + fanout).min(nodes - 2) {
                    dag.insert_directed(id(from), id(to)).unwrap();
                }
            }
            for (target, kind) in [
                (1, "neighbor"),
                (nodes / 8, "one_eighth"),
                (nodes / 4, "quarter"),
                (nodes / 2, "half"),
                (nodes - 2, "last_connected"),
                (nodes - 1, "miss"),
            ] {
                let mut workspace = GraphWorkspace::default();
                assert_eq!(dag.reaches_with(id(0), id(target), &mut workspace), kind != "miss");
                for reuse in [true, false] {
                    let buffer = if reuse { "reused" } else { "fresh" };
                    sample(
                        out,
                        "dag_reachability",
                        &format!("nodes={nodes};fanout={fanout};target={kind};workspace={buffer}"),
                        || {
                            let mut fresh;
                            let ws = if reuse {
                                &mut workspace
                            } else {
                                fresh = GraphWorkspace::default();
                                &mut fresh
                            };
                            dag.reaches_with(black_box(id(0)), black_box(id(target)), black_box(ws))
                        },
                    );
                }
            }
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one linear sweep over arms, endpoints and weightings; splitting it would scatter the shared fixture"
)]
fn survival(out: &mut impl Write) {
    use antecedent_stats::survival::{
        KnownCensoring, SurvivalEndpoint, SurvivalRows,
        randomized_survival_bootstrap_difference_band, randomized_survival_bootstrap_intervals,
        randomized_survival_ipcw_summary, randomized_survival_summary,
    };

    for arm_rows in [128, 512, 2048] {
        let treated: Vec<_> = (0..arm_rows * 2).map(|i| i >= arm_rows).collect();
        let cause: Vec<i64> = (0..treated.len())
            .map(|i| match (i % 8, treated[i]) {
                (0, _) | (1, false) => 1,
                (2, _) => 2,
                _ => 0,
            })
            .collect();
        let duration: Vec<_> =
            cause.iter().map(|&code| if code == 0 { 3.0 } else { code as f64 }).collect();
        let binary: Vec<_> = cause.iter().map(|&code| i64::from(code > 0)).collect();
        let entry: Vec<_> =
            (0..treated.len()).map(|i| if i % 8 >= 6 { 1.5 } else { 0.0 }).collect();
        let probabilities = [1.0, 0.8, 0.7, 0.6].repeat(treated.len());
        let known = KnownCensoring {
            times: &[0.0, 1.0, 2.0, 3.0],
            survival: &probabilities,
            minimum_probability: 0.01,
        };
        for (endpoint, name, codes) in [
            (SurvivalEndpoint::Survival, "rmst", &binary),
            (SurvivalEndpoint::CumulativeIncidence { target_cause: 1 }, "incidence", &cause),
        ] {
            let fixture = SurvivalRows {
                duration: &duration,
                event_code: codes,
                treated: &treated,
                delayed_entry: None,
            };
            let config = format!("arm_rows={arm_rows};endpoint={name}");
            let expected = if name == "rmst" { 0.25 } else { -0.125 };
            for delayed in [false, true] {
                let rows = SurvivalRows { delayed_entry: delayed.then_some(&entry), ..fixture };
                for weighted in [false, true] {
                    let evaluate = || {
                        if weighted {
                            randomized_survival_ipcw_summary(
                                black_box(&rows),
                                black_box(&known),
                                3.0,
                                endpoint,
                            )
                            .unwrap()
                            .0
                        } else {
                            randomized_survival_summary(black_box(&rows), 3.0, endpoint).unwrap()
                        }
                    };
                    let answer = evaluate();
                    let expected_delayed = if name == "rmst" {
                        let mean = |p: f64| 1.0 + (1.0 - p / 0.75) * (2.0 - 0.125 / (1.0 - p));
                        mean(0.125) - mean(0.25)
                    } else {
                        -0.125 / 0.75
                    };
                    let contrast = if name == "rmst" {
                        answer.rmst_treated.unwrap() - answer.rmst_control.unwrap()
                    } else {
                        answer.treated.last().unwrap() - answer.control.last().unwrap()
                    };
                    near(contrast, if delayed { expected_delayed } else { expected });
                    sample(
                        out,
                        "survival_risk_set",
                        &format!("{config};delayed_entry={delayed};ipcw={weighted}"),
                        evaluate,
                    );
                }
            }

            let interval = || {
                randomized_survival_bootstrap_intervals(
                    black_box(&fixture),
                    None,
                    3.0,
                    endpoint,
                    299,
                    17,
                )
                .unwrap()
            };
            let verified = interval();
            assert_eq!(verified.replicates_ok, 299);
            let band = || {
                randomized_survival_bootstrap_difference_band(
                    black_box(&duration),
                    black_box(codes),
                    black_box(&treated),
                    3.0,
                    endpoint,
                    399,
                    17,
                )
                .unwrap()
            };
            let verified = band();
            assert_eq!(verified.replicates_ok, 399);
            let observed = if name == "rmst" { 0.125 } else { expected };
            near(*verified.difference.last().unwrap(), observed);
            sample(
                out,
                "survival_bootstrap_interval",
                &format!("{config};replicates=299"),
                interval,
            );
            sample(out, "survival_bootstrap_band", &format!("{config};replicates=399"), band);
        }
    }
}

fn main() {
    set_counting(false);
    let mut args = std::env::args().skip(1);
    let family = args.next().unwrap_or_else(|| "all".into());
    let families: [(&str, Sweep); 8] = [
        ("gather", gather_sweep),
        ("reductions", reductions),
        ("covariance", covariance_sweep),
        ("contingency", contingency_sweep),
        ("partial_correlation", partial_correlation_sweep),
        ("linear_algebra", linear_algebra),
        ("reachability", reachability),
        ("survival", survival),
    ];
    assert!(
        args.next().is_none()
            && (family == "all" || families.iter().any(|(name, _)| family == *name)),
        "pass all, gather, reductions, covariance, contingency, partial_correlation, linear_algebra, reachability, or survival"
    );
    let mut out = BufWriter::new(stdout());
    writeln!(out, "operation,configuration,iterations_per_batch,elapsed_ns_0,elapsed_ns_1,elapsed_ns_2,elapsed_ns_3,elapsed_ns_4,elapsed_ns_5,elapsed_ns_6,allocation_calls,allocated_bytes,peak_extra_live_bytes").unwrap();
    for (name, sweep) in families {
        if family == "all" || family == name {
            sweep(&mut out);
        }
    }
    out.flush().unwrap();
}
