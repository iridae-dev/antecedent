// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_kernels::{cholesky::*, gram::*, numeric::*, portable, update_scatter};
use std::{hint::black_box, io::Write, time::Instant};
// Darwin clock() reports process CPU microseconds. Use this only in the
// standalone single-threaded benchmark, never in the kernel library.
#[cfg(target_os = "macos")]
fn cpu_us() -> u64 {
    unsafe extern "C" {
        fn clock() -> std::ffi::c_ulong;
    }
    // SAFETY: clock has no arguments or preconditions.
    unsafe { clock() }
}
fn main() {
    let mut args = std::env::args().skip(1);
    let case = args.next().unwrap();
    let n: usize = args.next().unwrap().parse().unwrap();
    let mut file = std::fs::File::create(args.next().unwrap()).unwrap();
    let mut seed = 42u64;
    let mut data = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 11) as f64 / 9007199254740992.0 - 0.5
            })
            .collect::<Vec<_>>()
    };
    let mut a = data(n * n);
    for i in 0..n {
        a[i * n + i] = n as f64;
    }
    // rank-K keeps the same sample size with only K distinct levels.
    let levels = case.strip_prefix("rank-").map(|k| k.parse::<u32>().unwrap());
    if let Some(k) = levels {
        assert!(k > 0);
        for value in &mut a {
            *value = f64::from(((value.to_bits() >> 20) % u64::from(k)) as u32);
        }
    }
    let b = data(n);
    let d = data(n * 4096);
    let other: Vec<_> = a.iter().map(|x| ((x.to_bits() >> 20) % 16) as u32).collect();
    let codes: Vec<_> = a.iter().map(|x| (x.to_bits() % 16) as u32).collect();
    let l = if matches!(case.as_str(), "inv" | "back" | "fwd") {
        let mut l = vec![0.; n * n];
        cholesky_spd_into(&a, n, &mut l).unwrap();
        l
    } else {
        Vec::new()
    };
    let mut out = vec![0.; n * n];
    let mut y = vec![0.; n];
    let mut run = |out: &mut Vec<f64>| {
        match case.as_str() {
            "spd" => cholesky_spd_into(&a, n, out).unwrap(),
            "psd" => cholesky_psd_into(&a, n, 1e-12, out).unwrap(),
            "inv" => *out = chol_inverse(&l, n),
            "fwd" => forward_solve_into(&l, n, &b, out),
            "back" => back_solve_into(&l, n, &b, out),
            "gram" => *out = design_gram_cholesky(&d, 4096, n).unwrap(),
            "square" => *out = invert_square(&a, n).unwrap(),
            "solve" => *out = solve_square(&a, n, &b).unwrap(),
            _ if case == "rank" || levels.is_some() => midranks_into(&a, out).unwrap(),
            "scatter" => {
                y.fill(0.);
                update_scatter(&mut y, out, 5, &b);
            }
            "scalar-pairs" => antecedent_kernels::scalar::pairwise_l1_fill(&b, out).unwrap(),
            "weights" => normalize_log_weights_into(&a, out).unwrap(),
            "counts" | "diffuse" => antecedent_kernels::scalar::accumulate_contingency(
                &codes,
                if case == "counts" { &codes } else { &other },
                &mut out[..256],
                16,
            )
            .unwrap(),
            "pairs" => portable::pairwise_l1_fill(&b, out).unwrap(),
            _ => panic!(),
        }
        black_box(&out);
    };
    run(&mut out);
    for x in &out {
        file.write_all(&x.to_le_bytes()).unwrap();
    }
    #[cfg(target_os = "macos")]
    if args.next().as_deref() == Some("cpu") {
        let mut times = Vec::new();
        for _ in 0..7 {
            let start = cpu_us();
            let mut count = 0;
            loop {
                for _ in 0..4 {
                    run(&mut out);
                }
                count += 4;
                let elapsed = cpu_us() - start;
                if elapsed >= 15000 {
                    times.push(elapsed * 1000 / count);
                    break;
                }
            }
        }
        times.sort();
        println!("{}", times[3]);
        return;
    }
    let mut times = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        let mut count = 0;
        while t.elapsed().as_millis() < 15 {
            run(&mut out);
            count += 1;
        }
        times.push(t.elapsed().as_nanos() / count);
    }
    times.sort();
    println!("{}", times[3]);
}
