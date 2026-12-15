// SPDX-License-Identifier: MIT OR Apache-2.0
//! Emit deterministic differential-test records, including refusal and scratch state.
use antecedent_kernels::{cholesky::*, gram::*, numeric::*, scalar, try_update_scatter};
use std::io::{self, Write};

fn emit(w: &mut impl Write, values: &[f64]) {
    for x in values {
        w.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn main() {
    let mut w = io::BufWriter::new(io::stdout().lock());
    let mut state = 93u64;
    let mut sample = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / 9007199254740992.0 - 0.5
    };
    for n in [1, 3, 4, 7, 8, 15, 31, 32, 33, 63, 64, 65, 66, 67, 97, 128, 129] {
        let mut a: Vec<_> = (0..n * n).map(|_| sample()).collect();
        let b: Vec<_> = (0..n).map(|_| sample()).collect();
        for i in 0..n {
            a[i * n + i] = n as f64;
        }
        let mut l = vec![0.; n * n];
        cholesky_spd_into(&a, n, &mut l).unwrap();
        emit(&mut w, &chol_inverse(&l, n));
        let mut y = vec![0.; n];
        let mut x = y.clone();
        chol_solve_into(&l, n, &b, &mut y, &mut x);
        emit(&mut w, &y);
        emit(&mut w, &x);
        for case in 0..6 {
            let mut m = a.clone();
            match case {
                1 => m.rotate_left(n),
                2 => m[n * n - 1] = 0.,
                3 => m[n * n - 1] = f64::NAN,
                4 => m[n * n - 1] = f64::MAX,
                5 => m.fill(0.),
                _ => {}
            }
            for output in [solve_square(&m, n, &b), invert_square(&m, n)] {
                w.write_all(&[u8::from(output.is_some())]).unwrap();
                if let Some(v) = output {
                    emit(&mut w, &v);
                }
            }
            match cholesky_spd_pivots_into(&m, n, &mut l) {
                Ok(r) => emit(&mut w, &[r]),
                Err(e) => {
                    write!(w, "{:?}", e.error).unwrap();
                    emit(&mut w, &[e.ratio]);
                }
            }
            emit(&mut w, &l);
            write!(w, "{:?}", cholesky_psd_into(&m, n, 1e-12, &mut l)).unwrap();
            emit(&mut w, &l);
        }
    }
    for n in [1, 31, 32, 33, 255, 256, 257, 384, 512] {
        let mut b: Vec<_> = (0..n).map(|_| sample()).collect();
        let mut mean: Vec<_> = (0..n).map(|_| sample()).collect();
        let mut m: Vec<_> = (0..n * n).map(|_| sample()).collect();
        for count in [1, 23, u64::MAX] {
            try_update_scatter(&mut mean, &mut m, count, &b).unwrap();
            emit(&mut w, &mean);
            emit(&mut w, &m);
        }
        for last in [-0., f64::INFINITY, f64::NAN] {
            b[n - 1] = last;
            scalar::pairwise_l1_fill(&b, &mut m).unwrap();
            emit(&mut w, &m);
        }
    }
    for n in [255, 256, 257, 513] {
        for p in [1, 3, 4, 5, 8, 13] {
            for scale in [1., 1e-200, 1e200] {
                let d: Vec<_> = (0..n * p).map(|_| sample() * scale).collect();
                emit(&mut w, &design_gram_cholesky(&d, n, p).unwrap());
            }
        }
    }
    for n in [1, 2, 3, 4, 5, 6, 7, 1003, 8191, 8192, 8193, 32769] {
        let mut v: Vec<_> = (0..n).map(|_| sample() * 1500.).collect();
        let mut out = vec![0.; n];
        for last in [-0., f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            v[n - 1] = last;
            write!(w, "{:?}", normalize_log_weights_into(&v, &mut out)).unwrap();
            emit(&mut w, &out);
        }
        for (i, x) in v.iter_mut().enumerate() {
            if i % 7 == 0 {
                *x = [-0., 0., f64::NAN, -f64::NAN][i % 4];
            }
        }
        out.resize(n, 0.);
        let mut order = Vec::new();
        midranks_with_order_into(&v, &mut out, &mut order, |k| {
            w.write_all(&k.to_le_bytes()).unwrap()
        })
        .unwrap();
        emit(&mut w, &out);
        for i in order {
            w.write_all(&i.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}
