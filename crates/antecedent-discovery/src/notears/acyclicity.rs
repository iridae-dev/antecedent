//! Smooth exact acyclicity constraint \(h(W)=\operatorname{tr}(e^{W\circ W})-d\).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

const TAYLOR_TERMS: u32 = 20;

/// Scratch buffers for \(h(W)\) / \(\nabla h\) (grow-only).
#[derive(Clone, Debug, Default)]
pub(crate) struct AcyclicityWorkspace {
    pub hadamard: Vec<f64>,
    pub expm: Vec<f64>,
    pub grad: Vec<f64>,
    /// Temps for scaling-and-squaring Taylor expm.
    pub a: Vec<f64>,
    pub t0: Vec<f64>,
    pub t1: Vec<f64>,
}

impl AcyclicityWorkspace {
    pub(crate) fn prepare(&mut self, d: usize) {
        let n2 = d.saturating_mul(d);
        grow(&mut self.hadamard, n2);
        grow(&mut self.expm, n2);
        grow(&mut self.grad, n2);
        grow(&mut self.a, n2);
        grow(&mut self.t0, n2);
        grow(&mut self.t1, n2);
    }
}

fn grow(v: &mut Vec<f64>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

/// \(h(W)=\operatorname{tr}(\exp(W\circ W))-d\).
///
/// Writes `expm(W∘W)` into `ws.expm` for reuse by [`grad_h`].
#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
pub(crate) fn h_of_w(
    w: &[f64],
    d: usize,
    ws: &mut AcyclicityWorkspace,
) -> Result<f64, &'static str> {
    ws.prepare(d);
    let n2 = d * d;
    for i in 0..n2 {
        let v = w[i] * w[i];
        if !v.is_finite() {
            return Err("non-finite W∘W entry in acyclicity constraint");
        }
        ws.hadamard[i] = v;
    }
    // Copy into `a` first so `matrix_exp` can borrow `ws` mutably.
    ws.a[..n2].copy_from_slice(&ws.hadamard[..n2]);
    matrix_exp_inplace(d, ws)?;
    let mut tr = 0.0;
    for i in 0..d {
        tr += ws.expm[i * d + i];
    }
    if !tr.is_finite() {
        return Err("non-finite trace(expm(W∘W))");
    }
    Ok(tr - d as f64)
}

/// \(\nabla h = \exp(W\circ W)^\top \circ 2W\).
///
/// Requires [`h_of_w`] (or equivalent) to have filled `ws.expm` for the same `W`.
pub(crate) fn grad_h(w: &[f64], d: usize, ws: &mut AcyclicityWorkspace) {
    // expm^T ∘ 2W
    for i in 0..d {
        for j in 0..d {
            let e_ji = ws.expm[j * d + i];
            ws.grad[i * d + j] = e_ji * 2.0 * w[i * d + j];
        }
    }
}

/// Scaling-and-squaring with truncated Taylor series into `ws.expm`.
/// Input matrix is already in `ws.a`.
fn matrix_exp_inplace(d: usize, ws: &mut AcyclicityWorkspace) -> Result<(), &'static str> {
    let n2 = d * d;

    // 1-norm for scaling.
    let mut norm1 = 0.0;
    for j in 0..d {
        let mut col = 0.0;
        for i in 0..d {
            col += ws.a[i * d + j].abs();
        }
        if col > norm1 {
            norm1 = col;
        }
    }
    if !norm1.is_finite() {
        return Err("non-finite matrix 1-norm in expm");
    }

    // Scale so ||A/2^s||_1 <= 1.
    let mut s = 0u32;
    let mut scaled_norm = norm1;
    while scaled_norm > 1.0 && s < 40 {
        scaled_norm *= 0.5;
        s += 1;
    }
    let scale = 2.0_f64.powi(-i32::try_from(s).unwrap_or(40));
    for i in 0..n2 {
        ws.a[i] *= scale;
    }

    // Taylor: exp(A) = Σ_{k=0}^{K} A^k / k!
    // t0 = current power A^k / k!, accumulate into expm.
    for i in 0..n2 {
        ws.expm[i] = 0.0;
        ws.t0[i] = 0.0;
    }
    for i in 0..d {
        ws.expm[i * d + i] = 1.0;
        ws.t0[i * d + i] = 1.0;
    }
    for k in 1..=TAYLOR_TERMS {
        // t1 = t0 * A
        matmul(&ws.t0[..n2], &ws.a[..n2], &mut ws.t1[..n2], d);
        let inv_k = 1.0 / f64::from(k);
        for i in 0..n2 {
            ws.t0[i] = ws.t1[i] * inv_k;
            ws.expm[i] += ws.t0[i];
        }
    }

    // Square s times.
    for _ in 0..s {
        matmul(&ws.expm[..n2], &ws.expm[..n2], &mut ws.t0[..n2], d);
        ws.expm[..n2].copy_from_slice(&ws.t0[..n2]);
    }

    for i in 0..n2 {
        if !ws.expm[i].is_finite() {
            return Err("non-finite expm entry");
        }
    }
    Ok(())
}

fn matmul(a: &[f64], b: &[f64], out: &mut [f64], d: usize) {
    if d == 0 {
        return;
    }
    let out = &mut out[..d * d];
    out.fill(0.0);
    // Reuse each row of B for two outputs. Each element still has the original
    // sum in ascending k order with separate multiplication and addition.
    for (a_rows, out_rows) in a[..d * d].chunks(2 * d).zip(out.chunks_mut(2 * d)) {
        let (top, bottom) = out_rows.split_at_mut(d);
        if bottom.is_empty() {
            for (&x, b_row) in a_rows.iter().zip(b.chunks_exact(d)) {
                for (o, &v) in top.iter_mut().zip(b_row) {
                    *o += x * v;
                }
            }
        } else {
            let (left, right) = a_rows.split_at(d);
            for ((&x, &y), b_row) in left.iter().zip(right).zip(b.chunks_exact(d)) {
                for ((t, b), &v) in top.iter_mut().zip(bottom.iter_mut()).zip(b_row) {
                    *t += x * v;
                    *b += y * v;
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "acyclicity_oracle_tests.rs"]
mod oracle_tests;
