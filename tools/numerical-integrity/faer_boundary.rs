//! Binary128 residuals for the opt-in faer boundary checks.

use std::{fs::OpenOptions, io::Write as _};

use faer::MatRef;

pub(super) fn admit(operation: &str, rows: usize, columns: usize, terms: usize) -> bool {
    if std::env::var_os("ANTECEDENT_FAER_REPORT").is_none() {
        return false;
    }
    // A diagnostic test may exercise large production-shaped inputs. Report
    // limits explicitly instead of crediting a call whose residual was skipped.
    if rows.saturating_mul(columns).saturating_mul(terms) > 2_000_000 {
        emit(operation, rows, columns, "unchecked", "work limit");
        return false;
    }
    true
}

fn emit(operation: &str, rows: usize, columns: usize, status: &str, detail: &str) {
    if let Some(path) = std::env::var_os("ANTECEDENT_FAER_REPORT") {
        let line = format!("{operation}\t{rows}\t{columns}\t{status}\t{detail}\n");
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("open faer boundary report")
            .write_all(line.as_bytes())
            .expect("write faer boundary report");
    }
}

fn report(operation: &str, rows: usize, columns: usize, error: f128) {
    let tolerance = 64.0_f128 * f64::EPSILON as f128 * rows.max(columns).max(1) as f128;
    let status = if error.is_finite() && error <= tolerance { "passed" } else { "failed" };
    emit(
        operation,
        rows,
        columns,
        status,
        &format!("scaled error={:e}; limit={:e}", error as f64, tolerance as f64),
    );
}

fn normalized(error: f128, scale: f128) -> f128 {
    if !error.is_finite() || !scale.is_finite() {
        return f128::INFINITY;
    }
    if scale == 0.0 { if error == 0.0 { 0.0 } else { f128::INFINITY } } else { error.abs() / scale }
}

/// Full residuals are computed in binary128. Test the normal equations
/// componentwise so that naturally large least-squares residuals are allowed.
pub(super) fn least_squares(
    design: impl Fn(usize, usize) -> f64,
    rhs: impl Fn(usize) -> f64,
    solution: impl Fn(usize) -> f64,
    rows: usize,
    columns: usize,
) {
    let operation = "pivoted_qr_least_squares";
    if !admit(operation, rows, columns, 2) {
        return;
    }
    let residual: Vec<_> = (0..rows)
        .map(|row| {
            let mut predicted = 0.0_f128;
            let y = rhs(row) as f128;
            let mut magnitude = y.abs();
            for col in 0..columns {
                let term = design(row, col) as f128 * solution(col) as f128;
                predicted += term;
                magnitude += term.abs();
            }
            (y - predicted, magnitude)
        })
        .collect();
    let mut worst = 0.0_f128;
    for col in 0..columns {
        let mut error = 0.0_f128;
        let mut magnitude = 0.0_f128;
        for (row, &(residual, row_scale)) in residual.iter().enumerate() {
            let value = design(row, col) as f128;
            error += value * residual;
            magnitude += value.abs() * row_scale;
        }
        worst = worst.max(normalized(error, magnitude));
    }
    report(operation, rows, columns, worst);
}

fn orthogonality(matrix: MatRef<'_, f64>) -> f128 {
    let (rows, cols) = matrix.shape();
    let mut worst = 0.0_f128;
    for j in 0..cols {
        for i in 0..=j {
            let dot = (0..rows)
                .fold(0.0_f128, |sum, k| sum + matrix[(k, i)] as f128 * matrix[(k, j)] as f128);
            worst = worst.max(normalized(dot - if i == j { 1.0 } else { 0.0 }, 1.0));
        }
    }
    worst
}

pub(super) fn pivoted_qr(
    input: MatRef<'_, f64>,
    packed: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    permutation: &[usize],
) {
    let (rows, cols) = input.shape();
    let size = rows.min(cols);
    let mut worst = orthogonality(q);
    for column in 0..cols {
        let source_col = permutation[column];
        let scale = (0..rows)
            .fold(0.0_f128, |largest, row| largest.max((input[(row, source_col)] as f128).abs()));
        for row in 0..rows {
            let rebuilt = (0..size.min(column + 1))
                .fold(0.0_f128, |sum, k| sum + q[(row, k)] as f128 * packed[(k, column)] as f128);
            worst = worst.max(normalized(rebuilt - input[(row, source_col)] as f128, scale));
        }
    }
    report("pivoted_qr", rows, cols, worst);
}

pub(super) fn triangular_inverse(factor: MatRef<'_, f64>, inverse: MatRef<'_, f64>) {
    let n = inverse.nrows();
    let operation = "qr_triangular_inverse";
    if !admit(operation, n, n, n) {
        return;
    }
    let mut worst = 0.0_f128;
    for j in 0..n {
        for i in 0..n {
            let expected = if i == j { 1.0_f128 } else { 0.0 };
            let mut magnitude = expected;
            let mut sum = 0.0_f128;
            for k in i..n {
                let term = factor[(i, k)] as f128 * inverse[(k, j)] as f128;
                sum += term;
                magnitude += term.abs();
            }
            worst = worst.max(normalized(sum - expected, magnitude));
        }
    }
    report(operation, n, n, worst);
}

pub(super) fn thin_svd(
    input: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    v: MatRef<'_, f64>,
    singular: impl Fn(usize) -> f64,
) {
    let (rows, cols) = input.shape();
    let size = rows.min(cols);
    let operation = "thin_svd";
    if !admit(operation, rows, cols, size.saturating_mul(3)) {
        return;
    }
    let mut scale = 0.0_f128;
    for c in 0..cols {
        for r in 0..rows {
            scale = scale.max((input[(r, c)] as f128).abs());
        }
    }
    let mut worst = orthogonality(u).max(orthogonality(v));
    for c in 0..cols {
        for r in 0..rows {
            let rebuilt = (0..size).fold(0.0_f128, |sum, k| {
                sum + u[(r, k)] as f128 * singular(k) as f128 * v[(c, k)] as f128
            });
            worst = worst.max(normalized(rebuilt - input[(r, c)] as f128, scale));
        }
    }
    report(operation, rows, cols, worst);
}

pub(super) fn symmetric_eigen(
    input: MatRef<'_, f64>,
    vectors: MatRef<'_, f64>,
    values: impl Fn(usize) -> f64,
) {
    let n = input.nrows();
    let operation = "self_adjoint_evd";
    if !admit(operation, n, n, n.saturating_mul(2)) {
        return;
    }
    let mut scale = 0.0_f128;
    for col in 0..n {
        for row in col..n {
            scale = scale.max((input[(row, col)] as f128).abs());
        }
    }
    let mut worst = orthogonality(vectors);
    for col in 0..n {
        let value = values(col) as f128;
        for row in 0..n {
            let av = (0..n).fold(0.0_f128, |sum, k| {
                sum + input[(row.max(k), row.min(k))] as f128 * vectors[(k, col)] as f128
            });
            worst = worst.max(normalized(av - value * vectors[(row, col)] as f128, scale));
        }
    }
    report(operation, n, n, worst);
}
