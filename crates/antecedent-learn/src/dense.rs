//! Shared dense materialization for faer-backed learners.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::design::{DesignView, Layout};
use crate::error::LearnError;

/// Gather a dense column-major design for the view's logical rows.
pub(crate) fn materialize_dense_colmajor(
    x: DesignView<'_>,
) -> Result<(std::borrow::Cow<'_, [f64]>, usize, usize), LearnError> {
    let nrows = x.nrows();
    let ncols = x.ncols();
    let d = x.dense();
    if x.row_selection().is_none() && d.layout() == Layout::ColumnMajor {
        let need = nrows.saturating_mul(ncols);
        return Ok((std::borrow::Cow::Borrowed(&d.values()[..need]), nrows, ncols));
    }
    let mut out = vec![0.0; nrows.saturating_mul(ncols)];
    for c in 0..ncols {
        for r in 0..nrows {
            out[c * nrows + r] = x.get(r, c)?;
        }
    }
    Ok((std::borrow::Cow::Owned(out), nrows, ncols))
}

/// Gather physical-aligned values onto logical rows of `x`.
pub(crate) fn gather_physical(
    values: &[f64],
    x: DesignView<'_>,
    logical_rows: usize,
) -> Result<Vec<f64>, LearnError> {
    let mut out = vec![0.0; logical_rows];
    for r in 0..logical_rows {
        out[r] = values[x.physical_index(r)?];
    }
    Ok(out)
}

/// Binary-probability nuisances train on coded 0/1 labels, not class scores.
#[allow(clippy::float_cmp, reason = "Treatment coding is exact, not a numeric tolerance")]
pub(crate) fn require_binary_labels(y: &[f64]) -> Result<(), LearnError> {
    if y.iter().any(|&value| value != 0.0 && value != 1.0) {
        return Err(LearnError::Shape {
            message: "binary-probability targets must be coded 0 or 1",
        });
    }
    Ok(())
}

/// Linear predictor into `out` (logical rows).
pub(crate) fn predict_linear(
    coefficients: &[f64],
    x: DesignView<'_>,
    out: &mut [f64],
) -> Result<(), LearnError> {
    if out.len() != x.nrows() {
        return Err(LearnError::Shape { message: "predict out length != logical rows" });
    }
    if coefficients.len() != x.ncols() {
        return Err(LearnError::Shape { message: "coefficient length != ncols" });
    }
    // Materialize once (borrowed when already column-major) and accumulate column by
    // column: contiguous reads instead of a bounds-checked accessor per element. The
    // per-row summation order is ascending column.
    if let Some(selection) = x.row_selection()
        && x.dense().layout() == Layout::ColumnMajor
    {
        // A fold of a column-major buffer is read in place through its row ids.
        let stride = x.physical_nrows();
        let values = x.dense().values();
        out.fill(0.0);
        for (c, beta) in coefficients.iter().enumerate() {
            let col = &values[c * stride..(c + 1) * stride];
            for (slot, &row) in out.iter_mut().zip(selection.indices()) {
                *slot += col[usize::try_from(row).expect("row id")] * beta;
            }
        }
        return Ok(());
    }
    let (design, nrows, ncols) = materialize_dense_colmajor(x)?;
    out.fill(0.0);
    for (c, beta) in coefficients.iter().enumerate().take(ncols) {
        let col = &design[c * nrows..(c + 1) * nrows];
        for (slot, v) in out.iter_mut().zip(col) {
            *slot += v * beta;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design::RowSelection;

    #[test]
    fn predict_linear_reads_a_fold_in_place_with_the_packed_result() {
        let matrix = [1.0, 2.5, -3.0, 0.5, 4.0, 0.1, 0.2, 0.3, 0.4, 0.5];
        let ids = [4_u64, 1, 3];
        let beta = [0.7, -1.3];
        let fold = DesignView::from_column_major(&matrix, 5, 2)
            .unwrap()
            .with_rows(RowSelection::new(&ids))
            .unwrap();
        let mut got = [0.0; 3];
        predict_linear(&beta, fold, &mut got).unwrap();
        let (packed, rows, cols) = materialize_dense_colmajor(fold).unwrap();
        let mut want = [0.0; 3];
        for c in 0..cols {
            for r in 0..rows {
                want[r] += packed[c * rows + r] * beta[c];
            }
        }
        assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits));
    }
}
