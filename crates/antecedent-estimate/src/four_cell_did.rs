//! Point contrast of four treatment-by-period means.
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Cell summaries for a repeated cross-section, indexed by treatment and post period.
#[derive(Default)]
pub struct FourCellDid {
    sums: [[f64; 2]; 2],
    counts: [[usize; 2]; 2],
}

impl FourCellDid {
    /// Accumulate one observed outcome.
    pub fn observe(&mut self, value: f64, treated: bool, post: bool) -> Result<(), &'static str> {
        if !value.is_finite() {
            return Err("outcomes must be finite");
        }
        let (g, t) = (usize::from(treated), usize::from(post));
        self.sums[g][t] += value;
        self.counts[g][t] += 1;
        Ok(())
    }

    /// Cell means and the difference of time differences. Every cell must be populated.
    pub fn finish(&self) -> Result<FourCellContrast, &'static str> {
        if self.counts.iter().flatten().any(|n| *n == 0) {
            return Err(
                "2x2 difference in differences requires observations in all four treatment-by-time cells",
            );
        }
        let means: [[f64; 2]; 2] = std::array::from_fn(|g| {
            std::array::from_fn(|t| self.sums[g][t] / self.counts[g][t] as f64)
        });
        let effect = (means[1][1] - means[1][0]) - (means[0][1] - means[0][0]);
        if !effect.is_finite() {
            return Err("2x2 difference in differences exceeds finite arithmetic");
        }
        Ok(FourCellContrast { means, counts: self.counts, effect })
    }
}

/// Point estimate and the cell summaries needed by the cluster sandwich.
pub struct FourCellContrast {
    /// Mean of each treatment-by-period cell.
    pub means: [[f64; 2]; 2],
    /// Number of observations in each cell.
    pub counts: [[usize; 2]; 2],
    /// Treated change minus control change.
    pub effect: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_point_uses_all_four_means_and_requires_every_cell() {
        let mut cells = FourCellDid::default();
        for (value, treated, post) in [
            (2.0, false, false),
            (4.0, false, false),
            (6.0, false, true),
            (8.0, true, false),
        ] {
            cells.observe(value, treated, post).unwrap();
        }
        assert!(cells.finish().is_err());
        cells.observe(16.0, true, true).unwrap();
        let result = cells.finish().unwrap();
        assert_eq!(result.counts, [[2, 1], [1, 1]]);
        assert_eq!(result.means, [[3.0, 6.0], [8.0, 16.0]]);
        assert_eq!(result.effect, 5.0);
        assert!(cells.observe(f64::NAN, true, true).is_err());
    }
}
