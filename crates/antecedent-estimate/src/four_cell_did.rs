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
        for (value, treated, post) in
            [(2.0, false, false), (4.0, false, false), (6.0, false, true), (8.0, true, false)]
        {
            cells.observe(value, treated, post).unwrap();
        }
        assert!(cells.finish().is_err());
        cells.observe(16.0, true, true).unwrap();
        let result = cells.finish().unwrap();
        assert_eq!(result.counts, [[2, 1], [1, 1]]);
        assert_eq!(result.means, [[3.0, 6.0], [8.0, 16.0]]);
        assert_eq!(result.effect.to_bits(), 5.0_f64.to_bits());
        assert!(cells.observe(f64::NAN, true, true).is_err());
    }
}

/// Rows at each treatment level in input order, with a common reference level.
pub struct CategoricalDidGroups {
    rows: Vec<Vec<usize>>,
    reference: usize,
}

/// The binary design for one level against the declared reference.
pub struct DidLevelPair {
    /// Encoded level contrasted with the reference.
    pub level: usize,
    /// Input row indices in their original order.
    pub rows: Vec<usize>,
    /// Treatment indicator for each selected row.
    pub treated: Vec<bool>,
}

impl CategoricalDidGroups {
    /// Partition a categorical design once. Labels are encoded in the caller's display order.
    pub fn new(groups: &[usize], levels: usize, reference: usize) -> Result<Self, &'static str> {
        if levels < 2 || levels > groups.len() || reference >= levels {
            return Err(
                "categorical DiD needs at least two populated levels and a declared reference",
            );
        }
        let mut rows = vec![Vec::new(); levels];
        for (row, &group) in groups.iter().enumerate() {
            rows.get_mut(group).ok_or("undeclared treatment level")?.push(row);
        }
        if rows.iter().any(Vec::is_empty) {
            return Err("categorical DiD includes an unpopulated level");
        }
        Ok(Self { rows, reference })
    }

    /// Produce the binary designs one at a time so shared reference rows occupy memory once.
    pub fn pairs(&self) -> impl Iterator<Item = DidLevelPair> + '_ {
        (0..self.rows.len()).filter_map(|level| self.pair(level))
    }

    /// Select one design by its encoded level, excluding the reference itself.
    #[must_use]
    pub fn pair(&self, level: usize) -> Option<DidLevelPair> {
        let group = self.rows.get(level)?;
        if level == self.reference {
            return None;
        }
        let reference = &self.rows[self.reference];
        let mut rows = Vec::with_capacity(group.len() + reference.len());
        let mut treated = Vec::with_capacity(rows.capacity());
        let mut control = reference.iter().copied().peekable();
        for &row in group {
            while let Some(index) = control.next_if(|&index| index < row) {
                rows.push(index);
                treated.push(false);
            }
            rows.push(row);
            treated.push(true);
        }
        rows.extend(control);
        treated.resize(rows.len(), false);
        Some(DidLevelPair { level, rows, treated })
    }
}

#[cfg(test)]
mod categorical_tests {
    use super::*;

    #[test]
    fn each_pair_contains_only_its_level_and_the_requested_reference_in_source_order() {
        let groups = CategoricalDidGroups::new(&[1, 2, 0, 2, 1], 3, 2).unwrap();
        let pairs: Vec<_> = groups.pairs().collect();
        assert_eq!(pairs.len(), 2);
        assert_eq!(
            (pairs[0].level, &pairs[0].rows, &pairs[0].treated),
            (0, &vec![1, 2, 3], &vec![false, true, false])
        );
        assert_eq!(
            (pairs[1].level, &pairs[1].rows, &pairs[1].treated),
            (1, &vec![0, 1, 3, 4], &vec![true, false, false, true])
        );
        assert!(CategoricalDidGroups::new(&[0, 2, 2], 3, 0).is_err());
        assert!(CategoricalDidGroups::new(&[0, 1, 2], 2, 0).is_err());
    }
}
