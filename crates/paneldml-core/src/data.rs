// crates/paneldml-core/src/data.rs
use faer::{Mat, MatRef};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DataError {
    #[error("panel requires at least {min_obs} observations, got {actual}")]
    TooFewObservations { min_obs: usize, actual: usize },
    #[error("length mismatch for '{field}': expected {expected}, got {actual}")]
    LengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("non-finite value (NaN or Inf) encountered in '{field}' at row {row}")]
    NonFiniteValue { field: &'static str, row: usize },
    #[error("row index {index} out of bounds for panel with {n_obs} observations")]
    RowIndexOutOfBounds { index: usize, n_obs: usize },
}

/// Zero-copy borrowed view over an observed panel dataset.
///
/// Supports arbitrary signed row/column strides in `x` and `z` via `faer::MatRef`,
/// enabling zero-copy ingestion from both row-major NumPy and column-major R matrices.
#[derive(Clone)]
pub struct PanelView<'a> {
    pub y: &'a [f64],
    pub d: &'a [f64],
    pub x: MatRef<'a, f64>,
    pub z: Option<MatRef<'a, f64>>,
    pub unit_id: &'a [u32],
    pub time_id: &'a [u32],
    pub fe_groups: Vec<&'a [u32]>,
    pub clusters: Vec<&'a [u32]>,
}

impl<'a> PanelView<'a> {
    #[inline]
    pub fn n_obs(&self) -> usize {
        self.y.len()
    }

    #[inline]
    pub fn n_features(&self) -> usize {
        self.x.ncols()
    }

    #[inline]
    pub fn n_instruments(&self) -> usize {
        self.z.map_or(0, |m| m.ncols())
    }

    /// Returns active cluster slices, defaulting to one-way clustering on `unit_id`
    /// whenever `self.clusters` is empty.
    pub fn effective_clusters(&self) -> Vec<&'a [u32]> {
        if self.clusters.is_empty() {
            vec![self.unit_id]
        } else {
            self.clusters.clone()
        }
    }

    /// Validates dimensional alignment across all vectors, matrices, FE factors, and cluster IDs.
    pub fn validate_shapes(&self) -> Result<(), DataError> {
        let n = self.y.len();
        if n < 4 {
            return Err(DataError::TooFewObservations {
                min_obs: 4,
                actual: n,
            });
        }
        if self.d.len() != n {
            return Err(DataError::LengthMismatch {
                field: "d",
                expected: n,
                actual: self.d.len(),
            });
        }
        if self.x.nrows() != n {
            return Err(DataError::LengthMismatch {
                field: "x",
                expected: n,
                actual: self.x.nrows(),
            });
        }
        if let Some(z) = self.z {
            if z.nrows() != n {
                return Err(DataError::LengthMismatch {
                    field: "z",
                    expected: n,
                    actual: z.nrows(),
                });
            }
        }
        if self.unit_id.len() != n {
            return Err(DataError::LengthMismatch {
                field: "unit_id",
                expected: n,
                actual: self.unit_id.len(),
            });
        }
        if self.time_id.len() != n {
            return Err(DataError::LengthMismatch {
                field: "time_id",
                expected: n,
                actual: self.time_id.len(),
            });
        }
        for fe in &self.fe_groups {
            if fe.len() != n {
                return Err(DataError::LengthMismatch {
                    field: "fe_groups",
                    expected: n,
                    actual: fe.len(),
                });
            }
        }
        for cl in &self.clusters {
            if cl.len() != n {
                return Err(DataError::LengthMismatch {
                    field: "clusters",
                    expected: n,
                    actual: cl.len(),
                });
            }
        }
        Ok(())
    }

    /// Validates both shapes and finiteness of all floating-point buffers (`y`, `d`, `x`, `z`).
    pub fn validate_strict(&self) -> Result<(), DataError> {
        self.validate_shapes()?;
        for (i, &v) in self.y.iter().enumerate() {
            if !v.is_finite() {
                return Err(DataError::NonFiniteValue { field: "y", row: i });
            }
        }
        for (i, &v) in self.d.iter().enumerate() {
            if !v.is_finite() {
                return Err(DataError::NonFiniteValue { field: "d", row: i });
            }
        }
        for j in 0..self.x.ncols() {
            for i in 0..self.x.nrows() {
                if !self.x[(i, j)].is_finite() {
                    return Err(DataError::NonFiniteValue { field: "x", row: i });
                }
            }
        }
        if let Some(z) = self.z {
            for j in 0..z.ncols() {
                for i in 0..z.nrows() {
                    if !z[(i, j)].is_finite() {
                        return Err(DataError::NonFiniteValue { field: "z", row: i });
                    }
                }
            }
        }
        Ok(())
    }

    /// Materializes an owned row-subset panel with an optional replacement outcome vector
    /// (used by `LPDML` to construct horizon-aligned subpanels).
    pub fn subset_rows(
        &self,
        rows: &[usize],
        override_y: Option<&[f64]>,
    ) -> Result<OwnedPanel, DataError> {
        let n = self.n_obs();
        let m = rows.len();
        if m < 4 {
            return Err(DataError::TooFewObservations {
                min_obs: 4,
                actual: m,
            });
        }
        if let Some(oy) = override_y {
            if oy.len() != m {
                return Err(DataError::LengthMismatch {
                    field: "override_y",
                    expected: m,
                    actual: oy.len(),
                });
            }
        }

        let mut y = Vec::with_capacity(m);
        let mut d = Vec::with_capacity(m);
        let mut unit_id = Vec::with_capacity(m);
        let mut time_id = Vec::with_capacity(m);
        let p = self.x.ncols();
        let mut x = Mat::<f64>::zeros(m, p);
        let mut z = self.z.map(|zm| Mat::<f64>::zeros(m, zm.ncols()));
        let mut fe_groups: Vec<Vec<u32>> = self
            .fe_groups
            .iter()
            .map(|_| Vec::with_capacity(m))
            .collect();
        let mut clusters: Vec<Vec<u32>> = self
            .clusters
            .iter()
            .map(|_| Vec::with_capacity(m))
            .collect();

        for (pos, &r) in rows.iter().enumerate() {
            if r >= n {
                return Err(DataError::RowIndexOutOfBounds { index: r, n_obs: n });
            }
            y.push(override_y.map_or(self.y[r], |oy| oy[pos]));
            d.push(self.d[r]);
            unit_id.push(self.unit_id[r]);
            time_id.push(self.time_id[r]);

            for j in 0..p {
                x[(pos, j)] = self.x[(r, j)];
            }
            if let (Some(zm_src), Some(ref mut zm_dst)) = (self.z, z.as_mut()) {
                for j in 0..zm_src.ncols() {
                    zm_dst[(pos, j)] = zm_src[(r, j)];
                }
            }
            for (k, fe) in self.fe_groups.iter().enumerate() {
                fe_groups[k].push(fe[r]);
            }
            for (k, cl) in self.clusters.iter().enumerate() {
                clusters[k].push(cl[r]);
            }
        }

        Ok(OwnedPanel {
            y,
            d,
            x,
            z,
            unit_id,
            time_id,
            fe_groups,
            clusters,
        })
    }
}

/// Owned panel container convertible back to a borrowed `PanelView<'_>`.
#[derive(Debug, Clone)]
pub struct OwnedPanel {
    pub y: Vec<f64>,
    pub d: Vec<f64>,
    pub x: Mat<f64>,
    pub z: Option<Mat<f64>>,
    pub unit_id: Vec<u32>,
    pub time_id: Vec<u32>,
    pub fe_groups: Vec<Vec<u32>>,
    pub clusters: Vec<Vec<u32>>,
}

impl OwnedPanel {
    pub fn as_view(&self) -> PanelView<'_> {
        PanelView {
            y: &self.y,
            d: &self.d,
            x: self.x.as_ref(),
            z: self.z.as_ref().map(|m| m.as_ref()),
            unit_id: &self.unit_id,
            time_id: &self.time_id,
            fe_groups: self.fe_groups.iter().map(|v| v.as_slice()).collect(),
            clusters: self.clusters.iter().map(|v| v.as_slice()).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_view_validates_shapes_finiteness_and_subsetting() {
        let y = [1.0, 2.0, 3.0, 4.0, 5.0];
        let d = [0.5, 1.5, 0.2, 1.1, 0.8];
        let u = [0u32, 0, 1, 1, 2];
        let t = [0u32, 1, 0, 1, 0];
        let mut x = Mat::<f64>::zeros(5, 2);
        for i in 0..5 {
            x[(i, 0)] = i as f64;
            x[(i, 1)] = (i as f64) * 2.0;
        }

        let view = PanelView {
            y: &y,
            d: &d,
            x: x.as_ref(),
            z: None,
            unit_id: &u,
            time_id: &t,
            fe_groups: vec![&u, &t],
            clusters: vec![],
        };
        view.validate_strict().unwrap();
        assert_eq!(view.effective_clusters().len(), 1);

        let sub = view
            .subset_rows(&[0, 1, 3, 4], Some(&[10.0, 20.0, 30.0, 40.0]))
            .unwrap();
        let sub_view = sub.as_view();
        sub_view.validate_strict().unwrap();
        assert_eq!(sub_view.n_obs(), 4);
        assert_eq!(sub_view.y, &[10.0, 20.0, 30.0, 40.0]);
        assert_eq!(sub_view.x[(2, 0)], 3.0);
    }
}
