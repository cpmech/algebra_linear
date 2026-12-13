//! Compressed sparse matrix storage, views, SpMV, transpose, and Gustavson SpMM.
//!
//! Reference algorithms:
//! - Gustavson (1978), "Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
//!   Transposition", ACM Trans. Math. Softw. 4(3):250–269.
//! - Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., Chapter 3.

use super::error::{Error, Result};
use super::parallel::{
    aligned_ranges, effective_threads_for_len, effective_threads_for_nnz, nnz_row_ranges, par_chunks_mut_ranges, par_chunks_mut2_map, par_map_ranges,
};
use crate::Complex64;

/// Borrowed view of a square compressed sparse column (CSC) matrix.
#[derive(Clone, Copy, Debug)]
pub struct CscView<'a> {
    /// Matrix dimension (`n x n`).
    pub n: usize,
    /// Column pointers (`len == n + 1`).
    pub col_ptr: &'a [usize],
    /// Zero-based row indices (`len == col_ptr[n]`).
    pub row_idx: &'a [usize],
    /// Nonzero numerical values (`len == col_ptr[n]`).
    pub values: &'a [f64],
}

impl<'a> CscView<'a> {
    /// Validates and constructs a square CSC matrix view.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadShape`] if pointer/index lengths or ranges are invalid,
    /// or [`Error::NotFinite`] if any entry is NaN or infinite.
    pub fn new(col_ptr: &'a [usize], row_idx: &'a [usize], values: &'a [f64]) -> Result<Self> {
        let n = col_ptr.len().checked_sub(1).ok_or(Error::BadShape("col_ptr must have length >= 1"))?;
        if n > u32::MAX as usize {
            return Err(Error::BadShape("matrix dimension exceeds u32::MAX"));
        }
        let nnz = col_ptr[n];
        if col_ptr[0] != 0 || row_idx.len() != nnz || values.len() != nnz {
            return Err(Error::BadShape("col_ptr, row_idx, and values lengths disagree"));
        }
        for col in 0..n {
            let start = col_ptr[col];
            let end = col_ptr[col + 1];
            if start > end || end > nnz {
                return Err(Error::BadShape("col_ptr is not monotonic"));
            }
            for &r in &row_idx[start..end] {
                if r >= n {
                    return Err(Error::BadShape("row index out of bounds"));
                }
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::NotFinite);
        }
        Ok(Self { n, col_ptr, row_idx, values })
    }

    /// Computes `y = A * x` directly from CSC storage without transposing.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for col in 0..self.n {
            let xj = x[col];
            if xj == 0.0 {
                continue;
            }
            let start = self.col_ptr[col];
            let end = self.col_ptr[col + 1];
            let rows = &self.row_idx[start..end];
            let vals = &self.values[start..end];
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                y[r] += v * xj;
            }
        }
    }
}

/// Borrowed view of a square compressed sparse row (CSR) matrix.
#[derive(Clone, Copy, Debug)]
pub struct CsrView<'a> {
    /// Matrix dimension (`n x n`).
    pub n: usize,
    /// Row pointers (`len == n + 1`).
    pub row_ptr: &'a [usize],
    /// Zero-based column indices (`len == row_ptr[n]`).
    pub col_idx: &'a [usize],
    /// Nonzero numerical values (`len == row_ptr[n]`).
    pub values: &'a [f64],
}

impl<'a> CsrView<'a> {
    /// Validates and constructs a square CSR matrix view.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadShape`] if pointer/index lengths or ranges are invalid,
    /// or [`Error::NotFinite`] if any entry is NaN or infinite.
    pub fn new(row_ptr: &'a [usize], col_idx: &'a [usize], values: &'a [f64]) -> Result<Self> {
        let n = row_ptr.len().checked_sub(1).ok_or(Error::BadShape("row_ptr must have length >= 1"))?;
        if n > u32::MAX as usize {
            return Err(Error::BadShape("matrix dimension exceeds u32::MAX"));
        }
        let nnz = row_ptr[n];
        if row_ptr[0] != 0 || col_idx.len() != nnz || values.len() != nnz {
            return Err(Error::BadShape("row_ptr, col_idx, and values lengths disagree"));
        }
        for row in 0..n {
            let start = row_ptr[row];
            let end = row_ptr[row + 1];
            if start > end || end > nnz {
                return Err(Error::BadShape("row_ptr is not monotonic"));
            }
            for &c in &col_idx[start..end] {
                if c >= n {
                    return Err(Error::BadShape("column index out of bounds"));
                }
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::NotFinite);
        }
        Ok(Self { n, row_ptr, col_idx, values })
    }

    /// Computes `y = A * x` directly from CSR storage.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        for (row, yi) in y.iter_mut().enumerate().take(self.n) {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let cols = &self.col_idx[start..end];
            let vals = &self.values[start..end];
            let mut sum = 0.0;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                sum += v * x[c];
            }
            *yi = sum;
        }
    }
}

/// Owned compressed sparse row (CSR) matrix with sorted, deduplicated column indices per row.
///
/// Uses `u32` column indices internally to reduce memory footprint and SpMV memory bandwidth
/// by 25% on 64-bit platforms while exposing 0-based `usize` APIs externally.
#[derive(Clone, Debug)]
pub(crate) struct CsrMatrix {
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) col_idx: Vec<u32>,
    pub(crate) values: Vec<f64>,
}

impl CsrMatrix {
    /// Creates an empty `nrows x ncols` CSR matrix.
    pub(crate) fn empty(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            row_ptr: vec![0; nrows + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Returns the number of stored nonzeros.
    #[inline]
    pub(crate) fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Builds an owned CSR matrix from a validated CSR view, sorting and merging any duplicate
    /// column indices within each row.
    pub(crate) fn from_csr_view(view: CsrView<'_>) -> Self {
        let n = view.n;
        let nnz = view.values.len();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        let mut scratch: Vec<(u32, f64)> = Vec::new();
        row_ptr.push(0);

        for row in 0..n {
            let start = view.row_ptr[row];
            let end = view.row_ptr[row + 1];
            let cols = &view.col_idx[start..end];
            let vals = &view.values[start..end];

            // Fast path: check if already strictly sorted.
            let mut strictly_sorted = true;
            for k in 1..cols.len() {
                if cols[k] <= cols[k - 1] {
                    strictly_sorted = false;
                    break;
                }
            }
            if strictly_sorted {
                for (&c, &v) in cols.iter().zip(vals.iter()) {
                    col_idx.push(c as u32);
                    values.push(v);
                }
            } else {
                scratch.clear();
                scratch.extend(cols.iter().zip(vals.iter()).map(|(&c, &v)| (c as u32, v)));
                scratch.sort_unstable_by_key(|&(c, _)| c);
                let mut k = 0;
                while k < scratch.len() {
                    let c = scratch[k].0;
                    let mut sum = scratch[k].1;
                    k += 1;
                    while k < scratch.len() && scratch[k].0 == c {
                        sum += scratch[k].1;
                        k += 1;
                    }
                    col_idx.push(c);
                    values.push(sum);
                }
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            nrows: n,
            ncols: n,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Builds an owned CSR matrix from a validated CSC view by transposing CSC -> CSR in `O(nnz)`.
    ///
    /// Because columns are visited in ascending order `0..n`, the resulting CSR rows are
    /// naturally sorted in ascending column order (duplicate entries within a column are merged).
    pub(crate) fn from_csc_view(view: CscView<'_>) -> Self {
        let n = view.n;
        let nnz = view.values.len();
        let mut row_counts = vec![0usize; n];
        for &r in view.row_idx {
            row_counts[r] += 1;
        }

        let mut row_ptr = vec![0usize; n + 1];
        for r in 0..n {
            row_ptr[r + 1] = row_ptr[r] + row_counts[r];
        }

        let mut cursor = row_ptr[..n].to_vec();
        let mut col_idx = vec![0u32; nnz];
        let mut values = vec![0.0f64; nnz];

        for col in 0..n {
            let c_u32 = col as u32;
            let start = view.col_ptr[col];
            let end = view.col_ptr[col + 1];
            for k in start..end {
                let r = view.row_idx[k];
                let dst = cursor[r];
                col_idx[dst] = c_u32;
                values[dst] = view.values[k];
                cursor[r] = dst + 1;
            }
        }

        // Check if any row had duplicate column indices (only possible if a CSC column had duplicates).
        let mut has_dups = false;
        'outer: for r in 0..n {
            let s = row_ptr[r];
            let e = row_ptr[r + 1];
            for k in (s + 1)..e {
                if col_idx[k] == col_idx[k - 1] {
                    has_dups = true;
                    break 'outer;
                }
            }
        }

        if has_dups {
            let mut new_row_ptr = Vec::with_capacity(n + 1);
            let mut new_col_idx = Vec::with_capacity(nnz);
            let mut new_values = Vec::with_capacity(nnz);
            new_row_ptr.push(0);
            for r in 0..n {
                let s = row_ptr[r];
                let e = row_ptr[r + 1];
                let mut k = s;
                while k < e {
                    let c = col_idx[k];
                    let mut sum = values[k];
                    k += 1;
                    while k < e && col_idx[k] == c {
                        sum += values[k];
                        k += 1;
                    }
                    new_col_idx.push(c);
                    new_values.push(sum);
                }
                new_row_ptr.push(new_col_idx.len());
            }
            return Self {
                nrows: n,
                ncols: n,
                row_ptr: new_row_ptr,
                col_idx: new_col_idx,
                values: new_values,
            };
        }

        Self {
            nrows: n,
            ncols: n,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Builds an owned CSR matrix directly from a symmetric CSC view without transposing.
    pub(crate) fn from_symmetric_csc_view(view: CscView<'_>) -> Self {
        Self::from_csr_view(CsrView {
            n: view.n,
            row_ptr: view.col_ptr,
            col_idx: view.row_idx,
            values: view.values,
        })
    }

    /// Computes `y = A * x` with 4-way unrolled inner loops to hide floating-point latency.
    #[inline]
    pub(crate) fn spmv(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        let col_idx = &self.col_idx;
        let values = &self.values;

        for (row, yi) in y.iter_mut().enumerate().take(self.nrows) {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let cols = &col_idx[start..end];
            let vals = &values[start..end];
            let len = cols.len();

            let mut s0 = 0.0;
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            let mut s3 = 0.0;
            let mut k = 0;
            while k + 4 <= len {
                s0 += vals[k] * x[cols[k] as usize];
                s1 += vals[k + 1] * x[cols[k + 1] as usize];
                s2 += vals[k + 2] * x[cols[k + 2] as usize];
                s3 += vals[k + 3] * x[cols[k + 3] as usize];
                k += 4;
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            while k < len {
                sum += vals[k] * x[cols[k] as usize];
                k += 1;
            }
            *yi = sum;
        }
    }

    /// Computes `y = A * x` in parallel across up to `threads` scoped threads.
    #[inline]
    pub(crate) fn spmv_par(&self, x: &[f64], y: &mut [f64], threads: usize) {
        let nt = effective_threads_for_nnz(self.nnz(), threads);
        if nt <= 1 {
            self.spmv(x, y);
            return;
        }
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        let ranges = nnz_row_ranges(&self.row_ptr, nt);
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let values = &self.values;
        par_chunks_mut_ranges(y, &ranges, |_idx, r0, r1, y_chunk| {
            for (local, row) in (r0..r1).enumerate() {
                let start = row_ptr[row];
                let end = row_ptr[row + 1];
                let cols = &col_idx[start..end];
                let vals = &values[start..end];
                let len = cols.len();

                let mut s0 = 0.0;
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                let mut s3 = 0.0;
                let mut k = 0;
                while k + 4 <= len {
                    s0 += vals[k] * x[cols[k] as usize];
                    s1 += vals[k + 1] * x[cols[k + 1] as usize];
                    s2 += vals[k + 2] * x[cols[k + 2] as usize];
                    s3 += vals[k + 3] * x[cols[k + 3] as usize];
                    k += 4;
                }
                let mut sum = (s0 + s1) + (s2 + s3);
                while k < len {
                    sum += vals[k] * x[cols[k] as usize];
                    k += 1;
                }
                y_chunk[local] = sum;
            }
        });
    }

    /// Computes `r = b - A * x` in a single pass over `A`.
    #[inline]
    pub(crate) fn residual(&self, b: &[f64], x: &[f64], r: &mut [f64]) {
        debug_assert_eq!(b.len(), self.nrows);
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(r.len(), self.nrows);
        let col_idx = &self.col_idx;
        let values = &self.values;

        for row in 0..self.nrows {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let cols = &col_idx[start..end];
            let vals = &values[start..end];
            let len = cols.len();

            let mut s0 = 0.0;
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            let mut s3 = 0.0;
            let mut k = 0;
            while k + 4 <= len {
                s0 += vals[k] * x[cols[k] as usize];
                s1 += vals[k + 1] * x[cols[k + 1] as usize];
                s2 += vals[k + 2] * x[cols[k + 2] as usize];
                s3 += vals[k + 3] * x[cols[k + 3] as usize];
                k += 4;
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            while k < len {
                sum += vals[k] * x[cols[k] as usize];
                k += 1;
            }
            r[row] = b[row] - sum;
        }
    }

    /// Computes `r = b - A * x` in parallel across up to `threads` scoped threads.
    #[inline]
    pub(crate) fn residual_par(&self, b: &[f64], x: &[f64], r: &mut [f64], threads: usize) {
        let nt = effective_threads_for_nnz(self.nnz(), threads);
        if nt <= 1 {
            self.residual(b, x, r);
            return;
        }
        debug_assert_eq!(b.len(), self.nrows);
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(r.len(), self.nrows);
        let ranges = nnz_row_ranges(&self.row_ptr, nt);
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let values = &self.values;
        par_chunks_mut_ranges(r, &ranges, |_idx, r0, r1, r_chunk| {
            for (local, row) in (r0..r1).enumerate() {
                let start = row_ptr[row];
                let end = row_ptr[row + 1];
                let cols = &col_idx[start..end];
                let vals = &values[start..end];
                let len = cols.len();

                let mut s0 = 0.0;
                let mut s1 = 0.0;
                let mut s2 = 0.0;
                let mut s3 = 0.0;
                let mut k = 0;
                while k + 4 <= len {
                    s0 += vals[k] * x[cols[k] as usize];
                    s1 += vals[k + 1] * x[cols[k + 1] as usize];
                    s2 += vals[k + 2] * x[cols[k + 2] as usize];
                    s3 += vals[k + 3] * x[cols[k + 3] as usize];
                    k += 4;
                }
                let mut sum = (s0 + s1) + (s2 + s3);
                while k < len {
                    sum += vals[k] * x[cols[k] as usize];
                    k += 1;
                }
                r_chunk[local] = b[row] - sum;
            }
        });
    }

    /// Computes `y = A^T * x` (for rectangular or square CSR matrices).
    #[cfg(test)]
    pub(crate) fn spmv_transpose(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.nrows);
        debug_assert_eq!(y.len(), self.ncols);
        y.fill(0.0);
        for row in 0..self.nrows {
            let xr = x[row];
            if xr == 0.0 {
                continue;
            }
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let cols = &self.col_idx[start..end];
            let vals = &self.values[start..end];
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                y[c as usize] += v * xr;
            }
        }
    }

    /// Extracts the main diagonal of a square CSR matrix (`0.0` if missing).
    pub(crate) fn extract_diagonal(&self) -> Vec<f64> {
        let mut diag = vec![0.0; self.nrows];
        for row in 0..self.nrows {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let target = row as u32;
            if let Ok(offset) = self.col_idx[start..end].binary_search(&target) {
                diag[row] = self.values[start + offset];
            }
        }
        diag
    }

    /// Finds the index into `col_idx`/`values` of each diagonal entry `a_{ii}` (`None` if absent).
    pub(crate) fn find_diagonal_positions(&self) -> Vec<Option<usize>> {
        let mut pos = vec![None; self.nrows];
        for row in 0..self.nrows {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let target = row as u32;
            if let Ok(offset) = self.col_idx[start..end].binary_search(&target) {
                pos[row] = Some(start + offset);
            }
        }
        pos
    }

    /// Returns the explicit transpose `A^T` as a sorted CSR matrix in `O(nnz)`.
    pub(crate) fn transpose(&self) -> Self {
        let nrows_t = self.ncols;
        let ncols_t = self.nrows;
        let nnz = self.nnz();
        let mut counts = vec![0usize; nrows_t];
        for &c in &self.col_idx {
            counts[c as usize] += 1;
        }
        let mut row_ptr = vec![0usize; nrows_t + 1];
        for r in 0..nrows_t {
            row_ptr[r + 1] = row_ptr[r] + counts[r];
        }
        let mut cursor = row_ptr[..nrows_t].to_vec();
        let mut col_idx = vec![0u32; nnz];
        let mut values = vec![0.0f64; nnz];

        for r in 0..self.nrows {
            let r_u32 = r as u32;
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for k in start..end {
                let c = self.col_idx[k] as usize;
                let dst = cursor[c];
                col_idx[dst] = r_u32;
                values[dst] = self.values[k];
                cursor[c] = dst + 1;
            }
        }

        Self {
            nrows: nrows_t,
            ncols: ncols_t,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Converts a small square CSR matrix to dense column-major storage (`n x n`).
    pub(crate) fn to_dense_col_major(&self) -> Vec<f64> {
        let n = self.nrows;
        let mut dense = vec![0.0; n * n];
        for r in 0..n {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for k in start..end {
                let c = self.col_idx[k] as usize;
                dense[r + c * n] = self.values[k];
            }
        }
        dense
    }

    /// Applies symmetric diagonal equilibration `A <- D A D` in place (preserving SPD structure)
    /// and returns `d` where `d[i] = 1 / sqrt(|a_{ii}|)` (or `1 / sqrt(row_max)` if `a_{ii} == 0`).
    pub(crate) fn equilibrate_symmetric(&mut self) -> Vec<f64> {
        let n = self.nrows;
        let mut scale = vec![1.0f64; n];
        let diag = self.extract_diagonal();
        for i in 0..n {
            let d = diag[i].abs();
            let base = if d > 0.0 && d.is_finite() {
                d
            } else {
                let start = self.row_ptr[i];
                let end = self.row_ptr[i + 1];
                let mut rmax = 0.0f64;
                for &v in &self.values[start..end] {
                    rmax = rmax.max(v.abs());
                }
                rmax
            };
            if base > 0.0 && base.is_finite() {
                scale[i] = (1.0 / base.sqrt()).clamp(1.0e-150, 1.0e150);
            }
        }
        for r in 0..n {
            let sr = scale[r];
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for k in start..end {
                let c = self.col_idx[k] as usize;
                self.values[k] = (self.values[k] * sr) * scale[c];
            }
        }
        scale
    }

    /// Applies multi-pass Ruiz infinity-norm equilibration `A <- D_r A D_c` in place and returns
    /// `(row_scale, col_scale)`.
    ///
    /// Accumulates `D_r` and `D_c` across passes (clamped to `[1e-150, 1e150]` so reciprocal
    /// unscaling never overflows or underflows) and applies the final scaling to `self.values`
    /// once with left-associated multiplication `(a_{ij} * d_r) * d_c` so explicit zero slots
    /// never suffer `0.0 * inf = NaN`.
    pub(crate) fn equilibrate_ruiz(&mut self, passes: usize) -> (Vec<f64>, Vec<f64>) {
        let n = self.nrows;
        let mut dr = vec![1.0f64; n];
        let mut dc = vec![1.0f64; n];
        if passes == 0 || n == 0 {
            return (dr, dc);
        }
        let mut row_max = vec![0.0f64; n];
        let mut col_max = vec![0.0f64; n];

        for _ in 0..passes {
            row_max.fill(0.0);
            col_max.fill(0.0);
            for r in 0..n {
                let sr = dr[r];
                let start = self.row_ptr[r];
                let end = self.row_ptr[r + 1];
                let mut rmax = 0.0f64;
                for k in start..end {
                    let c = self.col_idx[k] as usize;
                    let av = ((self.values[k] * sr) * dc[c]).abs();
                    if av > rmax {
                        rmax = av;
                    }
                    if av > col_max[c] {
                        col_max[c] = av;
                    }
                }
                row_max[r] = rmax;
            }
            for i in 0..n {
                if row_max[i] > 0.0 && row_max[i].is_finite() {
                    dr[i] = (dr[i] / row_max[i].sqrt()).clamp(1.0e-150, 1.0e150);
                }
                if col_max[i] > 0.0 && col_max[i].is_finite() {
                    dc[i] = (dc[i] / col_max[i].sqrt()).clamp(1.0e-150, 1.0e150);
                }
            }
        }

        for r in 0..n {
            let sr = dr[r];
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for k in start..end {
                let c = self.col_idx[k] as usize;
                self.values[k] = (self.values[k] * sr) * dc[c];
            }
        }
        (dr, dc)
    }

    /// Computes a single-pass `O(nnz)` structural and numerical profile of a square CSR matrix.
    pub(crate) fn profile(&self) -> MatrixProfile {
        let n = self.nrows;
        if n == 0 {
            return MatrixProfile {
                max_abs: 0.0,
                min_nonzero_row_inf: 0.0,
                max_row_inf: 0.0,
                min_nonzero_col_inf: 0.0,
                max_col_inf: 0.0,
                zero_or_tiny_diag_count: 0,
                min_diag_ratio: 1.0,
                has_nonpositive_diag: false,
                avg_row_nnz: 0.0,
                max_row_nnz: 0,
            };
        }

        let mut max_abs = 0.0f64;
        let mut min_nonzero_row_inf = f64::INFINITY;
        let mut max_row_inf = 0.0f64;
        let mut col_inf = vec![0.0f64; self.ncols];
        let mut zero_or_tiny_diag_count = 0usize;
        let mut min_diag_ratio = f64::INFINITY;
        let mut has_nonpositive_diag = false;
        let mut max_row_nnz = 0usize;

        for row in 0..n {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let row_nnz = end - start;
            if row_nnz > max_row_nnz {
                max_row_nnz = row_nnz;
            }
            let mut row_inf = 0.0f64;
            let mut diag_val = 0.0f64;
            let row_u32 = row as u32;
            for k in start..end {
                let c = self.col_idx[k];
                let v = self.values[k];
                let av = v.abs();
                if c == row_u32 {
                    diag_val = v;
                }
                if av > row_inf {
                    row_inf = av;
                }
                let cu = c as usize;
                if av > col_inf[cu] {
                    col_inf[cu] = av;
                }
            }
            if row_inf > max_abs {
                max_abs = row_inf;
            }
            if row_inf > 0.0 {
                if row_inf < min_nonzero_row_inf {
                    min_nonzero_row_inf = row_inf;
                }
                if row_inf > max_row_inf {
                    max_row_inf = row_inf;
                }
                let ratio = diag_val.abs() / row_inf;
                if ratio < min_diag_ratio {
                    min_diag_ratio = ratio;
                }
                if diag_val.abs() <= 1.0e-12 * row_inf {
                    zero_or_tiny_diag_count += 1;
                }
            } else {
                zero_or_tiny_diag_count += 1;
                min_diag_ratio = 0.0;
            }
            if diag_val <= 0.0 {
                has_nonpositive_diag = true;
            }
        }

        let mut min_nonzero_col_inf = f64::INFINITY;
        let mut max_col_inf = 0.0f64;
        for &ci in &col_inf {
            if ci > 0.0 {
                if ci < min_nonzero_col_inf {
                    min_nonzero_col_inf = ci;
                }
                if ci > max_col_inf {
                    max_col_inf = ci;
                }
            }
        }
        if !min_nonzero_row_inf.is_finite() {
            min_nonzero_row_inf = 0.0;
        }
        if !min_nonzero_col_inf.is_finite() {
            min_nonzero_col_inf = 0.0;
        }
        if !min_diag_ratio.is_finite() {
            min_diag_ratio = 1.0;
        }

        MatrixProfile {
            max_abs,
            min_nonzero_row_inf,
            max_row_inf,
            min_nonzero_col_inf,
            max_col_inf,
            zero_or_tiny_diag_count,
            min_diag_ratio,
            has_nonpositive_diag,
            avg_row_nnz: (self.nnz() as f64) / (n as f64),
            max_row_nnz,
        }
    }

    /// Detects nodal block size (`6`, `3`, `2`, or `1`) by sampling strided candidate blocks and
    /// verifying that active (non-Dirichlet) rows within each block share the same block-column
    /// sparsity pattern.
    #[inline]
    pub(crate) fn detect_block_size(&self) -> usize {
        self.detect_block_size_with_min(1)
    }

    /// Detects nodal block size subject to a structural alignment floor `min_block_size` (`1` for
    /// real systems; `2` for interleaved `2x2` complex systems so `(Re, Im)` pairs stay grouped
    /// even when most off-diagonal couplings are purely real).
    pub(crate) fn detect_block_size_with_min(&self, min_block_size: usize) -> usize {
        let candidates: &[usize] = if min_block_size == 2 { &[6, 4, 2] } else { &[6, 3, 2] };

        for &b in candidates {
            if self.nrows < 2 * b || self.nrows % b != 0 {
                continue;
            }
            let n_pts = self.nrows / b;
            let n_samples = n_pts.min(512);
            let mut active_blocks = 0usize;
            let mut matched_blocks = 0usize;

            let mut row_bcols: Vec<Vec<usize>> = (0..b).map(|_| Vec::new()).collect();
            let mut row_hashes = [0u64; 6];
            let mut row_offsets = [0usize; 6];
            let mut first_cols = [0u32; 6];
            let mut last_cols = [0u32; 6];
            let mut dense_band = [false; 6];

            for s in 0..n_samples {
                let pt = (s * n_pts) / n_samples;
                let base = pt * b;
                let mut active_count = 0usize;

                let mut off_diag_nnz_sum = 0usize;
                let mut off_diag_bcol_sum = 0usize;

                for d in 0..b {
                    let row = base + d;
                    let start = self.row_ptr[row];
                    let end = self.row_ptr[row + 1];
                    let row_nnz = end - start;
                    // Skip Dirichlet-eliminated rows (row_nnz <= b) so component-wise symmetry BCs
                    // do not cause false negatives.
                    if row_nnz <= b {
                        continue;
                    }
                    let c_first = self.col_idx[start];
                    let c_last = self.col_idx[end - 1];
                    row_offsets[active_count] = d;
                    first_cols[active_count] = c_first;
                    last_cols[active_count] = c_last;
                    dense_band[active_count] = (c_last - c_first) as usize + 1 == row_nnz;

                    let buf = &mut row_bcols[active_count];
                    buf.clear();
                    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
                    let mut last_bc = usize::MAX;
                    let mut off_nnz = 0usize;
                    let mut off_bcols = 0usize;
                    for &c in &self.col_idx[start..end] {
                        let bc = (c as usize) / b;
                        if bc != pt {
                            off_nnz += 1;
                        }
                        if bc != last_bc {
                            last_bc = bc;
                            buf.push(bc);
                            if bc != pt {
                                off_bcols += 1;
                            }
                            hash ^= bc as u64;
                            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                        }
                    }
                    off_diag_nnz_sum += off_nnz;
                    off_diag_bcol_sum += off_bcols;
                    row_hashes[active_count] = hash;
                    active_count += 1;
                }

                if active_count < 2 {
                    continue;
                }
                active_blocks += 1;

                // Reject sliding scalar dense-band stencils [i - w ..= i + w], whose row endpoints
                // shift by +1 per scalar row even when c / b maps to the same block interval.
                if dense_band[..active_count].iter().all(|&db| db) && first_cols[0] > 0 && (last_cols[active_count - 1] as usize) + 1 < self.ncols {
                    let is_sliding_band = (1..active_count).all(|r| {
                        let shift = (row_offsets[r] - row_offsets[0]) as u32;
                        first_cols[r] == first_cols[0] + shift && last_cols[r] == last_cols[0] + shift
                    });
                    if is_sliding_band {
                        continue;
                    }
                }

                // Require genuine cross-DOF coupling in off-diagonal nodal blocks (avg >= 1.5
                // entries per off-diagonal block column). Scalar grids whose stride happens to
                // equal `b` (e.g., nx = 6 on 3D 7-point Poisson) have exactly 1.0 entry per
                // off-diagonal block column and are rejected cleanly.
                if off_diag_bcol_sum == 0 || off_diag_nnz_sum * 10 < 15 * off_diag_bcol_sum {
                    continue;
                }

                let ref_len = row_bcols[0].len();
                let ref_hash = row_hashes[0];
                let mut all_match = true;
                for r in 1..active_count {
                    if row_bcols[r].len() == ref_len && row_hashes[r] == ref_hash {
                        continue;
                    }
                    // Fall back to Jaccard overlap >= 0.90 over sorted deduplicated block columns.
                    let inter = sorted_intersection_len(&row_bcols[0], &row_bcols[r]);
                    let union = ref_len + row_bcols[r].len() - inter;
                    if union == 0 || inter * 100 < 90 * union {
                        all_match = false;
                        break;
                    }
                }
                if all_match {
                    matched_blocks += 1;
                }
            }

            if active_blocks >= 4 && matched_blocks * 100 >= 85 * active_blocks {
                return b;
            }
        }

        if min_block_size > 1 && self.nrows >= min_block_size && self.nrows % min_block_size == 0 {
            min_block_size
        } else {
            1
        }
    }

    /// Applies block-preserving symmetric diagonal equilibration `A <- D A D` in place, scaling
    /// every DOF of nodal block `pt` by the same scalar `1 / sqrt(||A_{pt,pt}||_F)` so rigid-body
    /// translation modes of vector elasticity remain exact.
    pub(crate) fn equilibrate_symmetric_block(&mut self, block_size: usize) -> Vec<f64> {
        let n = self.nrows;
        if block_size <= 1 || n % block_size != 0 {
            return self.equilibrate_symmetric();
        }
        let n_pts = n / block_size;
        let mut scale = vec![1.0f64; n];

        for pt in 0..n_pts {
            let base = pt * block_size;
            let base_u32 = base as u32;
            let end_u32 = (base + block_size) as u32;
            let mut frob_sq = 0.0f64;
            let mut rmax = 0.0f64;
            for d in 0..block_size {
                let row = base + d;
                let start = self.row_ptr[row];
                let end = self.row_ptr[row + 1];
                for k in start..end {
                    let c = self.col_idx[k];
                    let v = self.values[k];
                    let av = v.abs();
                    if av > rmax {
                        rmax = av;
                    }
                    if c >= base_u32 && c < end_u32 {
                        frob_sq += v * v;
                    }
                }
            }
            let frob = frob_sq.sqrt();
            let base_norm = if frob > 0.0 && frob.is_finite() { frob } else { rmax };
            let s = if base_norm > 0.0 && base_norm.is_finite() {
                (1.0 / base_norm.sqrt()).clamp(1.0e-150, 1.0e150)
            } else {
                1.0
            };
            for d in 0..block_size {
                scale[base + d] = s;
            }
        }

        for r in 0..n {
            let sr = scale[r];
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for k in start..end {
                let c = self.col_idx[k] as usize;
                self.values[k] = (self.values[k] * sr) * scale[c];
            }
        }
        scale
    }

    /// Returns the permuted CSR matrix `B[i, j] = A[row_perm[i], col_perm[j]]` with sorted columns.
    pub(crate) fn permute(&self, row_perm: &[usize], col_perm: &[usize]) -> Self {
        let n = self.nrows;
        debug_assert_eq!(row_perm.len(), n);
        debug_assert_eq!(col_perm.len(), self.ncols);
        let mut col_inv = vec![0u32; self.ncols];
        for (new_c, &orig_c) in col_perm.iter().enumerate() {
            col_inv[orig_c] = new_c as u32;
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(self.nnz());
        let mut values = Vec::with_capacity(self.nnz());
        let mut row_buf: Vec<(u32, f64)> = Vec::new();
        row_ptr.push(0);

        for &orig_r in row_perm {
            let start = self.row_ptr[orig_r];
            let end = self.row_ptr[orig_r + 1];
            row_buf.clear();
            row_buf.reserve(end - start);
            for k in start..end {
                row_buf.push((col_inv[self.col_idx[k] as usize], self.values[k]));
            }
            row_buf.sort_unstable_by_key(|&(c, _)| c);
            for &(c, v) in &row_buf {
                col_idx.push(c);
                values.push(v);
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            nrows: n,
            ncols: self.ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Builds the `2n x 2n` real-equivalent CSR matrix in interleaved `2x2` ordering
    /// (Day & Heroux 2001 `K2` formulation) from a general complex CSC matrix.
    ///
    /// Entry `a_{ij} = u + i v` maps to the contiguous `2x2` block `[u, -v; v, u]` at rows
    /// `(2*i, 2*i + 1)` and columns `(2*j, 2*j + 1)`.
    pub(crate) fn from_complex_csc(col_ptr: &[usize], row_idx: &[usize], values: &[Complex64]) -> Result<Self> {
        let n = validate_complex_csc(col_ptr, row_idx, values)?;
        let n2 = 2 * n;
        if n == 0 {
            return Ok(Self::empty(0, 0));
        }

        // Transpose complex CSC -> complex CSR rows in O(nnz), merging any duplicate entries.
        let nnz = values.len();
        let mut row_counts = vec![0usize; n];
        for &r in row_idx {
            row_counts[r] += 1;
        }
        let mut c_row_ptr = vec![0usize; n + 1];
        for r in 0..n {
            c_row_ptr[r + 1] = c_row_ptr[r] + row_counts[r];
        }
        let mut cursor = c_row_ptr[..n].to_vec();
        let mut c_col_idx = vec![0u32; nnz];
        let mut c_vals = vec![Complex64::new(0.0, 0.0); nnz];
        for col in 0..n {
            let c_u32 = col as u32;
            for k in col_ptr[col]..col_ptr[col + 1] {
                let r = row_idx[k];
                let dst = cursor[r];
                c_col_idx[dst] = c_u32;
                c_vals[dst] = values[k];
                cursor[r] = dst + 1;
            }
        }

        // Assemble interleaved 2n x 2n real CSR (each row is already strictly sorted).
        let mut r_row_ptr = Vec::with_capacity(n2 + 1);
        let mut r_col_idx = Vec::with_capacity(nnz * 2);
        let mut r_values = Vec::with_capacity(nnz * 2);
        let mut merged_row: Vec<(usize, f64, f64)> = Vec::new();
        r_row_ptr.push(0);

        for i in 0..n {
            let s = c_row_ptr[i];
            let e = c_row_ptr[i + 1];
            merged_row.clear();
            let mut k = s;
            while k < e {
                let j = c_col_idx[k] as usize;
                let mut re = c_vals[k].re;
                let mut im = c_vals[k].im;
                k += 1;
                while k < e && c_col_idx[k] as usize == j {
                    re += c_vals[k].re;
                    im += c_vals[k].im;
                    k += 1;
                }
                if re != 0.0 || im != 0.0 {
                    merged_row.push((j, re, im));
                }
            }

            // Real row 2*i: u * x_re - v * x_im.
            for &(j, u, v) in &merged_row {
                if u != 0.0 {
                    r_col_idx.push((2 * j) as u32);
                    r_values.push(u);
                }
                if v != 0.0 {
                    r_col_idx.push((2 * j + 1) as u32);
                    r_values.push(-v);
                }
            }
            r_row_ptr.push(r_col_idx.len());

            // Imaginary row 2*i + 1: v * x_re + u * x_im.
            for &(j, u, v) in &merged_row {
                if v != 0.0 {
                    r_col_idx.push((2 * j) as u32);
                    r_values.push(v);
                }
                if u != 0.0 {
                    r_col_idx.push((2 * j + 1) as u32);
                    r_values.push(u);
                }
            }
            r_row_ptr.push(r_col_idx.len());
        }

        Ok(Self {
            nrows: n2,
            ncols: n2,
            row_ptr: r_row_ptr,
            col_idx: r_col_idx,
            values: r_values,
        })
    }

    /// Builds the `2n x 2n` real-equivalent CSR matrix in interleaved `2x2` ordering directly from
    /// a full **Hermitian** complex CSC matrix (`A = A^H`) without a transpose scatter pass.
    ///
    /// Because `a_{ij} = conj(a_{ji})`, column `i` yields row `i` upon conjugation. When `A` is
    /// Hermitian Positive Definite (`z^H A z > 0`), the resulting `2n x 2n` matrix is strictly
    /// real symmetric positive definite (Day & Heroux 2001).
    pub(crate) fn from_hermitian_csc(col_ptr: &[usize], row_idx: &[usize], values: &[Complex64]) -> Result<Self> {
        let n = validate_complex_csc(col_ptr, row_idx, values)?;
        let n2 = 2 * n;
        if n == 0 {
            return Ok(Self::empty(0, 0));
        }

        let nnz = values.len();
        let mut r_row_ptr = Vec::with_capacity(n2 + 1);
        let mut r_col_idx = Vec::with_capacity(nnz * 2);
        let mut r_values = Vec::with_capacity(nnz * 2);
        let mut scratch: Vec<(usize, f64, f64)> = Vec::new();
        let mut merged_row: Vec<(usize, f64, f64)> = Vec::new();
        r_row_ptr.push(0);

        for i in 0..n {
            let s = col_ptr[i];
            let e = col_ptr[i + 1];
            let rows = &row_idx[s..e];
            let vals = &values[s..e];

            let mut strictly_sorted = true;
            for k in 1..rows.len() {
                if rows[k] <= rows[k - 1] {
                    strictly_sorted = false;
                    break;
                }
            }

            merged_row.clear();
            if strictly_sorted {
                for (&j, &z) in rows.iter().zip(vals.iter()) {
                    // Row i entry a_{ij} = conj(a_{ji}) = z.re - i * z.im.
                    // Hermitian diagonals are strictly real; discard any tiny imaginary noise on j == i.
                    let u = z.re;
                    let v = if j == i { 0.0 } else { -z.im };
                    if u != 0.0 || v != 0.0 {
                        merged_row.push((j, u, v));
                    }
                }
            } else {
                scratch.clear();
                scratch.extend(rows.iter().zip(vals.iter()).map(|(&j, &z)| (j, z.re, -z.im)));
                scratch.sort_unstable_by_key(|&(j, _, _)| j);
                let mut k = 0;
                while k < scratch.len() {
                    let j = scratch[k].0;
                    let mut u = scratch[k].1;
                    let mut v = scratch[k].2;
                    k += 1;
                    while k < scratch.len() && scratch[k].0 == j {
                        u += scratch[k].1;
                        v += scratch[k].2;
                        k += 1;
                    }
                    if j == i {
                        v = 0.0;
                    }
                    if u != 0.0 || v != 0.0 {
                        merged_row.push((j, u, v));
                    }
                }
            }

            // Real row 2*i: u * x_re - v * x_im.
            for &(j, u, v) in &merged_row {
                if u != 0.0 {
                    r_col_idx.push((2 * j) as u32);
                    r_values.push(u);
                }
                if v != 0.0 {
                    r_col_idx.push((2 * j + 1) as u32);
                    r_values.push(-v);
                }
            }
            r_row_ptr.push(r_col_idx.len());

            // Imaginary row 2*i + 1: v * x_re + u * x_im.
            for &(j, u, v) in &merged_row {
                if v != 0.0 {
                    r_col_idx.push((2 * j) as u32);
                    r_values.push(v);
                }
                if u != 0.0 {
                    r_col_idx.push((2 * j + 1) as u32);
                    r_values.push(u);
                }
            }
            r_row_ptr.push(r_col_idx.len());
        }

        Ok(Self {
            nrows: n2,
            ncols: n2,
            row_ptr: r_row_ptr,
            col_idx: r_col_idx,
            values: r_values,
        })
    }
    /// Computes the overflow-safe Euclidean 2-norm `|| |A| |x| ||_2` in the original unscaled
    /// coordinates directly from the working matrix `B = D_r P_r A P_c D_c` and working vector
    /// `x_work = D_c^{-1} P_c^T x`.
    ///
    /// Because `|B_{ij}| |x_work[j]| = d_r[i] |A_{r_i, c_j}| |x_{c_j}|` (`d_c[j] > 0` cancels
    /// identically), multiplying row `i`'s `(|B| |x_work|)_i` by `inv_row_scale[i] = 1 / d_r[i]`
    /// recovers the exact unscaled row-wise SpMV cancellation magnitude `(|A| |x|)_{r_i}` without
    /// mixing unrelated row and column scales on multi-scale systems.
    pub(crate) fn unscaled_abs_spmv_norm2(&self, x_work: &[f64], inv_row_scale: Option<&[f64]>, threads: usize) -> f64 {
        debug_assert_eq!(x_work.len(), self.ncols);
        let nt = effective_threads_for_nnz(self.nnz(), threads);
        let chunk_fn = |r0: usize, r1: usize| -> (f64, f64) {
            let mut scale = 0.0f64;
            let mut ssq = 0.0f64;
            for row in r0..r1 {
                let start = self.row_ptr[row];
                let end = self.row_ptr[row + 1];
                let mut row_abs = 0.0f64;
                for k in start..end {
                    let c = self.col_idx[k] as usize;
                    row_abs += self.values[k].abs() * x_work[c].abs();
                }
                let inv_rs = inv_row_scale.map_or(1.0, |s| s[row]);
                let unscaled = row_abs * inv_rs;
                if !unscaled.is_finite() {
                    return (unscaled.abs(), 1.0);
                }
                if unscaled > 0.0 {
                    if unscaled > scale {
                        let ratio = scale / unscaled;
                        ssq = 1.0 + ssq * ratio * ratio;
                        scale = unscaled;
                    } else {
                        let ratio = unscaled / scale;
                        ssq += ratio * ratio;
                    }
                }
            }
            (scale, ssq)
        };

        if nt <= 1 {
            let (s, q) = chunk_fn(0, self.nrows);
            return if !s.is_finite() { s } else { s * q.sqrt() };
        }
        let ranges = nnz_row_ranges(&self.row_ptr, nt);
        let partials = par_map_ranges(&ranges, chunk_fn);
        combine_scaled_norms(&partials)
    }
}

/// Structural and numerical scaling profile of a square sparse matrix.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MatrixProfile {
    pub(crate) max_abs: f64,
    pub(crate) min_nonzero_row_inf: f64,
    pub(crate) max_row_inf: f64,
    pub(crate) min_nonzero_col_inf: f64,
    pub(crate) max_col_inf: f64,
    pub(crate) zero_or_tiny_diag_count: usize,
    pub(crate) min_diag_ratio: f64,
    pub(crate) has_nonpositive_diag: bool,
    pub(crate) avg_row_nnz: f64,
    pub(crate) max_row_nnz: usize,
}

impl MatrixProfile {
    /// Returns `true` when extreme scaling disparities or magnitudes warrant automatic equilibration.
    #[inline]
    pub(crate) fn needs_equilibration(&self) -> bool {
        if self.max_abs == 0.0 {
            return false;
        }
        let row_ratio = if self.min_nonzero_row_inf > 0.0 {
            self.max_row_inf / self.min_nonzero_row_inf
        } else {
            1.0
        };
        let col_ratio = if self.min_nonzero_col_inf > 0.0 {
            self.max_col_inf / self.min_nonzero_col_inf
        } else {
            1.0
        };
        row_ratio > 1.0e2 || col_ratio > 1.0e2 || self.max_abs > 1.0e6 || (self.min_nonzero_row_inf > 0.0 && self.min_nonzero_row_inf < 1.0e-6)
    }

    /// Returns `true` when an SPD matrix has severe row-scale disparity (e.g., penalty BCs)
    /// warranting block-preserving symmetric equilibration without disturbing well-scaled FEM
    /// stiffness matrices whose entries merely use large physical units (e.g., Pa).
    #[inline]
    pub(crate) fn needs_spd_equilibration(&self) -> bool {
        if self.max_abs == 0.0 {
            return false;
        }
        let row_ratio = if self.min_nonzero_row_inf > 0.0 {
            self.max_row_inf / self.min_nonzero_row_inf
        } else {
            1.0
        };
        row_ratio > 1.0e6 || self.max_abs > 1.0e100 || (self.min_nonzero_row_inf > 0.0 && self.min_nonzero_row_inf < 1.0e-100)
    }
}

fn validate_complex_csc(col_ptr: &[usize], row_idx: &[usize], values: &[Complex64]) -> Result<usize> {
    let n = col_ptr.len().checked_sub(1).ok_or(Error::BadShape("col_ptr must have length >= 1"))?;
    let n2 = n.checked_mul(2).ok_or(Error::BadShape("complex matrix dimension overflows usize"))?;
    if n2 > u32::MAX as usize {
        return Err(Error::BadShape("interleaved complex matrix dimension exceeds u32::MAX"));
    }
    let nnz = col_ptr[n];
    if col_ptr[0] != 0 || row_idx.len() != nnz || values.len() != nnz {
        return Err(Error::BadShape("col_ptr, row_idx, and values lengths disagree"));
    }
    for col in 0..n {
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        if start > end || end > nnz {
            return Err(Error::BadShape("col_ptr is not monotonic"));
        }
        for &r in &row_idx[start..end] {
            if r >= n {
                return Err(Error::BadShape("row index out of bounds"));
            }
        }
    }
    if values.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err(Error::NotFinite);
    }
    Ok(n)
}

#[inline]
fn sorted_intersection_len(a: &[usize], b: &[usize]) -> usize {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut count = 0usize;
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
            core::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

pub(crate) fn spmm_csr_par(a: &CsrMatrix, b: &CsrMatrix, threads: usize) -> CsrMatrix {
    debug_assert_eq!(a.ncols, b.nrows);
    let m = a.nrows;
    let n = b.ncols;
    if m == 0 || n == 0 || a.nnz() == 0 || b.nnz() == 0 {
        return CsrMatrix::empty(m, n);
    }

    let nt = effective_threads_for_nnz(a.nnz().max(b.nnz()), threads).min(m);
    if nt <= 1 {
        return spmm_csr(a, b);
    }

    let ranges = nnz_row_ranges(&a.row_ptr, nt);
    let parts: Vec<(Vec<usize>, Vec<u32>, Vec<f64>)> = par_map_ranges(&ranges, |r0, r1| {
        let rows_in_chunk = r1 - r0;
        let est = ((a.row_ptr[r1] - a.row_ptr[r0]) * 2).max(rows_in_chunk);
        let mut row_lens = Vec::with_capacity(rows_in_chunk);
        let mut col_idx = Vec::with_capacity(est);
        let mut values = Vec::with_capacity(est);

        let mut marker = vec![usize::MAX; n];
        let mut acc = vec![0.0f64; n];
        let mut active_cols: Vec<u32> = Vec::with_capacity(128);

        for i in r0..r1 {
            active_cols.clear();
            let a_start = a.row_ptr[i];
            let a_end = a.row_ptr[i + 1];
            for ka in a_start..a_end {
                let k = a.col_idx[ka] as usize;
                let a_ik = a.values[ka];
                if a_ik == 0.0 {
                    continue;
                }
                let b_start = b.row_ptr[k];
                let b_end = b.row_ptr[k + 1];
                let b_cols = &b.col_idx[b_start..b_end];
                let b_vals = &b.values[b_start..b_end];
                for (&j_u32, &b_kj) in b_cols.iter().zip(b_vals.iter()) {
                    let j = j_u32 as usize;
                    if marker[j] != i {
                        marker[j] = i;
                        active_cols.push(j_u32);
                        acc[j] = a_ik * b_kj;
                    } else {
                        acc[j] += a_ik * b_kj;
                    }
                }
            }
            active_cols.sort_unstable();
            let before = col_idx.len();
            for &j_u32 in &active_cols {
                let v = acc[j_u32 as usize];
                if v != 0.0 {
                    col_idx.push(j_u32);
                    values.push(v);
                }
            }
            row_lens.push(col_idx.len() - before);
        }

        (row_lens, col_idx, values)
    });

    let total_nnz: usize = parts.iter().map(|p| p.1.len()).sum();
    let mut row_ptr = Vec::with_capacity(m + 1);
    let mut col_idx = Vec::with_capacity(total_nnz);
    let mut values = Vec::with_capacity(total_nnz);
    row_ptr.push(0);
    for (row_lens, c, v) in parts {
        let mut offset = col_idx.len();
        for len in row_lens {
            offset += len;
            row_ptr.push(offset);
        }
        col_idx.extend_from_slice(&c);
        values.extend_from_slice(&v);
    }

    CsrMatrix {
        nrows: m,
        ncols: n,
        row_ptr,
        col_idx,
        values,
    }
}

/// Single-pass Gustavson sparse matrix-matrix multiplication `C = A * B` in CSR format.
///
/// Reference: Gustavson (1978), ACM TOMS 4(3):250–269.
///
/// Accumulates each output row directly into a reusable dense workspace with integer marker
/// stamps (no hash maps and no redundant symbolic counting pass), producing sorted CSR rows
/// and dropping exact zeros.
pub(crate) fn spmm_csr(a: &CsrMatrix, b: &CsrMatrix) -> CsrMatrix {
    debug_assert_eq!(a.ncols, b.nrows);
    let m = a.nrows;
    let n = b.ncols;
    if m == 0 || n == 0 || a.nnz() == 0 || b.nnz() == 0 {
        return CsrMatrix::empty(m, n);
    }

    let est_nnz = a.nnz().saturating_add(b.nnz()).max(m);
    let mut row_ptr = Vec::with_capacity(m + 1);
    let mut col_idx = Vec::with_capacity(est_nnz);
    let mut values = Vec::with_capacity(est_nnz);
    row_ptr.push(0);

    let mut marker = vec![usize::MAX; n];
    let mut acc = vec![0.0f64; n];
    let mut active_cols: Vec<u32> = Vec::with_capacity(128);

    for i in 0..m {
        active_cols.clear();
        let a_start = a.row_ptr[i];
        let a_end = a.row_ptr[i + 1];
        for ka in a_start..a_end {
            let k = a.col_idx[ka] as usize;
            let a_ik = a.values[ka];
            if a_ik == 0.0 {
                continue;
            }
            let b_start = b.row_ptr[k];
            let b_end = b.row_ptr[k + 1];
            let b_cols = &b.col_idx[b_start..b_end];
            let b_vals = &b.values[b_start..b_end];
            for (&j_u32, &b_kj) in b_cols.iter().zip(b_vals.iter()) {
                let j = j_u32 as usize;
                if marker[j] != i {
                    marker[j] = i;
                    active_cols.push(j_u32);
                    acc[j] = a_ik * b_kj;
                } else {
                    acc[j] += a_ik * b_kj;
                }
            }
        }
        active_cols.sort_unstable();
        for &j_u32 in &active_cols {
            let v = acc[j_u32 as usize];
            if v != 0.0 {
                col_idx.push(j_u32);
                values.push(v);
            }
        }
        row_ptr.push(col_idx.len());
    }

    CsrMatrix {
        nrows: m,
        ncols: n,
        row_ptr,
        col_idx,
        values,
    }
}

/// Computes the Euclidean dot product `x^T y` with 4-way unrolling.
#[inline]
pub(crate) fn dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut i = 0;
    while i + 4 <= n {
        s0 += x[i] * y[i];
        s1 += x[i + 1] * y[i + 1];
        s2 += x[i + 2] * y[i + 2];
        s3 += x[i + 3] * y[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += x[i] * y[i];
        i += 1;
    }
    sum
}

/// Computes the Euclidean dot product `x^T y` in parallel with deterministic fixed-order reduction.
#[inline]
pub(crate) fn dot_par(x: &[f64], y: &[f64], threads: usize) -> f64 {
    let nt = effective_threads_for_len(x.len(), threads);
    if nt <= 1 {
        return dot(x, y);
    }
    let ranges = aligned_ranges(x.len(), nt, 64);
    let partials = par_map_ranges(&ranges, |r0, r1| dot(&x[r0..r1], &y[r0..r1]));
    partials.into_iter().sum()
}

/// Computes the Euclidean 2-norm `||x||_2` using Blue's overflow-safe scaling via `blas::dnrm2`.
#[inline]
pub(crate) fn norm2(x: &[f64]) -> f64 {
    crate::blas::dnrm2(x)
}

/// Computes `(scale_max, ssq)` for a slice with overflow/underflow protection.
#[inline]
fn norm2_scaled_chunk(x: &[f64]) -> (f64, f64) {
    let mut scale = 0.0f64;
    let mut ssq = 0.0f64;
    for &xi in x {
        if !xi.is_finite() {
            return (xi.abs(), 1.0);
        }
        let ax = xi.abs();
        if ax > 0.0 {
            if ax > scale {
                let ratio = scale / ax;
                ssq = 1.0 + ssq * ratio * ratio;
                scale = ax;
            } else {
                let ratio = ax / scale;
                ssq += ratio * ratio;
            }
        }
    }
    (scale, ssq)
}

/// Computes `(scale_max, ssq)` for element-wise scaled `x[i] * s[i]` without overflow/underflow.
#[inline]
fn scaled_norm2_chunk(x: &[f64], s: &[f64]) -> (f64, f64) {
    let mut scale = 0.0f64;
    let mut ssq = 0.0f64;
    for (&xi, &si) in x.iter().zip(s.iter()) {
        let prod = xi * si;
        if !prod.is_finite() {
            return (prod.abs(), 1.0);
        }
        let av = prod.abs();
        if av > 0.0 {
            if av > scale {
                let ratio = scale / av;
                ssq = 1.0 + ssq * ratio * ratio;
                scale = av;
            } else {
                let ratio = av / scale;
                ssq += ratio * ratio;
            }
        }
    }
    (scale, ssq)
}

#[inline]
fn combine_scaled_norms(partials: &[(f64, f64)]) -> f64 {
    let mut max_s = 0.0f64;
    for &(s, _) in partials {
        if !s.is_finite() {
            return s;
        }
        if s > max_s {
            max_s = s;
        }
    }
    if max_s == 0.0 {
        return 0.0;
    }
    let mut total_ssq = 0.0f64;
    for &(s, q) in partials {
        if s > 0.0 {
            let ratio = s / max_s;
            total_ssq += q * (ratio * ratio);
        }
    }
    max_s * total_ssq.sqrt()
}

/// Computes the Euclidean 2-norm `||x||_2` in parallel with deterministic reduction and
/// overflow/underflow fallback.
#[inline]
pub(crate) fn norm2_par(x: &[f64], threads: usize) -> f64 {
    let nt = effective_threads_for_len(x.len(), threads);
    if nt <= 1 {
        return norm2(x);
    }
    let ss = dot_par(x, x, threads);
    if ss > 1.0e-200 && ss < 1.0e200 {
        return ss.sqrt();
    }
    let ranges = aligned_ranges(x.len(), nt, 64);
    let partials = par_map_ranges(&ranges, |r0, r1| norm2_scaled_chunk(&x[r0..r1]));
    combine_scaled_norms(&partials)
}

/// Computes the overflow-safe Euclidean 2-norm `||diag(scale) * x||_2` in parallel with
/// deterministic reduction.
#[inline]
pub(crate) fn scaled_norm2_par(x: &[f64], scale: &[f64], threads: usize) -> f64 {
    debug_assert_eq!(x.len(), scale.len());
    let nt = effective_threads_for_len(x.len(), threads);
    if nt <= 1 {
        let (s, q) = scaled_norm2_chunk(x, scale);
        return if !s.is_finite() { s } else { s * q.sqrt() };
    }
    let ranges = aligned_ranges(x.len(), nt, 64);
    let partials = par_map_ranges(&ranges, |r0, r1| scaled_norm2_chunk(&x[r0..r1], &scale[r0..r1]));
    combine_scaled_norms(&partials)
}

/// Computes `y[i] += alpha * x[i]`.
#[inline]
pub(crate) fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

/// Computes `y[i] += alpha * x[i]` in parallel across up to `threads` scoped threads.
#[inline]
pub(crate) fn axpy_par(alpha: f64, x: &[f64], y: &mut [f64], threads: usize) {
    let nt = effective_threads_for_len(y.len(), threads);
    if nt <= 1 {
        axpy(alpha, x, y);
        return;
    }
    let ranges = aligned_ranges(y.len(), nt, 64);
    par_chunks_mut_ranges(y, &ranges, |_idx, r0, r1, y_chunk| {
        axpy(alpha, &x[r0..r1], y_chunk);
    });
}

/// Computes `p[i] = z[i] + beta * p[i]` in parallel across up to `threads` scoped threads.
#[inline]
pub(crate) fn xpay_par(z: &[f64], beta: f64, p: &mut [f64], threads: usize) {
    debug_assert_eq!(z.len(), p.len());
    let nt = effective_threads_for_len(p.len(), threads);
    if nt <= 1 {
        for (pi, &zi) in p.iter_mut().zip(z.iter()) {
            *pi = zi + beta * (*pi);
        }
        return;
    }
    let ranges = aligned_ranges(p.len(), nt, 64);
    par_chunks_mut_ranges(p, &ranges, |_idx, r0, r1, p_chunk| {
        for (pi, &zi) in p_chunk.iter_mut().zip(z[r0..r1].iter()) {
            *pi = zi + beta * (*pi);
        }
    });
}

/// Fuses `x += alpha * p`, `r -= alpha * q`, and computes `||r||_2` in a single parallel pass
/// (halving thread spawns and cutting memory traffic in PCG/FCG).
#[inline]
pub(crate) fn fused_cg_update_norm2_par(alpha: f64, p: &[f64], x: &mut [f64], q: &[f64], r: &mut [f64], threads: usize) -> f64 {
    let n = x.len();
    debug_assert_eq!(p.len(), n);
    debug_assert_eq!(q.len(), n);
    debug_assert_eq!(r.len(), n);
    let nt = effective_threads_for_len(n, threads);
    if nt <= 1 {
        let mut ssq = 0.0f64;
        for i in 0..n {
            x[i] += alpha * p[i];
            let ri = r[i] - alpha * q[i];
            r[i] = ri;
            ssq += ri * ri;
        }
        if ssq > 1.0e-200 && ssq < 1.0e200 {
            return ssq.sqrt();
        }
        return norm2(r);
    }

    let ranges = aligned_ranges(n, nt, 64);
    let partials = par_chunks_mut2_map(x, &ranges, r, &ranges, |_idx, r0, r1, x_chunk, r_chunk| {
        let p_c = &p[r0..r1];
        let q_c = &q[r0..r1];
        let mut ssq = 0.0f64;
        for i in 0..(r1 - r0) {
            x_chunk[i] += alpha * p_c[i];
            let ri = r_chunk[i] - alpha * q_c[i];
            r_chunk[i] = ri;
            ssq += ri * ri;
        }
        ssq
    });
    let ssq: f64 = partials.into_iter().sum();
    if ssq > 1.0e-200 && ssq < 1.0e200 {
        ssq.sqrt()
    } else {
        norm2_par(r, threads)
    }
}

/// Updates `x[i] += sum_{col=0..coeffs.len()} coeffs[col] * basis[col * n + i]` in a single
/// parallel pass.
#[inline]
pub(crate) fn lincomb_add_par(x: &mut [f64], basis: &[f64], coeffs: &[f64], n: usize, threads: usize) {
    let nt = effective_threads_for_len(n, threads);
    if nt <= 1 {
        for (col, &yc) in coeffs.iter().enumerate() {
            if yc != 0.0 {
                axpy(yc, &basis[col * n..(col + 1) * n], x);
            }
        }
        return;
    }
    let ranges = aligned_ranges(n, nt, 64);
    par_chunks_mut_ranges(x, &ranges, |_idx, r0, r1, x_chunk| {
        for (col, &yc) in coeffs.iter().enumerate() {
            if yc != 0.0 {
                let col_slice = &basis[col * n + r0..col * n + r1];
                axpy(yc, col_slice, x_chunk);
            }
        }
    });
}
