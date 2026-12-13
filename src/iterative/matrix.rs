//! Compressed sparse matrix storage, views, SpMV, transpose, and Gustavson SpMM.
//!
//! Reference algorithms:
//! - Gustavson (1978), "Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted
//!   Transposition", ACM Trans. Math. Softw. 4(3):250–269.
//! - Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., Chapter 3.

use super::error::{Error, Result};
use super::parallel::{aligned_ranges, effective_threads_for_len, effective_threads_for_nnz, nnz_row_ranges, par_chunks_mut_ranges, par_map_ranges};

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
                scale[i] = 1.0 / base.sqrt();
            }
        }
        for r in 0..n {
            let sr = scale[r];
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for k in start..end {
                let c = self.col_idx[k] as usize;
                self.values[k] *= sr * scale[c];
            }
        }
        scale
    }

    /// Applies multi-pass Ruiz infinity-norm equilibration `A <- D_r A D_c` in place and returns
    /// `(row_scale, col_scale)`.
    pub(crate) fn equilibrate_ruiz(&mut self, passes: usize) -> (Vec<f64>, Vec<f64>) {
        let n = self.nrows;
        let mut dr = vec![1.0f64; n];
        let mut dc = vec![1.0f64; n];
        let mut row_max = vec![0.0f64; n];
        let mut col_max = vec![0.0f64; n];

        for _ in 0..passes {
            row_max.fill(0.0);
            col_max.fill(0.0);
            for r in 0..n {
                let start = self.row_ptr[r];
                let end = self.row_ptr[r + 1];
                let mut rmax = 0.0f64;
                for k in start..end {
                    let av = self.values[k].abs();
                    if av > rmax {
                        rmax = av;
                    }
                    let c = self.col_idx[k] as usize;
                    if av > col_max[c] {
                        col_max[c] = av;
                    }
                }
                row_max[r] = rmax;
            }
            for i in 0..n {
                row_max[i] = if row_max[i] > 0.0 { 1.0 / row_max[i].sqrt() } else { 1.0 };
                col_max[i] = if col_max[i] > 0.0 { 1.0 / col_max[i].sqrt() } else { 1.0 };
                dr[i] *= row_max[i];
                dc[i] *= col_max[i];
            }
            for r in 0..n {
                let sr = row_max[r];
                let start = self.row_ptr[r];
                let end = self.row_ptr[r + 1];
                for k in start..end {
                    let c = self.col_idx[k] as usize;
                    self.values[k] *= sr * col_max[c];
                }
            }
        }
        (dr, dc)
    }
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
