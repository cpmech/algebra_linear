//! Incomplete LU preconditioners: `ILU(0)` and pivoted dual-threshold `ILUTP`.
//!
//! Reference algorithms:
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM:
//!   Algorithm 10.4 (`ILU(0)`), Algorithm 10.5 (`ILUT`), and Algorithm 10.6 (`ILUTP` with
//!   column pivoting).
//!
//! `ILUTP` optionally orders zero-diagonal rows last before elimination so symmetric indefinite
//! saddle-point (KKT) matrices `[A B^T; B 0]` form Schur-complement pivots cleanly, caps both
//! regular and zero-diagonal-protected upper fill by `max_fill`, and supports dynamic pivot-floor
//! rescue (`pivot_shift`) to avoid setup aborts on nearly singular Schur complements.

use core::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use super::error::{Error, Result};
use super::matrix::CsrMatrix;
use super::precond_basic::PrecondOp;

/// Parameters controlling [`super::Preconditioner::Ilut`] (`ILUTP` with dual dropping and
/// threshold column pivoting).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IlutParams {
    /// Maximum number of off-diagonal nonzeros retained per row in `L` and (separately) in `U`.
    pub max_fill: usize,
    /// Relative drop tolerance applied against each row's 2-norm (`0.0` disables magnitude dropping).
    pub drop_tol: f64,
    /// Column-pivoting threshold in `[0.0, 1.0]`: swap column `i` with the largest remaining
    /// entry in row `i` whenever `|u_ii| < pivot_tol * max_{j >= i} |u_ij|`.
    /// Setting `pivot_tol = 0.0` pivots only to rescue exact zero diagonals.
    pub pivot_tol: f64,
    /// When `true`, symmetrically permutes zero-diagonal rows/columns to the end before
    /// factorization so saddle-point KKT systems `[A B^T; B 0]` form Schur-complement pivots.
    pub reorder_zero_diag: bool,
    /// Relative pivot rescue floor (`>= 0.0`, default `1e-12`): whenever an eliminated pivot
    /// satisfies `|u_ii| < pivot_shift * row_norm` (or is zero), replaces it with
    /// `sign(u_ii) * max(1e-4 * row_norm, 1e-14)` instead of aborting setup. Set to `0.0` to
    /// strictly reject zero pivots with [`super::Error::SingularPreconditioner`].
    pub pivot_shift: f64,
}

impl Default for IlutParams {
    fn default() -> Self {
        Self {
            max_fill: 40,
            drop_tol: 1.0e-4,
            pivot_tol: 0.1,
            reorder_zero_diag: true,
            pivot_shift: 1.0e-12,
        }
    }
}

/// Returns `-1.0` for negative inputs and `+1.0` for zero or positive inputs.
#[inline]
fn sign_non_zero(v: f64) -> f64 {
    if v < 0.0 { -1.0 } else { 1.0 }
}

/// Zero-fill incomplete LU preconditioner (`ILU(0)`), IKJ variant.
#[derive(Clone, Debug)]
pub(crate) struct Ilu0Precond {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    values: Vec<f64>,
    diag_pos: Vec<usize>,
}

impl Ilu0Precond {
    /// Computes the in-place `ILU(0)` factorization on the exact sparsity pattern of `a`.
    pub(crate) fn setup(a: &CsrMatrix) -> Result<Self> {
        Self::setup_with_shift(a, 0.0)
    }

    /// Computes the in-place `ILU(0)` factorization of `a`, rescuing zero or tiny pivots when
    /// `pivot_shift > 0.0`.
    pub(crate) fn setup_with_shift(a: &CsrMatrix, pivot_shift: f64) -> Result<Self> {
        let n = a.nrows;
        let raw_diag = a.find_diagonal_positions();
        let mut diag_pos = Vec::with_capacity(n);
        for pos_opt in raw_diag {
            let pos = pos_opt.ok_or(Error::SingularPreconditioner("missing diagonal entry in ILU(0)"))?;
            diag_pos.push(pos);
        }

        let row_ptr = a.row_ptr.clone();
        let col_idx = a.col_idx.clone();
        let mut values = a.values.clone();

        // Reusable dense map from column index to position in the current row.
        let mut col_to_pos = vec![usize::MAX; n];

        for i in 0..n {
            let r_start = row_ptr[i];
            let r_end = row_ptr[i + 1];
            let r_diag = diag_pos[i];

            let mut row_norm_sq = 0.0;
            for pos in r_start..r_end {
                col_to_pos[col_idx[pos] as usize] = pos;
                let v = values[pos];
                row_norm_sq += v * v;
            }
            let row_norm = row_norm_sq.sqrt();

            // Eliminate entries k < i in ascending order.
            for pos_ik in r_start..r_diag {
                let k = col_idx[pos_ik] as usize;
                let u_kk = values[diag_pos[k]];
                if u_kk == 0.0 || !u_kk.is_finite() {
                    return Err(Error::SingularPreconditioner("zero pivot encountered in ILU(0)"));
                }
                let l_ik = values[pos_ik] / u_kk;
                values[pos_ik] = l_ik;

                // Update row i entries j > k present in both row i and row k.
                let k_end = row_ptr[k + 1];
                for pos_kj in (diag_pos[k] + 1)..k_end {
                    let j = col_idx[pos_kj] as usize;
                    let pos_ij = col_to_pos[j];
                    if pos_ij != usize::MAX {
                        values[pos_ij] -= l_ik * values[pos_kj];
                    }
                }
            }

            let mut u_ii = values[r_diag];
            if !u_ii.is_finite() {
                return Err(Error::SingularPreconditioner("non-finite diagonal pivot in ILU(0)"));
            }
            if pivot_shift > 0.0 && (u_ii == 0.0 || u_ii.abs() < pivot_shift * row_norm) {
                u_ii = sign_non_zero(u_ii) * (1.0e-4 * row_norm).max(1.0e-14);
                values[r_diag] = u_ii;
            } else if u_ii == 0.0 {
                return Err(Error::SingularPreconditioner("zero diagonal pivot in ILU(0)"));
            }

            for pos in r_start..r_end {
                col_to_pos[col_idx[pos] as usize] = usize::MAX;
            }
        }

        Ok(Self {
            n,
            row_ptr,
            col_idx,
            values,
            diag_pos,
        })
    }
}

impl PrecondOp for Ilu0Precond {
    fn apply(&self, _a: &CsrMatrix, r: &[f64], z: &mut [f64], _scratch: &mut [f64], _threads: usize) {
        let n = self.n;
        // Forward substitution: unit lower L y = r.
        for i in 0..n {
            let start = self.row_ptr[i];
            let diag = self.diag_pos[i];
            let mut sum = r[i];
            for k in start..diag {
                sum -= self.values[k] * z[self.col_idx[k] as usize];
            }
            z[i] = sum;
        }

        // Backward substitution: upper U z = y.
        for i in (0..n).rev() {
            let diag = self.diag_pos[i];
            let end = self.row_ptr[i + 1];
            let mut sum = z[i];
            for k in (diag + 1)..end {
                sum -= self.values[k] * z[self.col_idx[k] as usize];
            }
            z[i] = sum / self.values[diag];
        }
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.values.len()
    }
}

/// Dual-threshold incomplete LU preconditioner with threshold column pivoting (`ILUTP`).
///
/// Factorizes `P_r A P_c ≈ L U` where `L` is unit lower-triangular and `U` is upper-triangular.
#[derive(Clone, Debug)]
pub(crate) struct IlutPrecond {
    n: usize,
    row_perm: Vec<usize>,
    col_perm: Vec<usize>,
    l_row_ptr: Vec<usize>,
    l_col_idx: Vec<u32>,
    l_values: Vec<f64>,
    u_row_ptr: Vec<usize>,
    u_col_idx: Vec<u32>,
    u_values: Vec<f64>,
    u_diag: Vec<f64>,
}

impl IlutPrecond {
    /// Validates [`IlutParams`] without building a factorization.
    pub(crate) fn validate_params(params: IlutParams) -> Result<()> {
        if !params.drop_tol.is_finite() || params.drop_tol < 0.0 {
            return Err(Error::InvalidConfig("ILUT drop_tol must be finite and >= 0"));
        }
        if !params.pivot_tol.is_finite() || params.pivot_tol < 0.0 || params.pivot_tol > 1.0 {
            return Err(Error::InvalidConfig("ILUT pivot_tol must be in [0, 1]"));
        }
        if !params.pivot_shift.is_finite() || params.pivot_shift < 0.0 {
            return Err(Error::InvalidConfig("ILUT pivot_shift must be finite and >= 0"));
        }
        Ok(())
    }

    /// Computes the `ILUTP` factorization of `a`.
    pub(crate) fn setup(a: &CsrMatrix, params: IlutParams) -> Result<Self> {
        Self::validate_params(params)?;

        let n = a.nrows;
        let diag = a.extract_diagonal();
        let is_zero_diag: Vec<bool> = diag.iter().map(|&d| d == 0.0).collect();
        let has_zero_diag = is_zero_diag.iter().any(|&z| z);

        // Initial symmetric permutation: optionally push zero-diagonal rows/columns to the end
        // so that KKT systems [A B^T; B 0] eliminate A first and form Schur-complement pivots on
        // the constraint rows.
        let mut row_perm = Vec::with_capacity(n);
        if params.reorder_zero_diag && has_zero_diag {
            for i in 0..n {
                if !is_zero_diag[i] {
                    row_perm.push(i);
                }
            }
            for i in 0..n {
                if is_zero_diag[i] {
                    row_perm.push(i);
                }
            }
        } else {
            row_perm.extend(0..n);
        }

        let mut col_perm = row_perm.clone();
        let mut col_inv_perm = vec![0usize; n];
        for (perm_pos, &orig_col) in col_perm.iter().enumerate() {
            col_inv_perm[orig_col] = perm_pos;
        }

        let est_nnz = a.nnz().max(n);
        let mut l_row_ptr = Vec::with_capacity(n + 1);
        let mut l_col_idx: Vec<u32> = Vec::with_capacity(est_nnz);
        let mut l_values: Vec<f64> = Vec::with_capacity(est_nnz);
        l_row_ptr.push(0);

        let mut u_row_ptr = Vec::with_capacity(n + 1);
        let mut u_col_idx: Vec<u32> = Vec::with_capacity(est_nnz);
        let mut u_values: Vec<f64> = Vec::with_capacity(est_nnz);
        let mut u_diag = vec![0.0f64; n];
        u_row_ptr.push(0);

        // Reusable row working arrays.
        let mut w = vec![0.0f64; n];
        let mut w_flag = vec![0usize; n];
        let mut heap_l: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        let mut u_list: Vec<usize> = Vec::new();
        let mut l_cand: Vec<(usize, f64)> = Vec::new();
        let mut u_cand: Vec<(usize, f64)> = Vec::new();
        let mut u_protected: Vec<(usize, f64)> = Vec::new();

        for i in 0..n {
            let mark = i + 1;
            heap_l.clear();
            u_list.clear();
            l_cand.clear();
            u_cand.clear();
            u_protected.clear();

            let orig_r = row_perm[i];
            let r_start = a.row_ptr[orig_r];
            let r_end = a.row_ptr[orig_r + 1];

            let mut row_norm_sq = 0.0;
            for pos in r_start..r_end {
                let c_orig = a.col_idx[pos] as usize;
                let val = a.values[pos];
                row_norm_sq += val * val;
                let j = col_inv_perm[c_orig];
                w[j] = val;
                w_flag[j] = mark;
                if j < i {
                    heap_l.push(Reverse(j));
                } else {
                    u_list.push(j);
                }
            }

            let row_norm = row_norm_sq.sqrt();
            if row_norm == 0.0 {
                if params.pivot_shift > 0.0 {
                    u_diag[i] = 1.0;
                    l_row_ptr.push(l_col_idx.len());
                    u_row_ptr.push(u_col_idx.len());
                    continue;
                }
                return Err(Error::SingularPreconditioner("zero row encountered in ILUTP"));
            }
            let drop_thresh = params.drop_tol * row_norm;

            // Eliminate columns j < i in strictly increasing order.
            while let Some(Reverse(j)) = heap_l.pop() {
                let wj = w[j];
                if wj.abs() <= drop_thresh {
                    continue;
                }
                let l_ij = wj / u_diag[j];
                if !l_ij.is_finite() {
                    return Err(Error::SingularPreconditioner("non-finite multiplier in ILUTP"));
                }
                l_cand.push((j, l_ij));

                let uj_start = u_row_ptr[j];
                let uj_end = u_row_ptr[j + 1];
                for pos in uj_start..uj_end {
                    let c_orig = u_col_idx[pos] as usize;
                    let col = col_inv_perm[c_orig];
                    let upd = l_ij * u_values[pos];
                    if w_flag[col] != mark {
                        w_flag[col] = mark;
                        w[col] = -upd;
                        if col < i {
                            heap_l.push(Reverse(col));
                        } else {
                            u_list.push(col);
                        }
                    } else {
                        w[col] -= upd;
                    }
                }
            }

            // Threshold column pivoting among active entries col >= i.
            let mut max_abs = 0.0f64;
            let mut piv_col = i;
            for &col in &u_list {
                let av = w[col].abs();
                if av > max_abs || (av == max_abs && col < piv_col) {
                    max_abs = av;
                    piv_col = col;
                }
            }

            if !max_abs.is_finite() {
                return Err(Error::SingularPreconditioner("non-finite pivot row after elimination in ILUTP"));
            }

            if max_abs == 0.0 {
                if params.pivot_shift > 0.0 {
                    w[i] = (1.0e-4 * row_norm).max(1.0e-14);
                    w_flag[i] = mark;
                } else {
                    return Err(Error::SingularPreconditioner("zero pivot row after elimination in ILUTP"));
                }
            } else {
                let diag_abs = if w_flag[i] == mark { w[i].abs() } else { 0.0 };
                if diag_abs == 0.0 || diag_abs < params.pivot_tol * max_abs {
                    if piv_col != i {
                        col_perm.swap(i, piv_col);
                        col_inv_perm[col_perm[i]] = i;
                        col_inv_perm[col_perm[piv_col]] = piv_col;

                        let old_diag = if w_flag[i] == mark { w[i] } else { 0.0 };
                        let new_diag = w[piv_col];
                        w[i] = new_diag;
                        w_flag[i] = mark;
                        w[piv_col] = old_diag;
                    }
                }
            }

            let mut piv_val = if w_flag[i] == mark { w[i] } else { 0.0 };
            if !piv_val.is_finite() {
                return Err(Error::SingularPreconditioner("non-finite diagonal pivot in ILUTP"));
            }
            if params.pivot_shift > 0.0 && (piv_val == 0.0 || piv_val.abs() < params.pivot_shift * row_norm) {
                piv_val = sign_non_zero(piv_val) * (1.0e-4 * row_norm).max(1.0e-14);
            } else if piv_val == 0.0 {
                return Err(Error::SingularPreconditioner("zero diagonal pivot in ILUTP"));
            }
            u_diag[i] = piv_val;

            // Keep largest `max_fill` entries of L for row i.
            if params.max_fill > 0 {
                keep_largest_k(&mut l_cand, params.max_fill);
                l_cand.sort_unstable_by_key(|&(c, _)| c);
                for &(c, v) in &l_cand {
                    l_col_idx.push(c as u32);
                    l_values.push(v);
                }
            }
            l_row_ptr.push(l_col_idx.len());

            // Keep largest `max_fill` entries of U for row i (stored by original column index so
            // subsequent column pivots remain valid). Zero-diagonal target columns use a gentler
            // drop threshold (0.1 * drop_thresh) and are capped by `max_fill` to prevent O(n^2)
            // fill blowup on large MNA circuits and KKT systems.
            for &col in &u_list {
                if col == i {
                    continue;
                }
                let val = w[col];
                let c_orig = col_perm[col];
                if has_zero_diag && is_zero_diag[c_orig] {
                    if val.abs() > 0.1 * drop_thresh {
                        u_protected.push((c_orig, val));
                    }
                } else if val.abs() > drop_thresh {
                    u_cand.push((c_orig, val));
                }
            }
            if params.max_fill > 0 {
                keep_largest_k(&mut u_protected, params.max_fill);
                keep_largest_k(&mut u_cand, params.max_fill);
            } else {
                u_protected.clear();
                u_cand.clear();
            }
            for &(c_orig, v) in u_protected.iter().chain(u_cand.iter()) {
                u_col_idx.push(c_orig as u32);
                u_values.push(v);
            }
            u_row_ptr.push(u_col_idx.len());
        }

        // Remap stored U column indices from original numbering to final permuted column order,
        // and sort each row of U for cache-friendly backward substitution.
        let mut row_tmp: Vec<(u32, f64)> = Vec::new();
        for i in 0..n {
            let start = u_row_ptr[i];
            let end = u_row_ptr[i + 1];
            row_tmp.clear();
            for pos in start..end {
                let final_col = col_inv_perm[u_col_idx[pos] as usize] as u32;
                row_tmp.push((final_col, u_values[pos]));
            }
            row_tmp.sort_unstable_by_key(|&(c, _)| c);
            for (k, &(c, v)) in row_tmp.iter().enumerate() {
                u_col_idx[start + k] = c;
                u_values[start + k] = v;
            }
        }

        Ok(Self {
            n,
            row_perm,
            col_perm,
            l_row_ptr,
            l_col_idx,
            l_values,
            u_row_ptr,
            u_col_idx,
            u_values,
            u_diag,
        })
    }
}

impl PrecondOp for IlutPrecond {
    fn apply(&self, _a: &CsrMatrix, r: &[f64], z: &mut [f64], scratch: &mut [f64], _threads: usize) {
        let n = self.n;
        let y = &mut scratch[..n];

        // Apply row permutation: y = P_r r.
        for i in 0..n {
            y[i] = r[self.row_perm[i]];
        }

        // Forward substitution: unit lower L y = y.
        for i in 0..n {
            let start = self.l_row_ptr[i];
            let end = self.l_row_ptr[i + 1];
            let mut sum = y[i];
            for pos in start..end {
                sum -= self.l_values[pos] * y[self.l_col_idx[pos] as usize];
            }
            y[i] = sum;
        }

        // Backward substitution: upper U y = y.
        for i in (0..n).rev() {
            let start = self.u_row_ptr[i];
            let end = self.u_row_ptr[i + 1];
            let mut sum = y[i];
            for pos in start..end {
                sum -= self.u_values[pos] * y[self.u_col_idx[pos] as usize];
            }
            y[i] = sum / self.u_diag[i];
        }

        // Apply inverse column permutation: z = P_c y.
        for i in 0..n {
            z[self.col_perm[i]] = y[i];
        }
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.l_values.len() + self.u_values.len() + self.n
    }

    #[inline]
    fn scratch_len(&self) -> usize {
        self.n
    }
}

/// Retains the `k` entries with largest absolute value using deterministic tie-breaking by index.
fn keep_largest_k(items: &mut Vec<(usize, f64)>, k: usize) {
    if items.len() <= k {
        return;
    }
    let cmp = |a: &(usize, f64), b: &(usize, f64)| -> Ordering { b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)) };
    items.select_nth_unstable_by(k, cmp);
    items.truncate(k);
}
