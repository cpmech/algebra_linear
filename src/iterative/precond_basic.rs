//! Basic sparse preconditioners: Identity, Jacobi, Block-Jacobi, and SSOR.
//!
//! Reference: Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., Chapter 10.

use super::error::{Error, Result};
use super::matrix::CsrMatrix;
use super::parallel::{aligned_ranges, effective_threads_for_len, par_chunks_mut_ranges};
use crate::lapack;

/// Internal preconditioner operator applied inside Krylov solvers.
pub(crate) trait PrecondOp {
    /// Applies `z = M^{-1} r` without heap allocation, using `scratch` (of length `scratch_len()`).
    fn apply(&self, a: &CsrMatrix, r: &[f64], z: &mut [f64], scratch: &mut [f64], threads: usize);

    /// Total number of stored numerical entries in the preconditioner.
    fn nnz(&self) -> usize;

    /// Number of AMG hierarchy levels (`0` for non-AMG preconditioners).
    fn amg_levels(&self) -> usize {
        0
    }

    /// Required scratch buffer length in `f64` elements for [`Self::apply`].
    fn scratch_len(&self) -> usize {
        0
    }
}

/// Identity preconditioner (`M = I`).
#[derive(Clone, Debug)]
pub(crate) struct IdentityPrecond;

impl PrecondOp for IdentityPrecond {
    #[inline]
    fn apply(&self, _a: &CsrMatrix, r: &[f64], z: &mut [f64], _scratch: &mut [f64], _threads: usize) {
        z.copy_from_slice(r);
    }

    #[inline]
    fn nnz(&self) -> usize {
        0
    }
}

/// Point Jacobi (diagonal) preconditioner (`M = diag(A)`).
#[derive(Clone, Debug)]
pub(crate) struct JacobiPrecond {
    inv_diag: Vec<f64>,
}

impl JacobiPrecond {
    /// Builds the inverse diagonal of `a`.
    pub(crate) fn setup(a: &CsrMatrix) -> Result<Self> {
        let diag = a.extract_diagonal();
        let mut inv_diag = Vec::with_capacity(diag.len());
        for d in diag {
            if d == 0.0 || !d.is_finite() {
                return Err(Error::SingularPreconditioner("zero or non-finite diagonal entry in Jacobi"));
            }
            inv_diag.push(1.0 / d);
        }
        Ok(Self { inv_diag })
    }
}

impl PrecondOp for JacobiPrecond {
    #[inline]
    fn apply(&self, _a: &CsrMatrix, r: &[f64], z: &mut [f64], _scratch: &mut [f64], threads: usize) {
        let nt = effective_threads_for_len(z.len(), threads);
        if nt <= 1 {
            for ((zi, &ri), &inv_d) in z.iter_mut().zip(r.iter()).zip(self.inv_diag.iter()) {
                *zi = inv_d * ri;
            }
            return;
        }
        let ranges = aligned_ranges(z.len(), nt, 64);
        let inv_diag = &self.inv_diag;
        par_chunks_mut_ranges(z, &ranges, |_idx, r0, r1, z_chunk| {
            for ((zi, &ri), &inv_d) in z_chunk.iter_mut().zip(r[r0..r1].iter()).zip(inv_diag[r0..r1].iter()) {
                *zi = inv_d * ri;
            }
        });
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.inv_diag.len()
    }
}

/// Block-Jacobi preconditioner inverting contiguous `block_size x block_size` diagonal blocks.
///
/// Specialized fast paths handle `block_size = 2` (2D vector problems) and `block_size = 3`
/// (3D linear elasticity), while larger blocks invert via [`crate::lapack::dgetrf`] and
/// [`crate::lapack::dgetri`]. Trailing remainder DOFs (`n % block_size`) are inverted as a
/// smaller final block.
#[derive(Clone, Debug)]
pub(crate) struct BlockJacobiPrecond {
    block_size: usize,
    n: usize,
    /// Packed row-major inverse blocks for full blocks (`(n / bs) * bs * bs`).
    inv_blocks: Vec<f64>,
    /// Optional trailing remainder block of dimension `rem x rem` (`rem = n % bs`).
    rem_size: usize,
    rem_inv: Vec<f64>,
}

impl BlockJacobiPrecond {
    /// Extracts and inverts all diagonal blocks of size `block_size`.
    pub(crate) fn setup(a: &CsrMatrix, block_size: usize) -> Result<Self> {
        if block_size == 0 {
            return Err(Error::InvalidConfig("block_size must be >= 1"));
        }
        let n = a.nrows;
        let n_full = n / block_size;
        let rem_size = n % block_size;
        let bs2 = block_size * block_size;
        let mut inv_blocks = vec![0.0; n_full * bs2];
        let mut block_buf = vec![0.0; bs2];

        for b in 0..n_full {
            let base = b * block_size;
            extract_dense_diag_block(a, base, block_size, &mut block_buf);
            let dst = &mut inv_blocks[b * bs2..(b + 1) * bs2];
            invert_small_row_major(&block_buf, block_size, dst)?;
        }

        let mut rem_inv = vec![0.0; rem_size * rem_size];
        if rem_size > 0 {
            let base = n_full * block_size;
            let mut rem_buf = vec![0.0; rem_size * rem_size];
            extract_dense_diag_block(a, base, rem_size, &mut rem_buf);
            invert_small_row_major(&rem_buf, rem_size, &mut rem_inv)?;
        }

        Ok(Self {
            block_size,
            n,
            inv_blocks,
            rem_size,
            rem_inv,
        })
    }
}

impl PrecondOp for BlockJacobiPrecond {
    fn apply(&self, _a: &CsrMatrix, r: &[f64], z: &mut [f64], _scratch: &mut [f64], threads: usize) {
        let bs = self.block_size;
        let n_full = self.n / bs;
        let nt = effective_threads_for_len(self.n, threads);

        if nt > 1 && n_full >= nt {
            let full_len = n_full * bs;
            let ranges = aligned_ranges(full_len, nt, bs);
            let inv_blocks = &self.inv_blocks;
            let bs2 = bs * bs;
            par_chunks_mut_ranges(&mut z[..full_len], &ranges, |_idx, r0, r1, z_chunk| {
                let b_start = r0 / bs;
                let b_end = r1 / bs;
                match bs {
                    1 => {
                        for i in r0..r1 {
                            z_chunk[i - r0] = inv_blocks[i] * r[i];
                        }
                    }
                    2 => {
                        for b in b_start..b_end {
                            let i = 2 * b;
                            let loc = i - r0;
                            let m = &inv_blocks[4 * b..4 * b + 4];
                            let r0v = r[i];
                            let r1v = r[i + 1];
                            z_chunk[loc] = m[0] * r0v + m[1] * r1v;
                            z_chunk[loc + 1] = m[2] * r0v + m[3] * r1v;
                        }
                    }
                    3 => {
                        for b in b_start..b_end {
                            let i = 3 * b;
                            let loc = i - r0;
                            let m = &inv_blocks[9 * b..9 * b + 9];
                            let r0v = r[i];
                            let r1v = r[i + 1];
                            let r2v = r[i + 2];
                            z_chunk[loc] = m[0] * r0v + m[1] * r1v + m[2] * r2v;
                            z_chunk[loc + 1] = m[3] * r0v + m[4] * r1v + m[5] * r2v;
                            z_chunk[loc + 2] = m[6] * r0v + m[7] * r1v + m[8] * r2v;
                        }
                    }
                    _ => {
                        for b in b_start..b_end {
                            let base = b * bs;
                            let loc = base - r0;
                            let m = &inv_blocks[b * bs2..(b + 1) * bs2];
                            for row in 0..bs {
                                let mut sum = 0.0;
                                let m_row = &m[row * bs..(row + 1) * bs];
                                for col in 0..bs {
                                    sum += m_row[col] * r[base + col];
                                }
                                z_chunk[loc + row] = sum;
                            }
                        }
                    }
                }
            });
            if self.rem_size > 0 {
                let base = n_full * bs;
                let rs = self.rem_size;
                for row in 0..rs {
                    let mut sum = 0.0;
                    for col in 0..rs {
                        sum += self.rem_inv[row * rs + col] * r[base + col];
                    }
                    z[base + row] = sum;
                }
            }
            return;
        }

        match bs {
            1 => {
                for i in 0..self.n {
                    z[i] = self.inv_blocks[i] * r[i];
                }
            }
            2 => {
                for b in 0..n_full {
                    let i = 2 * b;
                    let m = &self.inv_blocks[4 * b..4 * b + 4];
                    let r0 = r[i];
                    let r1 = r[i + 1];
                    z[i] = m[0] * r0 + m[1] * r1;
                    z[i + 1] = m[2] * r0 + m[3] * r1;
                }
            }
            3 => {
                for b in 0..n_full {
                    let i = 3 * b;
                    let m = &self.inv_blocks[9 * b..9 * b + 9];
                    let r0 = r[i];
                    let r1 = r[i + 1];
                    let r2 = r[i + 2];
                    z[i] = m[0] * r0 + m[1] * r1 + m[2] * r2;
                    z[i + 1] = m[3] * r0 + m[4] * r1 + m[5] * r2;
                    z[i + 2] = m[6] * r0 + m[7] * r1 + m[8] * r2;
                }
            }
            _ => {
                let bs2 = bs * bs;
                for b in 0..n_full {
                    let base = b * bs;
                    let m = &self.inv_blocks[b * bs2..(b + 1) * bs2];
                    for row in 0..bs {
                        let mut sum = 0.0;
                        let m_row = &m[row * bs..(row + 1) * bs];
                        for col in 0..bs {
                            sum += m_row[col] * r[base + col];
                        }
                        z[base + row] = sum;
                    }
                }
            }
        }

        if self.rem_size > 0 {
            let base = n_full * bs;
            let rs = self.rem_size;
            for row in 0..rs {
                let mut sum = 0.0;
                for col in 0..rs {
                    sum += self.rem_inv[row * rs + col] * r[base + col];
                }
                z[base + row] = sum;
            }
        }
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.inv_blocks.len() + self.rem_inv.len()
    }
}

/// Extracts the `dim x dim` diagonal block at `(base..base+dim, base..base+dim)` in row-major order.
pub(crate) fn extract_dense_diag_block(a: &CsrMatrix, base: usize, dim: usize, out: &mut [f64]) {
    out.fill(0.0);
    let end_idx = (base + dim) as u32;
    let base_u32 = base as u32;
    for r in 0..dim {
        let row = base + r;
        let start = a.row_ptr[row];
        let end = a.row_ptr[row + 1];
        let cols = &a.col_idx[start..end];
        let vals = &a.values[start..end];
        let pos = cols.partition_point(|&c| c < base_u32);
        let mut k = pos;
        while k < cols.len() && cols[k] < end_idx {
            let c = (cols[k] - base_u32) as usize;
            out[r * dim + c] = vals[k];
            k += 1;
        }
    }
}

/// Inverts a small `dim x dim` row-major matrix into `dst` (row-major).
pub(crate) fn invert_small_row_major(src: &[f64], dim: usize, dst: &mut [f64]) -> Result<()> {
    match dim {
        0 => Ok(()),
        1 => {
            let d = src[0];
            if d == 0.0 || !d.is_finite() {
                return Err(Error::SingularPreconditioner("singular 1x1 diagonal block"));
            }
            dst[0] = 1.0 / d;
            Ok(())
        }
        2 => {
            let det = src[0] * src[3] - src[1] * src[2];
            if det == 0.0 || !det.is_finite() {
                return Err(Error::SingularPreconditioner("singular 2x2 diagonal block"));
            }
            let inv_det = 1.0 / det;
            dst[0] = src[3] * inv_det;
            dst[1] = -src[1] * inv_det;
            dst[2] = -src[2] * inv_det;
            dst[3] = src[0] * inv_det;
            Ok(())
        }
        3 => {
            let a00 = src[0];
            let a01 = src[1];
            let a02 = src[2];
            let a10 = src[3];
            let a11 = src[4];
            let a12 = src[5];
            let a20 = src[6];
            let a21 = src[7];
            let a22 = src[8];

            let c00 = a11 * a22 - a12 * a21;
            let c01 = -(a10 * a22 - a12 * a20);
            let c02 = a10 * a21 - a11 * a20;
            let det = a00 * c00 + a01 * c01 + a02 * c02;
            if det == 0.0 || !det.is_finite() {
                return Err(Error::SingularPreconditioner("singular 3x3 diagonal block"));
            }
            let inv_det = 1.0 / det;
            dst[0] = c00 * inv_det;
            dst[1] = -(a01 * a22 - a02 * a21) * inv_det;
            dst[2] = (a01 * a12 - a02 * a11) * inv_det;
            dst[3] = c01 * inv_det;
            dst[4] = (a00 * a22 - a02 * a20) * inv_det;
            dst[5] = -(a00 * a12 - a02 * a10) * inv_det;
            dst[6] = c02 * inv_det;
            dst[7] = -(a00 * a21 - a01 * a20) * inv_det;
            dst[8] = (a00 * a11 - a01 * a10) * inv_det;
            Ok(())
        }
        _ => {
            // Convert row-major to column-major for LAPACK dgetrf + dgetri.
            let mut col_major = vec![0.0; dim * dim];
            for r in 0..dim {
                for c in 0..dim {
                    col_major[r + c * dim] = src[r * dim + c];
                }
            }
            let (ipiv, _det) = lapack::dgetrf(&mut col_major, dim).map_err(|_| Error::SingularPreconditioner("singular diagonal block"))?;
            lapack::dgetri(&mut col_major, dim, &ipiv).map_err(|_| Error::SingularPreconditioner("singular diagonal block"))?;
            for r in 0..dim {
                for c in 0..dim {
                    dst[r * dim + c] = col_major[r + c * dim];
                }
            }
            Ok(())
        }
    }
}

/// Symmetric Successive Over-Relaxation (SSOR) preconditioner.
///
/// Applies `M^{-1} = (D + omega U)^{-1} D (D + omega L)^{-1}` directly against the stored CSR
/// matrix `A` with zero matrix duplication. When `A` is SPD and `0 < omega < 2`, `M` is SPD and
/// safe for PCG. Setting `omega = 1.0` yields Symmetric Gauss-Seidel.
#[derive(Clone, Debug)]
pub(crate) struct SsorPrecond {
    omega: f64,
    inv_diag: Vec<f64>,
    diag_pos: Vec<usize>,
}

impl SsorPrecond {
    /// Precomputes diagonal positions and inverse diagonal entries of `a`.
    pub(crate) fn setup(a: &CsrMatrix, omega: f64) -> Result<Self> {
        if !omega.is_finite() || omega <= 0.0 || omega >= 2.0 {
            return Err(Error::InvalidConfig("SSOR omega must be in (0, 2)"));
        }
        let n = a.nrows;
        let raw_pos = a.find_diagonal_positions();
        let mut diag_pos = Vec::with_capacity(n);
        let mut inv_diag = Vec::with_capacity(n);

        for (i, pos_opt) in raw_pos.into_iter().enumerate() {
            let pos = pos_opt.ok_or(Error::SingularPreconditioner("missing diagonal entry in SSOR"))?;
            let d = a.values[pos];
            if d == 0.0 || !d.is_finite() {
                return Err(Error::SingularPreconditioner("zero diagonal entry in SSOR"));
            }
            let _ = i;
            diag_pos.push(pos);
            inv_diag.push(1.0 / d);
        }

        Ok(Self { omega, inv_diag, diag_pos })
    }
}

impl PrecondOp for SsorPrecond {
    fn apply(&self, a: &CsrMatrix, r: &[f64], z: &mut [f64], _scratch: &mut [f64], _threads: usize) {
        let n = a.nrows;
        let omega = self.omega;
        let col_idx = &a.col_idx;
        let values = &a.values;

        // Forward sweep: solve (D + omega L) w = r directly into z.
        for i in 0..n {
            let start = a.row_ptr[i];
            let diag = self.diag_pos[i];
            let mut sum = 0.0;
            for k in start..diag {
                sum += values[k] * z[col_idx[k] as usize];
            }
            z[i] = (r[i] - omega * sum) * self.inv_diag[i];
        }

        // Backward sweep: solve (D + omega U) z = D w.
        // Algebraically: z[i] = w[i] - omega * inv_diag[i] * sum_{j > i} a_{ij} z[j].
        for i in (0..n).rev() {
            let diag = self.diag_pos[i];
            let end = a.row_ptr[i + 1];
            let mut sum = 0.0;
            for k in (diag + 1)..end {
                sum += values[k] * z[col_idx[k] as usize];
            }
            z[i] -= omega * self.inv_diag[i] * sum;
        }
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.inv_diag.len()
    }
}
