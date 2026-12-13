//! Smoothed-Aggregation Algebraic Multigrid (SA-AMG) preconditioner.
//!
//! Reference algorithms:
//! - Vaněk, P., Mandel, J., & Brezina, M. (1996). "Algebraic Multigrid by Smoothed Aggregation
//!   for Second and Fourth Order Elliptic Problems", *Computing* 56:179–196.
//! - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000). *A Multigrid Tutorial*, 2nd ed.,
//!   SIAM.
//! - Baker, A. H., Falgout, R. D., Kolev, T. V., & Yang, U. M. (2011). "Multigrid Smoothers
//!   for Ultrascale Computing", *SIAM J. Sci. Comput.* 33(5):2864–2887 (Eq. 3.5 `l1`-Hybrid SGS).
//! - Notay, Y. & Vassilevski, P. S. (2008). "Recursive Krylov-Based Multigrid Cycles",
//!   *Numer. Linear Algebra Appl.* 15:473–487 (2-iteration K-cycle).
//! - Notay, Y. (2010). "An Aggregation-Based Algebraic Multigrid Method",
//!   *Electron. Trans. Numer. Anal.* 37:123–146 (multi-pass heavy-edge pairwise aggregation).
//! - Adams, M., Brezina, M., Hu, J., & Tuminaro, R. (2003). "Parallel Multigrid Smoothing:
//!   Polynomial versus Gauss-Seidel", *J. Comput. Phys.* 188(2):593–610.
//!
//! Features:
//! - Block-aware strength of connection (`block_size = 1` scalar, `2`, `3`, `6` vector/complex,
//!   or automatic detection via `auto_block_size`) with exact partition-of-unity prolongators
//!   preserving rigid-body translations across all levels.
//! - Deterministic 3-phase greedy aggregation (`AmgCoarsening::Greedy`) and multi-pass heavy-edge
//!   pairwise aggregation (`AmgCoarsening::Pairwise`).
//! - Linear V-cycle and W-cycle (strictly symmetric for PCG) and nonlinear 2-iteration K-cycle
//!   (for flexible Krylov solvers such as `FCG(1)` and `FGMRES`).
//! - Nodal Block Symmetric Gauss-Seidel (`BlockSgs` / `BlockHybridSgs`), point `HybridSgs`,
//!   `l1`-Jacobi, and Chebyshev polynomial smoothers.
//! - Fast Gustavson sparse Galerkin triple product `A_c = P^T A P` and dense LAPACK coarse solves.

use super::error::{Error, Result};
use super::matrix::{CsrMatrix, axpy_par, dot_par, norm2, norm2_par, spmm_csr_par};
use super::parallel::{
    aligned_ranges, effective_threads_for_len, effective_threads_for_nnz, nnz_block_row_ranges, par_chunks_mut_ranges, par_map_ranges,
};
use super::precond_basic::{PrecondOp, SsorPrecond, extract_dense_diag_block, invert_small_row_major};
use crate::lapack;

/// Smoother used on each level of the SA-AMG hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmgSmoother {
    /// Forward Gauss-Seidel pre-smoothing and backward Gauss-Seidel post-smoothing.
    /// Automatically uses nodal block SGS (`BlockSgs` / `BlockHybridSgs`) when `block_size > 1`
    /// and parallel `l1`-Hybrid SGS (Baker, Falgout, Kolev & Yang 2011, Eq. 3.5) across multiple
    /// threads, producing an exactly symmetric SPD V-cycle operator for PCG.
    SymmetricGaussSeidel,
    /// Weighted `l1`-Jacobi smoother (`d_i = sum_j |a_{ij}|`), guaranteed convergent for SPD `A`.
    L1Jacobi,
    /// Symmetric Chebyshev polynomial smoother of degree `degree` (`1..=8`) over `[rho/16, 1.1*rho]`
    /// (Adams et al. 2003).
    Chebyshev {
        /// Polynomial degree (typically `1` or `2`).
        degree: usize,
    },
}

/// Multigrid cycle type used by [`AmgParams`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmgCycle {
    /// Standard linear V-cycle (one recursive coarse solve per level; strictly symmetric for PCG).
    V,
    /// Linear W-cycle (two symmetric recursive coarse solves per level; strictly symmetric for PCG).
    W,
    /// Nonlinear 2-iteration Krylov K-cycle (`FCG(1)` coarse-grid acceleration; Notay & Vassilevski
    /// 2008, *Numer. Linear Algebra Appl.* 15:473–487). Pair with [`super::Method::Fcg`] or
    /// [`super::Method::Fgmres`].
    K,
}

/// Aggregation coarsening strategy used by [`AmgParams`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmgCoarsening {
    /// Deterministic 3-phase greedy standard aggregation (Vaněk, Mandel & Brezina 1996).
    Greedy,
    /// Deterministic multi-pass heavy-edge pairwise aggregation (Notay 2010, *ETNA* 37:123–146),
    /// forming compact size-4 (2D) or size-8 (3D) box-like aggregates.
    Pairwise,
}

/// Configuration parameters for Smoothed-Aggregation AMG ([`super::Preconditioner::Amg`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmgParams {
    /// Number of consecutive DOFs per physical node (`1` scalar, `2` 2D vector/complex, `3` 3D
    /// elasticity, `6` shell/beam). Falls back to `1` if the matrix dimension is not divisible
    /// by `block_size`. Ignored when `auto_block_size` is `true`.
    pub block_size: usize,
    /// When `true`, automatically detects nodal `block_size` (`6`, `3`, `2`, or `1`) on level 0
    /// from the CSR block-column sparsity pattern (default `false`).
    pub auto_block_size: bool,
    /// Strength-of-connection threshold `theta` in `[0.0, 1.0)` (default `0.08`).
    pub strength_threshold: f64,
    /// Maximum number of hierarchy levels (default `20`).
    pub max_levels: usize,
    /// Coarsest-level dimension threshold below which dense LAPACK factorization is used (default `128`).
    pub coarse_size: usize,
    /// Number of pre-smoothing and post-smoothing sweeps per level (default `1`).
    pub sweeps: usize,
    /// Smoother applied at every non-coarse level.
    pub smoother: AmgSmoother,
    /// Whether to apply one damped Jacobi smoothing step to the tentative prolongator `P_0`.
    pub smooth_prolongator: bool,
    /// Upper bound on points merged into a single aggregate for [`AmgCoarsening::Greedy`] (default `27`).
    pub max_aggregate_size: usize,
    /// Multigrid cycle type (`V`, `W`, or `K`; default [`AmgCycle::V`]).
    pub cycle: AmgCycle,
    /// Aggregation strategy (`Greedy` or `Pairwise`; default [`AmgCoarsening::Greedy`]).
    pub coarsening: AmgCoarsening,
}

impl Default for AmgParams {
    fn default() -> Self {
        Self {
            block_size: 1,
            auto_block_size: false,
            strength_threshold: 0.08,
            max_levels: 20,
            coarse_size: 128,
            sweeps: 1,
            smoother: AmgSmoother::SymmetricGaussSeidel,
            smooth_prolongator: true,
            max_aggregate_size: 27,
            cycle: AmgCycle::V,
            coarsening: AmgCoarsening::Greedy,
        }
    }
}

impl AmgParams {
    /// Returns default SA-AMG parameters configured for `block_size` DOFs per node.
    #[inline]
    pub fn with_block_size(block_size: usize) -> Self {
        Self {
            block_size,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
enum LevelSmoother {
    SymmetricGaussSeidel {
        diag_pos: Vec<usize>,
        inv_diag: Vec<f64>,
    },
    /// Single-thread nodal block Symmetric Gauss-Seidel inverting each `b x b` diagonal block.
    BlockSgs {
        block_size: usize,
        inv_blocks: Vec<f64>,
    },
    /// Parallel `l1`-Hybrid Symmetric Gauss-Seidel (Baker, Falgout, Kolev & Yang 2011, Eq. 3.5).
    ///
    /// Applies block-independent forward/backward Gauss-Seidel on NNZ-balanced row partitions with
    /// `0.5 * off_l1` diagonal compensation so `2 M - A` remains strictly SPD and the V-cycle stays
    /// symmetric for PCG.
    HybridSgs {
        ranges: Vec<(usize, usize)>,
        diag_pos: Vec<usize>,
        shift: Vec<f64>,
        inv_diag_hat: Vec<f64>,
    },
    /// Parallel nodal block `l1`-Hybrid Symmetric Gauss-Seidel (Baker et al. 2011, Eq. 3.5) with
    /// block-aligned row partitions so no `b x b` nodal block is split across thread boundaries.
    BlockHybridSgs {
        block_size: usize,
        ranges: Vec<(usize, usize)>,
        shift: Vec<f64>,
        inv_blocks: Vec<f64>,
    },
    L1Jacobi {
        inv_l1_diag: Vec<f64>,
    },
    Chebyshev {
        degree: usize,
        inv_diag: Vec<f64>,
        lambda_min: f64,
        lambda_max: f64,
    },
}

#[derive(Clone, Debug)]
enum CoarseSolver {
    /// Exact dense Cholesky factor `L` (lower-triangular, column-major) from `lapack::dpotrf`.
    DenseCholesky { n: usize, l_factor: Vec<f64> },
    /// Exact dense LU factors with partial pivoting from `lapack::dgetrf`.
    DenseLu { n: usize, lu: Vec<f64>, ipiv: Vec<usize> },
    /// Fallback SSOR iterations if coarsening stalled above dense threshold.
    FallbackSsor { ssor: SsorPrecond, iters: usize },
}

#[derive(Clone, Debug)]
struct AmgLevel {
    /// Level operator (`None` on finest level 0 to avoid duplicating the caller's matrix `A`).
    a: Option<CsrMatrix>,
    /// Prolongation operator `P: n_coarse -> n_fine`.
    p: CsrMatrix,
    /// Restriction operator `R = P^T: n_fine -> n_coarse`.
    p_t: CsrMatrix,
    /// Level smoother.
    smoother: LevelSmoother,
    /// Dimension of this level.
    n: usize,
}

/// Precomputed Smoothed-Aggregation AMG hierarchy.
#[derive(Clone, Debug)]
pub(crate) struct AmgPrecond {
    levels: Vec<AmgLevel>,
    coarse_a: Option<CsrMatrix>,
    coarse_solver: CoarseSolver,
    sweeps: usize,
    cycle: AmgCycle,
    total_nnz: usize,
    scratch_size: usize,
}

impl AmgPrecond {
    /// Builds the SA-AMG hierarchy for `a` using up to `threads` scoped threads.
    pub(crate) fn setup(a: &CsrMatrix, params: AmgParams, threads: usize) -> Result<Self> {
        if !params.auto_block_size && params.block_size == 0 {
            return Err(Error::InvalidConfig("AMG block_size must be >= 1"));
        }
        if !params.strength_threshold.is_finite() || params.strength_threshold < 0.0 || params.strength_threshold >= 1.0 {
            return Err(Error::InvalidConfig("AMG strength_threshold must be in [0, 1)"));
        }
        if params.max_levels == 0 {
            return Err(Error::InvalidConfig("AMG max_levels must be >= 1"));
        }
        if params.sweeps == 0 {
            return Err(Error::InvalidConfig("AMG sweeps must be >= 1"));
        }
        if let AmgSmoother::Chebyshev { degree } = params.smoother {
            if degree == 0 || degree > 8 {
                return Err(Error::InvalidConfig("AMG Chebyshev degree must be in 1..=8"));
            }
        }

        let n0 = a.nrows;
        let requested_bs = if params.auto_block_size {
            a.detect_block_size()
        } else {
            params.block_size
        };
        let block_size = if requested_bs > 0 && n0 % requested_bs == 0 { requested_bs } else { 1 };
        let mut levels: Vec<AmgLevel> = Vec::new();
        let mut current_owned: Option<CsrMatrix> = None;
        let mut total_nnz = 0usize;

        for level_idx in 0..params.max_levels.saturating_sub(1) {
            let cur_a = current_owned.as_ref().unwrap_or(a);
            let n = cur_a.nrows;
            if n <= params.coarse_size {
                break;
            }

            let cur_bs = if n % block_size == 0 { block_size } else { 1 };
            let theta_level = if params.coarsening == AmgCoarsening::Pairwise && level_idx >= 1 {
                params.strength_threshold * 0.65_f64.powi(level_idx as i32)
            } else {
                params.strength_threshold
            };

            let strength = build_strength_graph(cur_a, cur_bs, theta_level, threads);
            let (agg, n_agg) = match params.coarsening {
                AmgCoarsening::Greedy => aggregate_points_greedy(&strength, params.max_aggregate_size.max(2)),
                AmgCoarsening::Pairwise => aggregate_points_pairwise(&strength),
            };
            let n_coarse = n_agg * cur_bs;

            // Stop coarsening if aggregation cannot meaningfully shrink the problem.
            if n_coarse == 0 || n_coarse >= n || (n_coarse * 100 > n * 85 && n > params.coarse_size) {
                break;
            }

            let p = build_prolongator(cur_a, &strength, &agg, n_agg, cur_bs, params.smooth_prolongator, threads);
            let p_t = p.transpose();
            let smoother = build_level_smoother(cur_a, params.smoother, cur_bs, threads)?;

            // Galerkin coarse operator: A_c = P^T * (A * P).
            let ap = spmm_csr_par(cur_a, &p, threads);
            let a_coarse = spmm_csr_par(&p_t, &ap, threads);

            total_nnz += p.nnz() + p_t.nnz();
            if level_idx > 0 {
                total_nnz += cur_a.nnz();
            }

            levels.push(AmgLevel {
                a: current_owned.take(),
                p,
                p_t,
                smoother,
                n,
            });
            current_owned = Some(a_coarse);
        }

        let coarsest_a_ref = current_owned.as_ref().unwrap_or(a);
        let coarse_solver = build_coarse_solver(coarsest_a_ref, params.coarse_size.max(256))?;

        if let Some(ref ca) = current_owned {
            total_nnz += ca.nnz();
        }
        total_nnz += match &coarse_solver {
            CoarseSolver::DenseCholesky { l_factor, .. } => l_factor.len(),
            CoarseSolver::DenseLu { lu, .. } => lu.len(),
            CoarseSolver::FallbackSsor { ssor, .. } => ssor.nnz(),
        };

        // Precompute exact scratch size for zero-allocation V/W/K cycles.
        let mut scratch_size = 0usize;
        let num_levels = levels.len();
        for (l, lvl) in levels.iter().enumerate() {
            let nc = lvl.p.ncols;
            scratch_size += 2 * lvl.n + 2 * nc; // r_buf + tmp_buf + b_coarse + x_coarse
            if l + 1 < num_levels {
                match params.cycle {
                    AmgCycle::V => {}
                    AmgCycle::W => scratch_size += 2 * nc, // r_c + e_c
                    AmgCycle::K => scratch_size += 4 * nc, // z1 + q1 + rc + z2
                }
            }
        }

        Ok(Self {
            levels,
            coarse_a: current_owned,
            coarse_solver,
            sweeps: params.sweeps,
            cycle: params.cycle,
            total_nnz,
            scratch_size,
        })
    }

    /// Exposes hierarchy prolongators to unit tests for partition-of-unity verification.
    #[cfg(test)]
    pub(crate) fn prolongators(&self) -> Vec<&CsrMatrix> {
        self.levels.iter().map(|l| &l.p).collect()
    }

    fn run_cycle(&self, a0: &CsrMatrix, level: usize, b: &[f64], x: &mut [f64], scratch: &mut [f64], threads: usize) {
        if level == self.levels.len() {
            let a_c = self.coarse_a.as_ref().unwrap_or(a0);
            solve_coarse(&self.coarse_solver, a_c, b, x);
            return;
        }

        let lvl = &self.levels[level];
        let a = lvl.a.as_ref().unwrap_or(a0);
        let n = lvl.n;
        let nc = lvl.p.ncols;

        // Partition scratch deterministically for this level and deeper levels.
        let (r_buf, rest) = scratch.split_at_mut(n);
        let (tmp_buf, rest) = rest.split_at_mut(n);
        let (b_coarse, rest) = rest.split_at_mut(nc);
        let (x_coarse, rest) = rest.split_at_mut(nc);

        // Pre-smoothing starting from x = 0.
        x.fill(0.0);
        apply_pre_smooth(&lvl.smoother, a, b, x, self.sweeps, true, tmp_buf, threads);

        // Compute residual r = b - A x and restrict b_c = P^T r.
        a.residual_par(b, x, r_buf, threads);
        lvl.p_t.spmv_par(r_buf, b_coarse, threads);

        // Recursive coarse-grid correction (V, W, or 2-iteration K-cycle).
        if level + 1 < self.levels.len() {
            let a_c = self.levels[level + 1].a.as_ref().expect("coarse level operator must exist");
            match self.cycle {
                AmgCycle::V => {
                    self.run_cycle(a0, level + 1, b_coarse, x_coarse, rest, threads);
                }
                AmgCycle::W => {
                    let (rc_buf, rest) = rest.split_at_mut(nc);
                    let (ec_buf, deeper_scratch) = rest.split_at_mut(nc);
                    // Visit 1: x_c = B_c b_c.
                    self.run_cycle(a0, level + 1, b_coarse, x_coarse, deeper_scratch, threads);
                    // Visit 2: x_c += B_c (b_c - A_c x_c) — symmetric operator (2 B_c - B_c A_c B_c).
                    a_c.residual_par(b_coarse, x_coarse, rc_buf, threads);
                    self.run_cycle(a0, level + 1, rc_buf, ec_buf, deeper_scratch, threads);
                    axpy_par(1.0, ec_buf, x_coarse, threads);
                }
                AmgCycle::K => {
                    // 2-iteration FCG(1) K-cycle (Notay & Vassilevski 2008).
                    let (z1_buf, rest) = rest.split_at_mut(nc);
                    let (q1_buf, rest) = rest.split_at_mut(nc);
                    let (rc_buf, rest) = rest.split_at_mut(nc);
                    let (z2_buf, deeper_scratch) = rest.split_at_mut(nc);

                    self.run_cycle(a0, level + 1, b_coarse, z1_buf, deeper_scratch, threads);
                    a_c.spmv_par(z1_buf, q1_buf, threads);
                    let pq1 = dot_par(z1_buf, q1_buf, threads);
                    let rz1 = dot_par(b_coarse, z1_buf, threads);
                    if !pq1.is_finite() || pq1 <= 0.0 || !rz1.is_finite() {
                        x_coarse.copy_from_slice(z1_buf);
                    } else {
                        let alpha1 = rz1 / pq1;
                        for i in 0..nc {
                            x_coarse[i] = alpha1 * z1_buf[i];
                            rc_buf[i] = b_coarse[i] - alpha1 * q1_buf[i];
                        }
                        let rc_norm = norm2_par(rc_buf, threads);
                        let bc_norm = norm2_par(b_coarse, threads);
                        if rc_norm > 0.25 * bc_norm {
                            self.run_cycle(a0, level + 1, rc_buf, z2_buf, deeper_scratch, threads);
                            let beta = -dot_par(z2_buf, q1_buf, threads) / pq1;
                            let rz2 = dot_par(rc_buf, z2_buf, threads);
                            let rp2 = if beta.is_finite() {
                                rz2 + beta * dot_par(rc_buf, z1_buf, threads)
                            } else {
                                -1.0
                            };
                            let use_p2 = beta.is_finite() && rp2 > 0.0;
                            if use_p2 {
                                axpy_par(beta, z1_buf, z2_buf, threads);
                            }
                            // Reuse q1_buf for q2 = A_c p2.
                            a_c.spmv_par(z2_buf, q1_buf, threads);
                            let pq2 = dot_par(z2_buf, q1_buf, threads);
                            let rp_use = if use_p2 { dot_par(rc_buf, z2_buf, threads) } else { rz2 };
                            if pq2.is_finite() && pq2 > 0.0 && rp_use.is_finite() {
                                let alpha2 = rp_use / pq2;
                                axpy_par(alpha2, z2_buf, x_coarse, threads);
                            }
                        }
                    }
                }
            }
        } else {
            self.run_cycle(a0, level + 1, b_coarse, x_coarse, rest, threads);
        }

        // Prolongate correction: x += P x_c.
        lvl.p.spmv_par(x_coarse, tmp_buf, threads);
        axpy_par(1.0, tmp_buf, x, threads);

        // Post-smoothing (adjoint of pre-smoothing so V/W cycles are symmetric).
        apply_post_smooth(&lvl.smoother, a, b, x, self.sweeps, tmp_buf, threads);
    }
}

impl PrecondOp for AmgPrecond {
    fn apply(&self, a: &CsrMatrix, r: &[f64], z: &mut [f64], scratch: &mut [f64], threads: usize) {
        self.run_cycle(a, 0, r, z, scratch, threads);
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.total_nnz
    }

    #[inline]
    fn amg_levels(&self) -> usize {
        self.levels.len() + 1
    }

    #[inline]
    fn scratch_len(&self) -> usize {
        self.scratch_size
    }
}

/// Point-level strength-of-connection graph (undirected symmetric CSR adjacency).
struct StrengthGraph {
    n_pts: usize,
    row_ptr: Vec<usize>,
    neighbors: Vec<usize>,
    weights: Vec<f64>,
}

/// Builds the point-level strength-of-connection graph using scalar magnitudes (`b == 1`)
/// or block Frobenius norms (`b > 1`), parallelized deterministically across point chunks.
fn build_strength_graph(a: &CsrMatrix, b: usize, theta: f64, threads: usize) -> StrengthGraph {
    let n = a.nrows;
    let n_pts = n / b;
    let nt = effective_threads_for_nnz(a.nnz(), threads).min(n_pts.max(1));
    let pt_ranges = aligned_ranges(n_pts, nt, 1);

    let parts: Vec<(Vec<usize>, Vec<usize>, Vec<f64>)> = if b == 1 {
        let diag = a.extract_diagonal();
        let sqrt_diag: Vec<f64> = diag.iter().map(|&d| d.abs().sqrt()).collect();
        par_map_ranges(&pt_ranges, |r0, r1| {
            let mut row_lens = Vec::with_capacity(r1 - r0);
            let mut neighbors = Vec::new();
            let mut weights = Vec::new();
            for i in r0..r1 {
                let before = neighbors.len();
                let sdi = sqrt_diag[i];
                if sdi > 0.0 {
                    let start = a.row_ptr[i];
                    let end = a.row_ptr[i + 1];
                    for k in start..end {
                        let j = a.col_idx[k] as usize;
                        if j == i {
                            continue;
                        }
                        let denom = sdi * sqrt_diag[j];
                        if denom > 0.0 {
                            let w = a.values[k].abs() / denom;
                            if w >= theta {
                                neighbors.push(j);
                                weights.push(w);
                            }
                        }
                    }
                }
                row_lens.push(neighbors.len() - before);
            }
            (row_lens, neighbors, weights)
        })
    } else {
        // Compute Frobenius norm of every b x b diagonal block.
        let mut sqrt_diag = vec![0.0f64; n_pts];
        par_chunks_mut_ranges(&mut sqrt_diag, &pt_ranges, |_idx, p0, p1, sd_chunk| {
            let mut blk = vec![0.0f64; b * b];
            for pt in p0..p1 {
                extract_dense_diag_block(a, pt * b, b, &mut blk);
                let sq: f64 = blk.iter().map(|&v| v * v).sum();
                sd_chunk[pt - p0] = sq.sqrt().sqrt();
            }
        });
        let sqrt_diag_ref = &sqrt_diag;

        par_map_ranges(&pt_ranges, |p0, p1| {
            let mut row_lens = Vec::with_capacity(p1 - p0);
            let mut neighbors = Vec::new();
            let mut weights = Vec::new();
            let mut marker = vec![usize::MAX; n_pts];
            let mut off_sq = vec![0.0f64; n_pts];
            let mut active: Vec<usize> = Vec::new();

            for pt_i in p0..p1 {
                let before = neighbors.len();
                let sdi = sqrt_diag_ref[pt_i];
                if sdi > 0.0 {
                    active.clear();
                    for d in 0..b {
                        let row = pt_i * b + d;
                        let start = a.row_ptr[row];
                        let end = a.row_ptr[row + 1];
                        for k in start..end {
                            let col = a.col_idx[k] as usize;
                            let pt_j = col / b;
                            if pt_j == pt_i {
                                continue;
                            }
                            let v2 = a.values[k] * a.values[k];
                            if marker[pt_j] != pt_i {
                                marker[pt_j] = pt_i;
                                active.push(pt_j);
                                off_sq[pt_j] = v2;
                            } else {
                                off_sq[pt_j] += v2;
                            }
                        }
                    }
                    active.sort_unstable();
                    for &pt_j in &active {
                        let denom = sdi * sqrt_diag_ref[pt_j];
                        if denom > 0.0 {
                            let w = off_sq[pt_j].sqrt() / denom;
                            if w >= theta {
                                neighbors.push(pt_j);
                                weights.push(w);
                            }
                        }
                    }
                }
                row_lens.push(neighbors.len() - before);
            }
            (row_lens, neighbors, weights)
        })
    };

    let total_edges: usize = parts.iter().map(|p| p.1.len()).sum();
    let mut row_ptr = Vec::with_capacity(n_pts + 1);
    let mut neighbors = Vec::with_capacity(total_edges);
    let mut weights = Vec::with_capacity(total_edges);
    row_ptr.push(0);
    for (row_lens, nb, wt) in parts {
        let mut offset = neighbors.len();
        for len in row_lens {
            offset += len;
            row_ptr.push(offset);
        }
        neighbors.extend_from_slice(&nb);
        weights.extend_from_slice(&wt);
    }

    StrengthGraph {
        n_pts,
        row_ptr,
        neighbors,
        weights,
    }
}

const UNAGGREGATED: usize = usize::MAX;

/// Deterministic 3-phase greedy standard aggregation (Vaněk, Mandel & Brezina 1996, Algorithm 1).
fn aggregate_points_greedy(graph: &StrengthGraph, max_agg_size: usize) -> (Vec<usize>, usize) {
    let n_pts = graph.n_pts;
    let mut agg = vec![UNAGGREGATED; n_pts];
    let mut agg_sizes: Vec<usize> = Vec::new();
    let mut cand: Vec<(usize, f64)> = Vec::new();

    // Phase 1: Form seed aggregates from unaggregated points whose entire strong neighborhood is free.
    for i in 0..n_pts {
        if agg[i] != UNAGGREGATED {
            continue;
        }
        let start = graph.row_ptr[i];
        let end = graph.row_ptr[i + 1];
        if start == end {
            continue; // Isolated / Dirichlet node: stays unaggregated.
        }
        let mut all_free = true;
        for k in start..end {
            if agg[graph.neighbors[k]] != UNAGGREGATED {
                all_free = false;
                break;
            }
        }
        if all_free {
            let aid = agg_sizes.len();
            agg[i] = aid;
            let mut sz = 1usize;
            if end - start < max_agg_size {
                for k in start..end {
                    agg[graph.neighbors[k]] = aid;
                    sz += 1;
                }
            } else {
                cand.clear();
                for k in start..end {
                    cand.push((graph.neighbors[k], graph.weights[k]));
                }
                cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for &(nb, _) in cand.iter().take(max_agg_size - 1) {
                    agg[nb] = aid;
                    sz += 1;
                }
            }
            agg_sizes.push(sz);
        }
    }

    // Phase 2: Attach remaining unaggregated points to their strongest neighboring aggregate.
    for i in 0..n_pts {
        if agg[i] != UNAGGREGATED {
            continue;
        }
        let start = graph.row_ptr[i];
        let end = graph.row_ptr[i + 1];
        if start == end {
            continue;
        }
        let mut best_aid = UNAGGREGATED;
        let mut best_w = -1.0f64;
        for k in start..end {
            let nb = graph.neighbors[k];
            let aid = agg[nb];
            if aid != UNAGGREGATED && agg_sizes[aid] < max_agg_size {
                let w = graph.weights[k];
                if w > best_w || (w == best_w && aid < best_aid) {
                    best_w = w;
                    best_aid = aid;
                }
            }
        }
        if best_aid != UNAGGREGATED {
            agg[i] = best_aid;
            agg_sizes[best_aid] += 1;
        }
    }

    // Phase 3: Group any remaining unaggregated non-isolated points into new aggregates.
    for i in 0..n_pts {
        if agg[i] != UNAGGREGATED {
            continue;
        }
        let start = graph.row_ptr[i];
        let end = graph.row_ptr[i + 1];
        if start == end {
            continue;
        }
        let aid = agg_sizes.len();
        agg[i] = aid;
        let mut sz = 1usize;
        for k in start..end {
            if sz >= max_agg_size {
                break;
            }
            let nb = graph.neighbors[k];
            if agg[nb] == UNAGGREGATED {
                agg[nb] = aid;
                sz += 1;
            }
        }
        agg_sizes.push(sz);
    }

    (agg, agg_sizes.len())
}

/// Deterministic multi-pass heavy-edge pairwise aggregation (Notay 2010, *ETNA* 37:123–146).
///
/// Runs 2 passes (aggregate size `<= 4`) when `avg_strong_deg < 12` (2D-like stencils) and 3 passes
/// (aggregate size `<= 8`) when `avg_strong_deg >= 12` (3D Hex8/Tet10 stencils), forming compact
/// box-like aggregates with low rotational interpolation error.
fn aggregate_points_pairwise(graph: &StrengthGraph) -> (Vec<usize>, usize) {
    let n_pts = graph.n_pts;
    if n_pts == 0 {
        return (Vec::new(), 0);
    }

    let mut active_pts = 0usize;
    for i in 0..n_pts {
        if graph.row_ptr[i + 1] > graph.row_ptr[i] {
            active_pts += 1;
        }
    }
    let avg_strong_deg = (graph.neighbors.len() as f64) / (active_pts.max(1) as f64);
    let num_passes = if avg_strong_deg >= 12.0 { 3usize } else { 2usize };

    // Pass 0 drops isolated/Dirichlet points (UNAGGREGATED); subsequent passes keep all aggregates.
    let (mut total_agg, mut n_cur) = pairwise_match_pass(graph, true);
    if num_passes <= 1 || n_cur <= 1 {
        return (total_agg, n_cur);
    }

    let mut cur_graph = coarsen_strength_graph(graph, &total_agg, n_cur);
    for pass in 1..num_passes {
        let (pass_agg, n_next) = pairwise_match_pass(&cur_graph, false);
        if n_next == 0 || n_next >= n_cur {
            break;
        }
        for slot in &mut total_agg {
            if *slot != UNAGGREGATED {
                *slot = pass_agg[*slot];
            }
        }
        n_cur = n_next;
        if pass + 1 < num_passes && n_cur > 1 {
            cur_graph = coarsen_strength_graph(&cur_graph, &pass_agg, n_cur);
        }
    }

    (total_agg, n_cur)
}

/// Single deterministic heavy-edge pairwise matching pass visiting vertices in ascending degree order.
fn pairwise_match_pass(graph: &StrengthGraph, drop_isolated: bool) -> (Vec<usize>, usize) {
    let n = graph.n_pts;
    let mut agg = vec![UNAGGREGATED; n];
    let mut deg = vec![0usize; n];
    for i in 0..n {
        deg[i] = graph.row_ptr[i + 1] - graph.row_ptr[i];
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| (deg[i], i));

    let mut n_agg = 0usize;
    for &i in &order {
        if agg[i] != UNAGGREGATED {
            continue;
        }
        let start = graph.row_ptr[i];
        let end = graph.row_ptr[i + 1];
        if start == end {
            if !drop_isolated {
                agg[i] = n_agg;
                n_agg += 1;
            }
            continue;
        }

        let mut best_j = UNAGGREGATED;
        let mut best_w = -1.0f64;
        let mut best_deg = usize::MAX;
        for k in start..end {
            let j = graph.neighbors[k];
            if agg[j] != UNAGGREGATED || j == i {
                continue;
            }
            let w = graph.weights[k];
            let dj = deg[j];
            let better = if w > best_w {
                true
            } else if w == best_w {
                dj < best_deg || (dj == best_deg && j < best_j)
            } else {
                false
            };
            if better {
                best_w = w;
                best_j = j;
                best_deg = dj;
            }
        }

        let aid = n_agg;
        n_agg += 1;
        agg[i] = aid;
        if best_j != UNAGGREGATED {
            agg[best_j] = aid;
        }
    }

    (agg, n_agg)
}

/// Coarsens a `StrengthGraph` onto aggregates `agg[u] -> 0..n_new` by summing inter-aggregate weights.
fn coarsen_strength_graph(graph: &StrengthGraph, agg: &[usize], n_new: usize) -> StrengthGraph {
    let n = graph.n_pts;
    let mut counts = vec![0usize; n_new];
    for &aid in agg {
        if aid != UNAGGREGATED {
            counts[aid] += 1;
        }
    }
    let mut mem_ptr = vec![0usize; n_new + 1];
    for a in 0..n_new {
        mem_ptr[a + 1] = mem_ptr[a] + counts[a];
    }
    let mut cursor = mem_ptr[..n_new].to_vec();
    let mut members = vec![0usize; mem_ptr[n_new]];
    for (u, &aid) in agg.iter().enumerate() {
        if aid != UNAGGREGATED {
            members[cursor[aid]] = u;
            cursor[aid] += 1;
        }
    }

    let mut row_ptr = Vec::with_capacity(n_new + 1);
    let mut neighbors = Vec::with_capacity(graph.neighbors.len() / 2);
    let mut weights = Vec::with_capacity(graph.weights.len() / 2);
    row_ptr.push(0);

    let mut marker = vec![usize::MAX; n_new];
    let mut acc = vec![0.0f64; n_new];
    let mut active: Vec<usize> = Vec::new();

    for a in 0..n_new {
        active.clear();
        for &u in &members[mem_ptr[a]..mem_ptr[a + 1]] {
            let start = graph.row_ptr[u];
            let end = graph.row_ptr[u + 1];
            for k in start..end {
                let b = agg[graph.neighbors[k]];
                if b == UNAGGREGATED || b == a {
                    continue;
                }
                if marker[b] != a {
                    marker[b] = a;
                    active.push(b);
                    acc[b] = graph.weights[k];
                } else {
                    acc[b] += graph.weights[k];
                }
            }
        }
        active.sort_unstable();
        for &b in &active {
            neighbors.push(b);
            weights.push(acc[b]);
        }
        row_ptr.push(neighbors.len());
    }

    let _ = n;
    StrengthGraph {
        n_pts: n_new,
        row_ptr,
        neighbors,
        weights,
    }
}

/// Builds the tentative or smoothed prolongator `P` (`n x (n_agg * b)`).
///
/// Uses unit aggregate scaling (`agg_scale = 1.0` for all non-empty aggregates) so both `P_0`
/// and smoothed `P = (I - omega D_b^{-1} A_f) P_0` form an exact partition of unity across
/// every level, preserving constant/translation rigid-body modes `1_l \otimes e_d` identically
/// on all levels `l = 0..L`.
fn build_prolongator(
    a: &CsrMatrix,
    strength: &StrengthGraph,
    agg: &[usize],
    n_agg: usize,
    b: usize,
    smooth_prolongator: bool,
    threads: usize,
) -> CsrMatrix {
    let n = a.nrows;
    let n_pts = strength.n_pts;
    let n_coarse = n_agg * b;

    // Exact partition of unity: 1.0 for every non-empty aggregate, 0.0 if empty.
    let mut agg_counts = vec![0usize; n_agg];
    for &aid in agg {
        if aid != UNAGGREGATED {
            agg_counts[aid] += 1;
        }
    }
    let agg_scale: Vec<f64> = agg_counts.iter().map(|&cnt| if cnt > 0 { 1.0 } else { 0.0 }).collect();

    if !smooth_prolongator {
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        row_ptr.push(0);
        for pt in 0..n_pts {
            let aid = agg[pt];
            for d in 0..b {
                if aid != UNAGGREGATED {
                    col_idx.push((aid * b + d) as u32);
                    values.push(agg_scale[aid]);
                }
                row_ptr.push(col_idx.len());
            }
        }
        return CsrMatrix {
            nrows: n,
            ncols: n_coarse,
            row_ptr,
            col_idx,
            values,
        };
    }

    // Precompute inverse diagonal blocks D_b^{-1} (falling back to scalar inverse if a block is singular).
    let bs2 = b * b;
    let mut inv_d_blocks = vec![0.0f64; n_pts * bs2];
    let mut blk = vec![0.0f64; bs2];
    for pt in 0..n_pts {
        extract_dense_diag_block(a, pt * b, b, &mut blk);
        let dst = &mut inv_d_blocks[pt * bs2..(pt + 1) * bs2];
        if invert_small_row_major(&blk, b, dst).is_err() {
            dst.fill(0.0);
            for d in 0..b {
                let diag_v = blk[d * b + d];
                dst[d * b + d] = if diag_v != 0.0 && diag_v.is_finite() { 1.0 / diag_v } else { 0.0 };
            }
        }
    }

    // Estimate spectral radius rho(D_b^{-1} A) via deterministic power iteration.
    let rho = estimate_spectral_radius(a, &inv_d_blocks, b, threads);
    let omega = if rho > 0.0 && rho.is_finite() { (4.0 / 3.0) / (1.05 * rho) } else { 0.0 };

    // Build P = (I - omega D_b^{-1} A_f) P_0 point-by-point (parallelized over point chunks).
    let nt = effective_threads_for_nnz(a.nnz(), threads).min(n_pts.max(1));
    let pt_ranges = aligned_ranges(n_pts, nt, 1);
    let parts: Vec<(Vec<usize>, Vec<u32>, Vec<f64>)> = par_map_ranges(&pt_ranges, |pt0, pt1| {
        let rows_in_chunk = (pt1 - pt0) * b;
        let mut row_lens = Vec::with_capacity(rows_in_chunk);
        let mut col_idx: Vec<u32> = Vec::with_capacity(rows_in_chunk * 4);
        let mut values: Vec<f64> = Vec::with_capacity(rows_in_chunk * 4);

        let mut agg_marker = vec![usize::MAX; n_agg];
        let mut active_aggs: Vec<usize> = Vec::new();
        let mut ap0_blocks: Vec<f64> = Vec::new();
        let mut agg_slot = vec![0usize; n_agg];
        let mut strong_marker = vec![usize::MAX; n_pts];
        let mut order: Vec<(usize, usize)> = Vec::new();

        for pt_i in pt0..pt1 {
            let aid_i = agg[pt_i];
            if aid_i == UNAGGREGATED {
                row_lens.extend(core::iter::repeat_n(0, b));
                continue;
            }

            let s_start = strength.row_ptr[pt_i];
            let s_end = strength.row_ptr[pt_i + 1];
            for k in s_start..s_end {
                strong_marker[strength.neighbors[k]] = pt_i;
            }

            active_aggs.clear();
            ap0_blocks.clear();

            agg_marker[aid_i] = pt_i;
            agg_slot[aid_i] = 0;
            active_aggs.push(aid_i);
            ap0_blocks.resize(bs2, 0.0);

            for r_loc in 0..b {
                let row = pt_i * b + r_loc;
                let start = a.row_ptr[row];
                let end = a.row_ptr[row + 1];
                for k in start..end {
                    let col = a.col_idx[k] as usize;
                    let pt_j = col / b;
                    let c_loc = col % b;
                    let val = a.values[k];

                    let is_strong_or_self = pt_j == pt_i || strong_marker[pt_j] == pt_i || agg[pt_j] == UNAGGREGATED;
                    let target_aid = if is_strong_or_self { agg[pt_j] } else { aid_i };
                    if target_aid == UNAGGREGATED {
                        continue;
                    }
                    let slot = if agg_marker[target_aid] != pt_i {
                        let s = active_aggs.len();
                        agg_marker[target_aid] = pt_i;
                        agg_slot[target_aid] = s;
                        active_aggs.push(target_aid);
                        ap0_blocks.resize((s + 1) * bs2, 0.0);
                        s
                    } else {
                        agg_slot[target_aid]
                    };

                    ap0_blocks[slot * bs2 + r_loc * b + c_loc] += val * agg_scale[target_aid];
                }
            }

            order.clear();
            order.extend(active_aggs.iter().copied().enumerate().map(|(slot, aid)| (aid, slot)));
            order.sort_unstable_by_key(|&(aid, _)| aid);

            let inv_d = &inv_d_blocks[pt_i * bs2..(pt_i + 1) * bs2];
            for r_loc in 0..b {
                let before = col_idx.len();
                for &(aid, slot) in &order {
                    let blk_ap = &ap0_blocks[slot * bs2..(slot + 1) * bs2];
                    for c_loc in 0..b {
                        let mut d_inv_ap = 0.0;
                        for m in 0..b {
                            d_inv_ap += inv_d[r_loc * b + m] * blk_ap[m * b + c_loc];
                        }
                        let mut p_val = -omega * d_inv_ap;
                        if aid == aid_i && r_loc == c_loc {
                            p_val += agg_scale[aid_i];
                        }
                        if p_val != 0.0 {
                            col_idx.push((aid * b + c_loc) as u32);
                            values.push(p_val);
                        }
                    }
                }
                row_lens.push(col_idx.len() - before);
            }
        }

        (row_lens, col_idx, values)
    });

    let total_nnz: usize = parts.iter().map(|p| p.1.len()).sum();
    let mut row_ptr = Vec::with_capacity(n + 1);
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
        nrows: n,
        ncols: n_coarse,
        row_ptr,
        col_idx,
        values,
    }
}

/// Estimates the largest eigenvalue magnitude of `D_b^{-1} A` using 8 deterministic power iterations.
fn estimate_spectral_radius(a: &CsrMatrix, inv_d_blocks: &[f64], b: usize, threads: usize) -> f64 {
    let n = a.nrows;
    if n == 0 {
        return 1.0;
    }
    let n_pts = n / b;
    let bs2 = b * b;

    let mut v = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for vi in &mut v {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f64) / ((1u64 << 31) as f64);
        *vi = 2.0 * u - 1.0;
    }
    let nrm = norm2(&v);
    if nrm == 0.0 {
        return 1.0;
    }
    for vi in &mut v {
        *vi /= nrm;
    }

    let mut rho = 1.0;
    for _ in 0..8 {
        a.spmv_par(&v, &mut w, threads);
        if b == 1 {
            for i in 0..n {
                w[i] *= inv_d_blocks[i];
            }
        } else {
            let mut tmp = [0.0f64; 8];
            for pt in 0..n_pts {
                let base = pt * b;
                let inv_d = &inv_d_blocks[pt * bs2..(pt + 1) * bs2];
                if b <= 8 {
                    for r in 0..b {
                        let mut sum = 0.0;
                        for c in 0..b {
                            sum += inv_d[r * b + c] * w[base + c];
                        }
                        tmp[r] = sum;
                    }
                    w[base..base + b].copy_from_slice(&tmp[..b]);
                } else {
                    let mut tvec = vec![0.0; b];
                    for r in 0..b {
                        let mut sum = 0.0;
                        for c in 0..b {
                            sum += inv_d[r * b + c] * w[base + c];
                        }
                        tvec[r] = sum;
                    }
                    w[base..base + b].copy_from_slice(&tvec);
                }
            }
        }
        let wn = norm2(&w);
        if wn == 0.0 || !wn.is_finite() {
            break;
        }
        rho = wn;
        let inv_wn = 1.0 / wn;
        for (vi, &wi) in v.iter_mut().zip(w.iter()) {
            *vi = wi * inv_wn;
        }
    }
    rho
}

fn build_level_smoother(a: &CsrMatrix, kind: AmgSmoother, cur_bs: usize, threads: usize) -> Result<LevelSmoother> {
    let n = a.nrows;
    match kind {
        AmgSmoother::SymmetricGaussSeidel => {
            let nt = effective_threads_for_nnz(a.nnz(), threads);
            let ranges = if nt > 1 {
                nnz_block_row_ranges(&a.row_ptr, cur_bs, nt)
            } else {
                vec![(0, n)]
            };

            // Try nodal block SGS / BlockHybridSgs whenever cur_bs > 1.
            if cur_bs > 1 && n > 0 && n % cur_bs == 0 {
                let n_pts = n / cur_bs;
                let bs2 = cur_bs * cur_bs;
                if ranges.len() > 1 {
                    let chunk_res: Vec<Result<(Vec<f64>, Vec<f64>)>> = par_map_ranges(&ranges, |r0, r1| {
                        let r0_u32 = r0 as u32;
                        let r1_u32 = r1 as u32;
                        let p0 = r0 / cur_bs;
                        let p1 = r1 / cur_bs;
                        let mut sh = vec![0.0f64; r1 - r0];
                        let mut inv_blks = vec![0.0f64; (p1 - p0) * bs2];
                        let mut blk = vec![0.0f64; bs2];
                        for pt in p0..p1 {
                            let base = pt * cur_bs;
                            extract_dense_diag_block(a, base, cur_bs, &mut blk);
                            for d in 0..cur_bs {
                                let row = base + d;
                                let mut off_l1 = 0.0f64;
                                for k in a.row_ptr[row]..a.row_ptr[row + 1] {
                                    let c = a.col_idx[k];
                                    if c < r0_u32 || c >= r1_u32 {
                                        off_l1 += a.values[k].abs();
                                    }
                                }
                                let diag_v = blk[d * cur_bs + d];
                                // Baker, Falgout, Kolev & Yang (2011), Eq. (3.5): delta = 0.5 * off_l1.
                                let delta = if diag_v >= 0.0 { 0.5 * off_l1 } else { -0.5 * off_l1 };
                                sh[row - r0] = delta;
                                blk[d * cur_bs + d] += delta;
                            }
                            let dst = &mut inv_blks[(pt - p0) * bs2..(pt - p0 + 1) * bs2];
                            invert_small_row_major(&blk, cur_bs, dst)?;
                        }
                        Ok((sh, inv_blks))
                    });
                    if chunk_res.iter().all(|r| r.is_ok()) {
                        let mut shift = Vec::with_capacity(n);
                        let mut inv_blocks = Vec::with_capacity(n_pts * bs2);
                        for item in chunk_res {
                            let (sh, ib) = item?;
                            shift.extend_from_slice(&sh);
                            inv_blocks.extend_from_slice(&ib);
                        }
                        return Ok(LevelSmoother::BlockHybridSgs {
                            block_size: cur_bs,
                            ranges,
                            shift,
                            inv_blocks,
                        });
                    }
                } else {
                    let mut inv_blocks = vec![0.0f64; n_pts * bs2];
                    let mut blk = vec![0.0f64; bs2];
                    let mut ok = true;
                    for pt in 0..n_pts {
                        extract_dense_diag_block(a, pt * cur_bs, cur_bs, &mut blk);
                        let dst = &mut inv_blocks[pt * bs2..(pt + 1) * bs2];
                        if invert_small_row_major(&blk, cur_bs, dst).is_err() {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        return Ok(LevelSmoother::BlockSgs {
                            block_size: cur_bs,
                            inv_blocks,
                        });
                    }
                }
            }

            // Point SGS / HybridSgs fallback.
            let raw_pos = a.find_diagonal_positions();
            let mut diag_pos = Vec::with_capacity(n);
            for pos_opt in raw_pos {
                let pos = pos_opt.ok_or(Error::SingularPreconditioner("missing diagonal entry in AMG smoother"))?;
                let d = a.values[pos];
                if d == 0.0 || !d.is_finite() {
                    return Err(Error::SingularPreconditioner("zero diagonal entry in AMG smoother"));
                }
                diag_pos.push(pos);
            }
            if ranges.len() > 1 {
                let diag_pos_ref = &diag_pos;
                let chunk_vals: Vec<(Vec<f64>, Vec<f64>)> = par_map_ranges(&ranges, |r0, r1| {
                    let r0_u32 = r0 as u32;
                    let r1_u32 = r1 as u32;
                    let mut sh = Vec::with_capacity(r1 - r0);
                    let mut idh = Vec::with_capacity(r1 - r0);
                    for i in r0..r1 {
                        let d = a.values[diag_pos_ref[i]];
                        let start = a.row_ptr[i];
                        let end = a.row_ptr[i + 1];
                        let mut off_l1 = 0.0;
                        for k in start..end {
                            let c = a.col_idx[k];
                            if c < r0_u32 || c >= r1_u32 {
                                off_l1 += a.values[k].abs();
                            }
                        }
                        // Baker, Falgout, Kolev & Yang (2011), Eq. (3.5): delta = 0.5 * off_l1.
                        let delta = if d > 0.0 { 0.5 * off_l1 } else { -0.5 * off_l1 };
                        sh.push(delta);
                        idh.push(1.0 / (d + delta));
                    }
                    (sh, idh)
                });
                let mut shift = Vec::with_capacity(n);
                let mut inv_diag_hat = Vec::with_capacity(n);
                for (sh, idh) in chunk_vals {
                    shift.extend_from_slice(&sh);
                    inv_diag_hat.extend_from_slice(&idh);
                }
                return Ok(LevelSmoother::HybridSgs {
                    ranges,
                    diag_pos,
                    shift,
                    inv_diag_hat,
                });
            }
            let mut inv_diag = Vec::with_capacity(n);
            for &pos in &diag_pos {
                inv_diag.push(1.0 / a.values[pos]);
            }
            Ok(LevelSmoother::SymmetricGaussSeidel { diag_pos, inv_diag })
        }
        AmgSmoother::L1Jacobi => {
            let mut inv_l1_diag = Vec::with_capacity(n);
            for i in 0..n {
                let start = a.row_ptr[i];
                let end = a.row_ptr[i + 1];
                let mut row_l1 = 0.0;
                for k in start..end {
                    row_l1 += a.values[k].abs();
                }
                if row_l1 == 0.0 || !row_l1.is_finite() {
                    return Err(Error::SingularPreconditioner("zero row in AMG l1-Jacobi smoother"));
                }
                inv_l1_diag.push(1.0 / row_l1);
            }
            Ok(LevelSmoother::L1Jacobi { inv_l1_diag })
        }
        AmgSmoother::Chebyshev { degree } => {
            let diag = a.extract_diagonal();
            let mut inv_diag = Vec::with_capacity(n);
            for d in diag {
                if d == 0.0 || !d.is_finite() {
                    return Err(Error::SingularPreconditioner("zero diagonal entry in AMG Chebyshev smoother"));
                }
                inv_diag.push(1.0 / d);
            }
            let rho = estimate_spectral_radius(a, &inv_diag, 1, threads);
            // Standard 3D SA-AMG Chebyshev spectrum [rho/16, 1.1*rho] (Adams et al. 2003).
            let lambda_max = 1.1 * rho.max(1.0e-12);
            let lambda_min = 0.0625 * rho.max(1.0e-12);
            Ok(LevelSmoother::Chebyshev {
                degree,
                inv_diag,
                lambda_min,
                lambda_max,
            })
        }
    }
}

#[inline]
fn apply_inv_block(inv_blk: &[f64], bs: usize, rhs: &[f64], dst: &mut [f64]) {
    match bs {
        2 => {
            let r0 = rhs[0];
            let r1 = rhs[1];
            dst[0] = inv_blk[0] * r0 + inv_blk[1] * r1;
            dst[1] = inv_blk[2] * r0 + inv_blk[3] * r1;
        }
        3 => {
            let r0 = rhs[0];
            let r1 = rhs[1];
            let r2 = rhs[2];
            dst[0] = inv_blk[0] * r0 + inv_blk[1] * r1 + inv_blk[2] * r2;
            dst[1] = inv_blk[3] * r0 + inv_blk[4] * r1 + inv_blk[5] * r2;
            dst[2] = inv_blk[6] * r0 + inv_blk[7] * r1 + inv_blk[8] * r2;
        }
        _ => {
            for r in 0..bs {
                let mut sum = 0.0;
                let row = &inv_blk[r * bs..(r + 1) * bs];
                for c in 0..bs {
                    sum += row[c] * rhs[c];
                }
                dst[r] = sum;
            }
        }
    }
}

fn apply_pre_smooth(
    smoother: &LevelSmoother,
    a: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    sweeps: usize,
    x_is_zero: bool,
    tmp: &mut [f64],
    threads: usize,
) {
    let n = a.nrows;
    match smoother {
        LevelSmoother::SymmetricGaussSeidel { diag_pos, inv_diag } => {
            let col_idx = &a.col_idx;
            let values = &a.values;
            for sweep in 0..sweeps {
                let skip_upper = x_is_zero && sweep == 0;
                for i in 0..n {
                    let start = a.row_ptr[i];
                    let end = a.row_ptr[i + 1];
                    let diag = diag_pos[i];
                    let mut sum = 0.0;
                    for k in start..diag {
                        sum += values[k] * x[col_idx[k] as usize];
                    }
                    if !skip_upper {
                        for k in (diag + 1)..end {
                            sum += values[k] * x[col_idx[k] as usize];
                        }
                    }
                    x[i] = (b[i] - sum) * inv_diag[i];
                }
            }
        }
        LevelSmoother::BlockSgs { block_size, inv_blocks } => {
            let bs = *block_size;
            let bs2 = bs * bs;
            let n_pts = n / bs;
            let col_idx = &a.col_idx;
            let values = &a.values;
            let mut rhs_stack = [0.0f64; 8];
            let mut rhs_heap = if bs > 8 { vec![0.0f64; bs] } else { Vec::new() };
            let rhs_buf: &mut [f64] = if bs <= 8 { &mut rhs_stack[..bs] } else { &mut rhs_heap };
            for sweep in 0..sweeps {
                let skip_upper = x_is_zero && sweep == 0;
                for pt in 0..n_pts {
                    let base = pt * bs;
                    let base_u32 = base as u32;
                    let end_u32 = (base + bs) as u32;
                    for d in 0..bs {
                        let row = base + d;
                        let mut sum = 0.0;
                        for k in a.row_ptr[row]..a.row_ptr[row + 1] {
                            let c = col_idx[k];
                            if c < base_u32 || (!skip_upper && c >= end_u32) {
                                sum += values[k] * x[c as usize];
                            }
                        }
                        rhs_buf[d] = b[row] - sum;
                    }
                    let inv_blk = &inv_blocks[pt * bs2..(pt + 1) * bs2];
                    apply_inv_block(inv_blk, bs, rhs_buf, &mut x[base..base + bs]);
                }
            }
        }
        LevelSmoother::HybridSgs {
            ranges,
            diag_pos,
            shift,
            inv_diag_hat,
        } => {
            let row_ptr = &a.row_ptr;
            let col_idx = &a.col_idx;
            let values = &a.values;
            for sweep in 0..sweeps {
                let skip_upper = x_is_zero && sweep == 0;
                if !skip_upper {
                    tmp.copy_from_slice(x);
                }
                let x_old: &[f64] = tmp;
                par_chunks_mut_ranges(x, ranges, |_idx, r0, r1, x_chunk| {
                    for i in r0..r1 {
                        let start = row_ptr[i];
                        let end = row_ptr[i + 1];
                        let diag = diag_pos[i];
                        let mut sum = 0.0;
                        for k in start..diag {
                            let c = col_idx[k] as usize;
                            if c >= r0 {
                                sum += values[k] * x_chunk[c - r0];
                            } else if !skip_upper {
                                sum += values[k] * x_old[c];
                            }
                        }
                        if !skip_upper {
                            for k in (diag + 1)..end {
                                sum += values[k] * x_old[col_idx[k] as usize];
                            }
                            x_chunk[i - r0] = (b[i] + shift[i] * x_old[i] - sum) * inv_diag_hat[i];
                        } else {
                            x_chunk[i - r0] = (b[i] - sum) * inv_diag_hat[i];
                        }
                    }
                });
            }
        }
        LevelSmoother::BlockHybridSgs {
            block_size,
            ranges,
            shift,
            inv_blocks,
        } => {
            let bs = *block_size;
            let bs2 = bs * bs;
            let row_ptr = &a.row_ptr;
            let col_idx = &a.col_idx;
            let values = &a.values;
            for sweep in 0..sweeps {
                let skip_upper = x_is_zero && sweep == 0;
                if !skip_upper {
                    tmp.copy_from_slice(x);
                }
                let x_old: &[f64] = tmp;
                par_chunks_mut_ranges(x, ranges, |_idx, r0, r1, x_chunk| {
                    let r0_u32 = r0 as u32;
                    let p0 = r0 / bs;
                    let p1 = r1 / bs;
                    let mut rhs_stack = [0.0f64; 8];
                    let mut rhs_heap = if bs > 8 { vec![0.0f64; bs] } else { Vec::new() };
                    let rhs_buf: &mut [f64] = if bs <= 8 { &mut rhs_stack[..bs] } else { &mut rhs_heap };
                    for pt in p0..p1 {
                        let base = pt * bs;
                        let base_u32 = base as u32;
                        let end_u32 = (base + bs) as u32;
                        for d in 0..bs {
                            let row = base + d;
                            let mut sum = 0.0;
                            for k in row_ptr[row]..row_ptr[row + 1] {
                                let c = col_idx[k];
                                if c < r0_u32 {
                                    if !skip_upper {
                                        sum += values[k] * x_old[c as usize];
                                    }
                                } else if c < base_u32 {
                                    sum += values[k] * x_chunk[c as usize - r0];
                                } else if !skip_upper && c >= end_u32 {
                                    sum += values[k] * x_old[c as usize];
                                }
                            }
                            rhs_buf[d] = if skip_upper {
                                b[row] - sum
                            } else {
                                b[row] + shift[row] * x_old[row] - sum
                            };
                        }
                        let inv_blk = &inv_blocks[pt * bs2..(pt + 1) * bs2];
                        let loc = base - r0;
                        apply_inv_block(inv_blk, bs, rhs_buf, &mut x_chunk[loc..loc + bs]);
                    }
                });
            }
        }
        LevelSmoother::L1Jacobi { inv_l1_diag } => {
            let nt = effective_threads_for_len(n, threads);
            for sweep in 0..sweeps {
                if x_is_zero && sweep == 0 {
                    if nt <= 1 {
                        for i in 0..n {
                            x[i] = inv_l1_diag[i] * b[i];
                        }
                    } else {
                        let ranges = aligned_ranges(n, nt, 64);
                        par_chunks_mut_ranges(x, &ranges, |_idx, r0, r1, x_chunk| {
                            for i in r0..r1 {
                                x_chunk[i - r0] = inv_l1_diag[i] * b[i];
                            }
                        });
                    }
                } else {
                    a.residual_par(b, x, tmp, threads);
                    if nt <= 1 {
                        for i in 0..n {
                            x[i] += inv_l1_diag[i] * tmp[i];
                        }
                    } else {
                        let r_ref: &[f64] = tmp;
                        let ranges = aligned_ranges(n, nt, 64);
                        par_chunks_mut_ranges(x, &ranges, |_idx, r0, r1, x_chunk| {
                            for i in r0..r1 {
                                x_chunk[i - r0] += inv_l1_diag[i] * r_ref[i];
                            }
                        });
                    }
                }
            }
        }
        LevelSmoother::Chebyshev {
            degree,
            inv_diag,
            lambda_min,
            lambda_max,
        } => {
            for sweep in 0..sweeps {
                apply_chebyshev_sweep(
                    a,
                    b,
                    x,
                    inv_diag,
                    *lambda_min,
                    *lambda_max,
                    *degree,
                    x_is_zero && sweep == 0,
                    tmp,
                    threads,
                );
            }
        }
    }
}

fn apply_post_smooth(smoother: &LevelSmoother, a: &CsrMatrix, b: &[f64], x: &mut [f64], sweeps: usize, tmp: &mut [f64], threads: usize) {
    let n = a.nrows;
    match smoother {
        LevelSmoother::SymmetricGaussSeidel { diag_pos, inv_diag } => {
            let col_idx = &a.col_idx;
            let values = &a.values;
            for _ in 0..sweeps {
                for i in (0..n).rev() {
                    let start = a.row_ptr[i];
                    let end = a.row_ptr[i + 1];
                    let diag = diag_pos[i];
                    let mut sum = 0.0;
                    for k in start..diag {
                        sum += values[k] * x[col_idx[k] as usize];
                    }
                    for k in (diag + 1)..end {
                        sum += values[k] * x[col_idx[k] as usize];
                    }
                    x[i] = (b[i] - sum) * inv_diag[i];
                }
            }
        }
        LevelSmoother::BlockSgs { block_size, inv_blocks } => {
            let bs = *block_size;
            let bs2 = bs * bs;
            let n_pts = n / bs;
            let col_idx = &a.col_idx;
            let values = &a.values;
            let mut rhs_stack = [0.0f64; 8];
            let mut rhs_heap = if bs > 8 { vec![0.0f64; bs] } else { Vec::new() };
            let rhs_buf: &mut [f64] = if bs <= 8 { &mut rhs_stack[..bs] } else { &mut rhs_heap };
            for _ in 0..sweeps {
                for pt in (0..n_pts).rev() {
                    let base = pt * bs;
                    let base_u32 = base as u32;
                    let end_u32 = (base + bs) as u32;
                    for d in 0..bs {
                        let row = base + d;
                        let mut sum = 0.0;
                        for k in a.row_ptr[row]..a.row_ptr[row + 1] {
                            let c = col_idx[k];
                            if c < base_u32 || c >= end_u32 {
                                sum += values[k] * x[c as usize];
                            }
                        }
                        rhs_buf[d] = b[row] - sum;
                    }
                    let inv_blk = &inv_blocks[pt * bs2..(pt + 1) * bs2];
                    apply_inv_block(inv_blk, bs, rhs_buf, &mut x[base..base + bs]);
                }
            }
        }
        LevelSmoother::HybridSgs {
            ranges,
            diag_pos,
            shift,
            inv_diag_hat,
        } => {
            let row_ptr = &a.row_ptr;
            let col_idx = &a.col_idx;
            let values = &a.values;
            for _ in 0..sweeps {
                tmp.copy_from_slice(x);
                let x_old: &[f64] = tmp;
                par_chunks_mut_ranges(x, ranges, |_idx, r0, r1, x_chunk| {
                    for i in (r0..r1).rev() {
                        let start = row_ptr[i];
                        let end = row_ptr[i + 1];
                        let diag = diag_pos[i];
                        let mut sum = 0.0;
                        for k in start..diag {
                            sum += values[k] * x_old[col_idx[k] as usize];
                        }
                        for k in (diag + 1)..end {
                            let c = col_idx[k] as usize;
                            if c < r1 {
                                sum += values[k] * x_chunk[c - r0];
                            } else {
                                sum += values[k] * x_old[c];
                            }
                        }
                        x_chunk[i - r0] = (b[i] + shift[i] * x_old[i] - sum) * inv_diag_hat[i];
                    }
                });
            }
        }
        LevelSmoother::BlockHybridSgs {
            block_size,
            ranges,
            shift,
            inv_blocks,
        } => {
            let bs = *block_size;
            let bs2 = bs * bs;
            let row_ptr = &a.row_ptr;
            let col_idx = &a.col_idx;
            let values = &a.values;
            for _ in 0..sweeps {
                tmp.copy_from_slice(x);
                let x_old: &[f64] = tmp;
                par_chunks_mut_ranges(x, ranges, |_idx, r0, r1, x_chunk| {
                    let r1_u32 = r1 as u32;
                    let p0 = r0 / bs;
                    let p1 = r1 / bs;
                    let mut rhs_stack = [0.0f64; 8];
                    let mut rhs_heap = if bs > 8 { vec![0.0f64; bs] } else { Vec::new() };
                    let rhs_buf: &mut [f64] = if bs <= 8 { &mut rhs_stack[..bs] } else { &mut rhs_heap };
                    for pt in (p0..p1).rev() {
                        let base = pt * bs;
                        let base_u32 = base as u32;
                        let end_u32 = (base + bs) as u32;
                        for d in 0..bs {
                            let row = base + d;
                            let mut sum = 0.0;
                            for k in row_ptr[row]..row_ptr[row + 1] {
                                let c = col_idx[k];
                                if c < base_u32 {
                                    sum += values[k] * x_old[c as usize];
                                } else if c >= end_u32 {
                                    if c < r1_u32 {
                                        sum += values[k] * x_chunk[c as usize - r0];
                                    } else {
                                        sum += values[k] * x_old[c as usize];
                                    }
                                }
                            }
                            rhs_buf[d] = b[row] + shift[row] * x_old[row] - sum;
                        }
                        let inv_blk = &inv_blocks[pt * bs2..(pt + 1) * bs2];
                        let loc = base - r0;
                        apply_inv_block(inv_blk, bs, rhs_buf, &mut x_chunk[loc..loc + bs]);
                    }
                });
            }
        }
        LevelSmoother::L1Jacobi { inv_l1_diag } => {
            let nt = effective_threads_for_len(n, threads);
            for _ in 0..sweeps {
                a.residual_par(b, x, tmp, threads);
                if nt <= 1 {
                    for i in 0..n {
                        x[i] += inv_l1_diag[i] * tmp[i];
                    }
                } else {
                    let r_ref: &[f64] = tmp;
                    let ranges = aligned_ranges(n, nt, 64);
                    par_chunks_mut_ranges(x, &ranges, |_idx, r0, r1, x_chunk| {
                        for i in r0..r1 {
                            x_chunk[i - r0] += inv_l1_diag[i] * r_ref[i];
                        }
                    });
                }
            }
        }
        LevelSmoother::Chebyshev {
            degree,
            inv_diag,
            lambda_min,
            lambda_max,
        } => {
            for _ in 0..sweeps {
                apply_chebyshev_sweep(a, b, x, inv_diag, *lambda_min, *lambda_max, *degree, false, tmp, threads);
            }
        }
    }
}

/// Applies a degree-`d` Chebyshev polynomial sweep using optimal roots on `[lambda_min, lambda_max]`,
/// skipping the first residual SpMV when `x_is_zero` is `true`.
fn apply_chebyshev_sweep(
    a: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    inv_diag: &[f64],
    lambda_min: f64,
    lambda_max: f64,
    degree: usize,
    x_is_zero: bool,
    r: &mut [f64],
    threads: usize,
) {
    let n = a.nrows;
    let nt = effective_threads_for_len(n, threads);
    let theta = 0.5 * (lambda_max + lambda_min);
    let delta = 0.5 * (lambda_max - lambda_min);
    for k in 0..degree {
        let angle = core::f64::consts::PI * (2.0 * (k as f64) + 1.0) / (2.0 * (degree as f64));
        let root = theta + delta * angle.cos();
        let inv_root = 1.0 / root;
        if x_is_zero && k == 0 {
            if nt <= 1 {
                for i in 0..n {
                    x[i] = inv_root * inv_diag[i] * b[i];
                }
            } else {
                let ranges = aligned_ranges(n, nt, 64);
                par_chunks_mut_ranges(x, &ranges, |_idx, r0, r1, x_chunk| {
                    for i in r0..r1 {
                        x_chunk[i - r0] = inv_root * inv_diag[i] * b[i];
                    }
                });
            }
            continue;
        }
        a.residual_par(b, x, r, threads);
        if nt <= 1 {
            for i in 0..n {
                x[i] += inv_root * inv_diag[i] * r[i];
            }
        } else {
            let r_ref: &[f64] = r;
            let ranges = aligned_ranges(n, nt, 64);
            par_chunks_mut_ranges(x, &ranges, |_idx, r0, r1, x_chunk| {
                for i in r0..r1 {
                    x_chunk[i - r0] += inv_root * inv_diag[i] * r_ref[i];
                }
            });
        }
    }
}

fn build_coarse_solver(a: &CsrMatrix, dense_limit: usize) -> Result<CoarseSolver> {
    let n = a.nrows;
    if n == 0 {
        return Ok(CoarseSolver::DenseCholesky { n: 0, l_factor: Vec::new() });
    }
    if n <= dense_limit {
        let dense = a.to_dense_col_major();
        let mut chol = dense.clone();
        if lapack::dpotrf(&mut chol, n).is_ok() {
            return Ok(CoarseSolver::DenseCholesky { n, l_factor: chol });
        }
        let mut lu = dense;
        if let Ok((ipiv, _det)) = lapack::dgetrf(&mut lu, n) {
            return Ok(CoarseSolver::DenseLu { n, lu, ipiv });
        }
        // If coarse matrix is numerically near-singular, add tiny Tikhonov regularization and retry LU.
        let mut reg = a.to_dense_col_major();
        let mut max_diag = 0.0f64;
        for i in 0..n {
            max_diag = max_diag.max(reg[i + i * n].abs());
        }
        let eps = 1.0e-12 * max_diag.max(1.0);
        for i in 0..n {
            reg[i + i * n] += eps;
        }
        if let Ok((ipiv, _det)) = lapack::dgetrf(&mut reg, n) {
            return Ok(CoarseSolver::DenseLu { n, lu: reg, ipiv });
        }
        return Err(Error::SingularPreconditioner("singular AMG coarse-grid matrix"));
    }

    let ssor = SsorPrecond::setup(a, 1.0)?;
    Ok(CoarseSolver::FallbackSsor { ssor, iters: 16 })
}

fn solve_coarse(solver: &CoarseSolver, a: &CsrMatrix, b: &[f64], x: &mut [f64]) {
    match solver {
        CoarseSolver::DenseCholesky { n, l_factor } => {
            let n = *n;
            x.copy_from_slice(b);
            for j in 0..n {
                let yj = x[j] / l_factor[j + j * n];
                x[j] = yj;
                for i in (j + 1)..n {
                    x[i] -= l_factor[i + j * n] * yj;
                }
            }
            for i in (0..n).rev() {
                let mut sum = x[i];
                for j in (i + 1)..n {
                    sum -= l_factor[j + i * n] * x[j];
                }
                x[i] = sum / l_factor[i + i * n];
            }
        }
        CoarseSolver::DenseLu { n, lu, ipiv } => {
            let n = *n;
            x.copy_from_slice(b);
            for k in 0..n {
                x.swap(k, ipiv[k]);
            }
            for j in 0..n {
                let yj = x[j];
                for i in (j + 1)..n {
                    x[i] -= lu[i + j * n] * yj;
                }
            }
            for i in (0..n).rev() {
                let mut sum = x[i];
                for j in (i + 1)..n {
                    sum -= lu[i + j * n] * x[j];
                }
                x[i] = sum / lu[i + i * n];
            }
        }
        CoarseSolver::FallbackSsor { ssor, iters } => {
            let mut r = vec![0.0; a.nrows];
            let mut dx = vec![0.0; a.nrows];
            x.fill(0.0);
            for _ in 0..*iters {
                a.residual(b, x, &mut r);
                ssor.apply(a, &r, &mut dx, &mut [], 1);
                for (xi, &dxi) in x.iter_mut().zip(dx.iter()) {
                    *xi += dxi;
                }
            }
        }
    }
}
