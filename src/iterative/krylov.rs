//! Krylov subspace iterative solvers: PCG, FCG(1), BiCGSTAB, restarted GMRES, FGMRES, and MINRES.
//!
//! Reference algorithms:
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM:
//!   - Algorithm 9.1 (Preconditioned Conjugate Gradient, PCG)
//!   - Algorithm 7.7 / §9.3 (Right-Preconditioned BiCGSTAB)
//!   - Algorithm 9.5 (Right-Preconditioned Restarted GMRES with Modified Gram-Schmidt and
//!     DGKS reorthogonalization, Daniel et al. 1976)
//!   - Algorithm 9.6 / Saad, Y. (1993), "A Flexible Inner-Outer Preconditioned GMRES Algorithm",
//!     *SIAM J. Sci. Comput.* 14(2):461–469 (Flexible GMRES, FGMRES)
//! - Notay, Y. (2000). "Flexible Conjugate Gradients", *SIAM J. Sci. Comput.* 22(4):1444–1460
//!   (`FCG(1)` for variable/nonlinear SPD preconditioners such as K-cycle AMG).
//! - Rigal, J. L. & Gaches, J. (1967). "On the Compatibility of a Given Solution with the Data
//!   of a Linear System", *J. ACM* 14(3):543–548 (normwise backward error criterion).
//! - Paige, C. C. & Saunders, M. A. (1975). "Solution of Sparse Indefinite Systems of Linear
//!   Equations", *SIAM J. Numer. Anal.* 12(4):617–629 (preconditioned MINRES).
//!
//! Every Krylov driver verifies the true unscaled residual `||b - A x||_2 / ||b||_2` (and
//! Rigal-Gaches backward error when hitting floating-point roundoff ceilings) before reporting
//! convergence, and reuses internal scratch buffers across repeated solves.

use super::error::{Error, Result};
use super::matrix::{CsrMatrix, axpy_par, dot_par, fused_cg_update_norm2_par, lincomb_add_par, norm2_par, scaled_norm2_par, xpay_par};
use super::parallel::{aligned_ranges, effective_threads_for_len, par_chunks_mut_ranges, par_chunks_mut2_map};
use super::precond_basic::PrecondOp;

/// Krylov subspace iteration method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Preconditioned Conjugate Gradient for symmetric positive-definite (SPD) systems with a
    /// fixed linear SPD preconditioner.
    Pcg,
    /// Flexible Conjugate Gradient `FCG(1)` (Notay 2000, *SIAM J. Sci. Comput.* 22(4):1444–1460)
    /// for SPD systems with variable or nonlinear preconditioners such as K-cycle SA-AMG.
    Fcg,
    /// Right-preconditioned Stabilized Bi-Conjugate Gradient for general non-symmetric systems.
    BiCgStab,
    /// Right-preconditioned restarted GMRES(`restart`) using Modified Gram-Schmidt with DGKS
    /// reorthogonalization and Givens rotations. Handles general and indefinite saddle-point systems.
    Gmres {
        /// Krylov subspace dimension before restart (typically `30` to `100`; default `50`).
        restart: usize,
    },
    /// Flexible restarted GMRES(`restart`) (Saad 1993, *SIAM J. Sci. Comput.* 14(2):461–469;
    /// Saad 2003, Algorithm 9.6), storing preconditioned basis vectors `z_j = M_j^{-1} v_j`
    /// directly so variable/nonlinear preconditioners are supported and the end-of-cycle
    /// preconditioner application is eliminated.
    Fgmres {
        /// Krylov subspace dimension before restart (typically `25` to `100`; default `50`).
        restart: usize,
    },
    /// Preconditioned MINRES (Paige & Saunders 1975) for symmetric (possibly indefinite) systems
    /// with a fixed linear symmetric positive-definite preconditioner.
    Minres,
}

/// Unscaled stopping, equilibration-reversal, and IEEE-754 `f64` SpMV roundoff-ceiling parameters
/// shared across all Krylov drivers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StoppingContext<'a> {
    pub(crate) b_norm_unscaled: f64,
    pub(crate) target_unscaled: f64,
    pub(crate) max_row_nnz: usize,
    /// Inverse row scales (`1 / row_scale`) aligned to the working (possibly permuted) row order.
    pub(crate) inv_row_scale: Option<&'a [f64]>,
}

impl<'a> StoppingContext<'a> {
    #[inline]
    fn is_equilibrated(&self) -> bool {
        self.inv_row_scale.is_some()
    }

    #[inline]
    fn initial_inner_tol(&self, b_scaled_norm: f64) -> f64 {
        if self.is_equilibrated() {
            0.5 * (self.target_unscaled / self.b_norm_unscaled) * b_scaled_norm
        } else {
            self.target_unscaled
        }
    }

    #[inline]
    fn unscaled_residual_norm(&self, r_work: &[f64], r_scaled_norm: f64, threads: usize) -> f64 {
        if let Some(inv_rs) = self.inv_row_scale {
            scaled_norm2_par(r_work, inv_rs, threads)
        } else {
            r_scaled_norm
        }
    }

    #[inline]
    fn meets_target(&self, r_unscaled_norm: f64, r_scaled_norm: f64, scaled_target: f64) -> bool {
        if self.is_equilibrated() {
            // Apply a 0.8 safety factor when equilibrated to absorb 1-ULP rounding between
            // D_r^{-1}(D_r b - fl(D_r A D_c) y) and the caller's unscaled b - A x.
            r_unscaled_norm <= 0.8 * self.target_unscaled && r_scaled_norm <= scaled_target
        } else {
            r_unscaled_norm <= self.target_unscaled
        }
    }

    /// Returns `true` when the explicit residual has reached the physical IEEE-754 `f64` row-wise
    /// cancellation ceiling `O(eps) * (|| |A| |x| ||_2 + ||b||_2)` after achieving at least 5
    /// orders of magnitude of forward residual reduction (and within `1e4` of `target_unscaled`).
    #[inline]
    fn hit_roundoff_floor(&self, a: &CsrMatrix, x_work: &[f64], r_unscaled_norm: f64, threads: usize) -> bool {
        let max_acceptable = (1.0e4 * self.target_unscaled).min(1.0e-5 * self.b_norm_unscaled);
        if !r_unscaled_norm.is_finite() || r_unscaled_norm > max_acceptable {
            return false;
        }
        let roundoff_tol = (64.0 * (self.max_row_nnz.clamp(8, 256) as f64) * f64::EPSILON).min(1.0e-11);
        let ax_abs = a.unscaled_abs_spmv_norm2(x_work, self.inv_row_scale, threads);
        ax_abs.is_finite() && r_unscaled_norm <= roundoff_tol * (ax_abs + self.b_norm_unscaled)
    }

    #[inline]
    fn tighten_inner_tol(&self, inner_tol: f64, r_unscaled_norm: f64, b_scaled_norm: f64) -> f64 {
        let floor = if self.is_equilibrated() {
            f64::MIN_POSITIVE
        } else {
            32.0 * f64::EPSILON * b_scaled_norm
        };
        (inner_tol * (self.target_unscaled / r_unscaled_norm) * 0.5).max(floor)
    }
}

/// Tracks true-residual stagnation across consecutive verification checks (`< 20%` decrease).
#[derive(Clone, Copy, Debug)]
struct StallTracker {
    prev_true_norm: f64,
    stall_count: usize,
}

impl StallTracker {
    #[inline]
    fn new() -> Self {
        Self {
            prev_true_norm: f64::INFINITY,
            stall_count: 0,
        }
    }

    /// Records `true_unscaled_norm` and returns `(stalled, hit_roundoff_floor)`.
    #[inline]
    fn record_and_check(
        &mut self,
        ctx: &StoppingContext<'_>,
        a: &CsrMatrix,
        x_work: &[f64],
        true_unscaled_norm: f64,
        threads: usize,
    ) -> (bool, bool) {
        if true_unscaled_norm >= 0.8 * self.prev_true_norm {
            self.stall_count += 1;
        } else {
            self.stall_count = 0;
        }
        self.prev_true_norm = self.prev_true_norm.min(true_unscaled_norm);
        if self.stall_count >= 2 {
            (true, ctx.hit_roundoff_floor(a, x_work, true_unscaled_norm, threads))
        } else {
            (false, false)
        }
    }
}

/// Reusable scratch storage allocated once per solver setup and reused across `solve*` calls.
#[derive(Clone, Debug, Default)]
pub(crate) struct KrylovWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
    r_hat: Vec<f64>,
    s: Vec<f64>,
    t: Vec<f64>,
    y: Vec<f64>,
    gmres_v: Vec<f64>,
    gmres_z: Vec<f64>,
    gmres_h: Vec<f64>,
    gmres_cs: Vec<f64>,
    gmres_sn: Vec<f64>,
    gmres_g: Vec<f64>,
    gmres_y: Vec<f64>,
    y_prev: Vec<f64>,
    y_cur: Vec<f64>,
    z_cur: Vec<f64>,
    w_prev2: Vec<f64>,
    w_prev: Vec<f64>,
    w_cur: Vec<f64>,
    r_true: Vec<f64>,
    p_cur: Vec<f64>,
    aw_prev2: Vec<f64>,
    aw_prev: Vec<f64>,
    aw_cur: Vec<f64>,
    precond_scratch: Vec<f64>,
}

impl KrylovWorkspace {
    /// Ensures all buffers required for `(method, n, precond_scratch_len)` are allocated.
    pub(crate) fn resize(&mut self, method: Method, n: usize, precond_scratch_len: usize) {
        self.r.resize(n, 0.0);
        self.z.resize(n, 0.0);
        self.p.resize(n, 0.0);
        self.q.resize(n, 0.0);
        self.y_prev.clear();
        self.y_cur.clear();
        self.z_cur.clear();
        self.w_prev2.clear();
        self.w_prev.clear();
        self.w_cur.clear();
        self.r_true.clear();
        self.p_cur.clear();
        self.aw_prev2.clear();
        self.aw_prev.clear();
        self.aw_cur.clear();
        self.precond_scratch.resize(precond_scratch_len, 0.0);

        match method {
            Method::Pcg | Method::Fcg => {
                self.r_hat.clear();
                self.s.clear();
                self.t.clear();
                self.y.clear();
                self.gmres_v.clear();
                self.gmres_z.clear();
                self.gmres_h.clear();
                self.gmres_cs.clear();
                self.gmres_sn.clear();
                self.gmres_g.clear();
                self.gmres_y.clear();
            }
            Method::BiCgStab => {
                self.r_hat.resize(n, 0.0);
                self.s.resize(n, 0.0);
                self.t.resize(n, 0.0);
                self.y.resize(n, 0.0);
                self.gmres_v.clear();
                self.gmres_z.clear();
                self.gmres_h.clear();
                self.gmres_cs.clear();
                self.gmres_sn.clear();
                self.gmres_g.clear();
                self.gmres_y.clear();
            }
            Method::Gmres { restart } => {
                let m = restart.min(n).max(1);
                self.r_hat.clear();
                self.s.clear();
                self.t.clear();
                self.y.clear();
                self.gmres_v.resize((m + 1) * n, 0.0);
                self.gmres_z.clear();
                self.gmres_h.resize((m + 1) * m, 0.0);
                self.gmres_cs.resize(m, 0.0);
                self.gmres_sn.resize(m, 0.0);
                self.gmres_g.resize(m + 1, 0.0);
                self.gmres_y.resize(m, 0.0);
            }
            Method::Fgmres { restart } => {
                let m = restart.min(n).max(1);
                self.r_hat.clear();
                self.s.clear();
                self.t.clear();
                self.y.clear();
                self.gmres_v.resize((m + 1) * n, 0.0);
                self.gmres_z.resize(m * n, 0.0);
                self.gmres_h.resize((m + 1) * m, 0.0);
                self.gmres_cs.resize(m, 0.0);
                self.gmres_sn.resize(m, 0.0);
                self.gmres_g.resize(m + 1, 0.0);
                self.gmres_y.resize(m, 0.0);
            }
            Method::Minres => {
                self.r_hat.clear();
                self.s.clear();
                self.t.clear();
                self.y.clear();
                self.gmres_v.clear();
                self.gmres_z.clear();
                self.gmres_h.clear();
                self.gmres_cs.clear();
                self.gmres_sn.clear();
                self.gmres_g.clear();
                self.gmres_y.clear();
                self.y_prev.resize(n, 0.0);
                self.y_cur.resize(n, 0.0);
                self.z_cur.resize(n, 0.0);
                self.w_prev2.resize(n, 0.0);
                self.w_prev.resize(n, 0.0);
                self.w_cur.resize(n, 0.0);
                self.r_true.resize(n, 0.0);
                self.p_cur.resize(n, 0.0);
                self.aw_prev2.resize(n, 0.0);
                self.aw_prev.resize(n, 0.0);
                self.aw_cur.resize(n, 0.0);
                self.z.clear();
                self.p.clear();
            }
        }
    }
}

/// Summary returned by an individual Krylov driver call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KrylovOutcome {
    pub(crate) iterations: usize,
    pub(crate) rel_residual: f64,
}

/// Computes MINRES search direction `w_k` and its matrix image `A w_k` in parallel.
#[allow(clippy::too_many_arguments)]
fn minres_directions_par(
    z_cur: &[f64],
    w_prev: &[f64],
    w_prev2: &[f64],
    p_cur: &[f64],
    aw_prev: &[f64],
    aw_prev2: &[f64],
    a_k: f64,
    b_k: f64,
    inv_gamma: f64,
    w_cur: &mut [f64],
    aw_cur: &mut [f64],
    threads: usize,
) {
    let n = w_cur.len();
    let nt = effective_threads_for_len(n, threads);
    if nt <= 1 {
        for i in 0..n {
            w_cur[i] = (z_cur[i] - a_k * w_prev[i] - b_k * w_prev2[i]) * inv_gamma;
            aw_cur[i] = (p_cur[i] - a_k * aw_prev[i] - b_k * aw_prev2[i]) * inv_gamma;
        }
        return;
    }
    let ranges = aligned_ranges(n, nt, 64);
    let _ = par_chunks_mut2_map(w_cur, &ranges, aw_cur, &ranges, |_idx, r0, r1, wc, awc| {
        for i in 0..(r1 - r0) {
            let j = r0 + i;
            wc[i] = (z_cur[j] - a_k * w_prev[j] - b_k * w_prev2[j]) * inv_gamma;
            awc[i] = (p_cur[j] - a_k * aw_prev[j] - b_k * aw_prev2[j]) * inv_gamma;
        }
    });
}

/// Updates the MINRES solution and running residual in parallel: `x += g w`, `r -= g Aw`.
fn minres_update_x_residual_par(g_k: f64, w: &[f64], x: &mut [f64], aw: &[f64], residual: &mut [f64], threads: usize) {
    let n = x.len();
    let nt = effective_threads_for_len(n, threads);
    if nt <= 1 {
        for i in 0..n {
            x[i] += g_k * w[i];
            residual[i] -= g_k * aw[i];
        }
        return;
    }
    let ranges = aligned_ranges(n, nt, 64);
    let _ = par_chunks_mut2_map(x, &ranges, residual, &ranges, |_idx, r0, r1, xc, rc| {
        for i in 0..(r1 - r0) {
            let j = r0 + i;
            xc[i] += g_k * w[j];
            rc[i] -= g_k * aw[j];
        }
    });
}

/// Normalizes the next Lanczos pair: `y_next = q * inv_beta`, `z_next_r = z_r * inv_beta`.
fn minres_normalize_next_par(q: &[f64], y_next: &mut [f64], z_r: &mut [f64], inv_beta: f64, threads: usize) {
    let n = y_next.len();
    let nt = effective_threads_for_len(n, threads);
    if nt <= 1 {
        for i in 0..n {
            y_next[i] = q[i] * inv_beta;
            z_r[i] *= inv_beta;
        }
        return;
    }
    let ranges = aligned_ranges(n, nt, 64);
    let _ = par_chunks_mut2_map(y_next, &ranges, z_r, &ranges, |_idx, r0, r1, yc, zc| {
        for i in 0..(r1 - r0) {
            let j = r0 + i;
            yc[i] = q[j] * inv_beta;
            zc[i] *= inv_beta;
        }
    });
}

/// Scales two vectors in place in parallel.
fn minres_scale_pair_par(a: &mut [f64], b: &mut [f64], factor: f64, threads: usize) {
    let n = a.len();
    let nt = effective_threads_for_len(n, threads);
    if nt <= 1 {
        for v in a.iter_mut() {
            *v *= factor;
        }
        for v in b.iter_mut() {
            *v *= factor;
        }
        return;
    }
    let ranges = aligned_ranges(n, nt, 64);
    let _ = par_chunks_mut2_map(a, &ranges, b, &ranges, |_idx, r0, r1, ac, bc| {
        for i in 0..(r1 - r0) {
            ac[i] *= factor;
            bc[i] *= factor;
        }
    });
}

/// Runs preconditioned MINRES (`Method::Minres`) for symmetric (possibly indefinite) `A x = b`.
///
/// Reference: Paige, C. C. & Saunders, M. A. (1975), "Solution of Sparse Indefinite Systems
/// of Linear Equations", *SIAM J. Numer. Anal.* 12(4):617–629.
pub(crate) fn solve_minres(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    let b_scaled_norm = norm2_par(b, threads);
    let scaled_target = ctx.initial_inner_tol(b_scaled_norm);

    // Initial true residual in work coordinates.
    a.residual_par(b, x, &mut ws.r_true, threads);
    let r0_scaled = norm2_par(&ws.r_true, threads);
    let r0_unscaled = ctx.unscaled_residual_norm(&ws.r_true, r0_scaled, threads);
    if ctx.meets_target(r0_unscaled, r0_scaled, scaled_target) {
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: r0_unscaled / ctx.b_norm_unscaled,
        });
    }

    // First preconditioned Lanczos vector: z0 = M^{-1} r0, y0 = r0 / beta1, z0 /= beta1.
    precond.apply(a, &ws.r_true, &mut ws.z_cur, &mut ws.precond_scratch, threads);
    let beta1_sq = dot_par(&ws.r_true, &ws.z_cur, threads);
    if !beta1_sq.is_finite() || beta1_sq <= 0.0 {
        return Err(Error::Breakdown {
            method: "MINRES",
            iteration: 0,
        });
    }
    let beta1 = beta1_sq.sqrt();
    ws.y_cur.copy_from_slice(&ws.r_true);
    ws.y_prev.fill(0.0);
    ws.w_prev.fill(0.0);
    ws.w_prev2.fill(0.0);
    ws.aw_prev.fill(0.0);
    ws.aw_prev2.fill(0.0);
    let inv_beta1 = 1.0 / beta1;
    minres_scale_pair_par(&mut ws.y_cur, &mut ws.z_cur, inv_beta1, threads);

    const REFRESH_INTERVAL: usize = 16;
    const BREAKDOWN_FACTOR: f64 = 32.0;
    let floor_gate = (1.0e4 * ctx.target_unscaled).min(1.0e-5 * ctx.b_norm_unscaled);

    let mut phi_bar = beta1;
    let mut c_prev = 1.0;
    let mut s_prev = 0.0;
    let mut c_prev2 = 1.0;
    let mut s_prev2 = 0.0;
    let mut beta_k = 0.0;
    let mut lanczos_scale: f64 = 0.0;
    let mut stall = StallTracker::new();

    for iter in 0..max_iters {
        // Preconditioned Lanczos step:
        // p = A z_k, alpha = z_k^T p, q = p - alpha y_k - beta_k y_{k-1},
        // z_{k+1}^raw = M^{-1} q, beta_{k+1} = sqrt(q^T z_{k+1}^raw).
        a.spmv_par(&ws.z_cur, &mut ws.q, threads);
        ws.p_cur.copy_from_slice(&ws.q);
        let alpha = dot_par(&ws.z_cur, &ws.q, threads);
        if !alpha.is_finite() {
            return Err(Error::Breakdown {
                method: "MINRES",
                iteration: iter,
            });
        }
        axpy_par(-alpha, &ws.y_cur, &mut ws.q, threads);
        if beta_k != 0.0 {
            axpy_par(-beta_k, &ws.y_prev, &mut ws.q, threads);
        }
        precond.apply(a, &ws.q, &mut ws.r, &mut ws.precond_scratch, threads);
        let beta_next_sq = dot_par(&ws.q, &ws.r, threads);
        if !beta_next_sq.is_finite() {
            return Err(Error::Breakdown {
                method: "MINRES",
                iteration: iter,
            });
        }
        let beta_next = if beta_next_sq > 0.0 { beta_next_sq.sqrt() } else { 0.0 };
        lanczos_scale = lanczos_scale.max(alpha.abs()).max(beta_next);
        let beta_eff = if beta_next <= BREAKDOWN_FACTOR * f64::EPSILON * lanczos_scale {
            0.0
        } else {
            beta_next
        };
        let invariant = beta_eff == 0.0;

        // Givens QR of the tridiagonal projection (banded upper R):
        // a_k = R_{k-1,k}, b_k = R_{k-2,k}, d_k = pre-rotation diagonal at row k.
        let a_k = c_prev * c_prev2 * beta_k + s_prev * alpha;
        let b_k = s_prev2 * beta_k;
        let d_k = -s_prev * c_prev2 * beta_k + c_prev * alpha;
        let gamma_k = d_k.hypot(beta_eff);
        if !gamma_k.is_finite() || gamma_k == 0.0 {
            return Err(Error::Breakdown {
                method: "MINRES",
                iteration: iter,
            });
        }
        let c_k = d_k / gamma_k;
        let s_k = beta_eff / gamma_k;
        let g_k = c_k * phi_bar;
        let phi_bar_new = -s_k * phi_bar;
        let inv_gamma = 1.0 / gamma_k;

        // Search direction w_k = (z_k - a_k w_{k-1} - b_k w_{k-2}) / gamma_k,
        // its matrix image Aw_k = (p - a_k Aw_{k-1} - b_k Aw_{k-2}) / gamma_k,
        // solution update x_k = x_{k-1} + g_k w_k, and running residual r_k = r_{k-1} - g_k Aw_k.
        minres_directions_par(
            &ws.z_cur,
            &ws.w_prev,
            &ws.w_prev2,
            &ws.p_cur,
            &ws.aw_prev,
            &ws.aw_prev2,
            a_k,
            b_k,
            inv_gamma,
            &mut ws.w_cur,
            &mut ws.aw_cur,
            threads,
        );
        minres_update_x_residual_par(g_k, &ws.w_cur, x, &ws.aw_cur, &mut ws.r_true, threads);
        std::mem::swap(&mut ws.w_prev2, &mut ws.w_prev);
        std::mem::swap(&mut ws.w_prev, &mut ws.w_cur);
        std::mem::swap(&mut ws.aw_prev2, &mut ws.aw_prev);
        std::mem::swap(&mut ws.aw_prev, &mut ws.aw_cur);

        c_prev2 = c_prev;
        s_prev2 = s_prev;
        c_prev = c_k;
        s_prev = s_k;
        phi_bar = phi_bar_new;

        if invariant {
            a.residual_par(b, x, &mut ws.r_true, threads);
            let true_scaled = norm2_par(&ws.r_true, threads);
            let true_unscaled = ctx.unscaled_residual_norm(&ws.r_true, true_scaled, threads);
            if ctx.meets_target(true_unscaled, true_scaled, scaled_target) {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_unscaled / ctx.b_norm_unscaled,
                });
            }
            return Err(Error::Breakdown {
                method: "MINRES",
                iteration: iter,
            });
        }

        // Check the running residual every iteration. Refresh it explicitly when it meets the
        // target, approaches the roundoff gate, loses finiteness, or periodically to bound
        // accumulated recurrence error.
        let approx_scaled = norm2_par(&ws.r_true, threads);
        let approx_unscaled = ctx.unscaled_residual_norm(&ws.r_true, approx_scaled, threads);
        let is_last = iter + 1 == max_iters;
        let must_refresh = is_last
            || !approx_scaled.is_finite()
            || !approx_unscaled.is_finite()
            || ctx.meets_target(approx_unscaled, approx_scaled, scaled_target)
            || approx_unscaled <= floor_gate
            || (iter + 1) % REFRESH_INTERVAL == 0;
        if must_refresh {
            a.residual_par(b, x, &mut ws.r_true, threads);
            let true_scaled = norm2_par(&ws.r_true, threads);
            let true_unscaled = ctx.unscaled_residual_norm(&ws.r_true, true_scaled, threads);
            if ctx.meets_target(true_unscaled, true_scaled, scaled_target) {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_unscaled / ctx.b_norm_unscaled,
                });
            }
            let (_, at_roundoff) = stall.record_and_check(ctx, a, x, true_unscaled, threads);
            if at_roundoff {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_unscaled / ctx.b_norm_unscaled,
                });
            }
        }

        // Normalize the next Lanczos vectors and rotate the rolling workspace buffers.
        // ws.q holds y_{k+1} * beta_{k+1}; ws.r holds z_{k+1} * beta_{k+1}.
        let inv_beta = 1.0 / beta_next;
        minres_normalize_next_par(&ws.q, &mut ws.y_prev, &mut ws.r, inv_beta, threads);
        std::mem::swap(&mut ws.y_prev, &mut ws.y_cur);
        std::mem::swap(&mut ws.z_cur, &mut ws.r);
        beta_k = beta_next;
    }

    // The last iteration is always explicitly verified above; recompute the true residual once
    // more only for accurate NonConverged diagnostics when no convergence was detected.
    a.residual_par(b, x, &mut ws.r_true, threads);
    let final_scaled = norm2_par(&ws.r_true, threads);
    let final_unscaled = ctx.unscaled_residual_norm(&ws.r_true, final_scaled, threads);
    Err(Error::NonConverged {
        iterations: max_iters,
        rel_residual: final_unscaled / ctx.b_norm_unscaled,
    })
}

/// Runs Preconditioned Conjugate Gradient (`Method::Pcg`) for SPD `A x = b`.
pub(crate) fn solve_pcg(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    solve_cg_core(a, precond, b, x, ctx, max_iters, ws, threads, false)
}

/// Runs Flexible Conjugate Gradient `FCG(1)` (`Method::Fcg`, Notay 2000) for SPD `A x = b` with
/// variable or nonlinear preconditioners (such as K-cycle SA-AMG).
pub(crate) fn solve_fcg(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    solve_cg_core(a, precond, b, x, ctx, max_iters, ws, threads, true)
}

fn solve_cg_core(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
    flexible: bool,
) -> Result<KrylovOutcome> {
    let method_name = if flexible { "FCG" } else { "PCG" };
    let n = a.nrows;
    if n == 0 || ctx.b_norm_unscaled == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }

    let b_scaled_norm = norm2_par(b, threads);
    if b_scaled_norm == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let scaled_target = ctx.initial_inner_tol(b_scaled_norm);
    let mut inner_tol = scaled_target;

    a.residual_par(b, x, &mut ws.r, threads);
    let mut r_norm = norm2_par(&ws.r, threads);
    let r0_unscaled = ctx.unscaled_residual_norm(&ws.r, r_norm, threads);
    if ctx.meets_target(r0_unscaled, r_norm, scaled_target) {
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: r0_unscaled / ctx.b_norm_unscaled,
        });
    }

    precond.apply(a, &ws.r, &mut ws.z, &mut ws.precond_scratch, threads);
    ws.p.copy_from_slice(&ws.z);
    let mut rz_or_rp = dot_par(&ws.r, &ws.z, threads);
    if !rz_or_rp.is_finite() || rz_or_rp <= 0.0 {
        return Err(Error::Breakdown {
            method: method_name,
            iteration: 0,
        });
    }

    let mut stall = StallTracker::new();

    for iter in 0..max_iters {
        a.spmv_par(&ws.p, &mut ws.q, threads);
        let pq = dot_par(&ws.p, &ws.q, threads);
        if !pq.is_finite() || pq <= 0.0 {
            return Err(Error::Breakdown {
                method: method_name,
                iteration: iter,
            });
        }

        let alpha = rz_or_rp / pq;
        r_norm = fused_cg_update_norm2_par(alpha, &ws.p, x, &ws.q, &mut ws.r, threads);
        if !r_norm.is_finite() {
            return Err(Error::Breakdown {
                method: method_name,
                iteration: iter,
            });
        }

        if r_norm <= inner_tol {
            // Explicit true residual verification.
            a.residual_par(b, x, &mut ws.r, threads);
            let true_scaled_norm = norm2_par(&ws.r, threads);
            let true_unscaled_norm = ctx.unscaled_residual_norm(&ws.r, true_scaled_norm, threads);
            if ctx.meets_target(true_unscaled_norm, true_scaled_norm, scaled_target) {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_unscaled_norm / ctx.b_norm_unscaled,
                });
            }

            let (stalled, at_roundoff) = stall.record_and_check(ctx, a, x, true_unscaled_norm, threads);
            if at_roundoff {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_unscaled_norm / ctx.b_norm_unscaled,
                });
            }
            if stalled {
                return Err(Error::NonConverged {
                    iterations: iter + 1,
                    rel_residual: true_unscaled_norm / ctx.b_norm_unscaled,
                });
            }

            let drifted = true_scaled_norm > 2.0 * inner_tol;
            if ctx.is_equilibrated() && true_scaled_norm <= inner_tol && true_unscaled_norm > ctx.target_unscaled {
                inner_tol = ctx.tighten_inner_tol(inner_tol, true_unscaled_norm, b_scaled_norm);
            }

            if drifted || !ctx.is_equilibrated() {
                // Recursive residual drifted; refresh search direction from true residual.
                precond.apply(a, &ws.r, &mut ws.z, &mut ws.precond_scratch, threads);
                ws.p.copy_from_slice(&ws.z);
                rz_or_rp = dot_par(&ws.r, &ws.z, threads);
                if !rz_or_rp.is_finite() || rz_or_rp <= 0.0 {
                    return Err(Error::Breakdown {
                        method: method_name,
                        iteration: iter + 1,
                    });
                }
                continue;
            }
        }

        precond.apply(a, &ws.r, &mut ws.z, &mut ws.precond_scratch, threads);
        let rz_new = dot_par(&ws.r, &ws.z, threads);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(Error::Breakdown {
                method: method_name,
                iteration: iter + 1,
            });
        }

        if flexible {
            // FCG(1) exact 1-step A-orthogonalization (Notay 2000): beta = -z^T q / (p^T q).
            let beta = -dot_par(&ws.z, &ws.q, threads) / pq;
            if beta.is_finite() {
                xpay_par(&ws.z, beta, &mut ws.p, threads);
                let rp_new = dot_par(&ws.r, &ws.p, threads);
                if rp_new.is_finite() && rp_new > 0.0 {
                    rz_or_rp = rp_new;
                } else {
                    ws.p.copy_from_slice(&ws.z);
                    rz_or_rp = rz_new;
                }
            } else {
                ws.p.copy_from_slice(&ws.z);
                rz_or_rp = rz_new;
            }
        } else {
            let beta = rz_new / rz_or_rp;
            xpay_par(&ws.z, beta, &mut ws.p, threads);
            rz_or_rp = rz_new;
        }
    }

    a.residual_par(b, x, &mut ws.r, threads);
    let final_scaled = norm2_par(&ws.r, threads);
    let final_unscaled = ctx.unscaled_residual_norm(&ws.r, final_scaled, threads);
    Err(Error::NonConverged {
        iterations: max_iters,
        rel_residual: final_unscaled / ctx.b_norm_unscaled,
    })
}

/// Runs right-preconditioned BiCGSTAB (`Method::BiCgStab`) for general `A x = b`.
pub(crate) fn solve_bicgstab(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    let n = a.nrows;
    if n == 0 || ctx.b_norm_unscaled == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }

    let b_scaled_norm = norm2_par(b, threads);
    if b_scaled_norm == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let scaled_target = ctx.initial_inner_tol(b_scaled_norm);
    let mut inner_tol = scaled_target;

    a.residual_par(b, x, &mut ws.r, threads);
    let r0_scaled = norm2_par(&ws.r, threads);
    let r0_unscaled = ctx.unscaled_residual_norm(&ws.r, r0_scaled, threads);
    if ctx.meets_target(r0_unscaled, r0_scaled, scaled_target) {
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: r0_unscaled / ctx.b_norm_unscaled,
        });
    }

    ws.r_hat.copy_from_slice(&ws.r);
    ws.p.copy_from_slice(&ws.r);
    let mut rho = dot_par(&ws.r_hat, &ws.r, threads);
    let mut shadow_restarts = 0usize;
    let mut stall = StallTracker::new();

    for iter in 0..max_iters {
        if !rho.is_finite() || rho.abs() <= 1.0e-300 {
            shadow_restarts += 1;
            if shadow_restarts > 5 {
                return Err(Error::Breakdown {
                    method: "BiCGSTAB",
                    iteration: iter,
                });
            }
            a.residual_par(b, x, &mut ws.r, threads);
            let true_scaled = norm2_par(&ws.r, threads);
            let true_unscaled = ctx.unscaled_residual_norm(&ws.r, true_scaled, threads);
            if ctx.meets_target(true_unscaled, true_scaled, scaled_target) {
                return Ok(KrylovOutcome {
                    iterations: iter,
                    rel_residual: true_unscaled / ctx.b_norm_unscaled,
                });
            }
            ws.r_hat.copy_from_slice(&ws.r);
            ws.p.copy_from_slice(&ws.r);
            rho = dot_par(&ws.r_hat, &ws.r, threads);
            if !rho.is_finite() || rho.abs() <= 1.0e-300 {
                return Err(Error::Breakdown {
                    method: "BiCGSTAB",
                    iteration: iter,
                });
            }
        }

        // y = M^{-1} p, q = A y.
        precond.apply(a, &ws.p, &mut ws.y, &mut ws.precond_scratch, threads);
        a.spmv_par(&ws.y, &mut ws.q, threads);

        let r_hat_v = dot_par(&ws.r_hat, &ws.q, threads);
        if !r_hat_v.is_finite() || r_hat_v.abs() <= 1.0e-300 {
            return Err(Error::Breakdown {
                method: "BiCGSTAB",
                iteration: iter,
            });
        }
        let alpha = rho / r_hat_v;

        // s = r - alpha * q.
        bicgstab_form_s(&ws.r, alpha, &ws.q, &mut ws.s, threads);
        let s_norm = norm2_par(&ws.s, threads);
        if s_norm <= inner_tol {
            axpy_par(alpha, &ws.y, x, threads);
            a.residual_par(b, x, &mut ws.r, threads);
            let true_scaled = norm2_par(&ws.r, threads);
            let true_unscaled = ctx.unscaled_residual_norm(&ws.r, true_scaled, threads);
            if ctx.meets_target(true_unscaled, true_scaled, scaled_target) || stall.record_and_check(ctx, a, x, true_unscaled, threads).1 {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_unscaled / ctx.b_norm_unscaled,
                });
            }
            if ctx.is_equilibrated() && true_scaled <= inner_tol && true_unscaled > ctx.target_unscaled {
                inner_tol = ctx.tighten_inner_tol(inner_tol, true_unscaled, b_scaled_norm);
            }
            ws.r_hat.copy_from_slice(&ws.r);
            ws.p.copy_from_slice(&ws.r);
            rho = dot_par(&ws.r_hat, &ws.r, threads);
            continue;
        }

        // z = M^{-1} s, t = A z.
        precond.apply(a, &ws.s, &mut ws.z, &mut ws.precond_scratch, threads);
        a.spmv_par(&ws.z, &mut ws.t, threads);

        let tt = dot_par(&ws.t, &ws.t, threads);
        if !tt.is_finite() || tt <= 1.0e-300 {
            return Err(Error::Breakdown {
                method: "BiCGSTAB",
                iteration: iter,
            });
        }
        let ts = dot_par(&ws.t, &ws.s, threads);
        let omega = ts / tt;
        if !omega.is_finite() || omega.abs() <= 1.0e-300 {
            axpy_par(alpha, &ws.y, x, threads);
            a.residual_par(b, x, &mut ws.r, threads);
            let true_scaled = norm2_par(&ws.r, threads);
            let true_unscaled = ctx.unscaled_residual_norm(&ws.r, true_scaled, threads);
            if ctx.meets_target(true_unscaled, true_scaled, scaled_target) {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_unscaled / ctx.b_norm_unscaled,
                });
            }
            shadow_restarts += 1;
            if shadow_restarts > 5 {
                return Err(Error::Breakdown {
                    method: "BiCGSTAB",
                    iteration: iter,
                });
            }
            ws.r_hat.copy_from_slice(&ws.r);
            ws.p.copy_from_slice(&ws.r);
            rho = dot_par(&ws.r_hat, &ws.r, threads);
            continue;
        }

        // x += alpha * y + omega * z; r = s - omega * t.
        bicgstab_update_xr(alpha, omega, &ws.y, &ws.z, &ws.s, &ws.t, x, &mut ws.r, threads);

        let r_norm = norm2_par(&ws.r, threads);
        if !r_norm.is_finite() {
            return Err(Error::Breakdown {
                method: "BiCGSTAB",
                iteration: iter,
            });
        }
        if r_norm <= inner_tol {
            a.residual_par(b, x, &mut ws.r, threads);
            let true_scaled = norm2_par(&ws.r, threads);
            let true_unscaled = ctx.unscaled_residual_norm(&ws.r, true_scaled, threads);
            if ctx.meets_target(true_unscaled, true_scaled, scaled_target) || stall.record_and_check(ctx, a, x, true_unscaled, threads).1 {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_unscaled / ctx.b_norm_unscaled,
                });
            }
            if ctx.is_equilibrated() && true_scaled <= inner_tol && true_unscaled > ctx.target_unscaled {
                inner_tol = ctx.tighten_inner_tol(inner_tol, true_unscaled, b_scaled_norm);
            }
            ws.r_hat.copy_from_slice(&ws.r);
            ws.p.copy_from_slice(&ws.r);
            rho = dot_par(&ws.r_hat, &ws.r, threads);
            continue;
        }

        let rho_new = dot_par(&ws.r_hat, &ws.r, threads);
        let beta = (rho_new / rho) * (alpha / omega);
        if !beta.is_finite() {
            ws.r_hat.copy_from_slice(&ws.r);
            ws.p.copy_from_slice(&ws.r);
            rho = dot_par(&ws.r_hat, &ws.r, threads);
            continue;
        }

        bicgstab_update_p(&ws.r, beta, omega, &ws.q, &mut ws.p, threads);
        rho = rho_new;
    }

    a.residual_par(b, x, &mut ws.r, threads);
    let final_scaled = norm2_par(&ws.r, threads);
    let final_unscaled = ctx.unscaled_residual_norm(&ws.r, final_scaled, threads);
    Err(Error::NonConverged {
        iterations: max_iters,
        rel_residual: final_unscaled / ctx.b_norm_unscaled,
    })
}

/// Runs right-preconditioned restarted GMRES(`restart`) using Modified Gram-Schmidt with DGKS
/// reorthogonalization and Givens rotations.
pub(crate) fn solve_gmres(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    restart: usize,
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    solve_gmres_core(a, precond, b, x, restart, ctx, max_iters, ws, threads, false)
}

/// Runs Flexible restarted GMRES(`restart`) (Saad 1993 / Saad 2003 Algorithm 9.6), storing
/// `z_j = M_j^{-1} v_j` directly so variable/nonlinear preconditioners are supported and the
/// extra end-of-cycle preconditioner call is eliminated.
pub(crate) fn solve_fgmres(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    restart: usize,
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    solve_gmres_core(a, precond, b, x, restart, ctx, max_iters, ws, threads, true)
}

fn solve_gmres_core(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    restart: usize,
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
    flexible: bool,
) -> Result<KrylovOutcome> {
    let method_name = if flexible { "FGMRES" } else { "GMRES" };
    let n = a.nrows;
    if n == 0 || ctx.b_norm_unscaled == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    if restart == 0 {
        return Err(Error::InvalidConfig("GMRES restart must be >= 1"));
    }

    let b_scaled_norm = norm2_par(b, threads);
    if b_scaled_norm == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let scaled_target = ctx.initial_inner_tol(b_scaled_norm);
    let mut inner_tol = scaled_target;
    let m = restart.min(n).max(1);
    let h_rows = m + 1;

    let mut total_iters = 0usize;
    let mut stall = StallTracker::new();
    let mut last_cycle_hit_tol = false;

    loop {
        a.residual_par(b, x, &mut ws.r, threads);
        let beta = norm2_par(&ws.r, threads);
        if !beta.is_finite() {
            return Err(Error::Breakdown {
                method: method_name,
                iteration: total_iters,
            });
        }

        let r_unscaled_norm = ctx.unscaled_residual_norm(&ws.r, beta, threads);
        if ctx.meets_target(r_unscaled_norm, beta, scaled_target) {
            return Ok(KrylovOutcome {
                iterations: total_iters,
                rel_residual: r_unscaled_norm / ctx.b_norm_unscaled,
            });
        }
        if beta <= inner_tol || last_cycle_hit_tol {
            if stall.record_and_check(ctx, a, x, r_unscaled_norm, threads).1 {
                return Ok(KrylovOutcome {
                    iterations: total_iters,
                    rel_residual: r_unscaled_norm / ctx.b_norm_unscaled,
                });
            }
            if beta <= inner_tol && ctx.is_equilibrated() {
                inner_tol = ctx.tighten_inner_tol(inner_tol, r_unscaled_norm, b_scaled_norm);
            }
        }

        if total_iters >= max_iters {
            return Err(Error::NonConverged {
                iterations: total_iters,
                rel_residual: r_unscaled_norm / ctx.b_norm_unscaled,
            });
        }

        // v_0 = r / beta.
        scale_copy_par(&ws.r, 1.0 / beta, &mut ws.gmres_v[..n], threads);
        ws.gmres_g.fill(0.0);
        ws.gmres_g[0] = beta;
        ws.gmres_h.fill(0.0);

        let mut k_done = 0usize;
        let mut happy_breakdown = false;
        last_cycle_hit_tol = false;

        for j in 0..m {
            if total_iters >= max_iters {
                break;
            }
            total_iters += 1;

            let vj_start = j * n;
            if flexible {
                // z_j = M_j^{-1} v_j stored directly into gmres_z; q = A z_j.
                let vj = &ws.gmres_v[vj_start..vj_start + n];
                let zj = &mut ws.gmres_z[vj_start..vj_start + n];
                precond.apply(a, vj, zj, &mut ws.precond_scratch, threads);
                a.spmv_par(zj, &mut ws.q, threads);
            } else {
                // z = M^{-1} v_j, q = A z.
                precond.apply(a, &ws.gmres_v[vj_start..vj_start + n], &mut ws.z, &mut ws.precond_scratch, threads);
                a.spmv_par(&ws.z, &mut ws.q, threads);
            }

            let norm_before = norm2_par(&ws.q, threads);

            // Modified Gram-Schmidt pass 1.
            for i in 0..=j {
                let vi = &ws.gmres_v[i * n..(i + 1) * n];
                let hij = dot_par(vi, &ws.q, threads);
                ws.gmres_h[i + j * h_rows] = hij;
                axpy_par(-hij, vi, &mut ws.q, threads);
            }

            // DGKS reorthogonalization pass 2 when cancellation occurred.
            let mut h_next = norm2_par(&ws.q, threads);
            if h_next < core::f64::consts::FRAC_1_SQRT_2 * norm_before {
                for i in 0..=j {
                    let vi = &ws.gmres_v[i * n..(i + 1) * n];
                    let dh = dot_par(vi, &ws.q, threads);
                    ws.gmres_h[i + j * h_rows] += dh;
                    axpy_par(-dh, vi, &mut ws.q, threads);
                }
                h_next = norm2_par(&ws.q, threads);
            }

            ws.gmres_h[(j + 1) + j * h_rows] = h_next;
            let v_next = &mut ws.gmres_v[(j + 1) * n..(j + 2) * n];
            if h_next > 0.0 {
                scale_copy_par(&ws.q, 1.0 / h_next, v_next, threads);
            } else {
                v_next.fill(0.0);
                happy_breakdown = true;
            }

            // Apply existing Givens rotations to column j of H.
            for i in 0..j {
                let h0 = ws.gmres_h[i + j * h_rows];
                let h1 = ws.gmres_h[(i + 1) + j * h_rows];
                let c = ws.gmres_cs[i];
                let s = ws.gmres_sn[i];
                ws.gmres_h[i + j * h_rows] = c * h0 + s * h1;
                ws.gmres_h[(i + 1) + j * h_rows] = -s * h0 + c * h1;
            }

            // Construct and apply new Givens rotation eliminating H[j + 1, j].
            let h_jj = ws.gmres_h[j + j * h_rows];
            let h_jp1_j = ws.gmres_h[(j + 1) + j * h_rows];
            let (c, s) = givens_rotation(h_jj, h_jp1_j);
            ws.gmres_cs[j] = c;
            ws.gmres_sn[j] = s;
            ws.gmres_h[j + j * h_rows] = c * h_jj + s * h_jp1_j;
            ws.gmres_h[(j + 1) + j * h_rows] = 0.0;

            let g_j = ws.gmres_g[j];
            ws.gmres_g[j] = c * g_j;
            ws.gmres_g[j + 1] = -s * g_j;

            k_done = j + 1;
            if ws.gmres_g[j + 1].abs() <= inner_tol || happy_breakdown {
                last_cycle_hit_tol = true;
                break;
            }
        }

        // Solve upper-triangular H[0..k_done, 0..k_done] y = g[0..k_done].
        for i in (0..k_done).rev() {
            let mut sum = ws.gmres_g[i];
            for col in (i + 1)..k_done {
                sum -= ws.gmres_h[i + col * h_rows] * ws.gmres_y[col];
            }
            let diag = ws.gmres_h[i + i * h_rows];
            if diag == 0.0 || !diag.is_finite() {
                return Err(Error::Breakdown {
                    method: method_name,
                    iteration: total_iters,
                });
            }
            ws.gmres_y[i] = sum / diag;
        }

        if flexible {
            // FGMRES: update x += Z_{k_done} y directly (no extra preconditioner call).
            lincomb_add_par(x, &ws.gmres_z, &ws.gmres_y[..k_done], n, threads);
        } else {
            // GMRES: form p = V_{k_done} y and update x += M^{-1} p.
            ws.p.fill(0.0);
            lincomb_add_par(&mut ws.p, &ws.gmres_v, &ws.gmres_y[..k_done], n, threads);
            precond.apply(a, &ws.p, &mut ws.z, &mut ws.precond_scratch, threads);
            axpy_par(1.0, &ws.z, x, threads);
        }

        if happy_breakdown {
            a.residual_par(b, x, &mut ws.r, threads);
            let true_scaled = norm2_par(&ws.r, threads);
            let true_unscaled = ctx.unscaled_residual_norm(&ws.r, true_scaled, threads);
            if ctx.meets_target(true_unscaled, true_scaled, scaled_target) || ctx.hit_roundoff_floor(a, x, true_unscaled, threads) {
                return Ok(KrylovOutcome {
                    iterations: total_iters,
                    rel_residual: true_unscaled / ctx.b_norm_unscaled,
                });
            }
            return Err(Error::Breakdown {
                method: method_name,
                iteration: total_iters,
            });
        }
    }
}

/// Computes `dst[i] = src[i] * scale` in parallel.
#[inline]
fn scale_copy_par(src: &[f64], scale: f64, dst: &mut [f64], threads: usize) {
    let nt = effective_threads_for_len(dst.len(), threads);
    if nt <= 1 {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * scale;
        }
        return;
    }
    let ranges = aligned_ranges(dst.len(), nt, 64);
    par_chunks_mut_ranges(dst, &ranges, |_idx, r0, r1, dst_chunk| {
        for (d, &s) in dst_chunk.iter_mut().zip(src[r0..r1].iter()) {
            *d = s * scale;
        }
    });
}

/// Computes `s[i] = r[i] - alpha * q[i]` in parallel for BiCGSTAB.
#[inline]
fn bicgstab_form_s(r: &[f64], alpha: f64, q: &[f64], s: &mut [f64], threads: usize) {
    let nt = effective_threads_for_len(s.len(), threads);
    if nt <= 1 {
        for ((si, &ri), &qi) in s.iter_mut().zip(r.iter()).zip(q.iter()) {
            *si = ri - alpha * qi;
        }
        return;
    }
    let ranges = aligned_ranges(s.len(), nt, 64);
    par_chunks_mut_ranges(s, &ranges, |_idx, r0, r1, s_chunk| {
        for ((si, &ri), &qi) in s_chunk.iter_mut().zip(r[r0..r1].iter()).zip(q[r0..r1].iter()) {
            *si = ri - alpha * qi;
        }
    });
}

/// Fuses `x += alpha * y + omega * z` and `r = s - omega * t` for BiCGSTAB in one parallel pass.
#[inline]
fn bicgstab_update_xr(alpha: f64, omega: f64, y: &[f64], z: &[f64], s: &[f64], t: &[f64], x: &mut [f64], r: &mut [f64], threads: usize) {
    let n = x.len();
    let nt = effective_threads_for_len(n, threads);
    if nt <= 1 {
        for i in 0..n {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        return;
    }
    let ranges = aligned_ranges(n, nt, 64);
    let _ = par_chunks_mut2_map(x, &ranges, r, &ranges, |_idx, r0, r1, x_chunk, r_chunk| {
        for local in 0..(r1 - r0) {
            let g = r0 + local;
            x_chunk[local] += alpha * y[g] + omega * z[g];
            r_chunk[local] = s[g] - omega * t[g];
        }
    });
}

/// Updates `p[i] = r[i] + beta * (p[i] - omega * q[i])` in parallel for BiCGSTAB.
#[inline]
fn bicgstab_update_p(r: &[f64], beta: f64, omega: f64, q: &[f64], p: &mut [f64], threads: usize) {
    let nt = effective_threads_for_len(p.len(), threads);
    if nt <= 1 {
        for ((pi, &ri), &qi) in p.iter_mut().zip(r.iter()).zip(q.iter()) {
            *pi = ri + beta * (*pi - omega * qi);
        }
        return;
    }
    let ranges = aligned_ranges(p.len(), nt, 64);
    par_chunks_mut_ranges(p, &ranges, |_idx, r0, r1, p_chunk| {
        for ((pi, &ri), &qi) in p_chunk.iter_mut().zip(r[r0..r1].iter()).zip(q[r0..r1].iter()) {
            *pi = ri + beta * (*pi - omega * qi);
        }
    });
}

/// Computes `(c, s)` such that `[c, s; -s, c] * [a; b] = [r; 0]` without overflow/underflow.
#[inline]
fn givens_rotation(a: f64, b: f64) -> (f64, f64) {
    if b == 0.0 {
        (1.0, 0.0)
    } else if a == 0.0 {
        (0.0, b.signum())
    } else {
        let r = a.hypot(b);
        (a / r, b / r)
    }
}
