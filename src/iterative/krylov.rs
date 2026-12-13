//! Krylov subspace iterative solvers: PCG, BiCGSTAB, and right-preconditioned restarted GMRES.
//!
//! Reference algorithms:
//! - Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed.:
//!   - Algorithm 9.1 (Preconditioned Conjugate Gradient, PCG)
//!   - Algorithm 7.7 / §9.3 (Right-Preconditioned BiCGSTAB)
//!   - Algorithm 9.5 (Right-Preconditioned Restarted GMRES with Modified Gram-Schmidt and
//!     DGKS reorthogonalization, Daniel et al. 1976).
//!
//! Every Krylov driver verifies the true unpreconditioned residual `||b - A x||_2 / ||b||_2`
//! before reporting convergence and reuses internal scratch buffers across repeated solves.

use super::error::{Error, Result};
use super::matrix::{CsrMatrix, axpy_par, dot_par, norm2};
use super::precond_basic::PrecondOp;

/// Krylov subspace iteration method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Preconditioned Conjugate Gradient for symmetric positive-definite (SPD) systems.
    Pcg,
    /// Right-preconditioned Stabilized Bi-Conjugate Gradient for general non-symmetric systems.
    BiCgStab,
    /// Right-preconditioned restarted GMRES(`restart`) using Modified Gram-Schmidt with DGKS
    /// reorthogonalization and Givens rotations. Handles general and indefinite saddle-point systems.
    Gmres {
        /// Krylov subspace dimension before restart (typically `30` to `100`; default `50`).
        restart: usize,
    },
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
    gmres_h: Vec<f64>,
    gmres_cs: Vec<f64>,
    gmres_sn: Vec<f64>,
    gmres_g: Vec<f64>,
    gmres_y: Vec<f64>,
    precond_scratch: Vec<f64>,
}

impl KrylovWorkspace {
    /// Ensures all buffers required for `(method, n, precond_scratch_len)` are allocated.
    pub(crate) fn resize(&mut self, method: Method, n: usize, precond_scratch_len: usize) {
        self.r.resize(n, 0.0);
        self.z.resize(n, 0.0);
        self.p.resize(n, 0.0);
        self.q.resize(n, 0.0);
        self.precond_scratch.resize(precond_scratch_len, 0.0);

        match method {
            Method::Pcg => {
                self.r_hat.clear();
                self.s.clear();
                self.t.clear();
                self.y.clear();
                self.gmres_v.clear();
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
                self.gmres_h.resize((m + 1) * m, 0.0);
                self.gmres_cs.resize(m, 0.0);
                self.gmres_sn.resize(m, 0.0);
                self.gmres_g.resize(m + 1, 0.0);
                self.gmres_y.resize(m, 0.0);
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

/// Runs Preconditioned Conjugate Gradient (`Method::Pcg`) for SPD `A x = b`.
pub(crate) fn solve_pcg(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    abs_tol: f64,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    let n = a.nrows;
    if n == 0 {
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }

    let b_norm = norm2(b);
    if b_norm == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let tol = (rel_tol * b_norm).max(abs_tol);

    a.residual_par(b, x, &mut ws.r, threads);
    let mut r_norm = norm2(&ws.r);
    if r_norm <= tol {
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: r_norm / b_norm,
        });
    }

    precond.apply(a, &ws.r, &mut ws.z, &mut ws.precond_scratch, threads);
    ws.p.copy_from_slice(&ws.z);
    let mut rz = dot_par(&ws.r, &ws.z, threads);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(Error::Breakdown { method: "PCG", iteration: 0 });
    }

    let mut refreshes = 0usize;

    for iter in 0..max_iters {
        a.spmv_par(&ws.p, &mut ws.q, threads);
        let pq = dot_par(&ws.p, &ws.q, threads);
        if !pq.is_finite() || pq <= 0.0 {
            return Err(Error::Breakdown {
                method: "PCG",
                iteration: iter,
            });
        }

        let alpha = rz / pq;
        axpy_par(alpha, &ws.p, x, threads);
        axpy_par(-alpha, &ws.q, &mut ws.r, threads);

        r_norm = norm2(&ws.r);
        if !r_norm.is_finite() {
            return Err(Error::Breakdown {
                method: "PCG",
                iteration: iter,
            });
        }

        if r_norm <= tol {
            // Explicit true residual verification.
            a.residual_par(b, x, &mut ws.r, threads);
            let true_norm = norm2(&ws.r);
            if true_norm <= tol {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_norm / b_norm,
                });
            }
            // Recursive residual drifted; refresh search direction from true residual.
            refreshes += 1;
            if refreshes > 4 {
                return Err(Error::NonConverged {
                    iterations: iter + 1,
                    rel_residual: true_norm / b_norm,
                });
            }
            precond.apply(a, &ws.r, &mut ws.z, &mut ws.precond_scratch, threads);
            ws.p.copy_from_slice(&ws.z);
            rz = dot_par(&ws.r, &ws.z, threads);
            if !rz.is_finite() || rz <= 0.0 {
                return Err(Error::Breakdown {
                    method: "PCG",
                    iteration: iter + 1,
                });
            }
            continue;
        }

        precond.apply(a, &ws.r, &mut ws.z, &mut ws.precond_scratch, threads);
        let rz_new = dot_par(&ws.r, &ws.z, threads);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(Error::Breakdown {
                method: "PCG",
                iteration: iter + 1,
            });
        }

        let beta = rz_new / rz;
        for (pi, &zi) in ws.p.iter_mut().zip(ws.z.iter()) {
            *pi = zi + beta * (*pi);
        }
        rz = rz_new;
    }

    a.residual_par(b, x, &mut ws.r, threads);
    let final_rel = norm2(&ws.r) / b_norm;
    Err(Error::NonConverged {
        iterations: max_iters,
        rel_residual: final_rel,
    })
}

/// Runs right-preconditioned BiCGSTAB (`Method::BiCgStab`) for general `A x = b`.
pub(crate) fn solve_bicgstab(
    a: &CsrMatrix,
    precond: &dyn PrecondOp,
    b: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    abs_tol: f64,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    let n = a.nrows;
    if n == 0 {
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }

    let b_norm = norm2(b);
    if b_norm == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let tol = (rel_tol * b_norm).max(abs_tol);

    a.residual_par(b, x, &mut ws.r, threads);
    let r0_norm = norm2(&ws.r);
    if r0_norm <= tol {
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: r0_norm / b_norm,
        });
    }

    ws.r_hat.copy_from_slice(&ws.r);
    ws.p.copy_from_slice(&ws.r);
    let mut rho = dot_par(&ws.r_hat, &ws.r, threads);
    let mut shadow_restarts = 0usize;

    for iter in 0..max_iters {
        if !rho.is_finite() || rho.abs() <= 1.0e-300 {
            // Restart shadow residual r_hat = r before declaring breakdown.
            shadow_restarts += 1;
            if shadow_restarts > 5 {
                return Err(Error::Breakdown {
                    method: "BiCGSTAB",
                    iteration: iter,
                });
            }
            a.residual_par(b, x, &mut ws.r, threads);
            let true_norm = norm2(&ws.r);
            if true_norm <= tol {
                return Ok(KrylovOutcome {
                    iterations: iter,
                    rel_residual: true_norm / b_norm,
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
        for ((si, &ri), &qi) in ws.s.iter_mut().zip(ws.r.iter()).zip(ws.q.iter()) {
            *si = ri - alpha * qi;
        }
        let s_norm = norm2(&ws.s);
        if s_norm <= tol {
            axpy_par(alpha, &ws.y, x, threads);
            a.residual_par(b, x, &mut ws.r, threads);
            let true_norm = norm2(&ws.r);
            if true_norm <= tol {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_norm / b_norm,
                });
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
            // Update with alpha step and restart shadow residual.
            axpy_par(alpha, &ws.y, x, threads);
            a.residual_par(b, x, &mut ws.r, threads);
            let true_norm = norm2(&ws.r);
            if true_norm <= tol {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_norm / b_norm,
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
        for ((xi, &yi), &zi) in x.iter_mut().zip(ws.y.iter()).zip(ws.z.iter()) {
            *xi += alpha * yi + omega * zi;
        }
        for ((ri, &si), &ti) in ws.r.iter_mut().zip(ws.s.iter()).zip(ws.t.iter()) {
            *ri = si - omega * ti;
        }

        let r_norm = norm2(&ws.r);
        if !r_norm.is_finite() {
            return Err(Error::Breakdown {
                method: "BiCGSTAB",
                iteration: iter,
            });
        }
        if r_norm <= tol {
            a.residual_par(b, x, &mut ws.r, threads);
            let true_norm = norm2(&ws.r);
            if true_norm <= tol {
                return Ok(KrylovOutcome {
                    iterations: iter + 1,
                    rel_residual: true_norm / b_norm,
                });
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

        for ((pi, &ri), &qi) in ws.p.iter_mut().zip(ws.r.iter()).zip(ws.q.iter()) {
            *pi = ri + beta * (*pi - omega * qi);
        }
        rho = rho_new;
    }

    a.residual_par(b, x, &mut ws.r, threads);
    let final_rel = norm2(&ws.r) / b_norm;
    Err(Error::NonConverged {
        iterations: max_iters,
        rel_residual: final_rel,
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
    rel_tol: f64,
    abs_tol: f64,
    max_iters: usize,
    ws: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    let n = a.nrows;
    if n == 0 {
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    if restart == 0 {
        return Err(Error::InvalidConfig("GMRES restart must be >= 1"));
    }

    let b_norm = norm2(b);
    if b_norm == 0.0 {
        x.fill(0.0);
        return Ok(KrylovOutcome {
            iterations: 0,
            rel_residual: 0.0,
        });
    }
    let tol = (rel_tol * b_norm).max(abs_tol);
    let m = restart.min(n).max(1);
    let h_rows = m + 1;

    let mut total_iters = 0usize;

    loop {
        a.residual_par(b, x, &mut ws.r, threads);
        let beta = norm2(&ws.r);
        if !beta.is_finite() {
            return Err(Error::Breakdown {
                method: "GMRES",
                iteration: total_iters,
            });
        }
        if beta <= tol {
            return Ok(KrylovOutcome {
                iterations: total_iters,
                rel_residual: beta / b_norm,
            });
        }
        if total_iters >= max_iters {
            return Err(Error::NonConverged {
                iterations: total_iters,
                rel_residual: beta / b_norm,
            });
        }

        // v_0 = r / beta.
        let inv_beta = 1.0 / beta;
        for i in 0..n {
            ws.gmres_v[i] = ws.r[i] * inv_beta;
        }
        ws.gmres_g.fill(0.0);
        ws.gmres_g[0] = beta;
        ws.gmres_h.fill(0.0);

        let mut k_done = 0usize;
        let mut happy_breakdown = false;

        for j in 0..m {
            if total_iters >= max_iters {
                break;
            }
            total_iters += 1;

            // z = M^{-1} v_j, q = A z.
            let vj_start = j * n;
            precond.apply(a, &ws.gmres_v[vj_start..vj_start + n], &mut ws.z, &mut ws.precond_scratch, threads);
            a.spmv_par(&ws.z, &mut ws.q, threads);

            let norm_before = norm2(&ws.q);

            // Modified Gram-Schmidt pass 1.
            for i in 0..=j {
                let vi = &ws.gmres_v[i * n..(i + 1) * n];
                let hij = dot_par(vi, &ws.q, threads);
                ws.gmres_h[i + j * h_rows] = hij;
                axpy_par(-hij, vi, &mut ws.q, threads);
            }

            // DGKS reorthogonalization pass 2 when cancellation occurred.
            let mut h_next = norm2(&ws.q);
            if h_next < core::f64::consts::FRAC_1_SQRT_2 * norm_before {
                for i in 0..=j {
                    let vi = &ws.gmres_v[i * n..(i + 1) * n];
                    let dh = dot_par(vi, &ws.q, threads);
                    ws.gmres_h[i + j * h_rows] += dh;
                    axpy_par(-dh, vi, &mut ws.q, threads);
                }
                h_next = norm2(&ws.q);
            }

            ws.gmres_h[(j + 1) + j * h_rows] = h_next;
            let v_next = &mut ws.gmres_v[(j + 1) * n..(j + 2) * n];
            if h_next > 0.0 {
                let inv_h = 1.0 / h_next;
                for (dst, &src) in v_next.iter_mut().zip(ws.q.iter()) {
                    *dst = src * inv_h;
                }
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
            if ws.gmres_g[j + 1].abs() <= tol || happy_breakdown {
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
                    method: "GMRES",
                    iteration: total_iters,
                });
            }
            ws.gmres_y[i] = sum / diag;
        }

        // Form p = V_{k_done} y and update x += M^{-1} p.
        ws.p.fill(0.0);
        for col in 0..k_done {
            let yc = ws.gmres_y[col];
            if yc != 0.0 {
                let vc = &ws.gmres_v[col * n..(col + 1) * n];
                axpy_par(yc, vc, &mut ws.p, threads);
            }
        }
        precond.apply(a, &ws.p, &mut ws.z, &mut ws.precond_scratch, threads);
        axpy_par(1.0, &ws.z, x, threads);

        if happy_breakdown {
            a.residual_par(b, x, &mut ws.r, threads);
            let true_norm = norm2(&ws.r);
            if true_norm <= tol {
                return Ok(KrylovOutcome {
                    iterations: total_iters,
                    rel_residual: true_norm / b_norm,
                });
            }
            return Err(Error::Breakdown {
                method: "GMRES",
                iteration: total_iters,
            });
        }
    }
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
