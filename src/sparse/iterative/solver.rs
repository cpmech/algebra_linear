//! Unified [`IterativeSolver`] handle and [`IterativeConfig`] presets.

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use web_time::Instant;

use super::error::{IterativeError, Result};
use super::krylov::{KrylovWorkspace, Method, solve_bicgstab, solve_gmres, solve_pcg};
use super::matrix::{CscView, CsrMatrix, CsrView};
use super::precond_amg::{AmgParams, AmgPrecond};
use super::precond_basic::{BlockJacobiPrecond, IdentityPrecond, JacobiPrecond, PrecondOp, SsorPrecond};
use super::precond_ilu::{Ilu0Precond, IlutParams, IlutPrecond};
use super::stats::IterativeStats;

/// Preconditioner choice for [`IterativeSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Preconditioner {
    /// No preconditioning (`M = I`).
    Identity,
    /// Point Jacobi (`M = diag(A)`).
    Jacobi,
    /// Block Jacobi inverting contiguous `block_size x block_size` diagonal blocks.
    BlockJacobi {
        /// Number of DOFs per nodal block (`1`, `2`, `3`, ...).
        block_size: usize,
    },
    /// Symmetric Successive Over-Relaxation (`0 < omega < 2`; `omega = 1.0` is Symmetric Gauss-Seidel).
    Ssor {
        /// Relaxation parameter `omega` in `(0, 2)`.
        omega: f64,
    },
    /// Zero-fill incomplete LU factorization (`ILU(0)`).
    Ilu0,
    /// Dual-threshold incomplete LU with threshold column pivoting (`ILUTP`).
    /// Suitable for non-symmetric and zero-diagonal indefinite saddle-point (KKT) systems.
    Ilut(IlutParams),
    /// Smoothed-Aggregation Algebraic Multigrid (SA-AMG) V-cycle.
    Amg(AmgParams),
}

/// Complete configuration for [`IterativeSolver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IterativeConfig {
    /// Krylov iteration method (`Pcg`, `BiCgStab`, or `Gmres`).
    pub method: Method,
    /// Preconditioner applied inside the Krylov loop.
    pub preconditioner: Preconditioner,
    /// Target relative residual tolerance `||b - A x||_2 / ||b||_2` (default `1e-10`).
    pub rel_tol: f64,
    /// Absolute residual floor `||b - A x||_2` (default `1e-14`).
    pub abs_tol: f64,
    /// Maximum Krylov iterations (`0` selects an automatic cap `n.clamp(500, 5_000)`).
    pub max_iterations: usize,
}

impl Default for IterativeConfig {
    fn default() -> Self {
        Self::spd_auto(1)
    }
}

impl IterativeConfig {
    /// Preset for symmetric positive-definite (SPD) systems using `PCG + SA-AMG(block_size)`.
    pub fn spd_auto(block_size: usize) -> Self {
        Self::pcg_amg(block_size)
    }

    /// Preset for general non-symmetric or indefinite saddle-point (KKT) systems using
    /// right-preconditioned `GMRES(50) + ILUTP`.
    pub fn general_auto() -> Self {
        Self::gmres_ilut()
    }

    /// `PCG` preconditioned with Smoothed-Aggregation AMG (`block_size` DOFs per node).
    pub fn pcg_amg(block_size: usize) -> Self {
        Self {
            method: Method::Pcg,
            preconditioner: Preconditioner::Amg(AmgParams::with_block_size(block_size)),
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
        }
    }

    /// `PCG` preconditioned with Block-Jacobi (`block_size` DOFs per node).
    pub fn pcg_block_jacobi(block_size: usize) -> Self {
        Self {
            method: Method::Pcg,
            preconditioner: Preconditioner::BlockJacobi { block_size },
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 0,
        }
    }

    /// `PCG` preconditioned with SSOR (`omega` in `(0, 2)`).
    pub fn pcg_ssor(omega: f64) -> Self {
        Self {
            method: Method::Pcg,
            preconditioner: Preconditioner::Ssor { omega },
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 0,
        }
    }

    /// Right-preconditioned `GMRES(50)` with pivoted `ILUTP`.
    pub fn gmres_ilut() -> Self {
        Self {
            method: Method::Gmres { restart: 50 },
            preconditioner: Preconditioner::Ilut(IlutParams::default()),
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
        }
    }

    /// Right-preconditioned `BiCGSTAB` with `ILU(0)`.
    pub fn bicgstab_ilu0() -> Self {
        Self {
            method: Method::BiCgStab,
            preconditioner: Preconditioner::Ilu0,
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
        }
    }

    fn validate(&self) -> Result<()> {
        if !self.rel_tol.is_finite() || self.rel_tol < 0.0 {
            return Err(IterativeError::InvalidConfig("rel_tol must be finite and >= 0"));
        }
        if !self.abs_tol.is_finite() || self.abs_tol < 0.0 {
            return Err(IterativeError::InvalidConfig("abs_tol must be finite and >= 0"));
        }
        if let Method::Gmres { restart } = self.method {
            if restart == 0 {
                return Err(IterativeError::InvalidConfig("GMRES restart must be >= 1"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum BuiltPrecond {
    Identity(IdentityPrecond),
    Jacobi(JacobiPrecond),
    BlockJacobi(BlockJacobiPrecond),
    Ssor(SsorPrecond),
    Ilu0(Ilu0Precond),
    Ilut(IlutPrecond),
    Amg(AmgPrecond),
}

impl BuiltPrecond {
    fn as_op(&self) -> &dyn PrecondOp {
        match self {
            Self::Identity(p) => p,
            Self::Jacobi(p) => p,
            Self::BlockJacobi(p) => p,
            Self::Ssor(p) => p,
            Self::Ilu0(p) => p,
            Self::Ilut(p) => p,
            Self::Amg(p) => p,
        }
    }
}

/// Reusable sparse iterative linear solver handle.
///
/// Call [`Self::setup_csc`], [`Self::setup_symmetric_csc`], or [`Self::setup_csr`] once to
/// ingest `A` and construct the preconditioner, then call [`Self::solve`],
/// [`Self::solve_in_place`], or [`Self::solve_warm`] for one or many right-hand sides with
/// zero heap allocation inside the Krylov iteration loop.
#[derive(Clone, Debug)]
pub struct IterativeSolver {
    config: IterativeConfig,
    matrix: Option<CsrMatrix>,
    precond: Option<BuiltPrecond>,
    workspace: KrylovWorkspace,
    stats: Option<IterativeStats>,
}

impl IterativeSolver {
    /// Creates a new solver handle with the given configuration.
    pub fn new(config: IterativeConfig) -> Self {
        Self {
            config,
            matrix: None,
            precond: None,
            workspace: KrylovWorkspace::default(),
            stats: None,
        }
    }

    /// Returns the active [`IterativeConfig`].
    #[inline]
    pub fn config(&self) -> IterativeConfig {
        self.config
    }

    /// Returns statistics from the most recent `setup_*` or `solve*` call.
    #[inline]
    pub fn stats(&self) -> Option<&IterativeStats> {
        self.stats.as_ref()
    }

    /// Sets up the solver from a general square compressed sparse column (CSC) matrix.
    ///
    /// Transposes CSC to CSR internally in `O(nnz)` time so row-oriented preconditioners and
    /// SpMV execute at peak speed. If `A` is symmetric, prefer [`Self::setup_symmetric_csc`] to
    /// skip the transpose.
    pub fn setup_csc(&mut self, col_ptr: &[usize], row_idx: &[usize], values: &[f64]) -> Result<()> {
        self.config.validate()?;
        let start = Instant::now();
        let view = CscView::new(col_ptr, row_idx, values)?;
        let matrix = CsrMatrix::from_csc_view(view);
        self.finish_setup(matrix, start)
    }

    /// Sets up the solver from a **symmetric** square CSC matrix without transposing.
    ///
    /// For a symmetric matrix `A = A^T`, CSC `(col_ptr, row_idx, values)` is identical to CSR
    /// `(row_ptr, col_idx, values)`, saving the transpose pass and temporary workspace.
    pub fn setup_symmetric_csc(&mut self, col_ptr: &[usize], row_idx: &[usize], values: &[f64]) -> Result<()> {
        self.config.validate()?;
        let start = Instant::now();
        let view = CscView::new(col_ptr, row_idx, values)?;
        let matrix = CsrMatrix::from_symmetric_csc_view(view);
        self.finish_setup(matrix, start)
    }

    /// Sets up the solver directly from a square compressed sparse row (CSR) matrix.
    pub fn setup_csr(&mut self, row_ptr: &[usize], col_idx: &[usize], values: &[f64]) -> Result<()> {
        self.config.validate()?;
        let start = Instant::now();
        let view = CsrView::new(row_ptr, col_idx, values)?;
        let matrix = CsrMatrix::from_csr_view(view);
        self.finish_setup(matrix, start)
    }

    fn finish_setup(&mut self, matrix: CsrMatrix, start: Instant) -> Result<()> {
        let built = match self.config.preconditioner {
            Preconditioner::Identity => BuiltPrecond::Identity(IdentityPrecond),
            Preconditioner::Jacobi => BuiltPrecond::Jacobi(JacobiPrecond::setup(&matrix)?),
            Preconditioner::BlockJacobi { block_size } => BuiltPrecond::BlockJacobi(BlockJacobiPrecond::setup(&matrix, block_size)?),
            Preconditioner::Ssor { omega } => BuiltPrecond::Ssor(SsorPrecond::setup(&matrix, omega)?),
            Preconditioner::Ilu0 => BuiltPrecond::Ilu0(Ilu0Precond::setup(&matrix)?),
            Preconditioner::Ilut(params) => BuiltPrecond::Ilut(IlutPrecond::setup(&matrix, params)?),
            Preconditioner::Amg(params) => BuiltPrecond::Amg(AmgPrecond::setup(&matrix, params)?),
        };

        let op = built.as_op();
        let n = matrix.nrows;
        let nnz_matrix = matrix.nnz();
        let nnz_precond = op.nnz();
        let amg_levels = op.amg_levels();
        self.workspace.resize(self.config.method, n, op.scratch_len());

        let setup_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.matrix = Some(matrix);
        self.precond = Some(built);
        self.stats = Some(IterativeStats {
            setup_ns,
            solve_ns: 0,
            iterations: 0,
            rel_residual: 0.0,
            nnz_matrix,
            nnz_precond,
            amg_levels,
            converged: false,
        });
        Ok(())
    }

    /// Solves `A x = rhs` starting from `x = 0`, writing the solution into `x`.
    pub fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<IterativeStats> {
        x.fill(0.0);
        self.solve_warm(rhs, x)
    }

    /// Solves `A x = b` in-place, reading the right-hand side from `rhs_and_sol` and overwriting
    /// it with the solution `x` (starting from `x_0 = 0`).
    pub fn solve_in_place(&mut self, rhs_and_sol: &mut [f64]) -> Result<IterativeStats> {
        let rhs = rhs_and_sol.to_vec();
        rhs_and_sol.fill(0.0);
        self.solve_warm(&rhs, rhs_and_sol)
    }

    /// Solves `A x = rhs` using the incoming entries of `x` as the initial guess (warm start).
    pub fn solve_warm(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<IterativeStats> {
        let matrix = self.matrix.as_ref().ok_or(IterativeError::NotSetup)?;
        let precond = self.precond.as_ref().ok_or(IterativeError::NotSetup)?;
        let n = matrix.nrows;
        if rhs.len() != n || x.len() != n {
            return Err(IterativeError::BadShape("rhs and x lengths must equal matrix dimension"));
        }
        if rhs.iter().any(|v| !v.is_finite()) || x.iter().any(|v| !v.is_finite()) {
            return Err(IterativeError::NotFinite);
        }

        let max_iters = if self.config.max_iterations == 0 {
            n.clamp(500, 5_000)
        } else {
            self.config.max_iterations
        };

        let start = Instant::now();
        let op = precond.as_op();
        let outcome = match self.config.method {
            Method::Pcg => solve_pcg(
                matrix,
                op,
                rhs,
                x,
                self.config.rel_tol,
                self.config.abs_tol,
                max_iters,
                &mut self.workspace,
            ),
            Method::BiCgStab => solve_bicgstab(
                matrix,
                op,
                rhs,
                x,
                self.config.rel_tol,
                self.config.abs_tol,
                max_iters,
                &mut self.workspace,
            ),
            Method::Gmres { restart } => solve_gmres(
                matrix,
                op,
                rhs,
                x,
                restart,
                self.config.rel_tol,
                self.config.abs_tol,
                max_iters,
                &mut self.workspace,
            ),
        };
        let solve_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        match outcome {
            Ok(res) => {
                if let Some(st) = self.stats.as_mut() {
                    st.solve_ns = solve_ns;
                    st.iterations = res.iterations;
                    st.rel_residual = res.rel_residual;
                    st.converged = true;
                    return Ok(st.clone());
                }
                unreachable!("stats is always initialized after setup")
            }
            Err(err) => {
                if let Some(st) = self.stats.as_mut() {
                    st.solve_ns = solve_ns;
                    st.converged = false;
                    if let IterativeError::NonConverged { iterations, rel_residual } = err {
                        st.iterations = iterations;
                        st.rel_residual = rel_residual;
                    }
                }
                Err(err)
            }
        }
    }
}
