//! Unified [`Solver`] handle and [`Config`] presets.

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use web_time::Instant;

use super::error::{Error, Result};
use super::krylov::{KrylovWorkspace, Method, solve_bicgstab, solve_gmres, solve_pcg};
use super::matrix::{CscView, CsrMatrix, CsrView};
use super::parallel::resolve_threads;
use super::precond_amg::{AmgParams, AmgPrecond};
use super::precond_basic::{BlockJacobiPrecond, IdentityPrecond, JacobiPrecond, PrecondOp, SsorPrecond};
use super::precond_ilu::{Ilu0Precond, IlutParams, IlutPrecond};
use super::stats::Stats;

/// Preconditioner choice for [`Solver`].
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

/// Complete configuration for [`Solver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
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
    /// When `true`, equilibrates `A` before preconditioning (symmetric diagonal scaling for `Pcg`;
    /// 3-pass Ruiz infinity-norm row/column scaling for `BiCgStab`/`Gmres`).
    pub equilibrate: bool,
    /// Number of worker threads for parallel setup and solve kernels (`0` = automatic via
    /// `std::thread::available_parallelism()`, capped at 8; `1` = single-threaded; ignored on `wasm32`).
    pub num_threads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self::spd(1)
    }
}

impl Config {
    /// Default preset for symmetric positive-definite (SPD) systems (`PCG + SA-AMG(block_size)`).
    #[inline]
    pub fn spd(block_size: usize) -> Self {
        Self::pcg_amg(block_size)
    }

    /// Default preset for general non-symmetric or indefinite saddle-point (KKT) systems
    /// (`GMRES(50) + ILUTP`).
    #[inline]
    pub fn general() -> Self {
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
            equilibrate: false,
            num_threads: 0,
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
            equilibrate: false,
            num_threads: 0,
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
            equilibrate: false,
            num_threads: 0,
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
            equilibrate: false,
            num_threads: 0,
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
            equilibrate: false,
            num_threads: 0,
        }
    }

    /// Sets the target relative residual tolerance.
    #[inline]
    pub fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = rel_tol;
        self
    }

    /// Sets the absolute residual floor.
    #[inline]
    pub fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.abs_tol = abs_tol;
        self
    }

    /// Sets the maximum number of Krylov iterations (`0` chooses an automatic cap).
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Enables or disables matrix equilibration before preconditioning and solve.
    #[inline]
    pub fn with_equilibration(mut self, equilibrate: bool) -> Self {
        self.equilibrate = equilibrate;
        self
    }

    /// Sets the thread count (`0` = automatic, `1` = single-threaded).
    #[inline]
    pub fn with_num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = num_threads;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.rel_tol.is_finite() || self.rel_tol < 0.0 {
            return Err(Error::InvalidConfig("rel_tol must be finite and >= 0"));
        }
        if !self.abs_tol.is_finite() || self.abs_tol < 0.0 {
            return Err(Error::InvalidConfig("abs_tol must be finite and >= 0"));
        }
        if let Method::Gmres { restart } = self.method {
            if restart == 0 {
                return Err(Error::InvalidConfig("GMRES restart must be >= 1"));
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

#[derive(Clone, Debug)]
struct Equilibration {
    row_scale: Vec<f64>,
    col_scale: Vec<f64>,
    rhs_scaled: Vec<f64>,
    x_scaled: Vec<f64>,
}

/// Reusable iterative sparse linear solver handle.
///
/// Call [`Self::setup_csc`], [`Self::setup_symmetric_csc`], or [`Self::setup_csr`] once to
/// ingest `A` and construct the preconditioner, then call [`Self::solve`],
/// [`Self::solve_in_place`], or [`Self::solve_warm`] for one or many right-hand sides with
/// zero heap allocation inside the Krylov iteration loop.
///
/// For single-RHS convenience, use [`Self::solve_csc`], [`Self::solve_symmetric_csc`], or
/// [`Self::solve_csr`].
#[derive(Clone, Debug)]
pub struct Solver {
    config: Config,
    matrix: Option<CsrMatrix>,
    equil: Option<Equilibration>,
    precond: Option<BuiltPrecond>,
    workspace: KrylovWorkspace,
    stats: Option<Stats>,
}

impl Solver {
    /// Creates a new solver handle with the given configuration.
    pub fn new(config: Config) -> Self {
        Self {
            config,
            matrix: None,
            equil: None,
            precond: None,
            workspace: KrylovWorkspace::default(),
            stats: None,
        }
    }

    /// One-shot convenience helper: sets up from general CSC and solves `A x = rhs` in place.
    pub fn solve_csc(config: Config, col_ptr: &[usize], row_idx: &[usize], values: &[f64], rhs_and_sol: &mut [f64]) -> Result<Stats> {
        let mut solver = Self::new(config);
        solver.setup_csc(col_ptr, row_idx, values)?;
        solver.solve_in_place(rhs_and_sol)
    }

    /// One-shot convenience helper: sets up from symmetric CSC (no transpose) and solves in place.
    pub fn solve_symmetric_csc(config: Config, col_ptr: &[usize], row_idx: &[usize], values: &[f64], rhs_and_sol: &mut [f64]) -> Result<Stats> {
        let mut solver = Self::new(config);
        solver.setup_symmetric_csc(col_ptr, row_idx, values)?;
        solver.solve_in_place(rhs_and_sol)
    }

    /// One-shot convenience helper: sets up from CSR directly and solves `A x = rhs` in place.
    pub fn solve_csr(config: Config, row_ptr: &[usize], col_idx: &[usize], values: &[f64], rhs_and_sol: &mut [f64]) -> Result<Stats> {
        let mut solver = Self::new(config);
        solver.setup_csr(row_ptr, col_idx, values)?;
        solver.solve_in_place(rhs_and_sol)
    }

    /// Returns the active [`Config`].
    #[inline]
    pub fn config(&self) -> Config {
        self.config
    }

    /// Returns statistics from the most recent `setup_*` or `solve*` call.
    #[inline]
    pub fn stats(&self) -> Option<&Stats> {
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

    fn finish_setup(&mut self, mut matrix: CsrMatrix, start: Instant) -> Result<()> {
        let n = matrix.nrows;
        let equil = if self.config.equilibrate && n > 0 {
            let (row_scale, col_scale) = match self.config.method {
                Method::Pcg => {
                    let d = matrix.equilibrate_symmetric();
                    (d.clone(), d)
                }
                Method::BiCgStab | Method::Gmres { .. } => matrix.equilibrate_ruiz(3),
            };
            Some(Equilibration {
                row_scale,
                col_scale,
                rhs_scaled: vec![0.0; n],
                x_scaled: vec![0.0; n],
            })
        } else {
            None
        };

        let threads = resolve_threads(self.config.num_threads);
        let built = match self.config.preconditioner {
            Preconditioner::Identity => BuiltPrecond::Identity(IdentityPrecond),
            Preconditioner::Jacobi => BuiltPrecond::Jacobi(JacobiPrecond::setup(&matrix)?),
            Preconditioner::BlockJacobi { block_size } => BuiltPrecond::BlockJacobi(BlockJacobiPrecond::setup(&matrix, block_size)?),
            Preconditioner::Ssor { omega } => BuiltPrecond::Ssor(SsorPrecond::setup(&matrix, omega)?),
            Preconditioner::Ilu0 => BuiltPrecond::Ilu0(Ilu0Precond::setup(&matrix)?),
            Preconditioner::Ilut(params) => BuiltPrecond::Ilut(IlutPrecond::setup(&matrix, params)?),
            Preconditioner::Amg(params) => BuiltPrecond::Amg(AmgPrecond::setup(&matrix, params, threads)?),
        };

        let op = built.as_op();
        let nnz_matrix = matrix.nnz();
        let nnz_precond = op.nnz();
        let amg_levels = op.amg_levels();
        self.workspace.resize(self.config.method, n, op.scratch_len());

        let setup_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.matrix = Some(matrix);
        self.equil = equil;
        self.precond = Some(built);
        self.stats = Some(Stats {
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
    pub fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<Stats> {
        x.fill(0.0);
        self.solve_warm(rhs, x)
    }

    /// Solves `A x = b` in-place, reading the right-hand side from `rhs_and_sol` and overwriting
    /// it with the solution `x` (starting from `x_0 = 0`).
    pub fn solve_in_place(&mut self, rhs_and_sol: &mut [f64]) -> Result<Stats> {
        let rhs = rhs_and_sol.to_vec();
        rhs_and_sol.fill(0.0);
        self.solve_warm(&rhs, rhs_and_sol)
    }

    /// Solves `A x = rhs` using the incoming entries of `x` as the initial guess (warm start).
    pub fn solve_warm(&mut self, rhs: &[f64], x: &mut [f64]) -> Result<Stats> {
        let matrix = self.matrix.as_ref().ok_or(Error::NotSetup)?;
        let precond = self.precond.as_ref().ok_or(Error::NotSetup)?;
        let n = matrix.nrows;
        if rhs.len() != n || x.len() != n {
            return Err(Error::BadShape("rhs and x lengths must equal matrix dimension"));
        }
        if rhs.iter().any(|v| !v.is_finite()) || x.iter().any(|v| !v.is_finite()) {
            return Err(Error::NotFinite);
        }

        let max_iters = if self.config.max_iterations == 0 {
            n.clamp(500, 5_000)
        } else {
            self.config.max_iterations
        };

        let start = Instant::now();
        let op = precond.as_op();
        let threads = resolve_threads(self.config.num_threads);

        let outcome = if let Some(eq) = self.equil.as_mut() {
            // Solve (D_r A D_c) y = D_r b, with initial guess y_0 = D_c^{-1} x_0, then x = D_c y.
            for i in 0..n {
                eq.rhs_scaled[i] = eq.row_scale[i] * rhs[i];
                eq.x_scaled[i] = x[i] / eq.col_scale[i];
            }
            let res = run_krylov(
                self.config.method,
                matrix,
                op,
                &eq.rhs_scaled,
                &mut eq.x_scaled,
                self.config.rel_tol,
                self.config.abs_tol,
                max_iters,
                &mut self.workspace,
                threads,
            );
            for i in 0..n {
                x[i] = eq.col_scale[i] * eq.x_scaled[i];
            }
            res
        } else {
            run_krylov(
                self.config.method,
                matrix,
                op,
                rhs,
                x,
                self.config.rel_tol,
                self.config.abs_tol,
                max_iters,
                &mut self.workspace,
                threads,
            )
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
                    if let Error::NonConverged { iterations, rel_residual } = err {
                        st.iterations = iterations;
                        st.rel_residual = rel_residual;
                    }
                }
                Err(err)
            }
        }
    }
}

fn run_krylov(
    method: Method,
    matrix: &CsrMatrix,
    op: &dyn PrecondOp,
    rhs: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    abs_tol: f64,
    max_iters: usize,
    workspace: &mut KrylovWorkspace,
    threads: usize,
) -> Result<super::krylov::KrylovOutcome> {
    match method {
        Method::Pcg => solve_pcg(matrix, op, rhs, x, rel_tol, abs_tol, max_iters, workspace, threads),
        Method::BiCgStab => solve_bicgstab(matrix, op, rhs, x, rel_tol, abs_tol, max_iters, workspace, threads),
        Method::Gmres { restart } => solve_gmres(matrix, op, rhs, x, restart, rel_tol, abs_tol, max_iters, workspace, threads),
    }
}
