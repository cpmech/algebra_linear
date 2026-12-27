//! Unified [`Solver`] handle and [`Config`] presets.
//!
//! Reference algorithms:
//! - Ruiz, D. (2001). "A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in
//!   Matrices", Tech. Rep. RAL-TR-2001-034.
//! - Day, D. & Heroux, M. A. (2001). "Solving Complex-Valued Linear Systems via Equivalent Real
//!   Formulations", *SIAM J. Sci. Comput.* 23(2):480–498 (`K2` interleaved `2x2` formulation).

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use web_time::Instant;

use super::error::{Error, Result};
use super::krylov::{
    KrylovOutcome, KrylovWorkspace, Method, StoppingContext, solve_bicgstab, solve_fcg, solve_fgmres, solve_gmres, solve_minres, solve_pcg,
};
use super::matrix::{CscView, CsrMatrix, CsrView, norm2_par};
use super::ordering::{mc64_lite_row_perm, rcm_ordering};
use super::parallel::resolve_threads;
use super::precond_amg::{AmgCoarsening, AmgCycle, AmgParams, AmgPrecond, AmgSmoother};
use super::precond_basic::{BlockJacobiPrecond, IdentityPrecond, JacobiPrecond, PrecondOp, SsorPrecond};
use super::precond_ilu::{Ilu0Precond, IlutParams, IlutPrecond};
use super::precond_ras::{RasParams, RasPrecond};
use super::stats::Stats;
use crate::Complex64;

/// Matrix size threshold above which [`Preconditioner::AutoGeneral`] switches from `ILUTP` to
/// parallel Restricted Additive Schwarz (`RAS`).
const AUTO_RAS_N_THRESH: usize = 150_000;

/// Matrix nonzero threshold above which [`Preconditioner::AutoGeneral`] switches from `ILUTP` to
/// parallel Restricted Additive Schwarz (`RAS`).
const AUTO_RAS_NNZ_THRESH: usize = 12_000_000;

/// Matrix size threshold above which [`Preconditioner::AutoGeneral`] clamps FGMRES restart to `25`
/// to bound Krylov basis memory usage.
const AUTO_RESTART_CLAMP_N: usize = 1_500_000;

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
    /// Smoothed-Aggregation Algebraic Multigrid (SA-AMG).
    Amg(AmgParams),
    /// Parallel Restricted Additive Schwarz domain decomposition (Cai & Sarkis 1999) with
    /// cache-resident local `ILUTP` subdomain solves.
    Ras(RasParams),
    /// Automatic SPD pipeline: profiles `A`, reroutes safely to [`Self::AutoGeneral`] if
    /// nonpositive diagonals are detected, detects nodal `block_size`, applies block-preserving
    /// symmetric equilibration when severe scaling disparity is present, and builds V-cycle
    /// Greedy SA-AMG with nodal `BlockHybridSgs`.
    AutoSpd,
    /// Automatic general/indefinite pipeline: profiles `A`, applies 5-pass Ruiz equilibration when
    /// needed, runs `MC64`-lite heavy-diagonal row matching when zero/tiny diagonals exist,
    /// applies Symmetric `RCM` ordering, and selects pivot-rescued `ILUTP` (moderate sizes) or
    /// parallel `RAS(overlap = 1)` (huge systems).
    AutoGeneral,
}

/// Complete configuration for [`Solver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    /// Krylov iteration method (`Pcg`, `Fcg`, `BiCgStab`, `Gmres`, `Fgmres`, or `Minres`).
    pub method: Method,
    /// Preconditioner applied inside the Krylov loop.
    pub preconditioner: Preconditioner,
    /// Target true unscaled relative residual tolerance `||b - A x||_2 / ||b||_2` (default `1e-10`;
    /// `1e-8` in `auto_spd` / `auto_general`).
    pub rel_tol: f64,
    /// Absolute unscaled residual floor `||b - A x||_2` (default `1e-14`).
    pub abs_tol: f64,
    /// Maximum Krylov iterations (`0` selects an automatic cap `n.clamp(500, 5_000)`).
    pub max_iterations: usize,
    /// When `true`, forces matrix equilibration before preconditioning (symmetric diagonal scaling
    /// for `Pcg`/`Fcg`/`Minres`; 5-pass Ruiz infinity-norm row/column scaling for
    /// `BiCgStab`/`Gmres`/`Fgmres`).
    /// Note that `AutoSpd` and `AutoGeneral` also enable equilibration automatically whenever
    /// matrix scaling ratios warrant it.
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

    /// Automatic high-performance preset for SPD systems (`PCG + AutoSpd`).
    ///
    /// Detects nodal `block_size` (`6`, `3`, `2`, `1`), applies block-preserving symmetric
    /// equilibration when severe scaling disparity is present, builds V-cycle Greedy SA-AMG with
    /// nodal `BlockHybridSgs`, and safely reroutes to `FGMRES(50) + AutoGeneral` if nonpositive
    /// diagonals are detected.
    pub fn auto_spd() -> Self {
        Self {
            method: Method::Pcg,
            preconditioner: Preconditioner::AutoSpd,
            rel_tol: 1.0e-8,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
            equilibrate: false,
            num_threads: 0,
        }
    }

    /// Automatic high-robustness preset for general non-symmetric, multi-scale, saddle-point, or
    /// huge circuit systems (`FGMRES(50) + AutoGeneral`).
    ///
    /// Profiles `A`, applies 5-pass Ruiz equilibration when needed, applies `MC64`-lite row
    /// matching and Symmetric `RCM` reordering, selects pivot-rescued `ILUTP` or parallel `RAS`,
    /// and clamps restart to `25` when `n > 1_500_000`.
    pub fn auto_general() -> Self {
        Self {
            method: Method::Fgmres { restart: 50 },
            preconditioner: Preconditioner::AutoGeneral,
            rel_tol: 1.0e-8,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
            equilibrate: false,
            num_threads: 0,
        }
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

    /// Preconditioned MINRES (`Method::Minres`) with the identity preconditioner for symmetric,
    /// possibly indefinite systems. Only `Identity`, positive-diagonal `Jacobi`, and positive-
    /// diagonal `SSOR` preconditioners are valid with MINRES; `Jacobi`/`SSOR` are selected by
    /// changing the public `preconditioner` field.
    pub fn minres() -> Self {
        Self {
            method: Method::Minres,
            preconditioner: Preconditioner::Identity,
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 0,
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
        if let Method::Gmres { restart } | Method::Fgmres { restart } = self.method {
            if restart == 0 {
                return Err(Error::InvalidConfig("GMRES restart must be >= 1"));
            }
        }
        if matches!(self.method, Method::Minres)
            && !matches!(
                self.preconditioner,
                Preconditioner::Identity | Preconditioner::Jacobi | Preconditioner::Ssor { .. }
            )
        {
            return Err(Error::InvalidConfig("MINRES supports only Identity, Jacobi, and SSOR preconditioners"));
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
    Ras(RasPrecond),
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
            Self::Ras(p) => p,
        }
    }
}

/// Equilibration and/or row/column permutation transform mapping between the caller's unscaled
/// original system `A x = b` and the working system `B x_work = rhs_work`.
#[derive(Clone, Debug)]
struct SystemTransform {
    /// Row scaling aligned to working row order: `row_scale_work[new_r] = dr[row_perm[new_r]]`.
    row_scale_work: Option<Vec<f64>>,
    /// Inverse row scaling aligned to working row order (`1 / row_scale_work[new_r]`).
    inv_row_scale_work: Option<Vec<f64>>,
    /// Column scaling aligned to working column order: `col_scale_work[new_c] = dc[col_perm[new_c]]`.
    col_scale_work: Option<Vec<f64>>,
    /// Optional row permutation (`row_perm[new_r] = orig_r`).
    row_perm: Option<Vec<usize>>,
    /// Optional column permutation (`col_perm[new_c] = orig_c`).
    col_perm: Option<Vec<usize>>,
    /// Reusable working right-hand side buffer.
    rhs_work: Vec<f64>,
    /// Reusable working solution buffer.
    x_work: Vec<f64>,
}

/// Reusable iterative sparse linear solver handle.
///
/// Call [`Self::setup_csc`], [`Self::setup_symmetric_csc`], [`Self::setup_csr`],
/// [`Self::setup_complex_csc`], or [`Self::setup_hermitian_csc`] once to ingest `A` and construct
/// the preconditioner, then call [`Self::solve`], [`Self::solve_in_place`], [`Self::solve_warm`],
/// or their complex twins for one or many right-hand sides with zero heap allocation inside the
/// Krylov iteration loop.
///
/// For single-RHS convenience, use [`Self::solve_csc`], [`Self::solve_symmetric_csc`],
/// [`Self::solve_csr`], [`Self::solve_complex_csc`], or [`Self::solve_hermitian_pd_csc`].
#[derive(Clone, Debug)]
pub struct Solver {
    config: Config,
    effective_method: Method,
    max_row_nnz: usize,
    matrix: Option<CsrMatrix>,
    transform: Option<SystemTransform>,
    precond: Option<BuiltPrecond>,
    workspace: KrylovWorkspace,
    stats: Option<Stats>,
    input_is_symmetric: bool,
}

impl Solver {
    /// Creates a new solver handle with the given configuration.
    pub fn new(config: Config) -> Self {
        Self {
            config,
            effective_method: config.method,
            max_row_nnz: 0,
            matrix: None,
            transform: None,
            precond: None,
            workspace: KrylovWorkspace::default(),
            stats: None,
            input_is_symmetric: false,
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

    /// One-shot convenience helper for general complex linear systems `A x = b` in CSC format
    /// using the interleaved `2x2` equivalent real formulation (`K2`, Day & Heroux 2001).
    ///
    /// Mapping each complex entry `a_{ij} = u + i v` to the contiguous `2x2` block `[u, -v; v, u]`
    /// preserves matrix bandwidth `2 * bw(A)` (instead of `n` in split `[Re -Im; Im Re]` ordering)
    /// and keeps purely imaginary diagonals (`Re(a_{ii}) = 0, Im(a_{ii}) != 0`) adjacent for
    /// immediate `2x2` pivoting/matching.
    pub fn solve_complex_csc(
        config: Config,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[Complex64],
        rhs_and_sol: &mut [Complex64],
    ) -> Result<Stats> {
        let mut solver = Self::new(config);
        solver.setup_complex_csc(col_ptr, row_idx, values)?;
        solver.solve_complex_in_place(rhs_and_sol)
    }

    /// One-shot convenience helper for complex Hermitian Positive Definite (`A = A^H`, `z^H A z > 0`)
    /// linear systems in full CSC format using the interleaved `2x2` equivalent real formulation
    /// (Day & Heroux 2001).
    ///
    /// Because the interleaved `2n x 2n` real matrix is strictly real SPD with `2x2` nodal blocks
    /// preserving the complex near-nullspace modes (`1` and `i`), pairing this entry with
    /// [`Config::auto_spd`] solves complex HPD systems at full `FCG(1) + SA-AMG` multigrid speed.
    pub fn solve_hermitian_pd_csc(
        config: Config,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[Complex64],
        rhs_and_sol: &mut [Complex64],
    ) -> Result<Stats> {
        let mut solver = Self::new(config);
        solver.setup_hermitian_csc(col_ptr, row_idx, values)?;
        solver.solve_complex_in_place(rhs_and_sol)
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
        self.input_is_symmetric = false;
        let start = Instant::now();
        let view = CscView::new(col_ptr, row_idx, values)?;
        let matrix = CsrMatrix::from_csc_view(view);
        self.finish_setup(matrix, 1, start)
    }

    /// Sets up the solver from a **symmetric** square CSC matrix without transposing.
    ///
    /// For a symmetric matrix `A = A^T`, CSC `(col_ptr, row_idx, values)` is identical to CSR
    /// `(row_ptr, col_idx, values)`, saving the transpose pass and temporary workspace.
    pub fn setup_symmetric_csc(&mut self, col_ptr: &[usize], row_idx: &[usize], values: &[f64]) -> Result<()> {
        self.config.validate()?;
        self.input_is_symmetric = true;
        let start = Instant::now();
        let view = CscView::new(col_ptr, row_idx, values)?;
        let matrix = CsrMatrix::from_symmetric_csc_view(view);
        self.finish_setup(matrix, 1, start)
    }

    /// Sets up the solver directly from a square compressed sparse row (CSR) matrix.
    pub fn setup_csr(&mut self, row_ptr: &[usize], col_idx: &[usize], values: &[f64]) -> Result<()> {
        self.config.validate()?;
        self.input_is_symmetric = false;
        let start = Instant::now();
        let view = CsrView::new(row_ptr, col_idx, values)?;
        let matrix = CsrMatrix::from_csr_view(view);
        self.finish_setup(matrix, 1, start)
    }

    /// Sets up the solver from a general complex square CSC matrix assembled into an interleaved
    /// `2n x 2n` real CSR matrix (`K2`, Day & Heroux 2001).
    ///
    /// Interleaving real and imaginary DOFs (`2*i`, `2*i + 1`) maps each complex entry
    /// `a_{ij} = u + i v` to the contiguous `2x2` block `[u, -v; v, u]`, keeping bandwidth at
    /// `2 * bw(A)` and avoiding split-ordering zero-diagonal blocks when `Re(a_{ii}) = 0`.
    pub fn setup_complex_csc(&mut self, col_ptr: &[usize], row_idx: &[usize], values: &[Complex64]) -> Result<()> {
        self.config.validate()?;
        self.input_is_symmetric = false;
        let start = Instant::now();
        let matrix = CsrMatrix::from_complex_csc(col_ptr, row_idx, values)?;
        self.finish_setup(matrix, 2, start)
    }

    /// Sets up the solver from a full **Hermitian** complex square CSC matrix (`A = A^H`)
    /// assembled directly into an interleaved `2n x 2n` real CSR matrix without transposing
    /// (Day & Heroux 2001).
    ///
    /// When `A` is Hermitian Positive Definite, the assembled `2n x 2n` real matrix is strictly
    /// real SPD with nodal block size `2 * b`, enabling [`Config::auto_spd`] (`FCG(1) + SA-AMG`).
    pub fn setup_hermitian_csc(&mut self, col_ptr: &[usize], row_idx: &[usize], values: &[Complex64]) -> Result<()> {
        self.config.validate()?;
        self.input_is_symmetric = true;
        let start = Instant::now();
        let matrix = CsrMatrix::from_hermitian_csc(col_ptr, row_idx, values)?;
        self.finish_setup(matrix, 2, start)
    }

    fn finish_setup(&mut self, mut matrix: CsrMatrix, min_block_size: usize, start: Instant) -> Result<()> {
        if matches!(self.config.method, Method::Minres) && !self.input_is_symmetric {
            return Err(Error::InvalidConfig("MINRES requires setup_symmetric_csc or setup_hermitian_csc"));
        }
        let n = matrix.nrows;
        let threads = resolve_threads(self.config.num_threads);
        let profile = matrix.profile();
        let max_row_nnz = profile.max_row_nnz;

        let mut raw_scales: Option<(Vec<f64>, Vec<f64>)> = None;
        let mut row_perm: Option<Vec<usize>> = None;
        let mut col_perm: Option<Vec<usize>> = None;
        let mut effective_method = self.config.method;

        let built = if n == 0 {
            BuiltPrecond::Identity(IdentityPrecond)
        } else {
            match self.config.preconditioner {
                Preconditioner::AutoSpd => {
                    if profile.has_nonpositive_diag {
                        // Caller passed an indefinite or zero-diagonal matrix to AutoSpd:
                        // safely reroute to the AutoGeneral pipeline rather than breaking down.
                        let (precond, meth, scales, rp, cp) =
                            setup_auto_general(&mut matrix, profile, self.config.equilibrate, Method::Fgmres { restart: 50 }, threads)?;
                        effective_method = meth;
                        raw_scales = scales;
                        row_perm = rp;
                        col_perm = cp;
                        precond
                    } else {
                        let block_size = matrix.detect_block_size_with_min(min_block_size);
                        if self.config.equilibrate || profile.needs_spd_equilibration() {
                            let d = matrix.equilibrate_symmetric_block(block_size);
                            raw_scales = Some((d.clone(), d));
                        }
                        let amg_params = AmgParams {
                            block_size,
                            auto_block_size: false,
                            cycle: AmgCycle::V,
                            coarsening: AmgCoarsening::Greedy,
                            smoother: AmgSmoother::SymmetricGaussSeidel,
                            ..AmgParams::default()
                        };
                        BuiltPrecond::Amg(AmgPrecond::setup(&matrix, amg_params, threads)?)
                    }
                }
                Preconditioner::AutoGeneral => {
                    let (precond, meth, scales, rp, cp) =
                        setup_auto_general(&mut matrix, profile, self.config.equilibrate, self.config.method, threads)?;
                    effective_method = meth;
                    raw_scales = scales;
                    row_perm = rp;
                    col_perm = cp;
                    precond
                }
                other => {
                    if self.config.equilibrate {
                        let scales = match self.config.method {
                            Method::Pcg | Method::Fcg | Method::Minres => {
                                let bs = if matches!(self.config.method, Method::Minres) {
                                    1
                                } else {
                                    match other {
                                        Preconditioner::BlockJacobi { block_size } => block_size,
                                        Preconditioner::Amg(p) if p.auto_block_size => matrix.detect_block_size_with_min(min_block_size),
                                        Preconditioner::Amg(p) => p.block_size,
                                        _ => min_block_size,
                                    }
                                };
                                let d = matrix.equilibrate_symmetric_block(bs);
                                (d.clone(), d)
                            }
                            Method::BiCgStab | Method::Gmres { .. } | Method::Fgmres { .. } => matrix.equilibrate_ruiz(5),
                        };
                        raw_scales = Some(scales);
                    }
                    if matches!(self.config.method, Method::Minres)
                        && matches!(other, Preconditioner::Jacobi | Preconditioner::Ssor { .. })
                        && matrix.extract_diagonal().iter().any(|&d| !d.is_finite() || d <= 0.0)
                    {
                        return Err(Error::InvalidConfig(
                            "MINRES Jacobi/SSOR preconditioners require a strictly positive diagonal",
                        ));
                    }
                    match other {
                        Preconditioner::Identity => BuiltPrecond::Identity(IdentityPrecond),
                        Preconditioner::Jacobi => BuiltPrecond::Jacobi(JacobiPrecond::setup(&matrix)?),
                        Preconditioner::BlockJacobi { block_size } => BuiltPrecond::BlockJacobi(BlockJacobiPrecond::setup(&matrix, block_size)?),
                        Preconditioner::Ssor { omega } => BuiltPrecond::Ssor(SsorPrecond::setup(&matrix, omega)?),
                        Preconditioner::Ilu0 => BuiltPrecond::Ilu0(Ilu0Precond::setup(&matrix)?),
                        Preconditioner::Ilut(params) => BuiltPrecond::Ilut(IlutPrecond::setup(&matrix, params)?),
                        Preconditioner::Amg(mut params) => {
                            if params.auto_block_size && min_block_size > 1 {
                                params.block_size = matrix.detect_block_size_with_min(min_block_size);
                                params.auto_block_size = false;
                            }
                            BuiltPrecond::Amg(AmgPrecond::setup(&matrix, params, threads)?)
                        }
                        Preconditioner::Ras(params) => BuiltPrecond::Ras(RasPrecond::setup(&matrix, params, threads)?),
                        Preconditioner::AutoSpd | Preconditioner::AutoGeneral => unreachable!(),
                    }
                }
            }
        };

        let transform = if raw_scales.is_some() || row_perm.is_some() || col_perm.is_some() {
            let (row_scale_work, inv_row_scale_work, col_scale_work) = if let Some((dr, dc)) = raw_scales {
                let rsw: Vec<f64> = match &row_perm {
                    Some(rp) => rp.iter().map(|&orig_r| dr[orig_r]).collect(),
                    None => dr,
                };
                let irsw: Vec<f64> = rsw.iter().map(|&s| 1.0 / s).collect();
                let csw: Vec<f64> = match &col_perm {
                    Some(cp) => cp.iter().map(|&orig_c| dc[orig_c]).collect(),
                    None => dc,
                };
                (Some(rsw), Some(irsw), Some(csw))
            } else {
                (None, None, None)
            };
            Some(SystemTransform {
                row_scale_work,
                inv_row_scale_work,
                col_scale_work,
                row_perm,
                col_perm,
                rhs_work: vec![0.0; n],
                x_work: vec![0.0; n],
            })
        } else {
            None
        };

        let op = built.as_op();
        let nnz_matrix = matrix.nnz();
        let nnz_precond = op.nnz();
        let amg_levels = op.amg_levels();
        self.workspace.resize(effective_method, n, op.scratch_len());

        let setup_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.effective_method = effective_method;
        self.max_row_nnz = max_row_nnz;
        self.matrix = Some(matrix);
        self.transform = transform;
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

        let start = Instant::now();
        let threads = resolve_threads(self.config.num_threads);

        let b_norm_unscaled = norm2_par(rhs, threads);
        if n == 0 || b_norm_unscaled == 0.0 {
            x.fill(0.0);
            let solve_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            if let Some(st) = self.stats.as_mut() {
                st.solve_ns = solve_ns;
                st.iterations = 0;
                st.rel_residual = 0.0;
                st.converged = true;
                return Ok(st.clone());
            }
            unreachable!("stats is always initialized after setup")
        }

        let target_unscaled = (self.config.rel_tol * b_norm_unscaled).max(self.config.abs_tol);
        let max_iters = if self.config.max_iterations == 0 {
            n.clamp(500, 5_000)
        } else {
            self.config.max_iterations
        };

        let op = precond.as_op();
        let outcome = if let Some(tr) = self.transform.as_mut() {
            // Map rhs -> rhs_work and x -> x_work under scaling and/or permutation.
            for new_r in 0..n {
                let orig_r = tr.row_perm.as_ref().map_or(new_r, |p| p[new_r]);
                let rs = tr.row_scale_work.as_ref().map_or(1.0, |s| s[new_r]);
                tr.rhs_work[new_r] = rs * rhs[orig_r];
            }
            for new_c in 0..n {
                let orig_c = tr.col_perm.as_ref().map_or(new_c, |p| p[new_c]);
                let cs = tr.col_scale_work.as_ref().map_or(1.0, |s| s[new_c]);
                tr.x_work[new_c] = x[orig_c] / cs;
            }
            let ctx = StoppingContext {
                b_norm_unscaled,
                target_unscaled,
                max_row_nnz: self.max_row_nnz,
                inv_row_scale: tr.inv_row_scale_work.as_deref(),
            };
            let res = run_krylov(
                self.effective_method,
                matrix,
                op,
                &tr.rhs_work,
                &mut tr.x_work,
                &ctx,
                max_iters,
                &mut self.workspace,
                threads,
            );
            for new_c in 0..n {
                let orig_c = tr.col_perm.as_ref().map_or(new_c, |p| p[new_c]);
                let cs = tr.col_scale_work.as_ref().map_or(1.0, |s| s[new_c]);
                x[orig_c] = cs * tr.x_work[new_c];
            }
            res
        } else {
            let ctx = StoppingContext {
                b_norm_unscaled,
                target_unscaled,
                max_row_nnz: self.max_row_nnz,
                inv_row_scale: None,
            };
            run_krylov(self.effective_method, matrix, op, rhs, x, &ctx, max_iters, &mut self.workspace, threads)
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

    /// Solves a complex linear system `A x = rhs` starting from `x = 0` after
    /// [`Self::setup_complex_csc`] or [`Self::setup_hermitian_csc`].
    pub fn solve_complex(&mut self, rhs: &[Complex64], x: &mut [Complex64]) -> Result<Stats> {
        x.fill(Complex64::new(0.0, 0.0));
        self.solve_complex_warm(rhs, x)
    }

    /// Solves a complex linear system `A x = b` in place after [`Self::setup_complex_csc`] or
    /// [`Self::setup_hermitian_csc`].
    pub fn solve_complex_in_place(&mut self, rhs_and_sol: &mut [Complex64]) -> Result<Stats> {
        let rhs = rhs_and_sol.to_vec();
        rhs_and_sol.fill(Complex64::new(0.0, 0.0));
        self.solve_complex_warm(&rhs, rhs_and_sol)
    }

    /// Solves a complex linear system `A x = rhs` using the incoming entries of `x` as the
    /// initial guess after [`Self::setup_complex_csc`] or [`Self::setup_hermitian_csc`].
    pub fn solve_complex_warm(&mut self, rhs: &[Complex64], x: &mut [Complex64]) -> Result<Stats> {
        let matrix = self.matrix.as_ref().ok_or(Error::NotSetup)?;
        let n2 = matrix.nrows;
        if n2 % 2 != 0 || rhs.len() * 2 != n2 || x.len() * 2 != n2 {
            return Err(Error::BadShape(
                "complex rhs and x lengths must equal half the interleaved matrix dimension",
            ));
        }
        let mut rhs_real = Vec::with_capacity(n2);
        for z in rhs {
            rhs_real.push(z.re);
            rhs_real.push(z.im);
        }
        let mut x_real = Vec::with_capacity(n2);
        for z in x.iter() {
            x_real.push(z.re);
            x_real.push(z.im);
        }
        let res = self.solve_warm(&rhs_real, &mut x_real);
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = Complex64::new(x_real[2 * i], x_real[2 * i + 1]);
        }
        res
    }
}

fn setup_auto_general(
    matrix: &mut CsrMatrix,
    profile: super::matrix::MatrixProfile,
    force_equilibrate: bool,
    requested_method: Method,
    threads: usize,
) -> Result<(BuiltPrecond, Method, Option<(Vec<f64>, Vec<f64>)>, Option<Vec<usize>>, Option<Vec<usize>>)> {
    let n = matrix.nrows;
    let effective_method = match requested_method {
        Method::Fgmres { restart } | Method::Gmres { restart } => Method::Fgmres {
            restart: if n > AUTO_RESTART_CLAMP_N { restart.min(25) } else { restart },
        },
        Method::Pcg | Method::Fcg => Method::Fgmres {
            restart: if n > AUTO_RESTART_CLAMP_N { 25 } else { 50 },
        },
        Method::BiCgStab => Method::BiCgStab,
        Method::Minres => unreachable!("MINRES cannot use automatic preconditioners"),
    };

    let did_equil = force_equilibrate || profile.needs_equilibration();
    let scales = if did_equil { Some(matrix.equilibrate_ruiz(5)) } else { None };
    let post_profile = if did_equil { matrix.profile() } else { profile };

    let mc_row_perm = if post_profile.zero_or_tiny_diag_count > 0 || post_profile.min_diag_ratio < 1.0e-2 {
        Some(mc64_lite_row_perm(matrix))
    } else {
        None
    };

    let rcm_perm = rcm_ordering(matrix, mc_row_perm.as_deref());
    let combined_row_perm: Vec<usize> = match &mc_row_perm {
        Some(mc) => rcm_perm.iter().map(|&k| mc[k]).collect(),
        None => rcm_perm.clone(),
    };
    let is_identity = combined_row_perm.iter().enumerate().all(|(i, &r)| i == r) && rcm_perm.iter().enumerate().all(|(i, &c)| i == c);

    let (row_perm, col_perm) = if is_identity {
        (None, None)
    } else {
        *matrix = matrix.permute(&combined_row_perm, &rcm_perm);
        (Some(combined_row_perm), Some(rcm_perm))
    };

    let still_has_zero_diag = matrix.extract_diagonal().contains(&0.0);

    let built = if n <= AUTO_RAS_N_THRESH && matrix.nnz() <= AUTO_RAS_NNZ_THRESH {
        let mut max_fill = ((2.0 * post_profile.avg_row_nnz).round() as usize).clamp(15, 40);
        let hub_row_thresh = ((16.0 * post_profile.avg_row_nnz).ceil() as usize).max(256);
        if post_profile.max_row_nnz > hub_row_thresh {
            max_fill = max_fill.min(25);
        }
        let params = IlutParams {
            max_fill,
            drop_tol: 1.0e-4,
            pivot_tol: 0.1,
            reorder_zero_diag: still_has_zero_diag,
            pivot_shift: 1.0e-12,
        };
        BuiltPrecond::Ilut(IlutPrecond::setup(matrix, params)?)
    } else {
        let ras_params = RasParams {
            subdomain_size: 24_576,
            overlap: 1,
            local_ilut: IlutParams {
                max_fill: 12,
                drop_tol: 1.0e-3,
                pivot_tol: 0.1,
                reorder_zero_diag: still_has_zero_diag,
                pivot_shift: 1.0e-12,
            },
        };
        BuiltPrecond::Ras(RasPrecond::setup(matrix, ras_params, threads)?)
    };

    Ok((built, effective_method, scales, row_perm, col_perm))
}

fn run_krylov(
    method: Method,
    matrix: &CsrMatrix,
    op: &dyn PrecondOp,
    rhs: &[f64],
    x: &mut [f64],
    ctx: &StoppingContext<'_>,
    max_iters: usize,
    workspace: &mut KrylovWorkspace,
    threads: usize,
) -> Result<KrylovOutcome> {
    match method {
        Method::Pcg => solve_pcg(matrix, op, rhs, x, ctx, max_iters, workspace, threads),
        Method::Fcg => solve_fcg(matrix, op, rhs, x, ctx, max_iters, workspace, threads),
        Method::BiCgStab => solve_bicgstab(matrix, op, rhs, x, ctx, max_iters, workspace, threads),
        Method::Minres => solve_minres(matrix, op, rhs, x, ctx, max_iters, workspace, threads),
        Method::Gmres { restart } => solve_gmres(matrix, op, rhs, x, restart, ctx, max_iters, workspace, threads),
        Method::Fgmres { restart } => solve_fgmres(matrix, op, rhs, x, restart, ctx, max_iters, workspace, threads),
    }
}
