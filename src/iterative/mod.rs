//! Pure-Rust iterative sparse linear solvers and preconditioners.
//!
//! This module implements clean-room Krylov subspace solvers and preconditioners targeting
//! 2D/3D elliptic and vector linear elasticity systems, multi-scale PDEs, symmetric indefinite
//! saddle-point (KKT) matrices, large MNA circuit systems, and complex systems without external
//! dependencies or unsafe code:
//!
//! - **Krylov drivers ([`Method`]):**
//!   - [`Method::Pcg`]: Preconditioned Conjugate Gradient for SPD systems.
//!   - [`Method::Fcg`]: Flexible Conjugate Gradient `FCG(1)` (Notay 2000) for SPD systems with
//!     variable or nonlinear preconditioners such as K-cycle AMG.
//!   - [`Method::BiCgStab`]: Right-preconditioned BiCGSTAB for general non-symmetric systems.
//!   - [`Method::Gmres`]: Right-preconditioned restarted GMRES(`m`) with Modified Gram-Schmidt,
//!     DGKS reorthogonalization, and Givens rotations.
//!   - [`Method::Fgmres`]: Flexible restarted GMRES(`m`) (Saad 1993 / Saad 2003 Algorithm 9.6)
//!     storing preconditioned basis vectors directly.
//!   - [`Method::Minres`]: Preconditioned MINRES (Paige & Saunders 1975) for symmetric
//!     (possibly indefinite) systems with a fixed linear SPD preconditioner (`Identity`,
//!     positive-diagonal `Jacobi`, or positive-diagonal `SSOR`).
//! - **Preconditioners ([`Preconditioner`]):**
//!   - [`Preconditioner::Identity`], [`Preconditioner::Jacobi`], [`Preconditioner::BlockJacobi`]
//!     (`block_size = 2, 3`, ...), and [`Preconditioner::Ssor`].
//!   - [`Preconditioner::Ilu0`] and pivoted dual-threshold [`Preconditioner::Ilut`] (`ILUTP`,
//!     handling zero-diagonal KKT saddle-point blocks with capped fill and pivot-floor rescue).
//!   - [`Preconditioner::Amg`]: Deterministic, block-aware Smoothed-Aggregation AMG (SA-AMG) with
//!     automatic nodal `block_size` detection, Greedy or Pairwise aggregation (Notay 2010),
//!     V/W/K cycles (Notay & Vassilevski 2008), nodal `BlockHybridSgs` / `l1`-Hybrid SGS
//!     (Baker et al. 2011), and dense LAPACK coarse solves.
//!   - [`Preconditioner::Ras`]: Parallel Restricted Additive Schwarz (Cai & Sarkis 1999) with
//!     cache-resident local `ILUTP` subdomain solves.
//!   - [`Preconditioner::AutoSpd`] and [`Preconditioner::AutoGeneral`]: Self-configuring pipelines
//!     combining matrix profiling, Ruiz/block-symmetric equilibration, `MC64`-lite matching
//!     (Duff 1981), Symmetric `RCM` ordering (Cuthill & McKee 1969), and complex interleaved
//!     `2x2` equivalence (Day & Heroux 2001).
//!
//! # References
//!
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
//! - Paige, C. C. & Saunders, M. A. (1975). "Solution of Sparse Indefinite Systems of Linear
//!   Equations", *SIAM J. Numer. Anal.* 12(4):617–629 (MINRES).
//! - Saad, Y. (1993). "A Flexible Inner-Outer Preconditioned GMRES Algorithm",
//!   *SIAM J. Sci. Comput.* 14(2):461–469.
//! - Vaněk, P., Mandel, J., & Brezina, M. (1996). "Algebraic Multigrid by Smoothed Aggregation
//!   for Second and Fourth Order Elliptic Problems", *Computing* 56:179–196.
//! - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000). *A Multigrid Tutorial*, 2nd ed.,
//!   SIAM.
//! - Gustavson, F. G. (1978). "Two Fast Algorithms for Sparse Matrices: Multiplication and
//!   Permuted Transposition", *ACM Trans. Math. Softw.* 4(3):250–269.
//! - Notay, Y. (2000). "Flexible Conjugate Gradients", *SIAM J. Sci. Comput.* 22(4):1444–1460.
//! - Notay, Y. & Vassilevski, P. S. (2008). "Recursive Krylov-Based Multigrid Cycles",
//!   *Numer. Linear Algebra Appl.* 15:473–487.
//! - Notay, Y. (2010). "An Aggregation-Based Algebraic Multigrid Method",
//!   *Electron. Trans. Numer. Anal.* 37:123–146.
//! - Baker, A. H., Falgout, R. D., Kolev, T. V., & Yang, U. M. (2011). "Multigrid Smoothers
//!   for Ultrascale Computing", *SIAM J. Sci. Comput.* 33(5):2864–2887.
//! - Cai, X.-C. & Sarkis, M. (1999). "A Restricted Additive Schwarz Preconditioner for General
//!   Sparse Linear Systems", *SIAM J. Sci. Comput.* 21(2):792–797.
//! - Cuthill, E. & McKee, J. (1969). "Reducing the Bandwidth of Sparse Symmetric Matrices",
//!   *Proc. 24th ACM Natl. Conf.*, pp. 157–172.
//! - Duff, I. S. (1981). "On Algorithms for Obtaining a Maximum Transversal" / Algorithm 575
//!   (`MC21`), *ACM Trans. Math. Softw.* 7(3):315–330, 387–390.
//! - Day, D. & Heroux, M. A. (2001). "Solving Complex-Valued Linear Systems via Equivalent Real
//!   Formulations", *SIAM J. Sci. Comput.* 23(2):480–498.
//!
//! # Example
//!
//! ```
//! use algebra_linear::iterative::{Config, Solver};
//!
//! // SPD 2x2 matrix A = [4 1; 1 3] in CSC form.
//! let col_ptr = [0, 2, 4];
//! let row_idx = [0, 1, 0, 1];
//! let values = [4.0, 1.0, 1.0, 3.0];
//!
//! let mut x = [1.0, 2.0];
//! let stats = Solver::solve_symmetric_csc(Config::spd(1), &col_ptr, &row_idx, &values, &mut x).unwrap();
//! assert!(stats.converged);
//! assert!((x[0] - 1.0 / 11.0).abs() < 1e-10);
//! assert!((x[1] - 7.0 / 11.0).abs() < 1e-10);
//! ```
#![forbid(unsafe_code)]

mod error;
mod krylov;
mod matrix;
mod ordering;
mod parallel;
mod precond_amg;
mod precond_basic;
mod precond_ilu;
mod precond_ras;
mod solver;
mod stats;
#[cfg(test)]
mod tests;

pub use {
    error::{Error, Result},
    krylov::Method,
    matrix::{CscView, CsrView},
    precond_amg::{AmgCoarsening, AmgCycle, AmgParams, AmgSmoother},
    precond_ilu::IlutParams,
    precond_ras::RasParams,
    solver::{Config, Preconditioner, Solver},
    stats::Stats,
};
