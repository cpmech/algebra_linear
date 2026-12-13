//! Pure-Rust iterative sparse linear solvers and preconditioners.
//!
//! This module implements clean-room Krylov subspace solvers and preconditioners targeting
//! 2D elliptic/harmonic systems, 3D vector linear elasticity, and symmetric indefinite
//! saddle-point (KKT) matrices without external dependencies or unsafe code:
//!
//! - **Krylov drivers ([`Method`]):**
//!   - [`Method::Pcg`]: Preconditioned Conjugate Gradient for SPD systems.
//!   - [`Method::BiCgStab`]: Right-preconditioned BiCGSTAB for general non-symmetric systems.
//!   - [`Method::Gmres`]: Right-preconditioned restarted GMRES(`m`) with Modified Gram-Schmidt,
//!     DGKS reorthogonalization, and Givens rotations for general and indefinite saddle-point
//!     systems.
//! - **Preconditioners ([`Preconditioner`]):**
//!   - [`Preconditioner::Identity`], [`Preconditioner::Jacobi`], [`Preconditioner::BlockJacobi`]
//!     (`block_size = 2, 3`, ...), and [`Preconditioner::Ssor`].
//!   - [`Preconditioner::Ilu0`] and pivoted dual-threshold [`Preconditioner::Ilut`] (`ILUTP`,
//!     handling zero-diagonal KKT saddle-point blocks).
//!   - [`Preconditioner::Amg`]: Deterministic, block-aware Smoothed-Aggregation AMG (SA-AMG)
//!     V-cycle with Gustavson Galerkin triple products `P^T A P` and dense LAPACK coarse solves.
//!
//! # References
//!
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.
//! - Vaněk, P., Mandel, J., & Brezina, M. (1996). "Algebraic Multigrid by Smoothed Aggregation
//!   for Second and Fourth Order Elliptic Problems", *Computing* 56:179–196.
//! - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000). *A Multigrid Tutorial*, 2nd ed.,
//!   SIAM.
//! - Gustavson, F. G. (1978). "Two Fast Algorithms for Sparse Matrices: Multiplication and
//!   Permuted Transposition", *ACM Trans. Math. Softw.* 4(3):250–269.
//!
//! # Example
//!
//! ```
//! use algebra_linear::sparse::iterative::{IterativeConfig, IterativeSolver};
//!
//! // SPD 2x2 matrix A = [4 1; 1 3] in CSC form.
//! let col_ptr = [0, 2, 4];
//! let row_idx = [0, 1, 0, 1];
//! let values = [4.0, 1.0, 1.0, 3.0];
//!
//! let mut solver = IterativeSolver::new(IterativeConfig::spd_auto(1));
//! solver.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
//! let mut x = [1.0, 2.0];
//! let stats = solver.solve_in_place(&mut x).unwrap();
//! assert!(stats.converged);
//! assert!((x[0] - 1.0 / 11.0).abs() < 1e-10);
//! assert!((x[1] - 7.0 / 11.0).abs() < 1e-10);
//! ```
#![forbid(unsafe_code)]

mod error;
mod krylov;
mod matrix;
mod precond_amg;
mod precond_basic;
mod precond_ilu;
mod solver;
mod stats;
#[cfg(test)]
mod tests;

pub use {
    error::{IterativeError, Result},
    krylov::Method,
    matrix::{CscView, CsrView},
    precond_amg::{AmgParams, AmgSmoother},
    precond_ilu::IlutParams,
    solver::{IterativeConfig, IterativeSolver, Preconditioner},
    stats::IterativeStats,
};
