#![warn(missing_docs)]
//! Pure-Rust BLAS, LAPACK, and iterative sparse linear solvers.
//!
//! # Layout
//!
//! The crate is organized around three top-level modules:
//!
//! * [`blas`] — dense BLAS Level 1–3 kernels (with runtime AVX2+FMA acceleration on `x86_64`
//!   and portable fallbacks on all targets including `wasm32`).
//! * [`lapack`] — native dense LAPACK drivers (`dgesv`, `dgetrf`, `dgetri`, `dpotrf`, `dsyev`,
//!   `dgesvd`, `dgeev`, `dggev`, and their complex twins).
//! * [`iterative`] — pure-Rust iterative sparse linear solvers (`PCG`, `BiCGSTAB`, restarted
//!   `GMRES`) with Jacobi, Block-Jacobi, SSOR, `ILU(0)`, pivoted `ILUTP`, and block-aware
//!   Smoothed-Aggregation AMG preconditioners.
//!
//! The C reference-parity harness (`dev_lapack.rs`, `parity.rs`) is feature-gated at the
//! `src/` root and is never compiled into normal builds.
//!
//! # Conventions
//!
//! * Dense matrices are column-major, so element `(i, j)` of an `nrow`-row matrix is at
//!   `data[i + j * nrow]`.
//! * Indices are 0-based and lengths are `usize`, unlike the Fortran routines that BLAS and
//!   LAPACK derive from.
//! * No routine asks the caller for a workspace buffer; workspaces are allocated and reused
//!   internally.
//!
//! # Provenance and verification
//!
//! Each dense routine names the LAPACK 3.12.1 source it follows, so it can be checked against
//! the reference. The iterative solvers are clean-room implementations of standard published
//! algorithms (Saad 2003; Vaněk, Mandel & Brezina 1996; Briggs et al. 2000; Gustavson 1978).
//!
//! The crate is distributed under `BSD-3-Clause`; see `LICENSE` for copyright notices and
//! license text.

pub mod blas;
pub mod iterative;
pub mod lapack;

pub(crate) mod constants;

#[cfg(feature = "dev_lapack")]
pub(crate) mod dev_lapack;

#[cfg(all(test, feature = "dev_lapack"))]
mod parity;

pub use num_complex::Complex64;

/// Builds a [`Complex64`] from its real and imaginary parts.
///
/// ```
/// use algebra_linear::{cpx, Complex64};
/// let z = cpx!(1.0, 2.0);
/// assert_eq!(z, Complex64::new(1.0, 2.0));
/// ```
#[macro_export]
macro_rules! cpx {
    ($real:expr, $imag:expr) => {
        $crate::Complex64::new($real, $imag)
    };
}

// run the code blocks in README.md as doctests
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctest;
