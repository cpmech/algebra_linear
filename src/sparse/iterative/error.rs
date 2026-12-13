//! Error types for the sparse iterative solvers.

use core::fmt;

/// Result alias for [`crate::sparse::iterative`] routines.
pub type Result<T> = core::result::Result<T, IterativeError>;

/// Errors returned by [`crate::sparse::iterative`] setup and solve routines.
#[derive(Clone, Debug, PartialEq)]
pub enum IterativeError {
    /// A matrix, vector, or index array had inconsistent or invalid dimensions.
    BadShape(&'static str),
    /// A matrix entry, right-hand side entry, or initial guess was NaN or infinite.
    NotFinite,
    /// A solver or preconditioner configuration parameter was out of range.
    InvalidConfig(&'static str),
    /// Setup failed because a diagonal entry, diagonal block, pivot, or coarse matrix was singular.
    SingularPreconditioner(&'static str),
    /// A Krylov iteration encountered numerical breakdown (for example, a non-positive curvature in PCG).
    Breakdown {
        /// Name of the Krylov method where breakdown occurred.
        method: &'static str,
        /// Zero-based iteration index where breakdown occurred.
        iteration: usize,
    },
    /// The Krylov iteration reached `max_iterations` without achieving the requested tolerance.
    NonConverged {
        /// Number of Krylov iterations executed.
        iterations: usize,
        /// Final true relative residual `||b - A x||_2 / ||b||_2`.
        rel_residual: f64,
    },
    /// `solve` was called before `setup_*`.
    NotSetup,
}

impl fmt::Display for IterativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadShape(msg) => write!(f, "invalid sparse matrix or vector shape: {msg}"),
            Self::NotFinite => write!(f, "non-finite (NaN or infinite) value encountered"),
            Self::InvalidConfig(msg) => write!(f, "invalid iterative solver configuration: {msg}"),
            Self::SingularPreconditioner(msg) => write!(f, "singular preconditioner: {msg}"),
            Self::Breakdown { method, iteration } => {
                write!(f, "{method} numerical breakdown at iteration {iteration}")
            }
            Self::NonConverged { iterations, rel_residual } => {
                write!(
                    f,
                    "iterative solver failed to converge after {iterations} iterations (rel_residual = {rel_residual:.3e})"
                )
            }
            Self::NotSetup => write!(f, "iterative solver has not been set up with a matrix"),
        }
    }
}

impl std::error::Error for IterativeError {}
