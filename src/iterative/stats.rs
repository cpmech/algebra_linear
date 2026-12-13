//! Diagnostic statistics for [`super::Solver`].

/// Diagnostic statistics recorded by [`super::Solver`].
///
/// Setup metrics (`setup_ns`, `nnz_matrix`, `nnz_precond`, `amg_levels`) are
/// populated by `setup_*`; solve metrics (`solve_ns`, `iterations`,
/// `rel_residual`, `converged`) are updated by every `solve*` call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    /// Wall-clock nanoseconds spent in the most recent preconditioner setup.
    pub setup_ns: u64,
    /// Wall-clock nanoseconds spent in the most recent Krylov solve.
    pub solve_ns: u64,
    /// Number of Krylov iterations executed in the most recent solve.
    pub iterations: usize,
    /// Final true relative residual `||b - A x||_2 / ||b||_2` (or scaled residual when equilibrated;
    /// `0.0` when `||b||_2 == 0`).
    pub rel_residual: f64,
    /// Number of stored nonzeros in the system matrix `A`.
    pub nnz_matrix: usize,
    /// Total stored nonzeros across the preconditioner (for example, `nnz(L + U)` for ILU or
    /// `sum(nnz(A_l) + nnz(P_l))` across AMG levels).
    pub nnz_precond: usize,
    /// Number of hierarchy levels constructed by SA-AMG (`0` for non-AMG preconditioners).
    pub amg_levels: usize,
    /// Whether the most recent solve satisfied the convergence criteria.
    pub converged: bool,
}
