//! Browser-target smoke test for the iterative sparse solver path.
//!
//! It exercises the `web-time` stopwatch used by preconditioner setup and
//! Krylov solves; without the shim, `Instant::now()` panics on
//! `wasm32-unknown-unknown`.
#![cfg(all(target_arch = "wasm32", target_os = "unknown"))]

use algebra_linear::iterative::{Config, Solver};
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn iterative_solver_runs_in_the_browser_target() {
    // A = [[4, 1], [1, 3]]
    let col_ptr = [0, 2, 4];
    let row_idx = [0, 1, 0, 1];
    let values = [4.0, 1.0, 1.0, 3.0];
    let mut solver = Solver::new(Config::spd(1).with_rel_tol(1e-13));
    solver.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
    let rhs = [1.0, 2.0];
    let mut x = [0.0, 0.0];
    solver.solve(&rhs, &mut x).unwrap();
    assert!(solver.stats().unwrap().converged);
    assert!((x[0] - 1.0 / 11.0).abs() < 1e-12);
    assert!((x[1] - 7.0 / 11.0).abs() < 1e-12);
}
