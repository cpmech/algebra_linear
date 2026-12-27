# algebra_linear - Pure-Rust BLAS, LAPACK, and Iterative Sparse Solvers

<p align="left">
  <img src="docs/web-assembly-logo.png" width="96" alt="WebAssembly logo"><br>
  <sub>Compiles for <code>wasm32-unknown-unknown</code> and <code>wasm32-wasip1</code></sub>
</p>

No external library, no C in a normal build, nothing to link — it compiles for any
target, including `wasm32-unknown-unknown`.

## What is here

| module | contents |
|---|---|
| `blas` | level 1–3: `dgemm` (+`tn`/`nt`/`tt`), `dgemv` (+trans), `ddot`, `dnrm2`, `dasum`, `idamax`, `daxpy`, `dlange`, `dger`, `dsyrk`, `dtrsv` (+transpose), `dtrsm`, and the complex twins `zgemm` (+transposes), `zgemv` (+trans), `zger`, `zherk`, `zsyrk`, `zaxpy`, `zscal`, `ztrsv` (+transpose), `ztrsm`, `dznrm2` |
| `lapack` | drivers: `dgesv`, `dgetrf`, `dgetri`, `dpotrf`, `dsyev`, `dgesvd`, `dgeev` (+left vectors), `dggev`, and the complex `zgesv`, `zgetrf`, `zgetri`, `zpotrf`, `zheev`, `zgeev`, `zgesvd`, `zggev`, plus the auxiliary routines; the `TESTING/LIN` accuracy checkers and the `TESTING/MATGEN` families are test-only and are not compiled into the crate |
| `iterative` | pure-Rust sparse iterative solvers (`Solver`, `Config`, `Stats`, `Error`) with `PCG`, `FCG(1)`, right-preconditioned `BiCGSTAB`, restarted `GMRES(m)`, `FGMRES(m)`, and `MINRES` paired with `Identity`, `Jacobi`, `BlockJacobi` (`block_size = 2, 3`, ...), `Ssor`, `Ilu0`, pivoted `Ilut` (`ILUTP` with zero-diagonal saddle-point support), `Ras`, and deterministic block-aware Smoothed-Aggregation AMG (`Amg`) |

Not every BLAS or LAPACK routine is here: the dense port covers the drivers a
numerical linear-algebra caller needs, and `iterative` covers large 2D/3D SPD,
non-symmetric, and saddle-point sparse linear systems. Each dense function names
the reference source it follows (for example "transcription of `dsytrd`/`dlatrd`")
so it can be checked against LAPACK 3.12.1.

## Conventions

- **Column-major**, so element `(i, j)` of an `nrow`-row matrix is `data[i + j * nrow]`.
- **0-based indices** and `usize` lengths, unlike the Fortran the dense routines are
  derived from.
- **No workspace arguments.** Workspaces are allocated and reused internally.
- **Sparse format.** `iterative::Solver` accepts CSC (`setup_csc`,
  `setup_symmetric_csc` with zero transpose) or CSR (`setup_csr`) directly.
- **Typed errors.** Dense drivers return `Result<(), LapackError>` rather than
  LAPACK's `INFO`, with `INFO < 0` mapped to `BadShape` and `INFO > 0` to `Singular`
  or `Convergence`. The iterative solver returns `iterative::Result`.
- An AVX2+FMA micro-kernel is selected at run time on x86-64; every other target
  (including `wasm32`) takes the portable blocked kernel.

## Iterative Sparse Solvers (`iterative`)

`iterative::Solver` ingests a sparse matrix once (`setup_csc`, `setup_symmetric_csc`,
or `setup_csr`) and solves one or many right-hand sides (`solve`, `solve_in_place`,
or warm-started `solve_warm`) with zero heap allocations inside the Krylov loop.
One-shot helpers (`Solver::solve_csc`, `Solver::solve_symmetric_csc`,
`Solver::solve_csr`) cover single-RHS calls. Large matrices automatically run in
parallel via `std::thread::scope` (zero external dependencies, `#![forbid(unsafe_code)]`,
deterministic, and single-threaded on `wasm32`); configure the thread count with
`Config::with_num_threads` (`0` = automatic up to 8 threads, `1` = single-threaded).

```rust
use algebra_linear::iterative::{Config, Solver};

fn main() -> algebra_linear::iterative::Result<()> {
    // SPD 2x2 matrix A = [4 1; 1 3] in CSC form.
    let col_ptr = [0, 2, 4];
    let row_idx = [0, 1, 0, 1];
    let values = [4.0, 1.0, 1.0, 3.0];

    let mut solver = Solver::new(Config::spd(1));
    solver.setup_symmetric_csc(&col_ptr, &row_idx, &values)?;

    let mut b = [1.0, 2.0];
    let stats = solver.solve_in_place(&mut b)?;
    assert!(stats.converged);
    assert!((b[0] - 1.0 / 11.0).abs() < 1e-10);
    assert!((b[1] - 7.0 / 11.0).abs() < 1e-10);

    // Solve a second right-hand side reusing the preconditioner and workspace.
    let mut x2 = [0.0, 0.0];
    solver.solve(&[2.0, 4.0], &mut x2)?;
    assert!((x2[0] - 2.0 / 11.0).abs() < 1e-10);
    assert!((x2[1] - 14.0 / 11.0).abs() < 1e-10);
    Ok(())
}
```

### Presets

- `Config::spd(block_size)` — `PCG + SA-AMG(block_size)` (`block_size = 1` for scalar PDEs, `2` or `3` for 2D/3D vector elasticity).
- `Config::general()` — right-preconditioned `GMRES(50) + ILUTP` for non-symmetric and symmetric indefinite saddle-point (KKT) matrices.
- `Config::pcg_block_jacobi(block_size)`, `Config::pcg_ssor(omega)`, `Config::bicgstab_ilu0()`.
- `Config::minres()` — preconditioned MINRES with `Identity` for symmetric (possibly indefinite) systems; change the public `preconditioner` field to positive-diagonal `Jacobi` or `SSOR`. Requires `setup_symmetric_csc` or `setup_hermitian_csc`.
- `.with_equilibration(true)` — optional symmetric diagonal scaling (for `PCG`/`FCG`/`MINRES`) or 5-pass Ruiz infinity-norm scaling (for `BiCGSTAB`/`GMRES`/`FGMRES`).

## Performance

Single-threaded release measurements (`rel_tol = 1e-10`):

- **2D scalar Laplacian (`N = 80,089`):** `Pcg + Amg(1)` solves in `37 ms` (`13` iterations).
- **3D quadratic `Hex20` elasticity (`N = 324,618` DOFs, `51.1M` nonzeros):** `Pcg + Amg(3)` solves in `11.5 s` (`45` iterations, `rel_res = 6.5e-11`).
- **2D indefinite KKT saddle-point (`N = 9,938`):** `Gmres(50) + Ilutp` solves in `72 ms` (`17` iterations).
- **Dense `dgemm`:** `60 ns` on `3x8 * 8x3`, `798 ns` (`34.7 GFLOP/s`) on `24x24`, `6.33 ms` (`39.5 GFLOP/s`) on `500x500`.

## Tests

```bash
cargo test                      # the kernels against closed-form results and invariants
```

The reference-parity harness is development-only and lives behind a feature: it
compiles `c_code/reference_lapack.c` against a locally built LAPACK 3.12.1 and
compares the dense kernels against it.

```bash
ALGEBRA_LINEAR_DEV_LAPACK_ROOT=/path/to/lapack/build \
  cargo test --features dev_lapack            # the same, plus the parity tests
```

Do not reach for `--all-features` here: `dev_lapack` is the only feature, so it
selects the harness, which cannot build without a local LAPACK.

`ALGEBRA_LINEAR_DEV_LAPACK_ROOT` must be a CMake build directory holding
`include/lapack.h` and `lib/liblapack.so`. There is no default: recording one would
put a developer's directory layout into released source.

## License

`BSD-3-Clause`. The dense kernels are based on LAPACK 3.12.1 and BLAS (BSD 3-Clause),
and the iterative sparse solver is clean-room BSD-3-Clause. The notices are in the
[`LICENSE`](LICENSE) file. The Rust code is by Dorival Pedroso. If you share a binary
that statically links this crate, you must include the [`LICENSE`](LICENSE) file.
