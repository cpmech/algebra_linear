//! Unit tests for `algebra_linear::iterative`.

use std::collections::BTreeMap;

use super::error::Error;
use super::krylov::Method;
use super::matrix::{CscView, CsrMatrix, CsrView, norm2, spmm_csr};
use super::precond_amg::{AmgCoarsening, AmgCycle, AmgParams, AmgPrecond, AmgSmoother};
use super::precond_basic::PrecondOp;
use super::precond_ilu::{Ilu0Precond, IlutParams, IlutPrecond};
use super::precond_ras::RasParams;
use super::solver::{Config, Preconditioner, Solver};
use crate::Complex64;

/// Converts `(row, col) -> val` triplets into sorted CSC `(col_ptr, row_idx, values)`.
fn triplets_to_csc(n: usize, triplets: &BTreeMap<(usize, usize), f64>) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (&(r, c), &v) in triplets {
        if v != 0.0 {
            cols[c].push((r, v));
        }
    }
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(triplets.len());
    let mut values = Vec::with_capacity(triplets.len());
    col_ptr.push(0);
    for mut col in cols {
        col.sort_unstable_by_key(|&(r, _)| r);
        for (r, v) in col {
            row_idx.push(r);
            values.push(v);
        }
        col_ptr.push(row_idx.len());
    }
    (col_ptr, row_idx, values)
}

/// Builds a 2D anisotropic 5-point Poisson matrix on an `nx x ny` interior grid (SPD).
fn build_poisson_2d(nx: usize, ny: usize, ax: f64, ay: f64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n = nx * ny;
    let mut t = BTreeMap::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let i = ix + iy * nx;
            t.insert((i, i), 2.0 * ax + 2.0 * ay);
            if ix > 0 {
                t.insert((i, i - 1), -ax);
            }
            if ix + 1 < nx {
                t.insert((i, i + 1), -ax);
            }
            if iy > 0 {
                t.insert((i, i - nx), -ay);
            }
            if iy + 1 < ny {
                t.insert((i, i + nx), -ay);
            }
        }
    }
    triplets_to_csc(n, &t)
}

/// Builds a 3D 7-point Poisson matrix on an `nx x ny x nz` interior grid (SPD).
fn build_poisson_3d(nx: usize, ny: usize, nz: usize, ax: f64, ay: f64, az: f64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n = nx * ny * nz;
    let mut t = BTreeMap::new();
    let idx = |ix: usize, iy: usize, iz: usize| ix + nx * (iy + ny * iz);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = idx(ix, iy, iz);
                t.insert((i, i), 2.0 * (ax + ay + az));
                if ix > 0 {
                    t.insert((i, idx(ix - 1, iy, iz)), -ax);
                }
                if ix + 1 < nx {
                    t.insert((i, idx(ix + 1, iy, iz)), -ax);
                }
                if iy > 0 {
                    t.insert((i, idx(ix, iy - 1, iz)), -ay);
                }
                if iy + 1 < ny {
                    t.insert((i, idx(ix, iy + 1, iz)), -ay);
                }
                if iz > 0 {
                    t.insert((i, idx(ix, iy, iz - 1)), -az);
                }
                if iz + 1 < nz {
                    t.insert((i, idx(ix, iy, iz + 1)), -az);
                }
            }
        }
    }
    triplets_to_csc(n, &t)
}

/// Builds a 2D non-symmetric upwind advection-diffusion matrix on an `nx x ny` grid.
fn build_advection_diffusion_2d(nx: usize, ny: usize, peclet_x: f64, peclet_y: f64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n = nx * ny;
    let mut t = BTreeMap::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let i = ix + iy * nx;
            t.insert((i, i), 4.0 + peclet_x.abs() + peclet_y.abs());
            if ix > 0 {
                t.insert((i, i - 1), -1.0 - peclet_x.max(0.0));
            }
            if ix + 1 < nx {
                t.insert((i, i + 1), -1.0 - (-peclet_x).max(0.0));
            }
            if iy > 0 {
                t.insert((i, i - nx), -1.0 - peclet_y.max(0.0));
            }
            if iy + 1 < ny {
                t.insert((i, i + nx), -1.0 - (-peclet_y).max(0.0));
            }
        }
    }
    triplets_to_csc(n, &t)
}

/// Builds a 3D Hex8 linear-elasticity stiffness matrix (`E = 10`, `nu = 0.4`, `block_size = 3`)
/// on an `nx x ny x nz` cell box with clamped `x = 0` face.
fn build_elasticity_3d(nx: usize, ny: usize, nz: usize, young: f64, nu: f64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = young / (2.0 * (1.0 + nu));

    let npx = nx + 1;
    let npy = ny + 1;
    let npz = nz + 1;

    // Only nodes with ix >= 1 are free (clamped face at ix == 0).
    let mut node_to_free: Vec<Option<usize>> = vec![None; npx * npy * npz];
    let mut free_count = 0usize;
    for iz in 0..npz {
        for iy in 0..npy {
            for ix in 0..npx {
                let nid = ix + npx * (iy + npy * iz);
                if ix > 0 {
                    node_to_free[nid] = Some(free_count);
                    free_count += 1;
                }
            }
        }
    }
    let n_dofs = 3 * free_count;

    // 8-node unit-cube Hex8 reference element stiffness integrated with 2x2x2 Gauss quadrature.
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let ref_coords: [[f64; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let hx = 1.0 / (nx as f64);
    let hy = 1.0 / (ny as f64);
    let hz = 1.0 / (nz as f64);
    let det_j = 0.125 * hx * hy * hz;

    let mut ke = vec![0.0f64; 24 * 24];
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let mut grads = [[0.0f64; 3]; 8];
                for a in 0..8 {
                    let s0 = ref_coords[a][0];
                    let s1 = ref_coords[a][1];
                    let s2 = ref_coords[a][2];
                    let dn_dxi = 0.125 * s0 * (1.0 + s1 * eta) * (1.0 + s2 * zeta);
                    let dn_deta = 0.125 * (1.0 + s0 * xi) * s1 * (1.0 + s2 * zeta);
                    let dn_dzeta = 0.125 * (1.0 + s0 * xi) * (1.0 + s1 * eta) * s2;
                    grads[a] = [dn_dxi * (2.0 / hx), dn_deta * (2.0 / hy), dn_dzeta * (2.0 / hz)];
                }
                for a in 0..8 {
                    let ga = grads[a];
                    for b in 0..8 {
                        let gb = grads[b];
                        let dot_ab = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
                        for i in 0..3 {
                            for j in 0..3 {
                                let diag = if i == j { mu * dot_ab } else { 0.0 };
                                let val = det_j * (lam * ga[i] * gb[j] + mu * ga[j] * gb[i] + diag);
                                ke[(3 * a + i) * 24 + (3 * b + j)] += val;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut triplets = BTreeMap::new();
    let nid = |ix: usize, iy: usize, iz: usize| ix + npx * (iy + npy * iz);
    for ez in 0..nz {
        for ey in 0..ny {
            for ex in 0..nx {
                let nodes = [
                    nid(ex, ey, ez),
                    nid(ex + 1, ey, ez),
                    nid(ex + 1, ey + 1, ez),
                    nid(ex, ey + 1, ez),
                    nid(ex, ey, ez + 1),
                    nid(ex + 1, ey, ez + 1),
                    nid(ex + 1, ey + 1, ez + 1),
                    nid(ex, ey + 1, ez + 1),
                ];
                for a in 0..8 {
                    let Some(fa) = node_to_free[nodes[a]] else { continue };
                    for b in 0..8 {
                        let Some(fb) = node_to_free[nodes[b]] else { continue };
                        for i in 0..3 {
                            for j in 0..3 {
                                let v = ke[(3 * a + i) * 24 + (3 * b + j)];
                                if v != 0.0 {
                                    *triplets.entry((3 * fa + i, 3 * fb + j)).or_insert(0.0) += v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    triplets_to_csc(n_dofs, &triplets)
}

/// Builds a symmetric indefinite saddle-point KKT system `[K B^T; B 0]` matching `durand_2019`:
/// 2D elasticity `K` on an `nx x ny` grid with fixed bottom edge and inclined sliding-boundary
/// Lagrange multipliers along the top edge (exact zero diagonal on the lower-right block).
fn build_kkt_saddle_point(nx: usize, ny: usize, put_constraints_first: bool) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n_nodes = nx * ny;
    let n_dofs = 2 * n_nodes;
    let mut triplets = BTreeMap::new();

    // 2D spring-elasticity SPD block K (coupled x-y).
    for iy in 0..ny {
        for ix in 0..nx {
            let node = ix + iy * nx;
            let dx = 2 * node;
            let dy = 2 * node + 1;
            if iy == 0 {
                // Fixed bottom edge.
                triplets.insert((dx, dx), 1.0);
                triplets.insert((dy, dy), 1.0);
                continue;
            }
            *triplets.entry((dx, dx)).or_insert(0.0) += 6.0;
            *triplets.entry((dy, dy)).or_insert(0.0) += 6.0;
            *triplets.entry((dx, dy)).or_insert(0.0) += 0.4;
            *triplets.entry((dy, dx)).or_insert(0.0) += 0.4;

            let neighbors = [
                (ix.wrapping_sub(1), iy, ix > 0),
                (ix + 1, iy, ix + 1 < nx),
                (ix, iy.wrapping_sub(1), iy > 0),
                (ix, iy + 1, iy + 1 < ny),
            ];
            for (nx_i, ny_i, valid) in neighbors {
                if !valid || ny_i == 0 {
                    continue;
                }
                let nb = nx_i + ny_i * nx;
                *triplets.entry((dx, 2 * nb)).or_insert(0.0) -= 1.2;
                *triplets.entry((dy, 2 * nb + 1)).or_insert(0.0) -= 1.2;
                *triplets.entry((dx, 2 * nb + 1)).or_insert(0.0) -= 0.08;
                *triplets.entry((dy, 2 * nb)).or_insert(0.0) -= 0.08;
            }
        }
    }

    // Inclined sliding constraints along top edge iy == ny - 1.
    let n_constraints = nx;
    let total = n_dofs + n_constraints;
    let angle = 0.6_f64;
    let normal = [-angle.sin(), angle.cos()];

    let mut full = BTreeMap::new();
    let map_idx = |orig: usize| -> usize {
        if !put_constraints_first {
            orig
        } else if orig >= n_dofs {
            orig - n_dofs
        } else {
            orig + n_constraints
        }
    };

    for (&(r, c), &v) in &triplets {
        full.insert((map_idx(r), map_idx(c)), v);
    }
    for ix in 0..nx {
        let node = ix + (ny - 1) * nx;
        let row = map_idx(n_dofs + ix);
        let dx = map_idx(2 * node);
        let dy = map_idx(2 * node + 1);
        full.insert((row, dx), normal[0]);
        full.insert((row, dy), normal[1]);
        full.insert((dx, row), normal[0]);
        full.insert((dy, row), normal[1]);
    }

    triplets_to_csc(total, &full)
}

fn manufactured_rhs_csc(col_ptr: &[usize], row_idx: &[usize], values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = col_ptr.len() - 1;
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5 * ((i as f64) * 0.13).cos()).collect();
    let view = CscView::new(col_ptr, row_idx, values).unwrap();
    let mut b = vec![0.0; n];
    view.spmv(&x_true, &mut b);
    (x_true, b)
}

fn rel_error(x: &[f64], x_true: &[f64]) -> f64 {
    let diff: Vec<f64> = x.iter().zip(x_true.iter()).map(|(a, b)| a - b).collect();
    norm2(&diff) / norm2(x_true).max(1.0e-30)
}

fn true_rel_residual_csc(col_ptr: &[usize], row_idx: &[usize], values: &[f64], b: &[f64], x: &[f64]) -> f64 {
    let view = CscView::new(col_ptr, row_idx, values).unwrap();
    let mut ax = vec![0.0; b.len()];
    view.spmv(x, &mut ax);
    let r: Vec<f64> = b.iter().zip(ax.iter()).map(|(bi, axi)| bi - axi).collect();
    norm2(&r) / norm2(b).max(1.0e-30)
}

#[test]
fn spmm_and_transpose_match_dense() {
    // 3x4 * 4x2 sparse product checked against dense reference.
    let a = CsrMatrix {
        nrows: 3,
        ncols: 4,
        row_ptr: vec![0, 2, 4, 6],
        col_idx: vec![0, 3, 1, 2, 0, 2],
        values: vec![2.0, -1.0, 3.0, 4.0, -2.0, 5.0],
    };
    let b = CsrMatrix {
        nrows: 4,
        ncols: 2,
        row_ptr: vec![0, 1, 3, 4, 5],
        col_idx: vec![0, 0, 1, 1, 0],
        values: vec![1.5, -2.0, 3.0, 0.5, 4.0],
    };
    let c = spmm_csr(&a, &b);
    let c_dense = {
        let mut out = vec![0.0; 3 * 2];
        for r in 0..c.nrows {
            for k in c.row_ptr[r]..c.row_ptr[r + 1] {
                out[r * 2 + c.col_idx[k] as usize] = c.values[k];
            }
        }
        out
    };
    // Exact: row 0 = [2*1.5 + (-1)*4, 0] = [-1, 0]
    //        row 1 = [3*(-2), 3*3 + 4*0.5] = [-6, 11]
    //        row 2 = [(-2)*1.5, 5*0.5] = [-3, 2.5]
    let expected = [-1.0, 0.0, -6.0, 11.0, -3.0, 2.5];
    for (got, exp) in c_dense.iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-14, "got {got}, expected {exp}");
    }

    let at = a.transpose();
    let x = [1.0, -2.0, 3.0];
    let mut y1 = [0.0; 4];
    let mut y2 = [0.0; 4];
    at.spmv(&x, &mut y1);
    a.spmv_transpose(&x, &mut y2);
    for (u, v) in y1.iter().zip(y2.iter()) {
        assert!((u - v).abs() < 1e-14);
    }
}

#[test]
fn poisson_2d_all_krylov_and_preconditioners() {
    let (col_ptr, row_idx, values) = build_poisson_2d(16, 16, 1.0, 1.0);
    let (x_true, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

    let preconds = [
        Preconditioner::Identity,
        Preconditioner::Jacobi,
        Preconditioner::BlockJacobi { block_size: 2 },
        Preconditioner::Ssor { omega: 1.2 },
        Preconditioner::Ilu0,
        Preconditioner::Ilut(IlutParams::default()),
        Preconditioner::Amg(AmgParams::default()),
        Preconditioner::Amg(AmgParams {
            smoother: AmgSmoother::L1Jacobi,
            ..AmgParams::default()
        }),
        Preconditioner::Amg(AmgParams {
            smoother: AmgSmoother::Chebyshev { degree: 2 },
            ..AmgParams::default()
        }),
        Preconditioner::Amg(AmgParams {
            smooth_prolongator: false,
            ..AmgParams::default()
        }),
        Preconditioner::Amg(AmgParams {
            cycle: AmgCycle::W,
            coarsening: AmgCoarsening::Pairwise,
            ..AmgParams::default()
        }),
    ];

    let methods = [
        Method::Pcg,
        Method::Fcg,
        Method::BiCgStab,
        Method::Gmres { restart: 40 },
        Method::Fgmres { restart: 40 },
    ];

    for method in methods {
        for precond in preconds {
            // PCG and FCG require a symmetric positive-definite preconditioner.
            if matches!(method, Method::Pcg | Method::Fcg) && matches!(precond, Preconditioner::Ilu0 | Preconditioner::Ilut(_)) {
                continue;
            }
            let cfg = Config {
                method,
                preconditioner: precond,
                rel_tol: 1.0e-10,
                abs_tol: 1.0e-14,
                max_iterations: 2_000,
                equilibrate: false,
                num_threads: 0,
            };
            let mut solver = Solver::new(cfg);
            solver.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
            let mut x = vec![0.0; b.len()];
            let stats = solver.solve(&b, &mut x).unwrap_or_else(|e| {
                panic!("failed for method={method:?}, precond={precond:?}: {e}");
            });
            assert!(stats.converged);
            let true_res = true_rel_residual_csc(&col_ptr, &row_idx, &values, &b, &x);
            assert!(true_res <= 1.0e-10, "method={method:?}, precond={precond:?}, true_res={true_res:.3e}");
            assert!(
                rel_error(&x, &x_true) < 1.0e-7,
                "method={method:?}, precond={precond:?}, rel_err={:.3e}",
                rel_error(&x, &x_true)
            );
        }
    }
}

#[test]
fn poisson_3d_amg_mesh_independent_scaling() {
    let mut iters_by_size = Vec::new();
    for m in [8usize, 14] {
        let (col_ptr, row_idx, values) = build_poisson_3d(m, m, m, 1.0, 1.0, 1.0);
        let (x_true, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

        let mut solver = Solver::new(Config::pcg_amg(1));
        solver.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
        let mut x = vec![0.0; b.len()];
        let stats = solver.solve(&b, &mut x).unwrap();
        assert!(stats.converged);
        assert!(stats.amg_levels >= 2);
        assert!(stats.rel_residual <= 1.0e-10);
        assert!(rel_error(&x, &x_true) < 1.0e-8);
        iters_by_size.push(stats.iterations);
    }
    // SA-AMG should converge in <= 30 iterations even on 14^3 = 2744 DOFs.
    assert!(
        iters_by_size[1] <= 30,
        "expected fast SA-AMG convergence on 3D Poisson, got {:?}",
        iters_by_size
    );
}

#[test]
fn elasticity_3d_block_amg_and_block_jacobi() {
    let (col_ptr, row_idx, values) = build_elasticity_3d(5, 5, 5, 10.0, 0.4);
    let (x_true, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

    let mut amg_solver = Solver::new(Config::pcg_amg(3));
    amg_solver.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
    let mut x_amg = vec![0.0; b.len()];
    let st_amg = amg_solver.solve(&b, &mut x_amg).unwrap();
    assert!(st_amg.converged);
    assert!(st_amg.rel_residual <= 1.0e-10);
    assert!(rel_error(&x_amg, &x_true) < 1.0e-7);

    let mut bj_solver = Solver::new(Config::pcg_block_jacobi(3));
    bj_solver.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
    let mut x_bj = vec![0.0; b.len()];
    let st_bj = bj_solver.solve(&b, &mut x_bj).unwrap();
    assert!(st_bj.converged);
    assert!(st_bj.rel_residual <= 1.0e-10);
    assert!(rel_error(&x_bj, &x_true) < 1.0e-7);

    // Block SA-AMG should require strictly fewer iterations than Block-Jacobi on 3D elasticity.
    assert!(
        st_amg.iterations < st_bj.iterations,
        "expected SA-AMG ({}) < BlockJacobi ({}) iterations",
        st_amg.iterations,
        st_bj.iterations
    );
}

#[test]
fn anisotropic_diffusion_converges() {
    let (col_ptr, row_idx, values) = build_poisson_2d(20, 20, 1_000.0, 1.0);
    let (x_true, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

    let mut solver = Solver::new(Config::pcg_amg(1));
    solver.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
    let mut x = vec![0.0; b.len()];
    let stats = solver.solve(&b, &mut x).unwrap();
    assert!(stats.converged);
    assert!(stats.rel_residual <= 1.0e-10);
    assert!(rel_error(&x, &x_true) < 1.0e-7);
}

#[test]
fn nonsymmetric_advection_diffusion_gmres_and_bicgstab() {
    let (col_ptr, row_idx, values) = build_advection_diffusion_2d(20, 20, 15.0, -8.0);
    let (x_true, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

    for cfg in [Config::gmres_ilut(), Config::bicgstab_ilu0()] {
        let mut solver = Solver::new(cfg);
        solver.setup_csc(&col_ptr, &row_idx, &values).unwrap();
        let mut x = vec![0.0; b.len()];
        let stats = solver.solve(&b, &mut x).unwrap();
        assert!(stats.converged);
        let true_res = true_rel_residual_csc(&col_ptr, &row_idx, &values, &b, &x);
        assert!(true_res <= 1.0e-10, "cfg={cfg:?}, true_res={true_res:.3e}");
        assert!(rel_error(&x, &x_true) < 1.0e-8);
    }
}

#[test]
fn kkt_zero_diagonal_saddle_point_gmres_and_bicgstab_ilutp() {
    for put_first in [false, true] {
        let (col_ptr, row_idx, values) = build_kkt_saddle_point(12, 12, put_first);
        let (x_true, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

        // Verify both GMRES+ILUTP and BiCGSTAB+ILUTP solve zero-diagonal saddle-point systems.
        let configs = [
            Config::gmres_ilut(),
            Config {
                method: Method::BiCgStab,
                preconditioner: Preconditioner::Ilut(IlutParams::default()),
                rel_tol: 1.0e-10,
                abs_tol: 1.0e-14,
                max_iterations: 2_000,
                equilibrate: false,
                num_threads: 0,
            },
        ];
        for cfg in configs {
            let mut solver = Solver::new(cfg);
            solver.setup_csc(&col_ptr, &row_idx, &values).unwrap();
            let mut x = vec![0.0; b.len()];
            let stats = solver.solve(&b, &mut x).unwrap_or_else(|e| {
                panic!("KKT solve failed (put_first={put_first}, cfg={cfg:?}): {e}");
            });
            assert!(stats.converged);
            let true_res = true_rel_residual_csc(&col_ptr, &row_idx, &values, &b, &x);
            assert!(true_res <= 1.0e-10, "true_res={true_res:.3e}");
            assert!(rel_error(&x, &x_true) < 1.0e-7, "rel_err={:.3e}", rel_error(&x, &x_true));
        }

        // Verify PCG correctly detects breakdown on indefinite KKT (non-SPD).
        let mut pcg = Solver::new(Config {
            method: Method::Pcg,
            preconditioner: Preconditioner::Identity,
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 500,
            equilibrate: false,
            num_threads: 0,
        });
        pcg.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
        let mut x = vec![0.0; b.len()];
        assert!(matches!(pcg.solve(&b, &mut x), Err(Error::Breakdown { .. })));
    }
}

#[test]
fn warm_start_and_multi_rhs_reuse() {
    let (col_ptr, row_idx, values) = build_poisson_2d(20, 20, 1.0, 1.0);
    let (x_true, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

    let mut solver = Solver::new(Config::pcg_ssor(1.1));
    solver.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();

    let mut x_cold = vec![0.0; b.len()];
    let st_cold = solver.solve(&b, &mut x_cold).unwrap();

    // Perturb true solution slightly and warm-start.
    let mut x_warm: Vec<f64> = x_true.iter().enumerate().map(|(i, &v)| v + 1.0e-4 * ((i as f64).sin())).collect();
    let st_warm = solver.solve_warm(&b, &mut x_warm).unwrap();

    assert!(st_warm.converged);
    assert!(
        st_warm.iterations < st_cold.iterations,
        "warm start ({}) should take fewer iterations than cold start ({})",
        st_warm.iterations,
        st_cold.iterations
    );

    // Solve a second RHS in-place on the same setup.
    let mut b2: Vec<f64> = b.iter().map(|&v| -2.5 * v).collect();
    let st2 = solver.solve_in_place(&mut b2).unwrap();
    assert!(st2.converged);
    for (got, &xt) in b2.iter().zip(x_true.iter()) {
        assert!((got + 2.5 * xt).abs() < 1.0e-8);
    }
}

#[test]
fn bitwise_determinism_across_repeated_runs() {
    let (col_ptr, row_idx, values) = build_elasticity_3d(4, 4, 4, 10.0, 0.4);
    let (_, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

    let mut s1 = Solver::new(Config::pcg_amg(3));
    s1.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
    let mut x1 = vec![0.0; b.len()];
    let st1 = s1.solve(&b, &mut x1).unwrap();

    let mut s2 = Solver::new(Config::pcg_amg(3));
    s2.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
    let mut x2 = vec![0.0; b.len()];
    let st2 = s2.solve(&b, &mut x2).unwrap();

    assert_eq!(st1.iterations, st2.iterations);
    assert_eq!(st1.nnz_precond, st2.nnz_precond);
    assert_eq!(st1.amg_levels, st2.amg_levels);
    for (a, b) in x1.iter().zip(x2.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "SA-AMG must be bit-for-bit deterministic");
    }

    // Same bitwise determinism check for GMRES + ILUTP on KKT saddle-point.
    let (k_ptr, k_idx, k_val) = build_kkt_saddle_point(10, 10, false);
    let (_, kb) = manufactured_rhs_csc(&k_ptr, &k_idx, &k_val);
    let mut g1 = Solver::new(Config::gmres_ilut());
    g1.setup_csc(&k_ptr, &k_idx, &k_val).unwrap();
    let mut gx1 = vec![0.0; kb.len()];
    g1.solve(&kb, &mut gx1).unwrap();

    let mut g2 = Solver::new(Config::gmres_ilut());
    g2.setup_csc(&k_ptr, &k_idx, &k_val).unwrap();
    let mut gx2 = vec![0.0; kb.len()];
    g2.solve(&kb, &mut gx2).unwrap();
    for (a, b) in gx1.iter().zip(gx2.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "GMRES+ILUTP must be bit-for-bit deterministic");
    }
}

#[test]
fn csr_setup_and_unsorted_duplicate_merging() {
    // 2x2 matrix A = [4 1; 1 3] provided unsorted with duplicate (0, 0) = 2 + 2.
    let row_ptr = [0, 3, 5];
    let col_idx = [0, 1, 0, 1, 0];
    let values = [2.0, 1.0, 2.0, 3.0, 1.0];

    assert!(CsrView::new(&row_ptr, &col_idx, &values).is_ok());
    let mut solver = Solver::new(Config::spd(1));
    solver.setup_csr(&row_ptr, &col_idx, &values).unwrap();
    let mut x = [1.0, 2.0];
    let stats = solver.solve_in_place(&mut x).unwrap();
    assert!(stats.converged);
    assert!((x[0] - 1.0 / 11.0).abs() < 1.0e-12);
    assert!((x[1] - 7.0 / 11.0).abs() < 1.0e-12);
}

#[test]
fn error_paths_and_edge_cases() {
    // NotSetup error.
    let mut solver = Solver::new(Config::default());
    assert_eq!(solver.solve_in_place(&mut [1.0]), Err(Error::NotSetup));

    // Empty 0x0 matrix.
    let mut empty = Solver::new(Config::default());
    empty.setup_csc(&[0], &[], &[]).unwrap();
    let st = empty.solve_in_place(&mut []).unwrap();
    assert_eq!(st.iterations, 0);
    assert!(st.converged);

    // Zero right-hand side returns zero immediately.
    let (col_ptr, row_idx, values) = build_poisson_2d(4, 4, 1.0, 1.0);
    let mut s = Solver::new(Config::pcg_amg(1));
    s.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
    let mut x = vec![5.0; 16];
    let st = s.solve(&[0.0; 16], &mut x).unwrap();
    assert_eq!(st.iterations, 0);
    assert_eq!(st.rel_residual, 0.0);
    assert!(x.iter().all(|&v| v == 0.0));

    // BadShape / NotFinite / InvalidConfig / NonConverged / SingularPreconditioner.
    assert!(matches!(s.setup_csc(&[], &[], &[]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csc(&[0, 1], &[0], &[f64::NAN]), Err(Error::NotFinite)));
    assert!(matches!(s.solve_in_place(&mut [1.0, 2.0]), Err(Error::BadShape(_))));
    assert!(matches!(s.solve(&[f64::INFINITY; 16], &mut [0.0; 16]), Err(Error::NotFinite)));

    let mut bad_cfg = Solver::new(Config::pcg_ssor(2.5));
    assert!(matches!(
        bad_cfg.setup_symmetric_csc(&col_ptr, &row_idx, &values),
        Err(Error::InvalidConfig(_))
    ));

    let mut sing = Solver::new(Config {
        method: Method::Pcg,
        preconditioner: Preconditioner::Jacobi,
        ..Config::default()
    });
    assert!(matches!(
        sing.setup_csc(&[0, 1, 2], &[1, 0], &[1.0, 1.0]),
        Err(Error::SingularPreconditioner(_))
    ));

    let mut tiny_cap = Solver::new(Config {
        method: Method::Pcg,
        preconditioner: Preconditioner::Identity,
        rel_tol: 1.0e-12,
        abs_tol: 0.0,
        max_iterations: 1,
        equilibrate: false,
        num_threads: 0,
    });
    tiny_cap.setup_symmetric_csc(&col_ptr, &row_idx, &values).unwrap();
    let (_, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);
    assert!(matches!(tiny_cap.solve(&b, &mut [0.0; 16]), Err(Error::NonConverged { .. })));
}

#[test]
fn equilibration_rescues_large_penalty_scale_disparity() {
    // 2D Poisson with a 1e10 Dirichlet penalty on boundary rows:
    // without equilibration, ||b|| is dominated by 1e10 and interior accuracy degrades severely;
    // with equilibration, both symmetric (PCG+AMG) and Ruiz (GMRES+ILUTP) cut error by orders of magnitude.
    let nx = 12;
    let ny = 12;
    let n = nx * ny;
    let mut t = BTreeMap::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let i = ix + iy * nx;
            let penalty = if ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny {
                1.0e10
            } else {
                0.0
            };
            t.insert((i, i), 4.0 + penalty);
            if ix > 0 {
                t.insert((i, i - 1), -1.0);
            }
            if ix + 1 < nx {
                t.insert((i, i + 1), -1.0);
            }
            if iy > 0 {
                t.insert((i, i - nx), -1.0);
            }
            if iy + 1 < ny {
                t.insert((i, i + nx), -1.0);
            }
        }
    }
    let (col_ptr, row_idx, values) = triplets_to_csc(n, &t);
    let (x_true, b) = manufactured_rhs_csc(&col_ptr, &row_idx, &values);

    let mut sol_raw = b.clone();
    Solver::solve_csc(Config::spd(1).with_rel_tol(1.0e-11), &col_ptr, &row_idx, &values, &mut sol_raw).unwrap();
    let err_raw = rel_error(&sol_raw, &x_true);

    for cfg in [
        Config::spd(1).with_equilibration(true).with_rel_tol(1.0e-12),
        Config::general().with_equilibration(true).with_rel_tol(1.0e-12),
    ] {
        let mut sol = b.clone();
        let st = Solver::solve_csc(cfg, &col_ptr, &row_idx, &values, &mut sol).unwrap();
        assert!(st.converged);
        let err = rel_error(&sol, &x_true);
        assert!(
            err < 1.0e-6 && err < err_raw * 1.0e-3,
            "equilibrated solve rel_err={err:.3e}, raw={err_raw:.3e} for {cfg:?}"
        );
    }

    // Also test one-shot solve_csr helper on a 1e6 penalty system to tight accuracy.
    let mut t6 = BTreeMap::new();
    for (&(r, c), &v) in &t {
        t6.insert((r, c), if v > 1.0e5 { 1.0e6 + 4.0 } else { v });
    }
    let (p6, i6, v6) = triplets_to_csc(n, &t6);
    let (xt6, b6) = manufactured_rhs_csc(&p6, &i6, &v6);
    let mut sol_csr = b6;
    let st = Solver::solve_csr(
        Config::spd(1)
            .with_equilibration(true)
            .with_rel_tol(1.0e-12)
            .with_abs_tol(1.0e-14)
            .with_max_iterations(1_000),
        &p6,
        &i6,
        &v6,
        &mut sol_csr,
    )
    .unwrap();
    assert!(st.converged);
    assert!(rel_error(&sol_csr, &xt6) < 1.0e-8);
}

#[test]
fn error_display_and_validation_branches() {
    // Exercise Display for every Error variant.
    let samples = [
        Error::BadShape("shape"),
        Error::NotFinite,
        Error::InvalidConfig("cfg"),
        Error::SingularPreconditioner("sing"),
        Error::Breakdown { method: "PCG", iteration: 3 },
        Error::NonConverged {
            iterations: 10,
            rel_residual: 1.0e-2,
        },
        Error::NotSetup,
    ];
    for err in &samples {
        assert!(!format!("{err}").is_empty());
    }

    // CscView / CsrView structural validation errors.
    let mut s = Solver::new(Config::default());
    assert!(matches!(s.setup_csc(&[1, 1], &[], &[]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csc(&[0, 2, 1], &[0, 1], &[1.0, 1.0]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csc(&[0, 1], &[0, 1], &[1.0]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csc(&[0, 1], &[5], &[1.0]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csr(&[], &[], &[]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csr(&[1, 1], &[], &[]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csr(&[0, 2, 1], &[0, 1], &[1.0, 1.0]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csr(&[0, 1], &[0], &[1.0, 2.0]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csr(&[0, 1], &[9], &[1.0]), Err(Error::BadShape(_))));
    assert!(matches!(s.setup_csr(&[0, 1], &[0], &[f64::NAN]), Err(Error::NotFinite)));

    // Config validation errors (restart=0, bad rel_tol/abs_tol, bad BlockJacobi, bad ILUT, bad AMG).
    let (cp, ri, val) = build_poisson_2d(3, 3, 1.0, 1.0);
    for bad in [
        Config {
            method: Method::Gmres { restart: 0 },
            ..Config::default()
        },
        Config {
            method: Method::Fgmres { restart: 0 },
            ..Config::default()
        },
        Config::default().with_rel_tol(-1.0),
        Config::default().with_abs_tol(-1.0),
        Config::pcg_block_jacobi(0),
        Config {
            preconditioner: Preconditioner::Ilut(IlutParams {
                drop_tol: -1.0,
                ..IlutParams::default()
            }),
            ..Config::general()
        },
        Config {
            preconditioner: Preconditioner::Ilut(IlutParams {
                pivot_tol: 2.0,
                ..IlutParams::default()
            }),
            ..Config::general()
        },
        Config {
            preconditioner: Preconditioner::Ilut(IlutParams {
                pivot_shift: -1.0,
                ..IlutParams::default()
            }),
            ..Config::general()
        },
        Config {
            preconditioner: Preconditioner::Amg(AmgParams {
                block_size: 0,
                ..AmgParams::default()
            }),
            ..Config::spd(1)
        },
        Config {
            preconditioner: Preconditioner::Amg(AmgParams {
                strength_threshold: 2.0,
                ..AmgParams::default()
            }),
            ..Config::spd(1)
        },
        Config {
            preconditioner: Preconditioner::Amg(AmgParams {
                max_levels: 0,
                ..AmgParams::default()
            }),
            ..Config::spd(1)
        },
        Config {
            preconditioner: Preconditioner::Amg(AmgParams {
                sweeps: 0,
                ..AmgParams::default()
            }),
            ..Config::spd(1)
        },
        Config {
            preconditioner: Preconditioner::Amg(AmgParams {
                smoother: AmgSmoother::Chebyshev { degree: 0 },
                ..AmgParams::default()
            }),
            ..Config::spd(1)
        },
    ] {
        let mut solver = Solver::new(bad);
        assert!(matches!(solver.setup_csc(&cp, &ri, &val), Err(Error::InvalidConfig(_))));
    }
}

#[test]
fn krylov_early_exits_breakdowns_and_nonconvergence() {
    let (cp, ri, val) = build_poisson_2d(4, 4, 1.0, 1.0);
    let (x_true, b) = manufactured_rhs_csc(&cp, &ri, &val);

    // Zero RHS and already-converged initial guess across all Krylov drivers.
    for method in [
        Method::Pcg,
        Method::Fcg,
        Method::BiCgStab,
        Method::Gmres { restart: 10 },
        Method::Fgmres { restart: 10 },
    ] {
        let mut s = Solver::new(Config {
            method,
            preconditioner: Preconditioner::Identity,
            rel_tol: 1.0e-12,
            abs_tol: 0.0,
            max_iterations: 200,
            equilibrate: false,
            num_threads: 0,
        });
        s.setup_csc(&cp, &ri, &val).unwrap();
        let mut x_zero = vec![3.0; 16];
        let st_zero = s.solve(&[0.0; 16], &mut x_zero).unwrap();
        assert_eq!(st_zero.iterations, 0);
        assert!(x_zero.iter().all(|&v| v == 0.0));

        let mut x_exact = x_true.clone();
        let st_warm = s.solve_warm(&b, &mut x_exact).unwrap();
        assert_eq!(st_warm.iterations, 0);

        // Empty 0x0 system for each Krylov method.
        let mut empty = Solver::new(Config {
            method,
            preconditioner: Preconditioner::Identity,
            ..Config::default()
        });
        empty.setup_csc(&[0], &[], &[]).unwrap();
        assert_eq!(empty.solve_in_place(&mut []).unwrap().iterations, 0);
    }

    // NonConverged for BiCGSTAB and GMRES with tiny iteration cap.
    for method in [Method::BiCgStab, Method::Gmres { restart: 2 }] {
        let mut s = Solver::new(Config {
            method,
            preconditioner: Preconditioner::Identity,
            rel_tol: 1.0e-14,
            abs_tol: 0.0,
            max_iterations: 1,
            equilibrate: false,
            num_threads: 0,
        });
        s.setup_csc(&cp, &ri, &val).unwrap();
        assert!(matches!(s.solve(&b, &mut [0.0; 16]), Err(Error::NonConverged { .. })));
    }

    // PCG breakdown on an indefinite matrix (p^T A p <= 0).
    let mut pcg_indef = Solver::new(Config {
        method: Method::Pcg,
        preconditioner: Preconditioner::Identity,
        ..Config::default()
    });
    pcg_indef.setup_csc(&[0, 1, 2], &[0, 1], &[-2.0, -3.0]).unwrap();
    assert!(matches!(
        pcg_indef.solve(&[1.0, 1.0], &mut [0.0, 0.0]),
        Err(Error::Breakdown { method: "PCG", .. })
    ));

    // One-shot solve_symmetric_csc helper.
    let mut sol = b.clone();
    let st = Solver::solve_symmetric_csc(Config::spd(1).with_rel_tol(1.0e-12), &cp, &ri, &val, &mut sol).unwrap();
    assert!(st.converged);
    assert!(rel_error(&sol, &x_true) < 1.0e-10);
}

#[test]
fn block_jacobi_general_sizes_and_amg_coarse_fallbacks() {
    // BlockJacobi with block_size = 1 and block_size = 4 on n = 10 (remainder block of size 2).
    let n = 10;
    let mut t = BTreeMap::new();
    for i in 0..n {
        t.insert((i, i), 5.0);
        if i > 0 {
            t.insert((i, i - 1), -1.0);
        }
        if i + 1 < n {
            t.insert((i, i + 1), -1.0);
        }
    }
    let (cp, ri, val) = triplets_to_csc(n, &t);
    let (x_true, b) = manufactured_rhs_csc(&cp, &ri, &val);
    for bs in [1, 4] {
        let mut sol = b.clone();
        let st = Solver::solve_symmetric_csc(Config::pcg_block_jacobi(bs).with_rel_tol(1.0e-12), &cp, &ri, &val, &mut sol).unwrap();
        assert!(st.converged);
        assert!(rel_error(&sol, &x_true) < 1.0e-10);
    }

    // Singular 2x2 and 3x3 diagonal blocks rejected by BlockJacobi.
    let mut bj2 = Solver::new(Config::pcg_block_jacobi(2));
    assert!(matches!(
        bj2.setup_csc(&[0, 2, 4], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0]),
        Err(Error::SingularPreconditioner(_))
    ));
    let mut bj3 = Solver::new(Config::pcg_block_jacobi(3));
    assert!(matches!(
        bj3.setup_csc(&[0, 1, 2, 3], &[0, 1, 2], &[1.0, 0.0, 1.0]),
        Err(Error::SingularPreconditioner(_))
    ));

    // AMG with FallbackSsor coarse solver (max_levels = 2, coarse_max_size = 2 on a 10x10 grid).
    let (cp10, ri10, val10) = build_poisson_2d(10, 10, 1.0, 1.0);
    let (xt10, b10) = manufactured_rhs_csc(&cp10, &ri10, &val10);
    let mut sol_ssor_coarse = b10.clone();
    let cfg_fallback = Config {
        method: Method::Pcg,
        preconditioner: Preconditioner::Amg(AmgParams {
            max_levels: 2,
            coarse_size: 2,
            ..AmgParams::default()
        }),
        rel_tol: 1.0e-11,
        abs_tol: 0.0,
        max_iterations: 500,
        equilibrate: false,
        num_threads: 0,
    };
    let st = Solver::solve_symmetric_csc(cfg_fallback, &cp10, &ri10, &val10, &mut sol_ssor_coarse).unwrap();
    assert!(st.converged);
    assert!(rel_error(&sol_ssor_coarse, &xt10) < 1.0e-9);

    // AMG DenseLu coarse path on a small symmetric indefinite matrix paired with GMRES.
    let mut sol_indef = vec![1.0, 2.0, 3.0, 4.0];
    let cp_i = [0, 2, 4, 6, 8];
    let ri_i = [0, 1, 0, 1, 2, 3, 2, 3];
    let val_i = [3.0, 1.0, 1.0, -4.0, 2.0, 1.0, 1.0, -5.0];
    let cfg_indef = Config {
        method: Method::Gmres { restart: 10 },
        preconditioner: Preconditioner::Amg(AmgParams::default()),
        rel_tol: 1.0e-12,
        abs_tol: 0.0,
        max_iterations: 50,
        equilibrate: false,
        num_threads: 0,
    };
    let st_indef = Solver::solve_csc(cfg_indef, &cp_i, &ri_i, &val_i, &mut sol_indef).unwrap();
    assert!(st_indef.converged);
}

#[test]
fn parallel_kernels_match_single_thread_and_stay_deterministic() {
    use super::matrix::{CsrMatrix, CsrView, axpy, axpy_par, dot, dot_par, spmm_csr, spmm_csr_par};

    // Build a 120x120 2D Poisson matrix (N = 14_400, nnz = 71_520 > MIN_PAR_NNZ = 65_536)
    // so every parallel CSR, AMG (HybridSgs/L1Jacobi/Chebyshev), and SpMM branch executes.
    let (cp, ri, val) = build_poisson_2d(120, 120, 1.0, 1.0);
    let n = cp.len() - 1;
    let (x_true, b) = manufactured_rhs_csc(&cp, &ri, &val);

    // 1. spmm_csr_par matches spmm_csr bit-for-bit.
    let csr = CsrMatrix::from_csr_view(CsrView::new(&cp, &ri, &val).unwrap());
    let c_seq = spmm_csr(&csr, &csr);
    let c_par = spmm_csr_par(&csr, &csr, 4);
    assert_eq!(c_seq.row_ptr, c_par.row_ptr);
    assert_eq!(c_seq.col_idx, c_par.col_idx);
    assert_eq!(c_seq.values, c_par.values);

    // 2. spmv_par and residual_par match sequential spmv/residual.
    let mut y_seq = vec![0.0; n];
    let mut y_par = vec![0.0; n];
    csr.spmv(&x_true, &mut y_seq);
    csr.spmv_par(&x_true, &mut y_par, 4);
    assert_eq!(y_seq, y_par);

    let mut r_seq = vec![0.0; n];
    let mut r_par = vec![0.0; n];
    csr.residual(&b, &x_true, &mut r_seq);
    csr.residual_par(&b, &x_true, &mut r_par, 4);
    assert_eq!(r_seq, r_par);

    // 3. dot_par, axpy_par, norm2_par, scaled_norm2_par, xpay_par, fused_cg_update_norm2_par,
    //    and lincomb_add_par on length >= MIN_PAR_VEC (70_000), including extreme scales.
    use super::matrix::{fused_cg_update_norm2_par, lincomb_add_par, norm2_par, scaled_norm2_par, xpay_par};
    let vn = 70_000;
    let vx: Vec<f64> = (0..vn).map(|i| ((i as f64) * 0.013).sin()).collect();
    let vy0: Vec<f64> = (0..vn).map(|i| ((i as f64) * 0.029).cos()).collect();
    let d_seq = dot(&vx, &vy0);
    let d_par = dot_par(&vx, &vy0, 4);
    assert!((d_seq - d_par).abs() <= 1.0e-11 * d_seq.abs().max(1.0));
    assert!((norm2(&vx) - norm2_par(&vx, 4)).abs() <= 1.0e-11 * norm2(&vx));

    // Extreme-magnitude norm2_par and scaled_norm2_par overflow/underflow safety.
    let v_huge = vec![1.0e200; vn];
    let n_huge = norm2_par(&v_huge, 4);
    assert!((n_huge - 1.0e200 * (vn as f64).sqrt()).abs() <= 1.0e-12 * n_huge);
    let v_tiny = vec![1.0e-200; vn];
    let n_tiny = norm2_par(&v_tiny, 4);
    assert!((n_tiny - 1.0e-200 * (vn as f64).sqrt()).abs() <= 1.0e-12 * n_tiny);
    let s_vec = vec![1.0e100; vn];
    let n_sc = scaled_norm2_par(&v_huge, &s_vec, 4);
    assert!((n_sc - 1.0e300 * (vn as f64).sqrt()).abs() <= 1.0e-12 * n_sc);

    let mut vy_seq = vy0.clone();
    let mut vy_par = vy0.clone();
    axpy(1.75, &vx, &mut vy_seq);
    axpy_par(1.75, &vx, &mut vy_par, 4);
    assert_eq!(vy_seq, vy_par);

    let mut xp_seq = vy0.clone();
    let mut xp_par = vy0.clone();
    xpay_par(&vx, 0.5, &mut xp_seq, 1);
    xpay_par(&vx, 0.5, &mut xp_par, 4);
    assert_eq!(xp_seq, xp_par);

    let mut fx_seq = vy0.clone();
    let mut fr_seq = vx.clone();
    let mut fx_par = vy0.clone();
    let mut fr_par = vx.clone();
    let fn_seq = fused_cg_update_norm2_par(0.25, &vx, &mut fx_seq, &vy0, &mut fr_seq, 1);
    let fn_par = fused_cg_update_norm2_par(0.25, &vx, &mut fx_par, &vy0, &mut fr_par, 4);
    assert_eq!(fx_seq, fx_par);
    assert_eq!(fr_seq, fr_par);
    assert!((fn_seq - fn_par).abs() <= 1.0e-11 * fn_seq.max(1.0));

    let basis = [vx.as_slice(), vy0.as_slice()].concat();
    let mut lc_seq = vec![0.0; vn];
    let mut lc_par = vec![0.0; vn];
    lincomb_add_par(&mut lc_seq, &basis, &[1.5, -0.75], vn, 1);
    lincomb_add_par(&mut lc_par, &basis, &[1.5, -0.75], vn, 4);
    assert_eq!(lc_seq, lc_par);

    // 4. PCG + SA-AMG with SymmetricGaussSeidel (HybridSgs), L1Jacobi, and Chebyshev smoothers
    //    at 4 threads converge to the same solution and are bitwise deterministic across runs.
    for smoother in [
        AmgSmoother::SymmetricGaussSeidel,
        AmgSmoother::L1Jacobi,
        AmgSmoother::Chebyshev { degree: 2 },
    ] {
        let cfg = Config {
            method: Method::Pcg,
            preconditioner: Preconditioner::Amg(AmgParams {
                smoother,
                ..AmgParams::default()
            }),
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 500,
            equilibrate: false,
            num_threads: 4,
        };
        let mut x1 = b.clone();
        let st1 = Solver::solve_symmetric_csc(cfg, &cp, &ri, &val, &mut x1).unwrap();
        assert!(st1.converged);
        assert!(rel_error(&x1, &x_true) < 1.0e-8);

        let mut x2 = b.clone();
        let st2 = Solver::solve_symmetric_csc(cfg, &cp, &ri, &val, &mut x2).unwrap();
        assert_eq!(st1.iterations, st2.iterations);
        assert_eq!(x1, x2, "parallel AMG solve with {smoother:?} must be bitwise deterministic");
    }

    // 5. Parallel Jacobi and BlockJacobi on length >= MIN_PAR_VEC (n = 70_002, block_size = 1, 2, 3, 4).
    let bn = 70_002;
    let mut b_cp = Vec::with_capacity(bn + 1);
    let mut b_ri = Vec::with_capacity(bn);
    let mut b_val = Vec::with_capacity(bn);
    b_cp.push(0);
    for i in 0..bn {
        b_ri.push(i);
        b_val.push(2.0 + (i % 7) as f64);
        b_cp.push(i + 1);
    }
    let rhs_b: Vec<f64> = (0..bn).map(|i| (i % 13) as f64 - 6.0).collect();
    for precond in [
        Preconditioner::Jacobi,
        Preconditioner::BlockJacobi { block_size: 1 },
        Preconditioner::BlockJacobi { block_size: 2 },
        Preconditioner::BlockJacobi { block_size: 3 },
        Preconditioner::BlockJacobi { block_size: 4 },
    ] {
        let cfg_p = Config {
            method: Method::Pcg,
            preconditioner: precond,
            rel_tol: 1.0e-12,
            abs_tol: 1.0e-14,
            max_iterations: 20,
            equilibrate: false,
            num_threads: 4,
        };
        let mut x_p = rhs_b.clone();
        let st_p = Solver::solve_symmetric_csc(cfg_p, &b_cp, &b_ri, &b_val, &mut x_p).unwrap();
        assert!(st_p.converged);
        for i in 0..bn {
            assert!((x_p[i] - rhs_b[i] / b_val[i]).abs() < 1.0e-11);
        }
    }

    // 5b. Exercise parallel vector tails in FCG, BiCGSTAB, and FGMRES on a 70_002 tridiagonal SPD system.
    let mut t_cp = Vec::with_capacity(bn + 1);
    let mut t_ri = Vec::with_capacity(3 * bn);
    let mut t_val = Vec::with_capacity(3 * bn);
    t_cp.push(0);
    for i in 0..bn {
        if i > 0 {
            t_ri.push(i - 1);
            t_val.push(-0.5);
        }
        t_ri.push(i);
        t_val.push(4.0 + (i % 5) as f64);
        if i + 1 < bn {
            t_ri.push(i + 1);
            t_val.push(-0.5);
        }
        t_cp.push(t_ri.len());
    }
    for method in [Method::Fcg, Method::BiCgStab, Method::Fgmres { restart: 10 }] {
        let cfg_t = Config {
            method,
            preconditioner: Preconditioner::Jacobi,
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 100,
            equilibrate: true,
            num_threads: 4,
        };
        let mut xt = rhs_b.clone();
        let st_t = Solver::solve_symmetric_csc(cfg_t, &t_cp, &t_ri, &t_val, &mut xt).unwrap();
        assert!(st_t.converged);
        assert!(true_rel_residual_csc(&t_cp, &t_ri, &t_val, &rhs_b, &xt) <= 1.0e-10);
    }

    // 6. Parallel HybridSgs V-cycle operator symmetry check: <M^{-1} u, v> == <u, M^{-1} v>.
    let amg = super::precond_amg::AmgPrecond::setup(&csr, AmgParams::default(), 4).unwrap();
    let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).sin()).collect();
    let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).cos()).collect();
    let mut mu = vec![0.0; n];
    let mut mv = vec![0.0; n];
    let mut scratch = vec![0.0; amg.scratch_len()];
    use super::precond_basic::PrecondOp;
    amg.apply(&csr, &u, &mut mu, &mut scratch, 4);
    amg.apply(&csr, &v, &mut mv, &mut scratch, 4);
    let lhs = dot(&mu, &v);
    let rhs_dot = dot(&u, &mv);
    assert!(
        (lhs - rhs_dot).abs() <= 1.0e-12 * lhs.abs().max(1.0),
        "HybridSgs AMG V-cycle must be symmetric: lhs={lhs:.15e}, rhs={rhs_dot:.15e}"
    );
}

#[test]
fn xenon1_analog_multiscale_1e28_equilibrated_true_residual() {
    // Non-symmetric 20x20 advection-diffusion matrix scaled by 1e28 (and mixed 1e28 / 1e20 rows)
    // while ||b||_2 ~ 1.0 so ||D_r b||_2 ~ 1e-14. Under the old abs_tol bug, the solver stopped
    // after < 1 order of magnitude with rel_res ~ 5e-2 and reported the scaled residual.
    let (cp0, ri0, val0) = build_advection_diffusion_2d(20, 20, 12.0, -6.0);
    let n = cp0.len() - 1;

    // Scale rows with a 1e8 intra-matrix disparity peaking at ~1e28.
    let row_mult: Vec<f64> = (0..n).map(|r| if r % 3 == 0 { 1.0e28 } else { 1.0e20 }).collect();
    let mut val = Vec::with_capacity(val0.len());
    for (k, &v) in val0.iter().enumerate() {
        val.push(v * row_mult[ri0[k]]);
    }

    // Build an O(1) right-hand side directly so ||b||_2 == 1.0 while max|a| ~ 1e28.
    let mut b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin() + 0.3 * ((i as f64) * 0.19).cos()).collect();
    let bn = norm2(&b);
    for bi in &mut b {
        *bi /= bn;
    }

    // 1. Config::auto_general() triggers Ruiz equilibration automatically and meets true unscaled tol.
    let mut x = b.clone();
    let st = Solver::solve_csc(
        Config::auto_general().with_rel_tol(1.0e-8).with_abs_tol(1.0e-14),
        &cp0,
        &ri0,
        &val,
        &mut x,
    )
    .unwrap();
    assert!(st.converged);
    let true_res = true_rel_residual_csc(&cp0, &ri0, &val, &b, &x);
    assert!(
        true_res < 1.0e-8,
        "xenon1-analog true unscaled residual too large: {true_res:.3e} (stats.rel_residual={:.3e})",
        st.rel_residual
    );
    // Stats::rel_residual must reflect the true unscaled residual (~1e-9), never the scaled
    // residual (~1e-22), agreeing with independently evaluated b - A x up to scaling roundoff.
    assert!(
        (st.rel_residual - true_res).abs() <= 0.5 * true_res + 1.0e-10,
        "Stats::rel_residual ({:.6e}) must match true unscaled residual ({:.6e})",
        st.rel_residual,
        true_res
    );

    // 2. Uniform 1e28-scaled matrix (||A|| ||x|| / ||b|| ~ O(1)) via AutoGeneral and BiCGSTAB:
    //    Stats::rel_residual matches independently computed true residual closely.
    let val_uni: Vec<f64> = val0.iter().map(|&v| v * 1.0e28).collect();
    let mut x_uni = b.clone();
    let st_uni = Solver::solve_csc(
        Config::auto_general().with_rel_tol(1.0e-8).with_abs_tol(1.0e-14),
        &cp0,
        &ri0,
        &val_uni,
        &mut x_uni,
    )
    .unwrap();
    assert!(st_uni.converged);
    let true_res_uni = true_rel_residual_csc(&cp0, &ri0, &val_uni, &b, &x_uni);
    assert!(true_res_uni < 1.0e-8, "AutoGeneral uniform 1e28 true_res={true_res_uni:.3e}");
    assert!(
        (st_uni.rel_residual - true_res_uni).abs() <= 1.0e-2 * true_res_uni.max(1.0e-12) + 1.0e-12,
        "AutoGeneral uniform 1e28 Stats::rel_residual ({:.6e}) vs true ({:.6e})",
        st_uni.rel_residual,
        true_res_uni
    );

    let mut x_bi = b.clone();
    let cfg_bi = Config {
        method: Method::BiCgStab,
        preconditioner: Preconditioner::Ilut(IlutParams::default()),
        rel_tol: 1.0e-8,
        abs_tol: 1.0e-14,
        max_iterations: 500,
        equilibrate: true,
        num_threads: 1,
    };
    let st_bi = Solver::solve_csc(cfg_bi, &cp0, &ri0, &val_uni, &mut x_bi).unwrap();
    assert!(st_bi.converged);
    let true_res_bi = true_rel_residual_csc(&cp0, &ri0, &val_uni, &b, &x_bi);
    assert!(true_res_bi < 1.0e-8, "BiCGSTAB 1e28 true_res={true_res_bi:.3e}");
    assert!(
        (st_bi.rel_residual - true_res_bi).abs() <= 1.0e-2 * true_res_bi.max(1.0e-12) + 1.0e-12,
        "BiCGSTAB Stats::rel_residual ({:.6e}) vs true ({:.6e})",
        st_bi.rel_residual,
        true_res_bi
    );
    // 3. Multi-scale SPD matrix (1e28 vs 1e20 rows, ||b||_2 == 1) with Jacobi + PCG/BiCGSTAB:
    //    because Jacobi reduces scaled residuals gradually, ||r_scaled|| crosses initial inner_tol
    //    while the 1e28 rows still exceed target_unscaled, exercising adaptive inner_tol tightening.
    let (p_cp, p_ri, p_val0) = build_poisson_2d(10, 10, 1.0, 1.0);
    let pn = p_cp.len() - 1;
    let p_scale: Vec<f64> = (0..pn).map(|i| if i < pn / 2 { 1.0e14 } else { 1.0e10 }).collect();
    let mut p_val = Vec::with_capacity(p_val0.len());
    for col in 0..pn {
        for k in p_cp[col]..p_cp[col + 1] {
            let row = p_ri[k];
            p_val.push(p_val0[k] * p_scale[row] * p_scale[col]);
        }
    }
    let mut pb: Vec<f64> = (0..pn).map(|i| ((i as f64) * 0.27).cos() + 0.5).collect();
    let pbn = norm2(&pb);
    for bi in &mut pb {
        *bi /= pbn;
    }
    for method in [
        Method::Pcg,
        Method::Fcg,
        Method::BiCgStab,
        Method::Gmres { restart: 30 },
        Method::Fgmres { restart: 30 },
    ] {
        let mut px = pb.clone();
        let cfg_t = Config {
            method,
            preconditioner: Preconditioner::Jacobi,
            rel_tol: 1.0e-8,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
            equilibrate: true,
            num_threads: 1,
        };
        let st_t = Solver::solve_symmetric_csc(cfg_t, &p_cp, &p_ri, &p_val, &mut px).unwrap();
        assert!(st_t.converged);
        let tr = true_rel_residual_csc(&p_cp, &p_ri, &p_val, &pb, &px);
        assert!(tr <= 2.0e-8, "method={method:?} multi-scale tightening true_res={tr:.3e}");
    }
}

#[test]
fn flan1565_analog_ill_conditioned_spd_backward_error_and_refresh() {
    // Construct a 1D SPD biharmonic operator A = L^2 (pentadiagonal, n = 150, kappa(A) ~ 8.3e7)
    // with x_true in the lowest eigenmode sin(pi*(i+1)/(n+1)), so EVERY row has |a_ij|*|x_j| ~ 16
    // while b = A x_true has entries ~ 1.9e-7 (7 orders of magnitude of row-wise cancellation!).
    // Thus IEEE-754 f64 evaluation of b - A x hits a genuine hardware roundoff floor around
    // ~1e-9 * ||b||_2 > rel_tol = 1e-11, while Rigal-Gaches backward error hits ~1e-16 <= 1e-11.
    let n = 150usize;
    let mut l_t = BTreeMap::new();
    for i in 0..n {
        l_t.insert((i, i), 2.0);
        if i > 0 {
            l_t.insert((i, i - 1), -1.0);
        }
        if i + 1 < n {
            l_t.insert((i, i + 1), -1.0);
        }
    }
    let (l_cp, l_ri, l_val) = triplets_to_csc(n, &l_t);
    let l_csr = CsrMatrix::from_symmetric_csc_view(CscView::new(&l_cp, &l_ri, &l_val).unwrap());
    let a_csr = spmm_csr(&l_csr, &l_csr);

    let mut a_t = BTreeMap::new();
    for r in 0..n {
        for k in a_csr.row_ptr[r]..a_csr.row_ptr[r + 1] {
            a_t.insert((r, a_csr.col_idx[k] as usize), a_csr.values[k]);
        }
    }
    let (cp, ri, val) = triplets_to_csc(n, &a_t);

    let x_true: Vec<f64> = (0..n)
        .map(|i| (core::f64::consts::PI * ((i + 1) as f64) / ((n + 1) as f64)).sin())
        .collect();
    let mut b = vec![0.0; n];
    a_csr.spmv(&x_true, &mut b);

    let a_inf: f64 = (0..n)
        .map(|r| a_csr.values[a_csr.row_ptr[r]..a_csr.row_ptr[r + 1]].iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let b_norm = norm2(&b);

    // Every driver must survive true-residual stagnation at the f64 cancellation ceiling (> 1e-11)
    // and converge cleanly via the Rigal-Gaches normwise backward-error floor.
    let mut hit_roundoff_floor = false;
    for cfg in [
        Config::pcg_ssor(1.0).with_rel_tol(1.0e-11).with_abs_tol(0.0).with_max_iterations(5_000),
        Config {
            method: Method::Fcg,
            preconditioner: Preconditioner::Ssor { omega: 1.0 },
            rel_tol: 1.0e-11,
            abs_tol: 0.0,
            max_iterations: 5_000,
            equilibrate: false,
            num_threads: 1,
        },
        Config {
            method: Method::BiCgStab,
            preconditioner: Preconditioner::Ilut(IlutParams::default()),
            rel_tol: 1.0e-11,
            abs_tol: 0.0,
            max_iterations: 5_000,
            equilibrate: false,
            num_threads: 1,
        },
        Config {
            method: Method::Fgmres { restart: 50 },
            preconditioner: Preconditioner::Ilut(IlutParams::default()),
            rel_tol: 1.0e-11,
            abs_tol: 0.0,
            max_iterations: 5_000,
            equilibrate: false,
            num_threads: 1,
        },
    ] {
        let mut x = vec![0.0; n];
        let mut solver = Solver::new(cfg);
        solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
        let st = solver.solve(&b, &mut x).unwrap_or_else(|e| {
            panic!("ill-conditioned SPD solve failed for {cfg:?}: {e}");
        });
        assert!(st.converged);
        let rel_res = true_rel_residual_csc(&cp, &ri, &val, &b, &x);
        if rel_res > 1.0e-11 {
            hit_roundoff_floor = true;
        }
        let denom = a_inf * norm2(&x) + b_norm;
        let backward_err = (rel_res * b_norm) / denom;
        assert!(
            backward_err <= 1.0e-11,
            "expected tight Rigal-Gaches backward error <= 1e-11, got {backward_err:.3e} (rel_res={rel_res:.3e}) for {cfg:?}"
        );
    }
    assert!(
        hit_roundoff_floor,
        "test must genuinely reach the f64 cancellation ceiling above 1e-11 so backward-error rescue is exercised"
    );
}

#[test]
fn elasticity_3d_auto_spd_detection_partition_of_unity_and_determinism() {
    // 6x6x6 Hex8 linear elasticity (3 DOFs/node) with component-wise Dirichlet symmetry BCs
    // (eliminate u_z = 0 on iz == 0 face, leaving u_x and u_y active) to test block detection.
    let (cp0, ri0, val0) = build_elasticity_3d(6, 6, 6, 10.0, 0.4);
    let n = cp0.len() - 1;
    let n_pts = n / 3;

    // Eliminate u_z (dof = 2) on every 7th node (simulating a symmetry face with row_nnz == 1).
    let mut is_dirichlet_dof = vec![false; n];
    for pt in 0..n_pts {
        if pt % 7 == 0 {
            is_dirichlet_dof[3 * pt + 2] = true;
        }
    }
    let mut triplets = BTreeMap::new();
    for col in 0..n {
        for k in cp0[col]..cp0[col + 1] {
            let row = ri0[k];
            let v = val0[k];
            if is_dirichlet_dof[row] || is_dirichlet_dof[col] {
                if row == col {
                    triplets.insert((row, col), 1.0);
                }
            } else {
                triplets.insert((row, col), v);
            }
        }
    }
    let (cp, ri, val) = triplets_to_csc(n, &triplets);
    let csr = CsrMatrix::from_symmetric_csc_view(CscView::new(&cp, &ri, &val).unwrap());

    // 1. detect_block_size() must detect 3 despite component-wise Dirichlet rows (row_nnz == 1).
    assert_eq!(csr.detect_block_size(), 3, "expected block_size=3 on 3D Hex8 with symmetry BCs");

    // Verify detect_block_size() returns 1 on scalar 2D/3D Poisson and 6 on a 6-DOF block mesh.
    let (p2_cp, p2_ri, p2_val) = build_poisson_2d(16, 16, 1.0, 1.0);
    let p2_csr = CsrMatrix::from_symmetric_csc_view(CscView::new(&p2_cp, &p2_ri, &p2_val).unwrap());
    assert_eq!(p2_csr.detect_block_size(), 1);
    let (p3_cp, p3_ri, p3_val) = build_poisson_3d(6, 6, 6, 1.0, 1.0, 1.0);
    let p3_csr = CsrMatrix::from_symmetric_csc_view(CscView::new(&p3_cp, &p3_ri, &p3_val).unwrap());
    assert_eq!(p3_csr.detect_block_size(), 1);

    // 6-DOF/node 2D shell-like block grid (10x10 nodes -> 600 DOFs).
    let mut shell_t = BTreeMap::new();
    for iy in 0..10usize {
        for ix in 0..10usize {
            let pt = ix + 10 * iy;
            for r in 0..6 {
                for c in 0..6 {
                    let v = if r == c { 12.0 } else { 0.2 };
                    shell_t.insert((6 * pt + r, 6 * pt + c), v);
                }
            }
            for (nx_i, ny_i, ok) in [
                (ix.wrapping_sub(1), iy, ix > 0),
                (ix + 1, iy, ix + 1 < 10),
                (ix, iy.wrapping_sub(1), iy > 0),
                (ix, iy + 1, iy + 1 < 10),
            ] {
                if !ok {
                    continue;
                }
                let nb = nx_i + 10 * ny_i;
                for r in 0..6 {
                    for c in 0..6 {
                        let v = if r == c { -1.5 } else { -0.05 };
                        shell_t.insert((6 * pt + r, 6 * nb + c), v);
                    }
                }
            }
        }
    }
    let (sh_cp, sh_ri, sh_val) = triplets_to_csc(600, &shell_t);
    let sh_csr = CsrMatrix::from_symmetric_csc_view(CscView::new(&sh_cp, &sh_ri, &sh_val).unwrap());
    assert_eq!(sh_csr.detect_block_size(), 6);
    // Solve the 6-DOF block system with AutoSpd to exercise general-block BlockSgs (bs = 6).
    let (sh_xt, sh_b) = manufactured_rhs_csc(&sh_cp, &sh_ri, &sh_val);
    let mut sh_x = sh_b.clone();
    let st_sh = Solver::solve_symmetric_csc(Config::auto_spd(), &sh_cp, &sh_ri, &sh_val, &mut sh_x).unwrap();
    assert!(st_sh.converged);
    assert!(rel_error(&sh_x, &sh_xt) < 1.0e-6);

    // 2. Verify multilevel partition-of-unity (P * 1_c == 1_f on interior nodes across levels).
    let csr_raw = CsrMatrix::from_symmetric_csc_view(CscView::new(&cp0, &ri0, &val0).unwrap());
    let amg = AmgPrecond::setup(
        &csr_raw,
        AmgParams {
            auto_block_size: true,
            coarse_size: 48,
            cycle: AmgCycle::K,
            coarsening: AmgCoarsening::Pairwise,
            ..AmgParams::default()
        },
        1,
    )
    .unwrap();
    let prols = amg.prolongators();
    assert!(prols.len() >= 2, "expected >= 2 prolongator levels, got {}", prols.len());
    let mut cur_a = csr_raw.clone();
    for (lvl_idx, p) in prols.iter().enumerate() {
        let nf = p.nrows;
        let nc = p.ncols;
        assert_eq!(nf % 3, 0);
        assert_eq!(nc % 3, 0);
        // Check constant translation e_d (d = 0, 1, 2) on rows where A * (1 \otimes e_d) == 0.
        for d in 0..3 {
            let mut one_f = vec![0.0; nf];
            let mut one_c = vec![0.0; nc];
            for pt in 0..(nf / 3) {
                one_f[3 * pt + d] = 1.0;
            }
            for pt in 0..(nc / 3) {
                one_c[3 * pt + d] = 1.0;
            }
            let mut a_one = vec![0.0; nf];
            cur_a.spmv(&one_f, &mut a_one);
            let mut p_one_c = vec![0.0; nf];
            p.spmv(&one_c, &mut p_one_c);

            let mut checked_interior = 0usize;
            for pt in 0..(nf / 3) {
                // Interior node: all 3 components of A * (1 \otimes e_d) vanish.
                let row_res = a_one[3 * pt].abs().max(a_one[3 * pt + 1].abs()).max(a_one[3 * pt + 2].abs());
                let diag_scale = cur_a.values[cur_a.row_ptr[3 * pt]..cur_a.row_ptr[3 * pt + 1]]
                    .iter()
                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                if row_res <= 1.0e-10 * diag_scale.max(1.0) {
                    checked_interior += 1;
                    assert!(
                        (p_one_c[3 * pt + d] - 1.0).abs() < 1.0e-10,
                        "level {lvl_idx} comp {d} node {pt}: P*1_c = {}, expected 1.0",
                        p_one_c[3 * pt + d]
                    );
                }
            }
            if lvl_idx == 0 {
                assert!(checked_interior > 0, "expected interior nodes on level 0");
            }
        }
        let pt_mat = p.transpose();
        let ap = spmm_csr(&cur_a, p);
        cur_a = spmm_csr(&pt_mat, &ap);
    }

    // 3. Compare Config::auto_spd() (V-cycle + Greedy + auto block_size + BlockHybridSgs) and
    //    explicit FCG + K-cycle + Pairwise (3+ levels) vs scalar Config::spd(1) on 8x8x8 Hex8
    //    (1944 DOFs, nnz > 65_536) and verify 4-thread determinism.
    let (cp_big, ri_big, val_big) = build_elasticity_3d(8, 8, 8, 10.0, 0.4);
    let (x_true_big, b_big) = manufactured_rhs_csc(&cp_big, &ri_big, &val_big);

    let mut x_scalar = b_big.clone();
    let st_scalar = Solver::solve_symmetric_csc(
        Config::spd(1).with_rel_tol(1.0e-10).with_num_threads(4),
        &cp_big,
        &ri_big,
        &val_big,
        &mut x_scalar,
    )
    .unwrap();
    assert!(st_scalar.converged);

    let cfg_auto = Config::auto_spd().with_rel_tol(1.0e-10).with_num_threads(4);
    let mut x_auto1 = b_big.clone();
    let st_auto1 = Solver::solve_symmetric_csc(cfg_auto, &cp_big, &ri_big, &val_big, &mut x_auto1).unwrap();
    let mut x_auto2 = b_big.clone();
    let st_auto2 = Solver::solve_symmetric_csc(cfg_auto, &cp_big, &ri_big, &val_big, &mut x_auto2).unwrap();

    assert!(st_auto1.converged);
    assert!(true_rel_residual_csc(&cp_big, &ri_big, &val_big, &b_big, &x_auto1) <= 1.0e-10);
    assert!(rel_error(&x_auto1, &x_true_big) < 1.0e-7);
    assert!(
        st_auto1.iterations * 4 < st_scalar.iterations * 3,
        "expected AutoSpd ({}) to use significantly fewer iterations than scalar V-cycle ({})",
        st_auto1.iterations,
        st_scalar.iterations
    );
    assert_eq!(st_auto1.iterations, st_auto2.iterations);
    assert_eq!(x_auto1, x_auto2, "4-thread AutoSpd solve must be bitwise deterministic");

    // Also exercise explicit FCG + 3+ level K-cycle + Pairwise + BlockHybridSgs.
    let cfg_kcycle = Config {
        method: Method::Fcg,
        preconditioner: Preconditioner::Amg(AmgParams {
            block_size: 3,
            auto_block_size: false,
            cycle: AmgCycle::K,
            coarsening: AmgCoarsening::Pairwise,
            smoother: AmgSmoother::SymmetricGaussSeidel,
            ..AmgParams::default()
        }),
        rel_tol: 1.0e-10,
        abs_tol: 1.0e-14,
        max_iterations: 2_000,
        equilibrate: false,
        num_threads: 4,
    };
    let mut x_kcycle = b_big.clone();
    let st_kcycle = Solver::solve_symmetric_csc(cfg_kcycle, &cp_big, &ri_big, &val_big, &mut x_kcycle).unwrap();
    assert!(st_kcycle.converged);
    assert!(
        st_kcycle.amg_levels >= 3,
        "expected >= 3 AMG levels to exercise K-cycle on 8x8x8 Hex8, got {}",
        st_kcycle.amg_levels
    );
    assert!(
        st_kcycle.iterations * 3 < st_scalar.iterations * 2,
        "expected K-cycle ({}) to use significantly fewer iterations than scalar V-cycle ({})",
        st_kcycle.iterations,
        st_scalar.iterations
    );
    assert!(rel_error(&x_kcycle, &x_true_big) < 1.0e-7);

    // Also test a slender 16x4x4 cantilever beam (higher rotational/bending conditioning):
    // AutoSpd (V-cycle + Greedy + BlockHybridSgs) uses fewer iterations than scalar V-cycle,
    // and explicit K-cycle + Pairwise reduces iteration count even further.
    let (cp_beam, ri_beam, val_beam) = build_elasticity_3d(16, 4, 4, 10.0, 0.4);
    let (x_true_beam, b_beam) = manufactured_rhs_csc(&cp_beam, &ri_beam, &val_beam);
    let mut x_beam_sc = b_beam.clone();
    let st_beam_sc = Solver::solve_symmetric_csc(Config::spd(1).with_rel_tol(1.0e-8), &cp_beam, &ri_beam, &val_beam, &mut x_beam_sc).unwrap();
    let mut x_beam_auto = b_beam.clone();
    let st_beam_auto = Solver::solve_symmetric_csc(Config::auto_spd(), &cp_beam, &ri_beam, &val_beam, &mut x_beam_auto).unwrap();
    assert!(st_beam_auto.converged);
    assert!(rel_error(&x_beam_auto, &x_true_beam) < 1.0e-5);
    assert!(
        st_beam_auto.iterations < st_beam_sc.iterations,
        "expected AutoSpd ({}) to beat scalar V-cycle ({}) on 16x4x4 elasticity",
        st_beam_auto.iterations,
        st_beam_sc.iterations
    );
    let mut x_beam_k = b_beam.clone();
    let st_beam_k = Solver::solve_symmetric_csc(cfg_kcycle.with_rel_tol(1.0e-8), &cp_beam, &ri_beam, &val_beam, &mut x_beam_k).unwrap();
    assert!(st_beam_k.converged);
    assert!(
        st_beam_k.iterations * 3 < st_beam_sc.iterations * 2,
        "expected K-cycle ({}) to significantly beat scalar V-cycle ({}) on 16x4x4 elasticity",
        st_beam_k.iterations,
        st_beam_sc.iterations
    );

    // Also solve the 6x6x6 symmetry-BC Hex8 system with AutoSpd.
    let (x_true, b) = manufactured_rhs_csc(&cp, &ri, &val);
    let mut x_sym = b.clone();
    let st_sym = Solver::solve_symmetric_csc(Config::auto_spd().with_rel_tol(1.0e-10), &cp, &ri, &val, &mut x_sym).unwrap();
    assert!(st_sym.converged);
    assert!(rel_error(&x_sym, &x_true) < 1.0e-7);

    // 4. Verify BlockSgs (1 thread) and BlockHybridSgs (4 threads) V-cycle and W-cycle symmetry
    //    <M^{-1} u, v> == <u, M^{-1} v> (using Pairwise + coarse_size=64 so W-cycle has >= 3 levels).
    let csr_big = CsrMatrix::from_symmetric_csc_view(CscView::new(&cp_big, &ri_big, &val_big).unwrap());
    let nb = csr_big.nrows;
    let u: Vec<f64> = (0..nb).map(|i| ((i as f64) * 0.13).sin()).collect();
    let v: Vec<f64> = (0..nb).map(|i| ((i as f64) * 0.29).cos()).collect();
    for (cycle, nt) in [(AmgCycle::V, 1usize), (AmgCycle::V, 4), (AmgCycle::W, 4)] {
        let amg_sym = AmgPrecond::setup(
            &csr_big,
            AmgParams {
                block_size: 3,
                coarse_size: 64,
                cycle,
                coarsening: AmgCoarsening::Pairwise,
                ..AmgParams::default()
            },
            nt,
        )
        .unwrap();
        assert!(amg_sym.amg_levels() >= 3);
        let mut mu = vec![0.0; nb];
        let mut mv = vec![0.0; nb];
        let mut scratch = vec![0.0; amg_sym.scratch_len()];
        amg_sym.apply(&csr_big, &u, &mut mu, &mut scratch, nt);
        amg_sym.apply(&csr_big, &v, &mut mv, &mut scratch, nt);
        let lhs: f64 = mu.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        let rhs_dot: f64 = u.iter().zip(mv.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs_dot).abs() <= 1.0e-11 * lhs.abs().max(1.0),
            "BlockSgs/BlockHybridSgs {cycle:?}-cycle (nt={nt}) must be symmetric: lhs={lhs:.15e}, rhs={rhs_dot:.15e}"
        );
    }

    // 5. Exercise K-cycle step 2 (||r_c|| > 0.25 ||b_c||) on a 4-level anisotropic 2D Poisson grid.
    let (an_cp, an_ri, an_val) = build_poisson_2d(40, 40, 1_000.0, 1.0);
    let (an_xt, an_b) = manufactured_rhs_csc(&an_cp, &an_ri, &an_val);
    let mut an_x = an_b.clone();
    let st_an = Solver::solve_symmetric_csc(
        Config {
            method: Method::Fcg,
            preconditioner: Preconditioner::Amg(AmgParams {
                coarse_size: 16,
                cycle: AmgCycle::K,
                coarsening: AmgCoarsening::Pairwise,
                ..AmgParams::default()
            }),
            rel_tol: 1.0e-10,
            abs_tol: 1.0e-14,
            max_iterations: 200,
            equilibrate: false,
            num_threads: 1,
        },
        &an_cp,
        &an_ri,
        &an_val,
        &mut an_x,
    )
    .unwrap();
    assert!(st_an.converged);
    assert!(st_an.amg_levels >= 4);
    assert!(rel_error(&an_x, &an_xt) < 1.0e-7);
}

#[test]
fn mna_saddle_point_hub_ilut_rescue_and_ras_parallel_determinism() {
    // 1. Badly scaled MNA / saddle-point system [1e8 * G, B^T; B, 0] with a high-degree global
    //    hub row/column and zero-diagonal voltage-source/branch rows.
    let (k_cp, k_ri, k_val) = build_kkt_saddle_point(12, 12, true);
    let n_base = k_cp.len() - 1;
    let n_kkt = n_base + 1; // Add 1 global hub row/column (power rail connected to 100+ nodes).
    let mut triplets = BTreeMap::new();
    let k_csr = CsrMatrix::from_csc_view(CscView::new(&k_cp, &k_ri, &k_val).unwrap());
    let k_diag = k_csr.extract_diagonal();
    for r in 0..n_base {
        for pos in k_csr.row_ptr[r]..k_csr.row_ptr[r + 1] {
            let c = k_csr.col_idx[pos] as usize;
            let v = k_csr.values[pos];
            // Scale the non-zero-diagonal G block by 1e8 while leaving B / B^T at O(1).
            let scaled = if k_diag[r] != 0.0 && k_diag[c] != 0.0 { 1.0e8 * v } else { v };
            triplets.insert((r, c), scaled);
        }
    }
    // Global hub row/column coupled to 120 primal DOFs with a zero diagonal (voltage source rail).
    let hub = n_base;
    let mut coupled = 0usize;
    for i in 0..n_base {
        if k_diag[i] != 0.0 && coupled < 120 {
            let w = 0.05 * (((i % 7) as f64) + 1.0);
            triplets.insert((hub, i), w);
            triplets.insert((i, hub), w);
            coupled += 1;
        }
    }
    let (mna_cp, mna_ri, mna_val) = triplets_to_csc(n_kkt, &triplets);
    // Physically scaled solution: primal displacements u ~ O(1), constraint reaction multipliers
    // lambda ~ O(1e8) matching the 1e8 * G stiffness block scale (so B^T lambda ~ 1e8 * G u).
    let x_true: Vec<f64> = (0..n_kkt)
        .map(|i| {
            let base = ((i as f64) * 0.37).sin() + 0.5 * ((i as f64) * 0.13).cos();
            if i == hub || k_diag[i] == 0.0 { 1.0e8 * base } else { base }
        })
        .collect();
    let mna_view = CscView::new(&mna_cp, &mna_ri, &mna_val).unwrap();
    let mut b = vec![0.0; n_kkt];
    mna_view.spmv(&x_true, &mut b);

    // Solve with Config::auto_general(): exercises Ruiz(5) + MC64-lite + RCM (hub-safe) + ILUTP.
    let mut x = b.clone();
    let st = Solver::solve_csc(Config::auto_general(), &mna_cp, &mna_ri, &mna_val, &mut x).unwrap();
    assert!(st.converged);
    let true_res = true_rel_residual_csc(&mna_cp, &mna_ri, &mna_val, &b, &x);
    assert!(true_res < 1.0e-8, "MNA/KKT AutoGeneral true_res={true_res:.3e}");
    assert!(rel_error(&x, &x_true) < 1.0e-6, "MNA/KKT rel_err={:.3e}", rel_error(&x, &x_true));

    // Also verify Config::auto_spd() safely reroutes an indefinite/zero-diag matrix to AutoGeneral.
    let mut x_reroute = b.clone();
    let st_rr = Solver::solve_csc(Config::auto_spd(), &mna_cp, &mna_ri, &mna_val, &mut x_reroute).unwrap();
    assert!(st_rr.converged);
    assert!(true_rel_residual_csc(&mna_cp, &mna_ri, &mna_val, &b, &x_reroute) < 1.0e-8);

    // 2. Verify ILUTP u_protected cap and dynamic pivot-floor rescue on a canceled Schur row.
    //    Build a 4x4 matrix whose row 3 cancels identically to zero during Gaussian elimination:
    //    rows 2 and 3 are identical, forcing max_abs == 0.0 after elimination of row 3.
    let sing_csr =
        CsrMatrix::from_csr_view(CsrView::new(&[0, 2, 4, 6, 8], &[0, 1, 0, 1, 2, 3, 2, 3], &[4.0, 1.0, 1.0, 4.0, 2.0, 2.0, 2.0, 2.0]).unwrap());
    assert!(
        IlutPrecond::setup(&sing_csr, IlutParams::default()).is_ok(),
        "default pivot_shift = 1e-12 must rescue canceled Schur pivot"
    );
    assert!(
        matches!(
            IlutPrecond::setup(
                &sing_csr,
                IlutParams {
                    pivot_shift: 0.0,
                    ..IlutParams::default()
                }
            ),
            Err(Error::SingularPreconditioner(_))
        ),
        "pivot_shift = 0.0 must still reject singular pivot"
    );
    assert!(
        Ilu0Precond::setup_with_shift(&sing_csr, 1.0e-12).is_ok(),
        "rescued ILU(0) must survive zero pivot"
    );

    // 3. Test Preconditioner::Ras (subdomain_size=64, overlap=1, num_threads=4) + FGMRES(20)
    //    on a general non-symmetric advection-diffusion + zero-diagonal coupled system (n = 528).
    let nx = 22usize;
    let ny = 22usize;
    let n_adv = nx * ny; // 484
    let n_c = 44usize; // 44 coupled zero-diagonal constraint rows -> n_tot = 528 >= 500
    let n_tot = n_adv + n_c;
    let (adv_cp, adv_ri, adv_val) = build_advection_diffusion_2d(nx, ny, 10.0, -7.0);
    let mut ras_t = BTreeMap::new();
    for col in 0..n_adv {
        for k in adv_cp[col]..adv_cp[col + 1] {
            ras_t.insert((adv_ri[k], col), adv_val[k]);
        }
    }
    for c in 0..n_c {
        let row = n_adv + c;
        let p0 = (c * 11) % n_adv;
        let p1 = (p0 + 1) % n_adv;
        ras_t.insert((row, p0), 1.0);
        ras_t.insert((row, p1), -0.5);
        ras_t.insert((p0, row), 1.0);
        ras_t.insert((p1, row), -0.5);
    }
    let (ras_cp, ras_ri, ras_val) = triplets_to_csc(n_tot, &ras_t);
    let (ras_x_true, ras_b) = manufactured_rhs_csc(&ras_cp, &ras_ri, &ras_val);

    let ras_cfg = Config {
        method: Method::Fgmres { restart: 20 },
        preconditioner: Preconditioner::Ras(RasParams {
            subdomain_size: 64,
            overlap: 1,
            local_ilut: IlutParams {
                max_fill: 15,
                drop_tol: 1.0e-3,
                pivot_tol: 0.1,
                reorder_zero_diag: true,
                pivot_shift: 1.0e-12,
            },
        }),
        rel_tol: 1.0e-8,
        abs_tol: 1.0e-14,
        max_iterations: 1_000,
        equilibrate: true,
        num_threads: 4,
    };

    let mut xr1 = ras_b.clone();
    let st_r1 = Solver::solve_csc(ras_cfg, &ras_cp, &ras_ri, &ras_val, &mut xr1).unwrap();
    let mut xr2 = ras_b.clone();
    let st_r2 = Solver::solve_csc(ras_cfg, &ras_cp, &ras_ri, &ras_val, &mut xr2).unwrap();

    assert!(st_r1.converged);
    assert!(true_rel_residual_csc(&ras_cp, &ras_ri, &ras_val, &ras_b, &xr1) < 1.0e-8);
    assert!(rel_error(&xr1, &ras_x_true) < 1.0e-6);
    assert_eq!(st_r1.iterations, st_r2.iterations);
    assert_eq!(xr1, xr2, "4-thread RAS + FGMRES solve must be bitwise deterministic");

    // Verify invalid RAS config is rejected and single-thread/empty RAS work cleanly.
    let mut bad_ras = Solver::new(Config {
        preconditioner: Preconditioner::Ras(RasParams {
            subdomain_size: 0,
            ..RasParams::default()
        }),
        ..Config::auto_general()
    });
    assert!(matches!(bad_ras.setup_csc(&ras_cp, &ras_ri, &ras_val), Err(Error::InvalidConfig(_))));

    let mut xr_seq = ras_b.clone();
    let st_r_seq = Solver::solve_csc(ras_cfg.with_num_threads(1), &ras_cp, &ras_ri, &ras_val, &mut xr_seq).unwrap();
    assert!(st_r_seq.converged);
    assert!(true_rel_residual_csc(&ras_cp, &ras_ri, &ras_val, &ras_b, &xr_seq) < 1.0e-8);

    // 4. Directly test MC64-lite Pass 2 augmenting-path DFS (greedy trap requiring depth-3
    //    alternating path) plus hub-column filtering in RAS.
    //    Row 0: cols 0 (10.0), 1 (1.0); Row 1: cols 1 (10.0), 2 (1.0);
    //    Row 2: cols 2 (10.0), 3 (1.0); Row 3: col 0 (10.0).
    //    Pass 1 visits degree-1 row 3 -> matches col 0; then row 0 takes col 1, row 1 takes col 2,
    //    row 2 takes col 3. Make all rows degree 2 so Pass 1 greedily steals col 0, 1, 2 leaving
    //    row 3 needing a 3-hop augmenting path 3 -> 0 -> 1 -> 2 -> 3!
    let aug_csr =
        CsrMatrix::from_csr_view(CsrView::new(&[0, 2, 4, 6, 8], &[0, 1, 1, 2, 2, 3, 0, 1], &[10.0, 2.0, 10.0, 2.0, 10.0, 2.0, 1.0, 0.01]).unwrap());
    let perm = super::ordering::mc64_lite_row_perm(&aug_csr);
    let permuted = aug_csr.permute(&perm, &[0, 1, 2, 3]);
    let pdiag = permuted.extract_diagonal();
    assert!(
        pdiag.iter().all(|&d| d != 0.0),
        "MC64-lite Pass 2 augmenting-path DFS must produce a zero-free diagonal, got {pdiag:?}"
    );
}

fn complex_triplets_to_csc(n: usize, triplets: &BTreeMap<(usize, usize), Complex64>) -> (Vec<usize>, Vec<usize>, Vec<Complex64>) {
    let mut cols: Vec<Vec<(usize, Complex64)>> = vec![Vec::new(); n];
    for (&(r, c), &v) in triplets {
        if v.re != 0.0 || v.im != 0.0 {
            cols[c].push((r, v));
        }
    }
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(triplets.len());
    let mut values = Vec::with_capacity(triplets.len());
    col_ptr.push(0);
    for mut col in cols {
        col.sort_unstable_by_key(|&(r, _)| r);
        for (r, v) in col {
            row_idx.push(r);
            values.push(v);
        }
        col_ptr.push(row_idx.len());
    }
    (col_ptr, row_idx, values)
}

fn complex_rel_residual_csc(col_ptr: &[usize], row_idx: &[usize], values: &[Complex64], b: &[Complex64], x: &[Complex64]) -> f64 {
    let n = b.len();
    let mut ax = vec![Complex64::new(0.0, 0.0); n];
    for col in 0..n {
        let xj = x[col];
        for k in col_ptr[col]..col_ptr[col + 1] {
            ax[row_idx[k]] += values[k] * xj;
        }
    }
    let r_sq: f64 = b.iter().zip(ax.iter()).map(|(bi, axi)| (bi - axi).norm_sqr()).sum();
    let b_sq: f64 = b.iter().map(|bi| bi.norm_sqr()).sum();
    r_sq.sqrt() / b_sq.sqrt().max(1.0e-30)
}

#[test]
fn complex_interleaved_pure_imag_diag_and_hpd_amg() {
    // 1. General non-Hermitian complex system with purely imaginary diagonal (Re(a_ii) == 0, Im(a_ii) != 0).
    let nx = 10usize;
    let ny = 10usize;
    let n = nx * ny;
    let mut t_gen = BTreeMap::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let i = ix + iy * nx;
            t_gen.insert((i, i), Complex64::new(0.0, 4.5));
            if ix > 0 {
                t_gen.insert((i, i - 1), Complex64::new(-0.8, 0.4));
            }
            if ix + 1 < nx {
                t_gen.insert((i, i + 1), Complex64::new(-1.1, -0.2));
            }
            if iy > 0 {
                t_gen.insert((i, i - nx), Complex64::new(-0.7, -0.35));
            }
            if iy + 1 < ny {
                t_gen.insert((i, i + nx), Complex64::new(-0.9, 0.25));
            }
        }
    }
    let (g_cp, g_ri, g_val) = complex_triplets_to_csc(n, &t_gen);
    let x_true_g: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(((i as f64) * 0.23).sin(), ((i as f64) * 0.41).cos()))
        .collect();
    let mut b_g = vec![Complex64::new(0.0, 0.0); n];
    for col in 0..n {
        for k in g_cp[col]..g_cp[col + 1] {
            b_g[g_ri[k]] += g_val[k] * x_true_g[col];
        }
    }

    let mut sol_g = b_g.clone();
    let st_g = Solver::solve_complex_csc(Config::auto_general(), &g_cp, &g_ri, &g_val, &mut sol_g).unwrap();
    assert!(st_g.converged);
    let res_g = complex_rel_residual_csc(&g_cp, &g_ri, &g_val, &b_g, &sol_g);
    assert!(res_g < 1.0e-8, "pure-imag-diag complex residual={res_g:.3e}");
    let err_g = sol_g.iter().zip(x_true_g.iter()).map(|(a, b)| (a - b).norm_sqr()).sum::<f64>().sqrt()
        / x_true_g.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    assert!(err_g < 1.0e-6, "pure-imag-diag complex rel_err={err_g:.3e}");

    // 2. Complex Hermitian Positive Definite (A^H = A, z^H A z > 0) 16x16 2D Helmholtz/Poisson
    //    with genuinely nonzero imaginary off-diagonals solved via SA-AMG (Config::auto_spd()).
    let hx = 16usize;
    let hy = 16usize;
    let nh = hx * hy; // 256 complex DOFs -> 512 interleaved real DOFs (> coarse_size = 128)
    let mut t_hpd = BTreeMap::new();
    for iy in 0..hy {
        for ix in 0..hx {
            let i = ix + iy * hx;
            t_hpd.insert((i, i), Complex64::new(5.0, 0.0));
            if ix > 0 {
                t_hpd.insert((i, i - 1), Complex64::new(-1.0, 0.3));
            }
            if ix + 1 < hx {
                t_hpd.insert((i, i + 1), Complex64::new(-1.0, -0.3));
            }
            if iy > 0 {
                t_hpd.insert((i, i - hx), Complex64::new(-1.0, -0.25));
            }
            if iy + 1 < hy {
                t_hpd.insert((i, i + hx), Complex64::new(-1.0, 0.25));
            }
        }
    }
    let (h_cp, h_ri, h_val) = complex_triplets_to_csc(nh, &t_hpd);
    let x_true_h: Vec<Complex64> = (0..nh)
        .map(|i| Complex64::new(((i as f64) * 0.17).cos(), ((i as f64) * 0.31).sin()))
        .collect();
    let mut b_h = vec![Complex64::new(0.0, 0.0); nh];
    for col in 0..nh {
        for k in h_cp[col]..h_cp[col + 1] {
            b_h[h_ri[k]] += h_val[k] * x_true_h[col];
        }
    }

    let mut sol_h = b_h.clone();
    let st_h = Solver::solve_hermitian_pd_csc(Config::auto_spd(), &h_cp, &h_ri, &h_val, &mut sol_h).unwrap();
    assert!(st_h.converged);
    assert!(
        st_h.amg_levels >= 2,
        "expected SA-AMG hierarchy >= 2 levels on complex HPD, got {}",
        st_h.amg_levels
    );
    let res_h = complex_rel_residual_csc(&h_cp, &h_ri, &h_val, &b_h, &sol_h);
    assert!(res_h < 1.0e-8, "complex HPD residual={res_h:.3e}");
    let err_h = sol_h.iter().zip(x_true_h.iter()).map(|(a, b)| (a - b).norm_sqr()).sum::<f64>().sqrt()
        / x_true_h.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    assert!(err_h < 1.0e-7, "complex HPD rel_err={err_h:.3e}");

    // 3. Test reusable complex handle, warm start, and complex validation errors.
    let mut handle = Solver::new(Config::auto_spd());
    handle.setup_hermitian_csc(&h_cp, &h_ri, &h_val).unwrap();
    let mut x_reused = vec![Complex64::new(0.0, 0.0); nh];
    let st_reused = handle.solve_complex(&b_h, &mut x_reused).unwrap();
    assert!(st_reused.converged);
    assert_eq!(x_reused, sol_h);
    assert!(matches!(handle.solve_complex(&b_h[..4], &mut x_reused), Err(Error::BadShape(_))));
    assert!(matches!(
        handle.setup_complex_csc(&[0, 1], &[0], &[Complex64::new(f64::NAN, 0.0)]),
        Err(Error::NotFinite)
    ));
}

#[test]
fn multiscale_1e28_mixed_rhs_no_false_backward_convergence() {
    // Regression test for multi-scale StoppingContext:
    // Mix a 1e28 block (where x ~ 1e-28 and b ~ 1.0) with an O(1) tridiagonal block (where x ~ 1.0
    // and b ~ 1.0), so ||A||_inf * ||x||_2 ~ 1e28 while true row-wise || |A| |x| ||_2 ~ O(1).
    let n = 24usize;

    // 1. Solvable 1e28 + O(1) system: must converge all the way to true unscaled rel_residual < 1e-8
    //    (requires inner_tol tightening below 32 * eps * ||b_scaled||_2 AND refusing premature
    //    acceptance via global ||A||_inf * ||x||_2).
    let mut t_ok = BTreeMap::new();
    t_ok.insert((0, 0), 2.0e28);
    t_ok.insert((0, 1), -0.5e28);
    t_ok.insert((1, 0), -0.5e28);
    t_ok.insert((1, 1), 2.0e28);
    for i in 2..n {
        t_ok.insert((i, i), 4.0);
        if i > 2 {
            t_ok.insert((i, i - 1), -1.0);
        }
        if i + 1 < n {
            t_ok.insert((i, i + 1), -1.0);
        }
    }
    let (cp_ok, ri_ok, val_ok) = triplets_to_csc(n, &t_ok);
    let b_mix: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { -0.75 }).collect();

    for cfg in [Config::auto_general(), Config::auto_spd()] {
        let mut x = b_mix.clone();
        let st = Solver::solve_csc(cfg, &cp_ok, &ri_ok, &val_ok, &mut x).unwrap();
        assert!(st.converged);
        let tr = true_rel_residual_csc(&cp_ok, &ri_ok, &val_ok, &b_mix, &x);
        assert!(
            tr <= 1.0e-8,
            "solvable 1e28+O(1) system stopped early with true unscaled rel_res={tr:.3e} for {cfg:?}"
        );
    }

    // 2. Inconsistent 1e28 rank-1 block [[1e28, 1e28], [1e28, 1e28]] with b[0]=1, b[1]=-1 coupled
    //    with a solvable O(1) block on rows 2..n: minimum possible unscaled ||b - A x||_2 is >= sqrt(2).
    //    Even though ||r_scaled||_2 drops to ~1e-14 immediately as rows 2..n converge, no Krylov
    //    driver may falsely report convergence via ||A||_inf * ||x||_2 = 1e28.
    let mut t_bad = t_ok;
    t_bad.insert((0, 0), 1.0e28);
    t_bad.insert((0, 1), 1.0e28);
    t_bad.insert((1, 0), 1.0e28);
    t_bad.insert((1, 1), 1.0e28);
    let (cp_bad, ri_bad, val_bad) = triplets_to_csc(n, &t_bad);
    let mut b_bad = b_mix;
    b_bad[0] = 1.0;
    b_bad[1] = -1.0;

    for method in [Method::BiCgStab, Method::Gmres { restart: 8 }, Method::Fgmres { restart: 8 }] {
        let cfg_bad = Config {
            method,
            preconditioner: Preconditioner::Ilut(IlutParams::default()),
            rel_tol: 1.0e-8,
            abs_tol: 1.0e-14,
            max_iterations: 40,
            equilibrate: true,
            num_threads: 1,
        };
        let mut x_bad = b_bad.clone();
        let res = Solver::solve_csc(cfg_bad, &cp_bad, &ri_bad, &val_bad, &mut x_bad);
        assert!(
            matches!(res, Err(Error::NonConverged { .. } | Error::Breakdown { .. })),
            "inconsistent 1e28+O(1) system must not falsely converge for {method:?}, got {res:?}"
        );
    }
}

#[test]
fn extreme_1e305_and_1em305_scaling_with_explicit_zeros_stays_finite() {
    // CSR matrix containing explicit 0.0 entries alongside 1e-305 and 1e305 rows:
    // verifies clamped left-associated scaling `(val * dr) * dc` never triggers `0.0 * inf = NaN`
    // or underflows 1e305 entries to 0.0.
    let row_ptr = [0usize, 3, 6, 8, 10];
    let col_idx = [0usize, 1, 2, 0, 1, 3, 2, 3, 2, 3];
    let vals_tiny = [4.0e-305, -1.0e-305, 0.0, -1.0e-305, 4.0e-305, 0.0, 4.0, -1.0, -1.0, 4.0];
    let mut csr_ruiz = CsrMatrix::from_csr_view(CsrView::new(&row_ptr, &col_idx, &vals_tiny).unwrap());
    let (dr, dc) = csr_ruiz.equilibrate_ruiz(5);
    assert!(dr.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(dc.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(
        csr_ruiz.values.iter().all(|v| v.is_finite()),
        "Ruiz scaling produced non-finite entries: {:?}",
        csr_ruiz.values
    );

    let vals_huge = [4.0e305, -1.0e305, 0.0, -1.0e305, 4.0e305, 0.0, 4.0, -1.0, -1.0, 4.0];
    let mut csr_sym = CsrMatrix::from_csr_view(CsrView::new(&row_ptr, &col_idx, &vals_huge).unwrap());
    let ds = csr_sym.equilibrate_symmetric_block(2);
    assert!(ds.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(csr_sym.values.iter().all(|v| v.is_finite()));
    assert!(csr_sym.extract_diagonal().iter().all(|&d| d > 0.0));

    // Full end-to-end solve on a 1e-300 / 1e300 scaled CSR matrix with explicit zeros.
    let vals_solve = [4.0e-300, -1.0e-300, 0.0, -1.0e-300, 4.0e-300, 0.0, 4.0e200, -1.0e200, -1.0e200, 4.0e200];
    let mut rhs_and_sol = [3.0e-300, 3.0e-300, 3.0e200, 3.0e200];
    let st = Solver::solve_csr(Config::auto_general(), &row_ptr, &col_idx, &vals_solve, &mut rhs_and_sol).unwrap();
    assert!(st.converged);
    for (i, &xi) in rhs_and_sol.iter().enumerate() {
        assert!((xi - 1.0).abs() < 1.0e-7, "x[{i}] = {xi}, expected 1.0");
    }
}

#[test]
fn complex_hpd_real_interior_couplings_and_sliding_scalar_band_detection() {
    // 1. Scalar dense-band matrix of size n = 120 with even half-bandwidth w = 20 ([i-20 ..= i+20]):
    //    c / 2 maps rows 2k and 2k+1 to the same block interval, but detect_block_size() must
    //    recognize the +1 sliding scalar band shift and return 1.
    let n_band = 120usize;
    let w = 20usize;
    let mut band_t = BTreeMap::new();
    for i in 0..n_band {
        let j0 = i.saturating_sub(w);
        let j1 = (i + w).min(n_band - 1);
        for j in j0..=j1 {
            let v = if i == j { 50.0 } else { -1.0 };
            band_t.insert((i, j), v);
        }
    }
    let (b_cp, b_ri, b_val) = triplets_to_csc(n_band, &band_t);
    let band_csr = CsrMatrix::from_symmetric_csc_view(CscView::new(&b_cp, &b_ri, &b_val).unwrap());
    assert_eq!(
        band_csr.detect_block_size(),
        1,
        "scalar banded matrix [i-20..=i+20] must not falsely trigger block_size > 1"
    );

    // 2. Complex HPD 16x16 system where all interior off-diagonals are purely real (-1.0 + 0i),
    //    only the x=0/y=0 boundary couplings carry imaginary phase, CSC rows are deliberately
    //    unsorted, and diagonals carry 1e-17 i floating-point noise.
    let hx = 16usize;
    let hy = 16usize;
    let nh = hx * hy;
    let mut t_hpd = BTreeMap::new();
    for iy in 0..hy {
        for ix in 0..hx {
            let i = ix + iy * hx;
            t_hpd.insert((i, i), Complex64::new(4.5, 1.0e-17));
            if ix > 0 {
                let im = if ix == 1 { 0.25 } else { 0.0 };
                t_hpd.insert((i, i - 1), Complex64::new(-1.0, im));
            }
            if ix + 1 < hx {
                let im = if ix == 0 { -0.25 } else { 0.0 };
                t_hpd.insert((i, i + 1), Complex64::new(-1.0, im));
            }
            if iy > 0 {
                t_hpd.insert((i, i - hx), Complex64::new(-1.0, 0.0));
            }
            if iy + 1 < hy {
                t_hpd.insert((i, i + hx), Complex64::new(-1.0, 0.0));
            }
        }
    }
    let (h_cp, mut h_ri, mut h_val) = complex_triplets_to_csc(nh, &t_hpd);
    // Reverse row order inside each CSC column to exercise the unsorted branch of from_hermitian_csc.
    for col in 0..nh {
        let s = h_cp[col];
        let e = h_cp[col + 1];
        h_ri[s..e].reverse();
        h_val[s..e].reverse();
    }

    let h_csr = CsrMatrix::from_hermitian_csc(&h_cp, &h_ri, &h_val).unwrap();
    assert_eq!(
        h_csr.detect_block_size_with_min(2),
        2,
        "interleaved complex HPD with real interior off-diagonals must keep min_block_size = 2"
    );
    // Confirm strictly real symmetry of K despite 1e-17 i noise on diagonal entries.
    let h_t = h_csr.transpose();
    assert_eq!(h_csr.row_ptr, h_t.row_ptr);
    assert_eq!(h_csr.col_idx, h_t.col_idx);
    for (&a, &b) in h_csr.values.iter().zip(h_t.values.iter()) {
        assert!((a - b).abs() <= 1.0e-15);
    }

    let x_true: Vec<Complex64> = (0..nh)
        .map(|i| Complex64::new(((i as f64) * 0.21).cos(), ((i as f64) * 0.33).sin()))
        .collect();
    let mut b_h = vec![Complex64::new(0.0, 0.0); nh];
    for col in 0..nh {
        for k in h_cp[col]..h_cp[col + 1] {
            let r = h_ri[k];
            let mut z = h_val[k];
            if r == col {
                z.im = 0.0;
            }
            b_h[r] += z * x_true[col];
        }
    }
    let mut sol = b_h.clone();
    let st = Solver::solve_hermitian_pd_csc(Config::auto_spd(), &h_cp, &h_ri, &h_val, &mut sol).unwrap();
    assert!(st.converged);
    assert!(st.amg_levels >= 2);
    assert!(complex_rel_residual_csc(&h_cp, &h_ri, &h_val, &b_h, &sol) < 1.0e-8);
}

#[test]
fn minres_solves_symmetric_indefinite_core() {
    // 2x2 symmetric indefinite zero-diagonal system: A = [[0, 1], [1, 0]].
    let mut t = BTreeMap::new();
    t.insert((0usize, 1usize), 1.0);
    t.insert((1usize, 0usize), 1.0);
    let (cp, ri, val) = triplets_to_csc(2, &t);
    let b = [3.0, 5.0];
    let x_true = [5.0, 3.0];

    let mut solver = Solver::new(Config::minres());
    assert_eq!(solver.config().method, Method::Minres);
    assert_eq!(solver.config().preconditioner, Preconditioner::Identity);
    assert_eq!(solver.config().rel_tol, 1.0e-10);
    assert_eq!(solver.config().abs_tol, 1.0e-14);
    assert_eq!(solver.config().max_iterations, 0);
    assert!(!solver.config().equilibrate);
    assert_eq!(solver.config().num_threads, 0);
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![0.0; 2];
    let st = solver.solve(&b, &mut x).unwrap();
    assert!(st.converged);
    assert!(st.iterations <= 2);
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-10);
    assert!(rel_error(&x, &x_true) <= 1.0e-10);

    // SPD 2D Poisson with the three allowed SPD preconditioners.
    let (cp, ri, val) = build_poisson_2d(8, 8, 1.0, 1.0);
    let (x_true, b) = manufactured_rhs_csc(&cp, &ri, &val);
    for precond in [Preconditioner::Identity, Preconditioner::Jacobi, Preconditioner::Ssor { omega: 1.2 }] {
        let cfg = Config {
            preconditioner: precond,
            ..Config::minres()
        };
        let mut solver = Solver::new(cfg);
        solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
        let mut x = vec![0.0; b.len()];
        let st = solver.solve(&b, &mut x).unwrap_or_else(|e| panic!("{precond:?}: {e}"));
        assert!(st.converged);
        assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-8, "{precond:?}");
        assert!(rel_error(&x, &x_true) < 1.0e-6, "{precond:?}");
    }

    // Symmetric indefinite with positive diagonal: Jacobi and SSOR are SPD.
    let mut t = BTreeMap::new();
    t.insert((0usize, 0usize), 2.0);
    t.insert((0usize, 1usize), 3.0);
    t.insert((1usize, 0usize), 3.0);
    t.insert((1usize, 1usize), 2.0);
    let (cp, ri, val) = triplets_to_csc(2, &t);
    let x_true = [1.0, -2.0];
    let b = [-4.0, -1.0];
    for precond in [Preconditioner::Jacobi, Preconditioner::Ssor { omega: 1.1 }] {
        let cfg = Config {
            preconditioner: precond,
            ..Config::minres()
        };
        let mut solver = Solver::new(cfg);
        solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
        let mut x = vec![0.0; 2];
        let st = solver.solve(&b, &mut x).unwrap();
        assert!(st.converged);
        assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-10);
        assert!(rel_error(&x, &x_true) <= 1.0e-10);
    }

    // Zero-diagonal KKT saddle point with Identity.
    let (cp, ri, val) = build_kkt_saddle_point(3, 3, false);
    let (x_true, b) = manufactured_rhs_csc(&cp, &ri, &val);
    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![0.0; b.len()];
    let st = solver.solve(&b, &mut x).unwrap();
    assert!(st.converged);
    assert!(st.iterations <= 2 * b.len());
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-8);
    assert!(rel_error(&x, &x_true) < 1.0e-6);
}

#[test]
fn minres_warm_start_reuse_and_equilibration() {
    let mut t = BTreeMap::new();
    t.insert((0usize, 1usize), 1.0);
    t.insert((1usize, 0usize), 1.0);
    let (cp, ri, val) = triplets_to_csc(2, &t);
    let b = [3.0, 5.0];
    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();

    // Exact warm start exits with zero iterations.
    let mut x = vec![5.0, 3.0];
    let st = solver.solve_warm(&b, &mut x).unwrap();
    assert!(st.converged);
    assert_eq!(st.iterations, 0);
    assert!(st.rel_residual <= 1.0e-15);

    // Reuse the same solver for a second right-hand side and in-place solve.
    let b2 = [-2.0, 7.0];
    let mut x2 = vec![0.0; 2];
    let st2 = solver.solve(&b2, &mut x2).unwrap();
    assert!(st2.converged);
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b2, &x2) <= 1.0e-10);
    let mut in_place = b2.to_vec();
    let st3 = solver.solve_in_place(&mut in_place).unwrap();
    assert!(st3.converged);
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b2, &in_place) <= 1.0e-10);

    // Symmetric diagonal equilibration rescues strongly scaled indefinite data.
    let mut t = BTreeMap::new();
    t.insert((0usize, 1usize), 1.0e8);
    t.insert((1usize, 0usize), 1.0e8);
    let (cp, ri, val) = triplets_to_csc(2, &t);
    let b = [1.0e8, 2.0e8];
    let mut solver = Solver::new(Config::minres().with_equilibration(true));
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![0.0; 2];
    let st = solver.solve(&b, &mut x).unwrap();
    assert!(st.converged);
    assert!(st.iterations <= 3);
    assert!((x[0] - 2.0).abs() < 1.0e-12 && (x[1] - 1.0).abs() < 1.0e-12);
    let true_res = true_rel_residual_csc(&cp, &ri, &val, &b, &x);
    assert!(true_res <= 1.0e-10);
    assert!((st.rel_residual - true_res).abs() <= 1.0e-10);
}

#[test]
fn minres_hermitian_indefinite_and_error_paths() {
    // 2x2 Hermitian indefinite zero-diagonal system.
    let mut t = BTreeMap::new();
    t.insert((0usize, 1usize), Complex64::new(1.0, 1.0));
    t.insert((1usize, 0usize), Complex64::new(1.0, -1.0));
    let (cp, ri, val) = complex_triplets_to_csc(2, &t);
    let x_true = [Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)];
    let b = [Complex64::new(4.0, 2.0), Complex64::new(3.0, 1.0)];
    let mut solver = Solver::new(Config::minres());
    solver.setup_hermitian_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![Complex64::new(0.0, 0.0); 2];
    let st = solver.solve_complex(&b, &mut x).unwrap();
    assert!(st.converged);
    assert!(complex_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-10);
    for i in 0..2 {
        assert!((x[i] - x_true[i]).norm() <= 1.0e-10);
    }

    // Disallowed preconditioners are rejected structurally.
    let (cp, ri, val) = build_poisson_2d(4, 4, 1.0, 1.0);
    for precond in [
        Preconditioner::BlockJacobi { block_size: 1 },
        Preconditioner::BlockJacobi { block_size: 2 },
        Preconditioner::Ilu0,
        Preconditioner::Ilut(IlutParams::default()),
        Preconditioner::Amg(AmgParams::default()),
        Preconditioner::Ras(RasParams::default()),
        Preconditioner::AutoSpd,
        Preconditioner::AutoGeneral,
    ] {
        let cfg = Config {
            method: Method::Minres,
            preconditioner: precond,
            ..Config::default()
        };
        let mut solver = Solver::new(cfg);
        assert!(matches!(solver.setup_symmetric_csc(&cp, &ri, &val), Err(Error::InvalidConfig(_))));
    }

    // General-matrix setup entries are rejected for MINRES.
    let mut solver = Solver::new(Config::minres());
    assert!(matches!(solver.setup_csc(&cp, &ri, &val), Err(Error::InvalidConfig(_))));
    let mut solver = Solver::new(Config::minres());
    assert!(matches!(solver.setup_csr(&cp, &ri, &val), Err(Error::InvalidConfig(_))));

    // Jacobi/SSOR require a strictly positive diagonal for MINRES.
    let mut t = BTreeMap::new();
    t.insert((0usize, 0usize), -1.0);
    t.insert((0usize, 1usize), 0.2);
    t.insert((1usize, 0usize), 0.2);
    t.insert((1usize, 1usize), 2.0);
    let (cp_neg, ri_neg, val_neg) = triplets_to_csc(2, &t);
    let mut t = BTreeMap::new();
    t.insert((0usize, 1usize), 1.0);
    t.insert((1usize, 0usize), 1.0);
    let (cp_zero, ri_zero, val_zero) = triplets_to_csc(2, &t);
    for precond in [Preconditioner::Jacobi, Preconditioner::Ssor { omega: 1.0 }] {
        let mut solver = Solver::new(Config {
            preconditioner: precond,
            ..Config::minres()
        });
        assert!(matches!(
            solver.setup_symmetric_csc(&cp_neg, &ri_neg, &val_neg),
            Err(Error::InvalidConfig(_))
        ));
        let mut solver = Solver::new(Config {
            preconditioner: precond,
            ..Config::minres()
        });
        assert!(matches!(
            solver.setup_symmetric_csc(&cp_zero, &ri_zero, &val_zero),
            Err(Error::InvalidConfig(_))
        ));
    }

    // Non-convergence reports NonConverged with the iteration count.
    let (cp, ri, val) = build_poisson_2d(8, 8, 1.0, 1.0);
    let (_, b) = manufactured_rhs_csc(&cp, &ri, &val);
    let mut solver = Solver::new(Config::minres().with_max_iterations(1).with_rel_tol(1.0e-12).with_abs_tol(0.0));
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![0.0; b.len()];
    assert!(matches!(solver.solve(&b, &mut x), Err(Error::NonConverged { iterations: 1, .. })));

    // Invariant subspace without meeting the target reports Breakdown.
    let t = BTreeMap::new();
    let (cp, ri, val) = triplets_to_csc(2, &t);
    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![0.0; 2];
    assert!(matches!(
        solver.solve(&[1.0, 2.0], &mut x),
        Err(Error::Breakdown { method: "MINRES", .. })
    ));
}

#[test]
fn minres_periodic_verification_inconsistent_breakdown_and_empty_systems() {
    // Larger SPD Poisson with Identity requires more than one check interval (32 iterations).
    let (cp, ri, val) = build_poisson_2d(16, 16, 1.0, 1.0);
    let (x_true, b) = manufactured_rhs_csc(&cp, &ri, &val);
    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![0.0; b.len()];
    let st = solver.solve(&b, &mut x).unwrap();
    assert!(st.converged);
    assert!(st.iterations > 32);
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-8);
    assert!(rel_error(&x, &x_true) < 1.0e-5);

    // Symmetric singular consistent/inconsistent system: invariant subspace before target.
    let mut t = BTreeMap::new();
    t.insert((0usize, 0usize), 1.0);
    let (cp_sing, ri_sing, val_sing) = triplets_to_csc(2, &t);
    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp_sing, &ri_sing, &val_sing).unwrap();
    let mut x = vec![0.0; 2];
    assert!(matches!(
        solver.solve(&[1.0, 1.0], &mut x),
        Err(Error::Breakdown { method: "MINRES", .. })
    ));

    // Empty 0x0 matrix and zero right-hand side paths.
    let mut empty = Solver::new(Config::minres());
    empty.setup_symmetric_csc(&[0], &[], &[]).unwrap();
    let st = empty.solve_in_place(&mut []).unwrap();
    assert_eq!(st.iterations, 0);
    assert!(st.converged);

    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp_sing, &ri_sing, &val_sing).unwrap();
    let mut x = vec![7.0; 2];
    let st = solver.solve(&[0.0, 0.0], &mut x).unwrap();
    assert_eq!(st.iterations, 0);
    assert_eq!(st.rel_residual, 0.0);
    assert!(x.iter().all(|&v| v == 0.0));
}

#[test]
fn minres_candidate_check_failure_roundoff_and_breakdown_guards() {
    // Preconditioner-scale mismatch: the M^{-1}-norm recurrence reaches the candidate threshold
    // before the true Euclidean residual does, then the solver continues and converges.
    let mut t = BTreeMap::new();
    t.insert((0usize, 0usize), 1.0e8);
    t.insert((0usize, 1usize), 1.0e-8);
    t.insert((1usize, 0usize), 1.0e-8);
    t.insert((1usize, 1usize), 1.0);
    let (cp, ri, val) = triplets_to_csc(2, &t);
    let mut solver = Solver::new(Config {
        preconditioner: Preconditioner::Jacobi,
        ..Config::minres()
    });
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let b = [0.0, 1.0];
    let mut x = vec![0.0; 2];
    let st = solver.solve(&b, &mut x).unwrap();
    assert!(st.converged);
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-12);
    assert!((x[1] - 1.0).abs() <= 1.0e-10);

    // Unreachable target below machine precision: accept the physical roundoff floor.
    let (cp, ri, val) = build_poisson_2d(8, 8, 1.0, 1.0);
    let (_, b) = manufactured_rhs_csc(&cp, &ri, &val);
    let mut solver = Solver::new(Config::minres().with_rel_tol(1.0e-19).with_abs_tol(0.0));
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![0.0; b.len()];
    let st = solver.solve(&b, &mut x).unwrap();
    assert!(st.converged);
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-12);

    // Non-finite initial preconditioned inner product (overflowing dot product).
    let mut t = BTreeMap::new();
    t.insert((0usize, 0usize), 1.0);
    t.insert((1usize, 1usize), 1.0);
    let (cp_id, ri_id, val_id) = triplets_to_csc(2, &t);
    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp_id, &ri_id, &val_id).unwrap();
    let mut x = vec![0.0; 2];
    assert!(matches!(
        solver.solve(&[1.0e308, 1.0e308], &mut x),
        Err(Error::Breakdown {
            method: "MINRES",
            iteration: 0
        })
    ));

    // Non-finite Lanczos scalar alpha (overflowing Rayleigh quotient).
    let mut t = BTreeMap::new();
    t.insert((0usize, 0usize), 1.0e308);
    t.insert((0usize, 1usize), 1.0e308);
    t.insert((1usize, 0usize), 1.0e308);
    t.insert((1usize, 1usize), 1.0e308);
    let (cp_huge, ri_huge, val_huge) = triplets_to_csc(2, &t);
    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp_huge, &ri_huge, &val_huge).unwrap();
    let mut x = vec![0.0; 2];
    assert!(matches!(
        solver.solve(&[1.0, 1.0], &mut x),
        Err(Error::Breakdown { method: "MINRES", .. })
    ));

    // Non-finite next Lanczos beta (overflowing residual dot product).
    let mut t = BTreeMap::new();
    t.insert((0usize, 0usize), 1.0e308);
    t.insert((1usize, 1usize), 1.0e300);
    let (cp_big, ri_big, val_big) = triplets_to_csc(2, &t);
    let mut solver = Solver::new(Config::minres());
    solver.setup_symmetric_csc(&cp_big, &ri_big, &val_big).unwrap();
    let mut x = vec![0.0; 2];
    assert!(matches!(
        solver.solve(&[1.0, 1.0], &mut x),
        Err(Error::Breakdown { method: "MINRES", .. })
    ));
}

#[test]
fn minres_reports_convergence_when_final_iteration_meets_tolerance() {
    // 3x3 SPD matrix with highly scaled diagonal and Jacobi preconditioner.
    let a = [
        95395.44224619161,
        -68.48585030867612,
        -1838.1421639656096,
        -68.48585030867612,
        4.676247272137369,
        -134.63395622292083,
        -1838.1421639656094,
        -134.63395622292083,
        312128.31362256734,
    ];
    let mut t = BTreeMap::new();
    for i in 0..3 {
        for j in 0..3 {
            t.insert((i, j), a[i * 3 + j]);
        }
    }
    let (cp, ri, val) = triplets_to_csc(3, &t);
    let b = [-0.04944189824163914, -0.0008661225438117981, -0.8304063049145043];
    let mut solver = Solver::new(Config {
        preconditioner: Preconditioner::Jacobi,
        rel_tol: 1.0e-2,
        abs_tol: 0.0,
        max_iterations: 2,
        ..Config::minres()
    });
    solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
    let mut x = vec![0.0; 3];
    let st = solver.solve(&b, &mut x).unwrap();
    assert!(st.converged);
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x) <= 1.0e-2);
}

#[test]
fn minres_parallel_kernels_match_single_thread_and_stay_deterministic() {
    // Two distinct eigenvalues make MINRES converge in two iterations while the vector
    // length exceeds the parallel threshold for normalization/direction/residual kernels.
    let n = 70_000;
    let mut cp = Vec::with_capacity(n + 1);
    let mut ri = Vec::with_capacity(n);
    let mut val = Vec::with_capacity(n);
    cp.push(0);
    for i in 0..n {
        ri.push(i);
        val.push(if i % 2 == 0 { 1.0 } else { 2.0 });
        cp.push(i + 1);
    }
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() + 0.5).collect();
    let expected: Vec<f64> = (0..n).map(|i| b[i] / if i % 2 == 0 { 1.0 } else { 2.0 }).collect();

    let solve = |threads: usize| {
        let mut solver = Solver::new(Config::minres().with_num_threads(threads));
        solver.setup_symmetric_csc(&cp, &ri, &val).unwrap();
        let mut x = vec![0.0; n];
        let st = solver.solve(&b, &mut x).unwrap();
        (st.iterations, x)
    };
    let (it1, x1) = solve(1);
    let (it2, x2) = solve(2);
    assert!(it1 <= 3);
    assert_eq!(it1, it2);
    assert!(rel_error(&x1, &x2) <= 1.0e-12);
    assert!(rel_error(&x1, &expected) < 1.0e-10);
    assert!(true_rel_residual_csc(&cp, &ri, &val, &b, &x1) <= 1.0e-10);
}
