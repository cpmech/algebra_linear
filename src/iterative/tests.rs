//! Unit tests for `algebra_linear::iterative`.

use std::collections::BTreeMap;

use super::error::Error;
use super::krylov::Method;
use super::matrix::{CscView, CsrMatrix, CsrView, norm2, spmm_csr};
use super::precond_amg::{AmgParams, AmgSmoother};
use super::precond_ilu::IlutParams;
use super::solver::{Config, Preconditioner, Solver};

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
    ];

    let methods = [Method::Pcg, Method::BiCgStab, Method::Gmres { restart: 40 }];

    for method in methods {
        for precond in preconds {
            // PCG requires a symmetric preconditioner (ILU(0) and ILUT are unsymmetric).
            if method == Method::Pcg && matches!(precond, Preconditioner::Ilu0 | Preconditioner::Ilut(_)) {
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

    // Zero RHS and already-converged initial guess across PCG, BiCGSTAB, and GMRES.
    for method in [Method::Pcg, Method::BiCgStab, Method::Gmres { restart: 10 }] {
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

    // 3. dot_par and axpy_par on length >= MIN_PAR_VEC (70_000).
    let vn = 70_000;
    let vx: Vec<f64> = (0..vn).map(|i| ((i as f64) * 0.013).sin()).collect();
    let vy0: Vec<f64> = (0..vn).map(|i| ((i as f64) * 0.029).cos()).collect();
    let d_seq = dot(&vx, &vy0);
    let d_par = dot_par(&vx, &vy0, 4);
    assert!((d_seq - d_par).abs() <= 1.0e-11 * d_seq.abs().max(1.0));
    let mut vy_seq = vy0.clone();
    let mut vy_par = vy0;
    axpy(1.75, &vx, &mut vy_seq);
    axpy_par(1.75, &vx, &mut vy_par, 4);
    assert_eq!(vy_seq, vy_par);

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
