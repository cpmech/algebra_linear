//! Deterministic head-to-head benchmark harness: `sparse::iterative` vs. `sparse::faer`.
//!
//! Covers Suites B1–B6:
//! - B1: 2D scalar elliptic / Laplacian (`N = 250 .. 80,000`)
//! - B2: 3D vector elasticity (`Hex8` / `Hex20`, `E = 10, nu = 0.4`, `N = 1,500 .. 350,000`)
//! - B3: 3D stiffness smoothing with sliding-plane projections (`N = 3,000 .. 80,000`)
//! - B4: Symmetric indefinite saddle-point / KKT (`[K B^T; B 0]`, `N = 500 .. 10,000`)
//! - B5: Hard ill-conditioned (1e4:1 anisotropy, 100:1 stretched elasticity, Pe=50 convection-diffusion)
//! - B6: Multi-RHS reuse (1 setup + 10 RHS solves, cold and warm start)
//!
//! Run in release mode:
//! `cargo run --release --example bench_sparse_vs_faer`
//! Or run one case directly (used internally for 120 s timeout enforcement):
//! `cargo run --release --example bench_sparse_vs_faer -- --single <case_id> <solver_name>`

use std::collections::BTreeMap;
use std::env;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use algebra_linear::blas::dnrm2;
use algebra_linear::sparse::faer::{LuMethod, SparseLu};
use algebra_linear::sparse::iterative::{AmgParams, CscView, IlutParams, IterativeConfig, IterativeSolver, Method, Preconditioner};

const TIMEOUT_SECS: u64 = 120;
const REL_TOL: f64 = 1.0e-10;

struct CscMatrix {
    n: usize,
    symmetric: bool,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CscMatrix {
    fn nnz(&self) -> usize {
        self.values.len()
    }

    fn spmv(&self, x: &[f64]) -> Vec<f64> {
        let view = CscView::new(&self.col_ptr, &self.row_idx, &self.values).unwrap();
        let mut y = vec![0.0; self.n];
        view.spmv(x, &mut y);
        y
    }

    fn true_rel_residual(&self, b: &[f64], x: &[f64]) -> f64 {
        let ax = self.spmv(x);
        let r: Vec<f64> = b.iter().zip(ax.iter()).map(|(bi, axi)| bi - axi).collect();
        dnrm2(&r) / dnrm2(b).max(1.0e-30)
    }
}

fn rel_error(x: &[f64], x_true: &[f64]) -> f64 {
    let diff: Vec<f64> = x.iter().zip(x_true.iter()).map(|(a, b)| a - b).collect();
    dnrm2(&diff) / dnrm2(x_true).max(1.0e-30)
}

fn manufactured_x(n: usize, shift: f64) -> Vec<f64> {
    (0..n)
        .map(|i| ((i as f64) * 0.37 + shift).sin() + 0.5 * ((i as f64) * 0.13 - shift).cos())
        .collect()
}

fn triplets_to_csc(n: usize, symmetric: bool, triplets: &BTreeMap<(usize, usize), f64>) -> CscMatrix {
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
    CscMatrix {
        n,
        symmetric,
        col_ptr,
        row_idx,
        values,
    }
}

/// Fast CSC builder directly from per-column `(row, val)` vectors (avoids BTreeMap overhead on large 3D meshes).
fn fast_cols_to_csc(n: usize, symmetric: bool, mut cols: Vec<Vec<(usize, f64)>>) -> CscMatrix {
    let total_est: usize = cols.iter().map(Vec::len).sum();
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(total_est);
    let mut values = Vec::with_capacity(total_est);
    col_ptr.push(0);

    for col in &mut cols {
        col.sort_unstable_by_key(|&(r, _)| r);
        let mut k = 0;
        while k < col.len() {
            let r = col[k].0;
            let mut sum = col[k].1;
            k += 1;
            while k < col.len() && col[k].0 == r {
                sum += col[k].1;
                k += 1;
            }
            if sum != 0.0 {
                row_idx.push(r);
                values.push(sum);
            }
        }
        col_ptr.push(row_idx.len());
    }
    CscMatrix {
        n,
        symmetric,
        col_ptr,
        row_idx,
        values,
    }
}

/// B1: 2D 5-point elliptic Laplacian on `nx x ny` grid.
fn build_b1_poisson_2d(nx: usize, ny: usize) -> CscMatrix {
    let n = nx * ny;
    let mut cols: Vec<Vec<(usize, f64)>> = (0..n).map(|_| Vec::with_capacity(5)).collect();
    for iy in 0..ny {
        for ix in 0..nx {
            let i = ix + iy * nx;
            cols[i].push((i, 4.0));
            if ix > 0 {
                cols[i].push((i - 1, -1.0));
            }
            if ix + 1 < nx {
                cols[i].push((i + 1, -1.0));
            }
            if iy > 0 {
                cols[i].push((i - nx, -1.0));
            }
            if iy + 1 < ny {
                cols[i].push((i + nx, -1.0));
            }
        }
    }
    fast_cols_to_csc(n, true, cols)
}

/// B2 (Hex20) & B5b (stretched Hex8): 3D linear elasticity (`E = 10, nu = 0.4`, clamped `x = 0`).
fn build_elasticity_3d_hex8(nx: usize, ny: usize, nz: usize, lx: f64, ly: f64, lz: f64, young: f64, nu: f64) -> CscMatrix {
    let lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = young / (2.0 * (1.0 + nu));
    let npx = nx + 1;
    let npy = ny + 1;
    let npz = nz + 1;

    let mut node_to_free = vec![None; npx * npy * npz];
    let mut free_count = 0usize;
    for iz in 0..npz {
        for iy in 0..npy {
            for ix in 0..npx {
                if ix > 0 {
                    node_to_free[ix + npx * (iy + npy * iz)] = Some(free_count);
                    free_count += 1;
                }
            }
        }
    }
    let n_dofs = 3 * free_count;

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
    let hx = lx / (nx as f64);
    let hy = ly / (ny as f64);
    let hz = lz / (nz as f64);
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
                    grads[a] = [
                        0.125 * s0 * (1.0 + s1 * eta) * (1.0 + s2 * zeta) * (2.0 / hx),
                        0.125 * (1.0 + s0 * xi) * s1 * (1.0 + s2 * zeta) * (2.0 / hy),
                        0.125 * (1.0 + s0 * xi) * (1.0 + s1 * eta) * s2 * (2.0 / hz),
                    ];
                }
                for a in 0..8 {
                    let ga = grads[a];
                    for b in 0..8 {
                        let gb = grads[b];
                        let dot_ab = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
                        for i in 0..3 {
                            for j in 0..3 {
                                let diag = if i == j { mu * dot_ab } else { 0.0 };
                                ke[(3 * a + i) * 24 + (3 * b + j)] += det_j * (lam * ga[i] * gb[j] + mu * ga[j] * gb[i] + diag);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut cols: Vec<Vec<(usize, f64)>> = (0..n_dofs).map(|_| Vec::with_capacity(81)).collect();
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
                                    cols[3 * fb + j].push((3 * fa + i, v));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    fast_cols_to_csc(n_dofs, true, cols)
}

/// B2 (Hex20): 20-node serendipity quadratic hexahedral 3D elasticity (`E = 10, nu = 0.4`, clamped `x = 0`).
fn build_elasticity_3d_hex20(nx: usize, ny: usize, nz: usize, young: f64, nu: f64) -> CscMatrix {
    let lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = young / (2.0 * (1.0 + nu));

    // Nodes on the doubled grid `(2*nx+1) x (2*ny+1) x (2*nz+1)`:
    // valid Hex20 nodes have at most one odd coordinate.
    let gx = 2 * nx + 1;
    let gy = 2 * ny + 1;
    let gz = 2 * nz + 1;
    let g_idx = |ix: usize, iy: usize, iz: usize| ix + gx * (iy + gy * iz);

    let mut grid_to_free: Vec<Option<usize>> = vec![None; gx * gy * gz];
    let mut free_count = 0usize;
    for iz in 0..gz {
        for iy in 0..gy {
            for ix in 0..gx {
                let odd = (ix & 1) + (iy & 1) + (iz & 1);
                if odd <= 1 && ix > 0 {
                    grid_to_free[g_idx(ix, iy, iz)] = Some(free_count);
                    free_count += 1;
                }
            }
        }
    }
    let n_dofs = 3 * free_count;

    // Local coordinates of the 20 Hex20 nodes on [-1, 1]^3 (8 corners + 12 edge midsides).
    let local_offsets: [(usize, usize, usize); 20] = [
        (0, 0, 0),
        (2, 0, 0),
        (2, 2, 0),
        (0, 2, 0),
        (0, 0, 2),
        (2, 0, 2),
        (2, 2, 2),
        (0, 2, 2),
        (1, 0, 0),
        (2, 1, 0),
        (1, 2, 0),
        (0, 1, 0),
        (1, 0, 2),
        (2, 1, 2),
        (1, 2, 2),
        (0, 1, 2),
        (0, 0, 1),
        (2, 0, 1),
        (2, 2, 1),
        (0, 2, 1),
    ];

    // 3x3x3 Gauss quadrature for Hex20 stiffness.
    let g3 = [-(3.0_f64 / 5.0).sqrt(), 0.0, (3.0_f64 / 5.0).sqrt()];
    let w3 = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
    let hx = 1.0 / (nx as f64);
    let hy = 1.0 / (ny as f64);
    let hz = 1.0 / (nz as f64);
    let det_j = 0.125 * hx * hy * hz;

    let mut ke = vec![0.0f64; 60 * 60];
    for (&xi, &wx) in g3.iter().zip(w3.iter()) {
        for (&eta, &wy) in g3.iter().zip(w3.iter()) {
            for (&zeta, &wz) in g3.iter().zip(w3.iter()) {
                let wdet = wx * wy * wz * det_j;
                let mut grads = [[0.0f64; 3]; 20];
                for a in 0..8 {
                    let s0 = (local_offsets[a].0 as f64) - 1.0;
                    let s1 = (local_offsets[a].1 as f64) - 1.0;
                    let s2 = (local_offsets[a].2 as f64) - 1.0;
                    let f0 = 1.0 + s0 * xi;
                    let f1 = 1.0 + s1 * eta;
                    let f2 = 1.0 + s2 * zeta;
                    let t = s0 * xi + s1 * eta + s2 * zeta - 2.0;
                    let dn_dxi = 0.125 * s0 * f1 * f2 * (t + f0);
                    let dn_deta = 0.125 * s1 * f0 * f2 * (t + f1);
                    let dn_dzeta = 0.125 * s2 * f0 * f1 * (t + f2);
                    grads[a] = [dn_dxi * (2.0 / hx), dn_deta * (2.0 / hy), dn_dzeta * (2.0 / hz)];
                }
                for a in 8..20 {
                    let o = local_offsets[a];
                    let (dn_dxi, dn_deta, dn_dzeta) = if o.0 == 1 {
                        let s1 = (o.1 as f64) - 1.0;
                        let s2 = (o.2 as f64) - 1.0;
                        let f1 = 1.0 + s1 * eta;
                        let f2 = 1.0 + s2 * zeta;
                        (
                            0.25 * (-2.0 * xi) * f1 * f2,
                            0.25 * (1.0 - xi * xi) * s1 * f2,
                            0.25 * (1.0 - xi * xi) * f1 * s2,
                        )
                    } else if o.1 == 1 {
                        let s0 = (o.0 as f64) - 1.0;
                        let s2 = (o.2 as f64) - 1.0;
                        let f0 = 1.0 + s0 * xi;
                        let f2 = 1.0 + s2 * zeta;
                        (
                            0.25 * s0 * (1.0 - eta * eta) * f2,
                            0.25 * f0 * (-2.0 * eta) * f2,
                            0.25 * f0 * (1.0 - eta * eta) * s2,
                        )
                    } else {
                        let s0 = (o.0 as f64) - 1.0;
                        let s1 = (o.1 as f64) - 1.0;
                        let f0 = 1.0 + s0 * xi;
                        let f1 = 1.0 + s1 * eta;
                        (
                            0.25 * s0 * f1 * (1.0 - zeta * zeta),
                            0.25 * f0 * s1 * (1.0 - zeta * zeta),
                            0.25 * f0 * f1 * (-2.0 * zeta),
                        )
                    };
                    grads[a] = [dn_dxi * (2.0 / hx), dn_deta * (2.0 / hy), dn_dzeta * (2.0 / hz)];
                }

                for a in 0..20 {
                    let ga = grads[a];
                    for b in 0..20 {
                        let gb = grads[b];
                        let dot_ab = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2];
                        for i in 0..3 {
                            for j in 0..3 {
                                let diag = if i == j { mu * dot_ab } else { 0.0 };
                                ke[(3 * a + i) * 60 + (3 * b + j)] += wdet * (lam * ga[i] * gb[j] + mu * ga[j] * gb[i] + diag);
                            }
                        }
                    }
                }
            }
        }
    }

    // Build CSC using per-column unsorted buckets (fast even at 350k DOFs).
    let mut cols: Vec<Vec<(usize, f64)>> = (0..n_dofs).map(|_| Vec::with_capacity(96)).collect();
    for ez in 0..nz {
        for ey in 0..ny {
            for ex in 0..nx {
                let mut elem_free = [None; 20];
                for a in 0..20 {
                    let o = local_offsets[a];
                    elem_free[a] = grid_to_free[g_idx(2 * ex + o.0, 2 * ey + o.1, 2 * ez + o.2)];
                }
                for a in 0..20 {
                    let Some(fa) = elem_free[a] else { continue };
                    for b in 0..20 {
                        let Some(fb) = elem_free[b] else { continue };
                        for i in 0..3 {
                            for j in 0..3 {
                                let v = ke[(3 * a + i) * 60 + (3 * b + j)];
                                if v != 0.0 {
                                    cols[3 * fb + j].push((3 * fa + i, v));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    fast_cols_to_csc(n_dofs, true, cols)
}

/// B3: 3D stiffness smoothing (`menendez_diaz_2005`) with sliding boundary projections
/// (interior nodes have 3 DOFs, sliding boundary faces have 2 DOFs, fixed corners eliminated).
fn build_b3_smoothing_3d(nx: usize, ny: usize, nz: usize) -> CscMatrix {
    let npx = nx + 1;
    let npy = ny + 1;
    let npz = nz + 1;
    let nid = |ix: usize, iy: usize, iz: usize| ix + npx * (iy + npy * iz);

    // Assign DOF offset and count per node (fixed x=0, sliding y=0/y=ny/z=0/z=nz, interior=3 DOFs).
    let mut dof_offset = vec![0usize; npx * npy * npz];
    let mut dof_count = vec![0usize; npx * npy * npz];
    let mut total_dofs = 0usize;
    for iz in 0..npz {
        for iy in 0..npy {
            for ix in 0..npx {
                let id = nid(ix, iy, iz);
                let cnt = if ix == 0 {
                    0
                } else if iy == 0 || iy == ny || iz == 0 || iz == nz {
                    2
                } else {
                    3
                };
                dof_offset[id] = total_dofs;
                dof_count[id] = cnt;
                total_dofs += cnt;
            }
        }
    }

    let mut cols: Vec<Vec<(usize, f64)>> = (0..total_dofs).map(|_| Vec::with_capacity(27)).collect();
    let dirs: [(isize, isize, isize); 6] = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)];
    for iz in 0..npz {
        for iy in 0..npy {
            for ix in 0..npx {
                let u = nid(ix, iy, iz);
                let cu = dof_count[u];
                if cu == 0 {
                    continue;
                }
                let ou = dof_offset[u];
                // Diagonal geometric stiffness + cross-component coupling (strictly SPD).
                for d in 0..cu {
                    cols[ou + d].push((ou + d, 6.6));
                    if d + 1 < cu {
                        cols[ou + d].push((ou + d + 1, 0.2));
                        cols[ou + d + 1].push((ou + d, 0.2));
                    }
                }
                for &(dx, dy, dz) in &dirs {
                    let nx_i = ix as isize + dx;
                    let ny_i = iy as isize + dy;
                    let nz_i = iz as isize + dz;
                    if nx_i < 0 || ny_i < 0 || nz_i < 0 {
                        continue;
                    }
                    let (nx_u, ny_u, nz_u) = (nx_i as usize, ny_i as usize, nz_i as usize);
                    if nx_u >= npx || ny_u >= npy || nz_u >= npz {
                        continue;
                    }
                    let v = nid(nx_u, ny_u, nz_u);
                    let cv = dof_count[v];
                    if cv == 0 {
                        continue;
                    }
                    let ov = dof_offset[v];
                    let m = cu.min(cv);
                    for d in 0..m {
                        cols[ov + d].push((ou + d, -1.0));
                    }
                }
            }
        }
    }
    fast_cols_to_csc(total_dofs, true, cols)
}

/// B4: Symmetric indefinite saddle-point KKT system (`durand_2019`), `[K B^T; B 0]`.
fn build_b4_kkt_2d(nx: usize, ny: usize) -> CscMatrix {
    let n_nodes = nx * ny;
    let n_dofs = 2 * n_nodes;
    let mut triplets = BTreeMap::new();

    // Assemble genuine 2D Q4 plane-strain linear elasticity (E = 10, nu = 0.3).
    let young = 10.0;
    let nu = 0.3;
    let d11 = young * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let d12 = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let d33 = young / (2.0 * (1.0 + nu));

    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let rcoords = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut ke = [0.0f64; 64];
    for &xi in &gp {
        for &eta in &gp {
            let mut gx = [0.0; 4];
            let mut gy = [0.0; 4];
            for a in 0..4 {
                gx[a] = 0.25 * rcoords[a][0] * (1.0 + rcoords[a][1] * eta);
                gy[a] = 0.25 * (1.0 + rcoords[a][0] * xi) * rcoords[a][1];
            }
            for a in 0..4 {
                for b in 0..4 {
                    ke[(2 * a) * 8 + (2 * b)] += d11 * gx[a] * gx[b] + d33 * gy[a] * gy[b];
                    ke[(2 * a) * 8 + (2 * b + 1)] += d12 * gx[a] * gy[b] + d33 * gy[a] * gx[b];
                    ke[(2 * a + 1) * 8 + (2 * b)] += d12 * gy[a] * gx[b] + d33 * gx[a] * gy[b];
                    ke[(2 * a + 1) * 8 + (2 * b + 1)] += d11 * gy[a] * gy[b] + d33 * gx[a] * gx[b];
                }
            }
        }
    }

    for ey in 0..(ny - 1) {
        for ex in 0..(nx - 1) {
            let nodes = [ex + ey * nx, (ex + 1) + ey * nx, (ex + 1) + (ey + 1) * nx, ex + (ey + 1) * nx];
            for a in 0..4 {
                for b in 0..4 {
                    for i in 0..2 {
                        for j in 0..2 {
                            let r = 2 * nodes[a] + i;
                            let c = 2 * nodes[b] + j;
                            let r_fixed = nodes[a] < nx;
                            let c_fixed = nodes[b] < nx;
                            if r_fixed || c_fixed {
                                continue;
                            }
                            *triplets.entry((r, c)).or_insert(0.0) += ke[(2 * a + i) * 8 + (2 * b + j)];
                        }
                    }
                }
            }
        }
    }
    // Fixed bottom boundary iy == 0 gets identity diagonal.
    for ix in 0..nx {
        triplets.insert((2 * ix, 2 * ix), 1.0);
        triplets.insert((2 * ix + 1, 2 * ix + 1), 1.0);
    }

    // Inclined sliding constraints on top (iy == ny - 1) and right (ix == nx - 1, iy > 0, iy < ny - 1).
    let mut sliding = Vec::new();
    for ix in 0..nx {
        let theta = 0.25 + 0.5 * (ix as f64) / (nx as f64);
        sliding.push((ix + (ny - 1) * nx, [-theta.sin(), theta.cos()]));
    }
    for iy in 1..(ny - 1) {
        sliding.push(((nx - 1) + iy * nx, [1.0, 0.0]));
    }

    let total = n_dofs + sliding.len();
    for (k, &(node, normal)) in sliding.iter().enumerate() {
        let row = n_dofs + k;
        let dx = 2 * node;
        let dy = 2 * node + 1;
        triplets.insert((row, dx), normal[0]);
        triplets.insert((row, dy), normal[1]);
        triplets.insert((dx, row), normal[0]);
        triplets.insert((dy, row), normal[1]);
    }
    triplets_to_csc(total, true, &triplets)
}

/// B5a: 3D anisotropic diffusion (`1e4 : 1 : 1`).
fn build_b5a_aniso_3d(nx: usize, ny: usize, nz: usize) -> CscMatrix {
    let n = nx * ny * nz;
    let (ax, ay, az) = (1.0e4, 1.0, 1.0);
    let idx = |ix: usize, iy: usize, iz: usize| ix + nx * (iy + ny * iz);
    let mut cols: Vec<Vec<(usize, f64)>> = (0..n).map(|_| Vec::with_capacity(7)).collect();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = idx(ix, iy, iz);
                cols[i].push((i, 2.0 * (ax + ay + az)));
                if ix > 0 {
                    cols[i].push((idx(ix - 1, iy, iz), -ax));
                }
                if ix + 1 < nx {
                    cols[i].push((idx(ix + 1, iy, iz), -ax));
                }
                if iy > 0 {
                    cols[i].push((idx(ix, iy - 1, iz), -ay));
                }
                if iy + 1 < ny {
                    cols[i].push((idx(ix, iy + 1, iz), -ay));
                }
                if iz > 0 {
                    cols[i].push((idx(ix, iy, iz - 1), -az));
                }
                if iz + 1 < nz {
                    cols[i].push((idx(ix, iy, iz + 1), -az));
                }
            }
        }
    }
    fast_cols_to_csc(n, true, cols)
}

/// B5c: Non-symmetric 3D upwind convection-diffusion (`Pe = 50`).
fn build_b5c_convdiff_3d(nx: usize, ny: usize, nz: usize, pe: f64) -> CscMatrix {
    let n = nx * ny * nz;
    let idx = |ix: usize, iy: usize, iz: usize| ix + nx * (iy + ny * iz);
    let mut cols: Vec<Vec<(usize, f64)>> = (0..n).map(|_| Vec::with_capacity(7)).collect();
    let (px, py, pz) = (pe, -0.5 * pe, 0.25 * pe);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = idx(ix, iy, iz);
                cols[i].push((i, 6.0 + px.abs() + py.abs() + pz.abs()));
                if ix > 0 {
                    cols[idx(ix - 1, iy, iz)].push((i, -1.0 - px.max(0.0)));
                }
                if ix + 1 < nx {
                    cols[idx(ix + 1, iy, iz)].push((i, -1.0 - (-px).max(0.0)));
                }
                if iy > 0 {
                    cols[idx(ix, iy - 1, iz)].push((i, -1.0 - py.max(0.0)));
                }
                if iy + 1 < ny {
                    cols[idx(ix, iy + 1, iz)].push((i, -1.0 - (-py).max(0.0)));
                }
                if iz > 0 {
                    cols[idx(ix, iy, iz - 1)].push((i, -1.0 - pz.max(0.0)));
                }
                if iz + 1 < nz {
                    cols[idx(ix, iy, iz + 1)].push((i, -1.0 - (-pz).max(0.0)));
                }
            }
        }
    }
    fast_cols_to_csc(n, false, cols)
}

fn build_case(case_id: &str) -> (CscMatrix, usize, bool) {
    // Returns (matrix, n_rhs, warm_start)
    match case_id {
        "B1_250" => (build_b1_poisson_2d(16, 16), 1, false),
        "B1_1k" => (build_b1_poisson_2d(32, 32), 1, false),
        "B1_5k" => (build_b1_poisson_2d(71, 71), 1, false),
        "B1_20k" => (build_b1_poisson_2d(141, 142), 1, false),
        "B1_80k" => (build_b1_poisson_2d(283, 283), 1, false),

        "B2_1.5k_hex20" => (build_elasticity_3d_hex20(5, 5, 5, 10.0, 0.4), 1, false),
        "B2_10k_hex20" => (build_elasticity_3d_hex20(9, 9, 10, 10.0, 0.4), 1, false),
        "B2_50k_hex20" => (build_elasticity_3d_hex20(16, 16, 16, 10.0, 0.4), 1, false),
        "B2_150k_hex20" => (build_elasticity_3d_hex20(23, 23, 23, 10.0, 0.4), 1, false),
        "B2_350k_hex20" => (build_elasticity_3d_hex20(30, 30, 31, 10.0, 0.4), 1, false),

        "B3_3k" => (build_b3_smoothing_3d(10, 10, 10), 1, false),
        "B3_20k" => (build_b3_smoothing_3d(19, 19, 19), 1, false),
        "B3_80k" => (build_b3_smoothing_3d(30, 30, 30), 1, false),

        "B4_500" => (build_b4_kkt_2d(16, 16), 1, false),
        "B4_2k" => (build_b4_kkt_2d(32, 32), 1, false),
        "B4_10k" => (build_b4_kkt_2d(70, 70), 1, false),

        "B5a_aniso_2k" => (build_b5a_aniso_3d(13, 13, 12), 1, false),
        "B5a_aniso_15k" => (build_b5a_aniso_3d(25, 25, 24), 1, false),
        "B5a_aniso_50k" => (build_b5a_aniso_3d(37, 37, 37), 1, false),

        "B5b_stretch_2k" => (build_elasticity_3d_hex8(9, 9, 9, 100.0, 1.0, 1.0, 10.0, 0.45), 1, false),
        "B5b_stretch_15k" => (build_elasticity_3d_hex8(17, 17, 17, 100.0, 1.0, 1.0, 10.0, 0.45), 1, false),

        "B5c_conv_2k" => (build_b5c_convdiff_3d(13, 13, 12, 50.0), 1, false),
        "B5c_conv_15k" => (build_b5c_convdiff_3d(25, 25, 24, 50.0), 1, false),
        "B5c_conv_50k" => (build_b5c_convdiff_3d(37, 37, 37, 50.0), 1, false),

        "B6a_2d_10rhs" => (build_b1_poisson_2d(71, 71), 10, true),
        "B6b_3d_10rhs" => (build_elasticity_3d_hex20(13, 13, 14, 10.0, 0.4), 10, true),

        _ => panic!("unknown case_id: {case_id}"),
    }
}

fn solver_config(name: &str) -> IterativeConfig {
    match name {
        "Pcg+Amg1" => IterativeConfig::pcg_amg(1),
        "Pcg+Amg3" => IterativeConfig::pcg_amg(3),
        "Pcg+Amg3_nosp" => IterativeConfig {
            method: Method::Pcg,
            preconditioner: Preconditioner::Amg(AmgParams {
                block_size: 3,
                smooth_prolongator: false,
                ..AmgParams::default()
            }),
            rel_tol: REL_TOL,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
        },
        "Pcg+BlockJac3" => IterativeConfig {
            method: Method::Pcg,
            preconditioner: Preconditioner::BlockJacobi { block_size: 3 },
            rel_tol: REL_TOL,
            abs_tol: 1.0e-14,
            max_iterations: 5_000,
        },
        "Pcg+Ssor" => IterativeConfig {
            method: Method::Pcg,
            preconditioner: Preconditioner::Ssor { omega: 1.2 },
            rel_tol: REL_TOL,
            abs_tol: 1.0e-14,
            max_iterations: 5_000,
        },
        "BiCgStab+Ilu0" => IterativeConfig::bicgstab_ilu0(),
        "Gmres+Ilutp" => IterativeConfig::gmres_ilut(),
        "Gmres+Ilutp80" => IterativeConfig {
            method: Method::Gmres { restart: 80 },
            preconditioner: Preconditioner::Ilut(IlutParams {
                max_fill: 80,
                drop_tol: 1.0e-5,
                pivot_tol: 0.1,
                reorder_zero_diag: true,
            }),
            rel_tol: REL_TOL,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
        },
        "BiCgStab+Ilutp" => IterativeConfig {
            method: Method::BiCgStab,
            preconditioner: Preconditioner::Ilut(IlutParams::default()),
            rel_tol: REL_TOL,
            abs_tol: 1.0e-14,
            max_iterations: 2_000,
        },
        _ => panic!("unknown solver: {name}"),
    }
}

fn median3(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn run_single(case_id: &str, solver_name: &str) {
    let (mat, n_rhs, warm_start) = build_case(case_id);
    let n = mat.n;
    let nnz_a = mat.nnz();

    let mut rhss = Vec::with_capacity(n_rhs);
    let mut x_trues = Vec::with_capacity(n_rhs);
    for k in 0..n_rhs {
        // For multi-RHS warm-start tests, perturb solution smoothly across load steps (like xie_2013).
        let shift = if warm_start { 0.01 * (k as f64) } else { (k as f64) * 1.1 };
        let xt = manufactured_x(n, shift);
        let b = mat.spmv(&xt);
        x_trues.push(xt);
        rhss.push(b);
    }

    // Run 3 trials for fast problems; if trial 1 exceeds 10 s, record 1 trial to stay within budget.
    let mut setup_ms_list = Vec::new();
    let mut solve_ms_list = Vec::new();
    let mut last_iters = 0usize;
    let mut last_res = 0.0f64;
    let mut last_err = 0.0f64;
    let mut last_nnz_p = 0usize;
    let mut last_mem_mb = 0.0f64;
    let mut status = "PASS".to_string();

    for trial in 0..3 {
        if solver_name == "Faer" {
            let t0 = Instant::now();
            let lu_res = SparseLu::analyze(&mat.col_ptr, &mat.row_idx, LuMethod::auto()).and_then(|mut lu| {
                lu.factorize(&mat.col_ptr, &mat.row_idx, &mat.values)?;
                Ok(lu)
            });
            let setup_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let lu = match lu_res {
                Ok(l) => l,
                Err(e) => {
                    status = format!("FAIL({e})");
                    break;
                }
            };

            let t1 = Instant::now();
            let mut max_res = 0.0f64;
            let mut max_err = 0.0f64;
            for k in 0..n_rhs {
                let mut sol = rhss[k].clone();
                if let Err(e) = lu.solve(&mut sol) {
                    status = format!("FAIL({e})");
                    break;
                }
                max_res = max_res.max(mat.true_rel_residual(&rhss[k], &sol));
                max_err = max_err.max(rel_error(&sol, &x_trues[k]));
            }
            let solve_ms = t1.elapsed().as_secs_f64() * 1_000.0;
            let st = lu.stats().unwrap();
            last_nnz_p = st.nnz_l + st.nnz_u;
            // Estimate working set: (nnz_l + nnz_u) * 16 bytes + input matrix.
            last_mem_mb = ((last_nnz_p + nnz_a) * 16) as f64 / (1024.0 * 1024.0);
            last_res = max_res;
            last_err = max_err;
            last_iters = 0;
            setup_ms_list.push(setup_ms);
            solve_ms_list.push(solve_ms);
            if max_res > 1.0e-8 {
                status = format!("FAIL(res={max_res:.1e})");
            }
            if setup_ms + solve_ms > 10_000.0 {
                break;
            }
        } else {
            let cfg = solver_config(solver_name);
            let mut solver = IterativeSolver::new(cfg);
            let t0 = Instant::now();
            let setup_res = if mat.symmetric {
                solver.setup_symmetric_csc(&mat.col_ptr, &mat.row_idx, &mat.values)
            } else {
                solver.setup_csc(&mat.col_ptr, &mat.row_idx, &mat.values)
            };
            let setup_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            if let Err(e) = setup_res {
                status = format!("FAIL({e})");
                setup_ms_list.push(setup_ms);
                solve_ms_list.push(0.0);
                break;
            }

            let t1 = Instant::now();
            let mut total_iters = 0usize;
            let mut max_res = 0.0f64;
            let mut max_err = 0.0f64;
            let mut x = vec![0.0; n];
            for k in 0..n_rhs {
                let res = if warm_start && k > 0 {
                    solver.solve_warm(&rhss[k], &mut x)
                } else {
                    solver.solve(&rhss[k], &mut x)
                };
                match res {
                    Ok(st) => {
                        total_iters += st.iterations;
                        max_res = max_res.max(mat.true_rel_residual(&rhss[k], &x));
                        max_err = max_err.max(rel_error(&x, &x_trues[k]));
                    }
                    Err(e) => {
                        if let Some(st) = solver.stats() {
                            total_iters += st.iterations;
                            max_res = st.rel_residual;
                        }
                        status = format!("FAIL({e})");
                        break;
                    }
                }
            }
            let solve_ms = t1.elapsed().as_secs_f64() * 1_000.0;
            let st = solver.stats().unwrap();
            last_nnz_p = st.nnz_precond;
            // Matrix CSR uses u32 col_idx + f64 val = 12 bytes/nnz; preconditioner ~12 bytes/nnz.
            last_mem_mb = ((nnz_a + last_nnz_p) * 12 + n * 64) as f64 / (1024.0 * 1024.0);
            last_iters = total_iters;
            last_res = max_res;
            last_err = max_err;
            setup_ms_list.push(setup_ms);
            solve_ms_list.push(solve_ms);
            if status != "PASS" || (setup_ms + solve_ms > 10_000.0 && trial == 0) {
                break;
            }
        }
    }

    let setup_ms = if setup_ms_list.is_empty() { 0.0 } else { median3(setup_ms_list) };
    let solve_ms = if solve_ms_list.is_empty() { 0.0 } else { median3(solve_ms_list) };
    let total_ms = setup_ms + solve_ms;

    println!(
        "ROW|{case_id}|{n}|{nnz_a}|{solver_name}|{setup_ms:.2}|{solve_ms:.2}|{total_ms:.2}|{last_iters}|{last_res:.2e}|{last_err:.2e}|{last_nnz_p}|{last_mem_mb:.1}|{status}"
    );
}

fn run_with_timeout(exe: &str, case_id: &str, solver_name: &str) -> String {
    let mut child = Command::new(exe)
        .args(["--single", case_id, solver_name])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn benchmark subprocess");

    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => {
                let output = child.wait_with_output().expect("wait_with_output failed");
                let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if let Some(line) = stdout.lines().find(|l| l.starts_with("ROW|")) {
                    return line.to_string();
                }
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                return format!("ROW|{case_id}|?|?|{solver_name}|0.00|0.00|0.00|0|nan|nan|0|0.0|CRASH({stderr})");
            }
            Ok(None) => {
                if start.elapsed() >= Duration::from_secs(TIMEOUT_SECS) {
                    let _ = child.kill();
                    let _ = child.wait();
                    return format!("ROW|{case_id}|-|-|{solver_name}|-|-|>{}000|-|-|-|0|-|TIMEOUT", TIMEOUT_SECS);
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                return format!("ROW|{case_id}|?|?|{solver_name}|0|0|0|0|nan|nan|0|0|ERR({e})");
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() == 4 && args[1] == "--single" {
        run_single(&args[2], &args[3]);
        return;
    }

    let exe = &args[0];
    let filter = args.get(1).map(String::as_str);

    let suite: Vec<(&str, Vec<&str>)> = vec![
        // B1: 2D Scalar Elliptic
        ("B1_250", vec!["Faer", "Pcg+Amg1", "Pcg+Ssor", "BiCgStab+Ilu0"]),
        ("B1_1k", vec!["Faer", "Pcg+Amg1", "Pcg+Ssor", "BiCgStab+Ilu0"]),
        ("B1_5k", vec!["Faer", "Pcg+Amg1", "Pcg+Ssor", "BiCgStab+Ilu0"]),
        ("B1_20k", vec!["Faer", "Pcg+Amg1", "Pcg+Ssor", "BiCgStab+Ilu0"]),
        ("B1_80k", vec!["Faer", "Pcg+Amg1", "Pcg+Ssor"]),
        // B2: 3D Vector Elasticity (Hex20, E=10, nu=0.4)
        ("B2_1.5k_hex20", vec!["Faer", "Pcg+Amg3", "Pcg+BlockJac3", "Pcg+Ssor"]),
        ("B2_10k_hex20", vec!["Faer", "Pcg+Amg3", "Pcg+BlockJac3", "Pcg+Ssor"]),
        ("B2_50k_hex20", vec!["Faer", "Pcg+Amg3", "Pcg+BlockJac3", "Pcg+Ssor"]),
        ("B2_150k_hex20", vec!["Faer", "Pcg+Amg3", "Pcg+BlockJac3"]),
        ("B2_350k_hex20", vec!["Pcg+Amg3", "Pcg+BlockJac3"]),
        // B3: 3D Stiffness Smoothing (menendez_diaz_2005)
        ("B3_3k", vec!["Faer", "Pcg+Amg1", "Pcg+BlockJac3"]),
        ("B3_20k", vec!["Faer", "Pcg+Amg1", "Pcg+BlockJac3"]),
        ("B3_80k", vec!["Faer", "Pcg+Amg1", "Pcg+BlockJac3"]),
        // B4: Indefinite Saddle-Point / KKT (durand_2019)
        ("B4_500", vec!["Faer", "Gmres+Ilutp", "BiCgStab+Ilutp"]),
        ("B4_2k", vec!["Faer", "Gmres+Ilutp", "BiCgStab+Ilutp"]),
        ("B4_10k", vec!["Faer", "Gmres+Ilutp", "Gmres+Ilutp80", "BiCgStab+Ilutp"]),
        // B5: Ill-Conditioned & Non-Symmetric
        ("B5a_aniso_2k", vec!["Faer", "Pcg+Amg1", "Gmres+Ilutp"]),
        ("B5a_aniso_15k", vec!["Faer", "Pcg+Amg1", "Gmres+Ilutp"]),
        ("B5a_aniso_50k", vec!["Faer", "Pcg+Amg1"]),
        ("B5b_stretch_2k", vec!["Faer", "Pcg+Amg3", "Gmres+Ilutp"]),
        ("B5b_stretch_15k", vec!["Faer", "Pcg+Amg3", "Gmres+Ilutp"]),
        ("B5c_conv_2k", vec!["Faer", "Gmres+Ilutp", "BiCgStab+Ilutp"]),
        ("B5c_conv_15k", vec!["Faer", "Gmres+Ilutp", "BiCgStab+Ilutp"]),
        ("B5c_conv_50k", vec!["Faer", "Gmres+Ilutp", "BiCgStab+Ilutp"]),
        // B6: Multi-RHS Reuse
        ("B6a_2d_10rhs", vec!["Faer", "Pcg+Amg1", "Pcg+Ssor"]),
        ("B6b_3d_10rhs", vec!["Faer", "Pcg+Amg3", "Pcg+BlockJac3"]),
    ];

    println!(
        "| Case | N | nnz(A) | Solver | Setup (ms) | Solve (ms) | Total (ms) | Speedup | Iters | RelRes | RelErr | nnz(P) | Mem (MB) | Status |"
    );
    println!("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");

    for (case_id, solvers) in suite {
        if let Some(f) = filter {
            if !case_id.starts_with(f) {
                continue;
            }
        }
        let mut faer_total: Option<f64> = None;
        for solver_name in solvers {
            let row = run_with_timeout(exe, case_id, solver_name);
            let parts: Vec<&str> = row.split('|').collect();
            if parts.len() >= 14 {
                let total_parsed = parts[7].parse::<f64>().ok();
                if solver_name == "Faer" {
                    faer_total = total_parsed;
                }
                let speedup_str = match (faer_total, total_parsed) {
                    (Some(ft), Some(it)) if it > 0.0 && solver_name != "Faer" => format!("{:.2}x", ft / it),
                    (None, Some(_)) if solver_name != "Faer" && case_id != "B2_350k_hex20" => ">120s/T".to_string(),
                    _ => "1.00x".to_string(),
                };
                println!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                    parts[1],
                    parts[2],
                    parts[3],
                    parts[4],
                    parts[5],
                    parts[6],
                    parts[7],
                    speedup_str,
                    parts[8],
                    parts[9],
                    parts[10],
                    parts[11],
                    parts[12],
                    parts[13]
                );
            } else {
                println!("{row}");
            }
        }
    }
}
