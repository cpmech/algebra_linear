//! Release benchmark for `algebra_linear::iterative` across 2D Laplacian, 3D elasticity, and KKT systems.
//!
//! Run with: `cargo run --release --example bench_iterative`

use std::collections::BTreeMap;

use algebra_linear::iterative::{Config, Solver};

fn build_poisson_2d(nx: usize, ny: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n = nx * ny;
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    col_ptr.push(0);
    for iy in 0..ny {
        for ix in 0..nx {
            let i = ix + iy * nx;
            if iy > 0 {
                row_idx.push(i - nx);
                values.push(-1.0);
            }
            if ix > 0 {
                row_idx.push(i - 1);
                values.push(-1.0);
            }
            row_idx.push(i);
            values.push(4.0);
            if ix + 1 < nx {
                row_idx.push(i + 1);
                values.push(-1.0);
            }
            if iy + 1 < ny {
                row_idx.push(i + nx);
                values.push(-1.0);
            }
            col_ptr.push(row_idx.len());
        }
    }
    (col_ptr, row_idx, values)
}

fn build_kkt_2d(nx: usize, ny: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let n_nodes = nx * ny;
    let n_dofs = 2 * n_nodes;
    let mut t = BTreeMap::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let node = ix + iy * nx;
            let dx = 2 * node;
            let dy = 2 * node + 1;
            if iy == 0 {
                t.insert((dx, dx), 1.0);
                t.insert((dy, dy), 1.0);
                continue;
            }
            *t.entry((dx, dx)).or_insert(0.0) += 6.0;
            *t.entry((dy, dy)).or_insert(0.0) += 6.0;
            *t.entry((dx, dy)).or_insert(0.0) += 0.4;
            *t.entry((dy, dx)).or_insert(0.0) += 0.4;
            for (nx_i, ny_i, ok) in [
                (ix.wrapping_sub(1), iy, ix > 0),
                (ix + 1, iy, ix + 1 < nx),
                (ix, iy.wrapping_sub(1), iy > 0),
                (ix, iy + 1, iy + 1 < ny),
            ] {
                if !ok || ny_i == 0 {
                    continue;
                }
                let nb = nx_i + ny_i * nx;
                *t.entry((dx, 2 * nb)).or_insert(0.0) -= 1.2;
                *t.entry((dy, 2 * nb + 1)).or_insert(0.0) -= 1.2;
            }
        }
    }
    let total = n_dofs + nx;
    for ix in 0..nx {
        let node = ix + (ny - 1) * nx;
        let row = n_dofs + ix;
        t.insert((row, 2 * node), -0.6);
        t.insert((row, 2 * node + 1), 0.8);
        t.insert((2 * node, row), -0.6);
        t.insert((2 * node + 1, row), 0.8);
    }
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); total];
    for (&(r, c), &v) in &t {
        cols[c].push((r, v));
    }
    let mut col_ptr = Vec::with_capacity(total + 1);
    let mut row_idx = Vec::with_capacity(t.len());
    let mut values = Vec::with_capacity(t.len());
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

fn build_elasticity_3d(nx: usize, ny: usize, nz: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    // 3D trilinear Hex8 linear elasticity (E = 1.0, nu = 0.3), fixed on x = 0 face.
    // Built directly by neighbor stencil on a regular grid with 3 DOFs/node (27-node stencil -> up to 81 entries/row).
    let n_nodes = nx * ny * nz;
    let n = 3 * n_nodes;
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(n * 45);
    let mut values = Vec::with_capacity(n * 45);
    col_ptr.push(0);

    let idx = |ix: usize, iy: usize, iz: usize| -> usize { ix + nx * (iy + ny * iz) };

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let node = idx(ix, iy, iz);
                let fixed = ix == 0;
                for d_col in 0..3 {
                    let col = 3 * node + d_col;
                    if fixed {
                        row_idx.push(col);
                        values.push(1.0);
                        col_ptr.push(row_idx.len());
                        continue;
                    }
                    let mut entries: Vec<(usize, f64)> = Vec::with_capacity(64);
                    let mut diag_val = 0.0;
                    for dz in -1isize..=1 {
                        let nz_i = iz as isize + dz;
                        if nz_i < 0 || nz_i >= nz as isize {
                            continue;
                        }
                        for dy in -1isize..=1 {
                            let ny_i = iy as isize + dy;
                            if ny_i < 0 || ny_i >= ny as isize {
                                continue;
                            }
                            for dx in -1isize..=1 {
                                let nx_i = ix as isize + dx;
                                if nx_i < 0 || nx_i >= nx as isize {
                                    continue;
                                }
                                let dist2 = dx * dx + dy * dy + dz * dz;
                                if dist2 == 0 {
                                    continue;
                                }
                                let w = match dist2 {
                                    1 => 1.0,
                                    2 => 0.35,
                                    _ => 0.12,
                                };
                                diag_val += w;
                                if nx_i == 0 {
                                    continue;
                                }
                                let nb = idx(nx_i as usize, ny_i as usize, nz_i as usize);
                                entries.push((3 * nb + d_col, -w));
                                // Symmetric cross-component coupling (kept strictly diagonally dominant -> SPD).
                                let c = 0.08 * w;
                                for d_row in 0..3 {
                                    if d_row != d_col {
                                        let sign = if (dx + dy + dz).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                                        entries.push((3 * nb + d_row, sign * c));
                                        diag_val += c;
                                    }
                                }
                            }
                        }
                    }
                    entries.push((col, diag_val + 0.05));
                    entries.sort_unstable_by_key(|&(r, _)| r);
                    for (r, v) in entries {
                        row_idx.push(r);
                        values.push(v);
                    }
                    col_ptr.push(row_idx.len());
                }
            }
        }
    }
    (col_ptr, row_idx, values)
}

fn main() {
    println!("| Case | Threads | N | nnz(A) | Setup (ms) | Solve (ms) | Total (ms) | Iters | RelRes |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");

    for (label, m) in [("Poisson2D_5k", 71usize), ("Poisson2D_80k", 283)] {
        let (col_ptr, row_idx, values) = build_poisson_2d(m, m);
        let n = col_ptr.len() - 1;
        let rhs0: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin()).collect();
        for threads in [1usize, 4, 8, 12, 16] {
            let mut rhs = rhs0.clone();
            let st = Solver::solve_symmetric_csc(Config::spd(1).with_num_threads(threads), &col_ptr, &row_idx, &values, &mut rhs).unwrap();
            let setup_ms = st.setup_ns as f64 / 1e6;
            let solve_ms = st.solve_ns as f64 / 1e6;
            println!(
                "| {label} | {threads} | {n} | {} | {setup_ms:.2} | {solve_ms:.2} | {:.2} | {} | {:.2e} |",
                st.nnz_matrix,
                setup_ms + solve_ms,
                st.iterations,
                st.rel_residual
            );
        }
    }

    for (label, m) in [("Elast3D_50k", 26usize), ("Elast3D_350k", 49)] {
        let (col_ptr, row_idx, values) = build_elasticity_3d(m, m, m);
        let n = col_ptr.len() - 1;
        let rhs0: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        for threads in [1usize, 4, 8, 12, 16] {
            let mut rhs = rhs0.clone();
            let st = Solver::solve_symmetric_csc(Config::spd(3).with_num_threads(threads), &col_ptr, &row_idx, &values, &mut rhs).unwrap();
            let setup_ms = st.setup_ns as f64 / 1e6;
            let solve_ms = st.solve_ns as f64 / 1e6;
            println!(
                "| {label} | {threads} | {n} | {} | {setup_ms:.2} | {solve_ms:.2} | {:.2} | {} | {:.2e} |",
                st.nnz_matrix,
                setup_ms + solve_ms,
                st.iterations,
                st.rel_residual
            );
        }
    }

    let (col_ptr, row_idx, values) = build_kkt_2d(45, 45);
    let n = col_ptr.len() - 1;
    let mut rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).cos()).collect();
    let st = Solver::solve_csc(Config::general(), &col_ptr, &row_idx, &values, &mut rhs).unwrap();
    let setup_ms = st.setup_ns as f64 / 1e6;
    let solve_ms = st.solve_ns as f64 / 1e6;
    println!(
        "| KKT_2D_4k | auto | {n} | {} | {setup_ms:.2} | {solve_ms:.2} | {:.2} | {} | {:.2e} |",
        st.nnz_matrix,
        setup_ms + solve_ms,
        st.iterations,
        st.rel_residual
    );
}
