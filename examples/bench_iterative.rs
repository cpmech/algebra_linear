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

fn main() {
    println!("| Case | N | nnz(A) | Setup (ms) | Solve (ms) | Iters | RelRes |");
    println!("|---|---:|---:|---:|---:|---:|---:|");

    for (label, m) in [("Poisson2D_5k", 71usize), ("Poisson2D_80k", 283)] {
        let (col_ptr, row_idx, values) = build_poisson_2d(m, m);
        let n = col_ptr.len() - 1;
        let mut rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin()).collect();
        let st = Solver::solve_symmetric_csc(Config::spd(1), &col_ptr, &row_idx, &values, &mut rhs).unwrap();
        println!(
            "| {label} | {n} | {} | {:.2} | {:.2} | {} | {:.2e} |",
            st.nnz_matrix,
            st.setup_ns as f64 / 1e6,
            st.solve_ns as f64 / 1e6,
            st.iterations,
            st.rel_residual
        );
    }

    let (col_ptr, row_idx, values) = build_kkt_2d(45, 45);
    let n = col_ptr.len() - 1;
    let mut rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).cos()).collect();
    let st = Solver::solve_csc(Config::general(), &col_ptr, &row_idx, &values, &mut rhs).unwrap();
    println!(
        "| KKT_2D_4k | {n} | {} | {:.2} | {:.2} | {} | {:.2e} |",
        st.nnz_matrix,
        st.setup_ns as f64 / 1e6,
        st.solve_ns as f64 / 1e6,
        st.iterations,
        st.rel_residual
    );
}
