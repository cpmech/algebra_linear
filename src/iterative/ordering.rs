//! Matrix reordering utilities: `MC64`-lite heavy-diagonal row matching and Symmetric Reverse
//! Cuthill-McKee (`RCM`) bandwidth reduction.
//!
//! Reference algorithms:
//! - Duff, I. S. (1981). "On Algorithms for Obtaining a Maximum Transversal" and "Algorithm 575:
//!   Permutations for a Zero-Free Diagonal (`MC21`)", *ACM Trans. Math. Softw.* 7(3):315–330,
//!   387–390.
//! - Duff, I. S. & Koster, J. (2001). "On Algorithms for Permuting Large Entries to the Diagonal
//!   of a Sparse Matrix (`MC64`)", *SIAM J. Matrix Anal. Appl.* 22(4):973–996.
//! - Cuthill, E. & McKee, J. (1969). "Reducing the Bandwidth of Sparse Symmetric Matrices",
//!   *Proc. 24th ACM Natl. Conf.*, pp. 157–172.
//! - George, A. & Liu, J. W. H. (1979). "An Implementation of a Pseudoperipheral Node Finder",
//!   *ACM Trans. Math. Softw.* 5(3):284–295.

use super::matrix::CsrMatrix;

const UNMATCHED: usize = usize::MAX;

/// Computes a deterministic `MC64`-lite static row permutation `row_perm` (`B[k, c] = A[row_perm[k], c]`)
/// placing strong entries onto the diagonal of `B`.
///
/// Works best after Ruiz scaling (`row_inf[i] ~ 1`):
/// 1. Pass 1 (`O(nnz)`): visits rows in ascending degree order (matching degree-1/degree-2 MNA
///    branch rows first) and greedily pairs each row `r` with its strongest unmatched column `c`
///    satisfying `|a_{r,c}| >= 0.05 * row_inf[r]`.
/// 2. Pass 2 (non-recursive lookahead augmenting-path DFS, Duff 1981 `MC21`): augments remaining
///    unmatched rows first along strong edges (`|a_{r,c}| >= 0.05 * row_inf[r]`) and then along
///    any nonzero edge to maximize diagonal cardinality.
/// 3. Any structurally unmatched columns receive remaining free rows deterministically.
pub(crate) fn mc64_lite_row_perm(a: &CsrMatrix) -> Vec<usize> {
    let n = a.nrows;
    if n == 0 {
        return Vec::new();
    }

    let mut row_inf = vec![0.0f64; n];
    for r in 0..n {
        let mut rmax = 0.0f64;
        for &v in &a.values[a.row_ptr[r]..a.row_ptr[r + 1]] {
            let av = v.abs();
            if av > rmax {
                rmax = av;
            }
        }
        row_inf[r] = rmax;
    }

    let mut row_to_col = vec![UNMATCHED; n];
    let mut col_to_row = vec![UNMATCHED; n];

    // Pass 1: Greedy ascending-degree heavy matching.
    let mut row_order: Vec<usize> = (0..n).collect();
    row_order.sort_unstable_by_key(|&r| (a.row_ptr[r + 1] - a.row_ptr[r], r));

    for &r in &row_order {
        let rinf = row_inf[r];
        if rinf == 0.0 {
            continue;
        }
        let thresh = 0.05 * rinf;
        let start = a.row_ptr[r];
        let end = a.row_ptr[r + 1];
        let mut best_c = UNMATCHED;
        let mut best_v = -1.0f64;
        for k in start..end {
            let c = a.col_idx[k] as usize;
            if col_to_row[c] != UNMATCHED {
                continue;
            }
            let av = a.values[k].abs();
            if av < thresh {
                continue;
            }
            let better = if av > best_v {
                true
            } else if av == best_v {
                // Deterministic tie-break: prefer keeping the natural diagonal, then smaller column.
                (c == r && best_c != r) || (best_c != r && c < best_c)
            } else {
                false
            };
            if better {
                best_v = av;
                best_c = c;
            }
        }
        if best_c != UNMATCHED {
            row_to_col[r] = best_c;
            col_to_row[best_c] = r;
        }
    }

    // Pass 2: Non-recursive lookahead augmenting-path DFS (Duff 1981, Algorithm 575).
    let edge_budget = a.nnz().max(n).saturating_mul(16);
    let mut visited_col = vec![0usize; n];
    let mut stamp = 0usize;
    let mut lookahead = vec![0usize; n];
    let mut dfs_rows: Vec<(usize, usize)> = Vec::new();
    let mut dfs_parent_col: Vec<usize> = Vec::new();

    for strong_only in [true, false] {
        lookahead.copy_from_slice(&a.row_ptr[..n]);
        let mut edges_visited = 0usize;

        for r_start in 0..n {
            if row_to_col[r_start] != UNMATCHED {
                continue;
            }
            if edges_visited >= edge_budget {
                break;
            }
            if row_inf[r_start] == 0.0 {
                continue;
            }

            // Cheap lookahead on r_start before starting DFS.
            let t0 = if strong_only { 0.05 * row_inf[r_start] } else { 0.0 };
            let r_end = a.row_ptr[r_start + 1];
            let mut matched_direct = false;
            while lookahead[r_start] < r_end {
                let k = lookahead[r_start];
                lookahead[r_start] = k + 1;
                edges_visited += 1;
                let av = a.values[k].abs();
                if av == 0.0 || (strong_only && av < t0) {
                    continue;
                }
                let c = a.col_idx[k] as usize;
                if col_to_row[c] == UNMATCHED {
                    row_to_col[r_start] = c;
                    col_to_row[c] = r_start;
                    matched_direct = true;
                    break;
                }
            }
            if matched_direct {
                continue;
            }

            stamp += 1;
            dfs_rows.clear();
            dfs_parent_col.clear();
            dfs_rows.push((r_start, a.row_ptr[r_start]));

            'dfs: while let Some((r_ref, edge_k)) = dfs_rows.last_mut() {
                let r = *r_ref;
                let end = a.row_ptr[r + 1];
                let tr = if strong_only { 0.05 * row_inf[r] } else { 0.0 };
                let mut pushed_child = false;

                while *edge_k < end {
                    let k = *edge_k;
                    *edge_k = k + 1;
                    edges_visited += 1;
                    let av = a.values[k].abs();
                    if av == 0.0 || (strong_only && av < tr) {
                        continue;
                    }
                    let c = a.col_idx[k] as usize;
                    if visited_col[c] == stamp {
                        continue;
                    }
                    visited_col[c] = stamp;

                    let r_next = col_to_row[c];
                    if r_next == UNMATCHED {
                        let mut cur_c = c;
                        while let Some((row_i, _)) = dfs_rows.pop() {
                            row_to_col[row_i] = cur_c;
                            col_to_row[cur_c] = row_i;
                            if let Some(prev_c) = dfs_parent_col.pop() {
                                cur_c = prev_c;
                            }
                        }
                        break 'dfs;
                    }

                    // Cheap lookahead on r_next before pushing onto the DFS stack.
                    let mut found_free = UNMATCHED;
                    let rn_end = a.row_ptr[r_next + 1];
                    let tn = if strong_only { 0.05 * row_inf[r_next] } else { 0.0 };
                    while lookahead[r_next] < rn_end {
                        let lk = lookahead[r_next];
                        lookahead[r_next] = lk + 1;
                        edges_visited += 1;
                        let lav = a.values[lk].abs();
                        if lav == 0.0 || (strong_only && lav < tn) {
                            continue;
                        }
                        let lc = a.col_idx[lk] as usize;
                        if col_to_row[lc] == UNMATCHED {
                            found_free = lc;
                            break;
                        }
                    }

                    if found_free != UNMATCHED {
                        row_to_col[r_next] = found_free;
                        col_to_row[found_free] = r_next;
                        let mut cur_c = c;
                        while let Some((row_i, _)) = dfs_rows.pop() {
                            row_to_col[row_i] = cur_c;
                            col_to_row[cur_c] = row_i;
                            if let Some(prev_c) = dfs_parent_col.pop() {
                                cur_c = prev_c;
                            }
                        }
                        break 'dfs;
                    }

                    dfs_parent_col.push(c);
                    dfs_rows.push((r_next, a.row_ptr[r_next]));
                    pushed_child = true;
                    break;
                }

                if !pushed_child {
                    dfs_rows.pop();
                    dfs_parent_col.pop();
                }
            }
        }
    }

    // Assign any remaining structurally unmatched rows to remaining unmatched columns.
    let mut free_rows = row_to_col
        .iter()
        .enumerate()
        .filter_map(|(r, &c)| if c == UNMATCHED { Some(r) } else { None });
    for slot in &mut col_to_row {
        if *slot == UNMATCHED {
            if let Some(r) = free_rows.next() {
                *slot = r;
            }
        }
    }

    col_to_row
}

/// Computes a deterministic Symmetric Reverse Cuthill-McKee (`RCM`) permutation `rcm_perm` on the
/// undirected graph `G(B) U G(B^T)` where `B[k, c] = A[row_perm[k], c]` (or `B = A` when
/// `row_perm` is `None`).
///
/// Uses a 3-step George-Liu pseudo-peripheral root search per connected component and skips hub
/// vertices (`deg > max(64, 8 * avg_deg)`) during BFS traversal so circuit power/ground rails do
/// not collapse level sets, placing hubs cleanly at the end.
pub(crate) fn rcm_ordering(a: &CsrMatrix, row_perm: Option<&[usize]>) -> Vec<usize> {
    let n = a.nrows;
    if n == 0 {
        return Vec::new();
    }

    // Build symmetric adjacency G(B) U G(B^T), ignoring self-loops.
    let mut raw_deg = vec![0usize; n];
    for k in 0..n {
        let orig_r = row_perm.map_or(k, |p| p[k]);
        let start = a.row_ptr[orig_r];
        let end = a.row_ptr[orig_r + 1];
        for pos in start..end {
            let c = a.col_idx[pos] as usize;
            if c != k {
                raw_deg[k] += 1;
                raw_deg[c] += 1;
            }
        }
    }

    let mut raw_ptr = vec![0usize; n + 1];
    for u in 0..n {
        raw_ptr[u + 1] = raw_ptr[u] + raw_deg[u];
    }
    let mut cursor = raw_ptr[..n].to_vec();
    let mut raw_adj = vec![0u32; raw_ptr[n]];
    for k in 0..n {
        let orig_r = row_perm.map_or(k, |p| p[k]);
        let start = a.row_ptr[orig_r];
        let end = a.row_ptr[orig_r + 1];
        for pos in start..end {
            let c = a.col_idx[pos] as usize;
            if c != k {
                raw_adj[cursor[k]] = c as u32;
                cursor[k] += 1;
                raw_adj[cursor[c]] = k as u32;
                cursor[c] += 1;
            }
        }
    }

    // Deduplicate each vertex's adjacency list in place within `raw_adj` to avoid a second 2*nnz allocation.
    drop(cursor);
    let mut adj_ptr = Vec::with_capacity(n + 1);
    let mut deg = vec![0usize; n];
    let mut write_pos = 0usize;
    adj_ptr.push(0);
    for u in 0..n {
        let r0 = raw_ptr[u];
        let r1 = raw_ptr[u + 1];
        raw_adj[r0..r1].sort_unstable();
        let mut prev = u32::MAX;
        for pos in r0..r1 {
            let nb = raw_adj[pos];
            if nb != prev {
                raw_adj[write_pos] = nb;
                write_pos += 1;
                prev = nb;
            }
        }
        deg[u] = write_pos - adj_ptr[u];
        adj_ptr.push(write_pos);
    }
    drop(raw_ptr);
    raw_adj.truncate(write_pos);
    let adj_idx = raw_adj;

    let avg_deg = (adj_idx.len() as f64) / (n as f64);
    let hub_thresh = ((8.0 * avg_deg).ceil() as usize).max(64);

    let mut visited = vec![false; n];
    let mut bfs_stamp = vec![0usize; n];
    let mut stamp = 0usize;
    let mut queue: Vec<usize> = Vec::new();
    let mut comp: Vec<usize> = Vec::new();
    let mut nbrs: Vec<usize> = Vec::new();
    let mut rcm_perm: Vec<usize> = Vec::with_capacity(n);

    // Pass 1: Non-hub connected components ordered by 3-step George-Liu + RCM.
    for seed in 0..n {
        if visited[seed] || deg[seed] > hub_thresh {
            continue;
        }

        let mut root = seed;
        let mut best_depth = 0usize;
        for _ in 0..3 {
            stamp += 1;
            queue.clear();
            bfs_stamp[root] = stamp;
            queue.push(root);

            let mut depth = 0usize;
            let mut layer_start = 0usize;
            let mut last_layer_start = 0usize;
            while layer_start < queue.len() {
                last_layer_start = layer_start;
                let layer_end = queue.len();
                depth += 1;
                for idx in layer_start..layer_end {
                    let u = queue[idx];
                    for &nb_u32 in &adj_idx[adj_ptr[u]..adj_ptr[u + 1]] {
                        let nb = nb_u32 as usize;
                        if bfs_stamp[nb] != stamp && deg[nb] <= hub_thresh {
                            bfs_stamp[nb] = stamp;
                            queue.push(nb);
                        }
                    }
                }
                layer_start = layer_end;
            }

            // Pick minimum-degree node in the deepest level set.
            let mut candidate = root;
            let mut cand_deg = usize::MAX;
            for &u in &queue[last_layer_start..] {
                if deg[u] < cand_deg || (deg[u] == cand_deg && u < candidate) {
                    cand_deg = deg[u];
                    candidate = u;
                }
            }
            if depth > best_depth {
                best_depth = depth;
                root = candidate;
            } else {
                break;
            }
        }

        // Standard Cuthill-McKee BFS on non-hub vertices, then reverse.
        comp.clear();
        visited[root] = true;
        comp.push(root);
        let mut head = 0usize;
        while head < comp.len() {
            let u = comp[head];
            head += 1;
            nbrs.clear();
            for &nb_u32 in &adj_idx[adj_ptr[u]..adj_ptr[u + 1]] {
                let nb = nb_u32 as usize;
                if !visited[nb] && deg[nb] <= hub_thresh {
                    nbrs.push(nb);
                }
            }
            nbrs.sort_unstable_by_key(|&nb| (deg[nb], nb));
            for &nb in &nbrs {
                if !visited[nb] {
                    visited[nb] = true;
                    comp.push(nb);
                }
            }
        }
        comp.reverse();
        rcm_perm.extend_from_slice(&comp);
    }

    // Pass 2: Append deferred hub vertices in ascending degree order.
    let mut hubs: Vec<usize> = (0..n).filter(|&u| !visited[u]).collect();
    hubs.sort_unstable_by_key(|&u| (deg[u], u));
    rcm_perm.extend_from_slice(&hubs);

    rcm_perm
}
