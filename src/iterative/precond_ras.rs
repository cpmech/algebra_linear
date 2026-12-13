//! Parallel Restricted Additive Schwarz (RAS) domain-decomposition preconditioner.
//!
//! Reference algorithm:
//! - Cai, X.-C. & Sarkis, M. (1999). "A Restricted Additive Schwarz Preconditioner for General
//!   Sparse Linear Systems", *SIAM J. Sci. Comput.* 21(2):792–797.
//!
//! Partitions `0..n` into cache-resident NNZ-balanced subdomains, expands each subdomain by
//! `overlap` CSR adjacency hops (filtering ultra-dense global hub columns when the boundary
//! would exceed the interior size), factors all local overlapped problems in parallel via
//! pivot-rescued `ILUTP`, and restricts each local solve strictly to its interior DOFs for
//! atomic-free, bitwise-deterministic parallel application.

use super::error::{Error, Result};
use super::matrix::CsrMatrix;
use super::parallel::{nnz_row_ranges, par_chunks_mut2_map, par_map_ranges};
use super::precond_basic::PrecondOp;
use super::precond_ilu::{IlutParams, IlutPrecond};

/// Configuration parameters for the parallel Restricted Additive Schwarz preconditioner
/// ([`super::Preconditioner::Ras`]).
///
/// Reference: Cai & Sarkis (1999), *SIAM J. Sci. Comput.* 21(2):792–797.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasParams {
    /// Target number of interior rows per subdomain (default `24_576`, L2/L3 cache-resident).
    pub subdomain_size: usize,
    /// Number of CSR graph-adjacency overlap hops appended to each subdomain (default `1`).
    pub overlap: usize,
    /// Local incomplete LU parameters applied independently on each overlapped subdomain.
    pub local_ilut: IlutParams,
}

impl Default for RasParams {
    fn default() -> Self {
        Self {
            subdomain_size: 24_576,
            overlap: 1,
            local_ilut: IlutParams {
                max_fill: 12,
                drop_tol: 1.0e-3,
                pivot_tol: 0.1,
                reorder_zero_diag: false,
                pivot_shift: 1.0e-12,
            },
        }
    }
}

#[derive(Clone, Debug)]
struct RasSubdomain {
    r0: usize,
    r1: usize,
    ext_nodes: Vec<usize>,
    ilut: IlutPrecond,
}

impl RasSubdomain {
    #[inline]
    fn local_dim(&self) -> usize {
        (self.r1 - self.r0) + self.ext_nodes.len()
    }
}

/// Parallel Restricted Additive Schwarz preconditioner with local pivot-rescued `ILUTP`.
#[derive(Clone, Debug)]
pub(crate) struct RasPrecond {
    subdomains: Vec<RasSubdomain>,
    worker_sub_ranges: Vec<(usize, usize)>,
    worker_row_ranges: Vec<(usize, usize)>,
    worker_scratch_ranges: Vec<(usize, usize)>,
    total_nnz: usize,
    scratch_size: usize,
}

impl RasPrecond {
    /// Partitions `a`, builds overlapped local matrices, and factors subdomains in parallel.
    pub(crate) fn setup(a: &CsrMatrix, params: RasParams, threads: usize) -> Result<Self> {
        if params.subdomain_size == 0 {
            return Err(Error::InvalidConfig("RAS subdomain_size must be >= 1"));
        }
        IlutPrecond::validate_params(params.local_ilut)?;

        let n = a.nrows;
        if n == 0 {
            return Ok(Self {
                subdomains: Vec::new(),
                worker_sub_ranges: Vec::new(),
                worker_row_ranges: Vec::new(),
                worker_scratch_ranges: Vec::new(),
                total_nnz: 0,
                scratch_size: 0,
            });
        }

        let nt = threads.max(1);
        let num_subdomains = n.div_ceil(params.subdomain_size).max(nt).min(n);
        let sub_ranges = nnz_row_ranges(&a.row_ptr, num_subdomains);
        let n_subs = sub_ranges.len();
        let n_workers = nt.min(n_subs).max(1);

        // Precompute column degrees once in O(nnz) for hub-column filtering during overlap expansion.
        let mut col_deg = vec![0usize; n];
        for &c in &a.col_idx {
            col_deg[c as usize] += 1;
        }
        let avg_row_nnz = (a.nnz() as f64) / (n as f64);
        let hub_thresh = ((16.0 * avg_row_nnz).ceil() as usize).max(64);

        // Ensure local ILUTP always rescues near-zero pivots inside RAS subdomains.
        let mut local_params = params.local_ilut;
        if local_params.pivot_shift == 0.0 {
            local_params.pivot_shift = 1.0e-12;
        }

        let mut worker_sub_ranges = Vec::with_capacity(n_workers);
        for w in 0..n_workers {
            let s0 = (n_subs * w) / n_workers;
            let s1 = (n_subs * (w + 1)) / n_workers;
            if s0 < s1 {
                worker_sub_ranges.push((s0, s1));
            }
        }

        let sub_ranges_ref = &sub_ranges;
        let col_deg_ref = &col_deg;
        let grouped: Vec<Result<Vec<RasSubdomain>>> = par_map_ranges(&worker_sub_ranges, |s0, s1| {
            let mut local_subs = Vec::with_capacity(s1 - s0);
            for &(r0, r1) in &sub_ranges_ref[s0..s1] {
                local_subs.push(build_subdomain(a, r0, r1, params.overlap, hub_thresh, col_deg_ref, local_params)?);
            }
            Ok(local_subs)
        });

        let mut subdomains = Vec::with_capacity(n_subs);
        for grp in grouped {
            subdomains.extend(grp?);
        }

        let mut total_nnz = 0usize;
        for sub in &subdomains {
            total_nnz += sub.ilut.nnz();
        }

        // Precompute worker interior row ranges and disjoint per-worker scratch regions.
        let mut worker_row_ranges = Vec::with_capacity(worker_sub_ranges.len());
        let mut worker_scratch_ranges = Vec::with_capacity(worker_sub_ranges.len());
        let mut scratch_cursor = 0usize;
        for &(s0, s1) in &worker_sub_ranges {
            let group_r0 = subdomains[s0].r0;
            let group_r1 = subdomains[s1 - 1].r1;
            worker_row_ranges.push((group_r0, group_r1));

            let max_m = subdomains[s0..s1].iter().map(RasSubdomain::local_dim).max().unwrap_or(0);
            let w_len = 3 * max_m;
            worker_scratch_ranges.push((scratch_cursor, scratch_cursor + w_len));
            scratch_cursor += w_len;
        }

        Ok(Self {
            subdomains,
            worker_sub_ranges,
            worker_row_ranges,
            worker_scratch_ranges,
            total_nnz,
            scratch_size: scratch_cursor,
        })
    }
}

fn build_subdomain(
    a: &CsrMatrix,
    r0: usize,
    r1: usize,
    overlap: usize,
    hub_thresh: usize,
    col_deg: &[usize],
    local_params: IlutParams,
) -> Result<RasSubdomain> {
    let interior = r1 - r0;
    let max_ext = interior;
    let mut ext_nodes: Vec<usize> = Vec::new();

    if overlap > 0 && max_ext > 0 {
        let mut frontier: Vec<usize> = (r0..r1).collect();
        let mut candidates: Vec<usize> = Vec::new();

        for _hop in 0..overlap {
            if frontier.is_empty() || ext_nodes.len() >= max_ext {
                break;
            }
            candidates.clear();
            for &u in &frontier {
                for &c_u32 in &a.col_idx[a.row_ptr[u]..a.row_ptr[u + 1]] {
                    let c = c_u32 as usize;
                    if c < r0 || c >= r1 {
                        candidates.push(c);
                    }
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
            // Exclude nodes already present in ext_nodes.
            candidates.retain(|c| ext_nodes.binary_search(c).is_err());
            if candidates.is_empty() {
                break;
            }

            let remaining = max_ext - ext_nodes.len();
            if candidates.len() > remaining {
                // Skip ultra-dense global hub columns when boundary would exceed interior size.
                let mut filtered: Vec<usize> = candidates
                    .iter()
                    .copied()
                    .filter(|&c| {
                        let rdeg = a.row_ptr[c + 1] - a.row_ptr[c];
                        rdeg.max(col_deg[c]) <= hub_thresh
                    })
                    .collect();
                if filtered.len() > remaining {
                    filtered.sort_unstable_by_key(|&c| ((a.row_ptr[c + 1] - a.row_ptr[c]).max(col_deg[c]), c));
                    filtered.truncate(remaining);
                }
                candidates = filtered;
            }

            if candidates.is_empty() {
                break;
            }
            frontier = candidates.clone();
            ext_nodes.extend_from_slice(&candidates);
            ext_nodes.sort_unstable();
        }
    }

    // Extract local m_p x m_p CSR matrix A_p with interior rows 0..interior followed by ext_nodes.
    let m_p = interior + ext_nodes.len();
    let mut row_ptr = Vec::with_capacity(m_p + 1);
    let mut col_idx: Vec<u32> = Vec::with_capacity(m_p * 8);
    let mut values: Vec<f64> = Vec::with_capacity(m_p * 8);
    let mut row_buf: Vec<(u32, f64)> = Vec::new();
    row_ptr.push(0);

    for local_r in 0..m_p {
        let g_r = if local_r < interior {
            r0 + local_r
        } else {
            ext_nodes[local_r - interior]
        };
        let start = a.row_ptr[g_r];
        let end = a.row_ptr[g_r + 1];
        row_buf.clear();
        for k in start..end {
            let c = a.col_idx[k] as usize;
            let local_c = if c >= r0 && c < r1 {
                Some(c - r0)
            } else if !ext_nodes.is_empty() {
                ext_nodes.binary_search(&c).ok().map(|pos| interior + pos)
            } else {
                None
            };
            if let Some(lc) = local_c {
                row_buf.push((lc as u32, a.values[k]));
            }
        }
        row_buf.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in &row_buf {
            col_idx.push(c);
            values.push(v);
        }
        row_ptr.push(col_idx.len());
    }

    let local_a = CsrMatrix {
        nrows: m_p,
        ncols: m_p,
        row_ptr,
        col_idx,
        values,
    };
    let ilut = IlutPrecond::setup(&local_a, local_params)?;

    Ok(RasSubdomain { r0, r1, ext_nodes, ilut })
}

#[inline]
fn apply_worker_subdomains(a: &CsrMatrix, subdomains: &[RasSubdomain], group_r0: usize, r: &[f64], z_chunk: &mut [f64], w_scratch: &mut [f64]) {
    for sub in subdomains {
        let interior = sub.r1 - sub.r0;
        let m_p = interior + sub.ext_nodes.len();
        let (local_r, rest) = w_scratch.split_at_mut(m_p);
        let (local_z, rest) = rest.split_at_mut(m_p);
        let local_ilut_scratch = &mut rest[..m_p];

        // Gather interior + overlap entries of r.
        local_r[..interior].copy_from_slice(&r[sub.r0..sub.r1]);
        for (k, &g_idx) in sub.ext_nodes.iter().enumerate() {
            local_r[interior + k] = r[g_idx];
        }

        // Local overlapped solve L_p U_p local_z = local_r.
        sub.ilut.apply(a, local_r, local_z, local_ilut_scratch, 1);

        // Restrict: write strictly the interior entries into z.
        let dst_off = sub.r0 - group_r0;
        z_chunk[dst_off..dst_off + interior].copy_from_slice(&local_z[..interior]);
    }
}

impl PrecondOp for RasPrecond {
    fn apply(&self, a: &CsrMatrix, r: &[f64], z: &mut [f64], scratch: &mut [f64], threads: usize) {
        if self.subdomains.is_empty() {
            return;
        }
        if threads <= 1 || self.worker_row_ranges.len() <= 1 {
            for (w_idx, &(s0, s1)) in self.worker_sub_ranges.iter().enumerate() {
                let (gr0, gr1) = self.worker_row_ranges[w_idx];
                let (sc0, sc1) = self.worker_scratch_ranges[w_idx];
                apply_worker_subdomains(a, &self.subdomains[s0..s1], gr0, r, &mut z[gr0..gr1], &mut scratch[sc0..sc1]);
            }
            return;
        }

        let subdomains = &self.subdomains;
        let worker_sub_ranges = &self.worker_sub_ranges;
        let _ = par_chunks_mut2_map(
            z,
            &self.worker_row_ranges,
            scratch,
            &self.worker_scratch_ranges,
            |w_idx, group_r0, _group_r1, z_chunk, w_scratch| {
                let (s0, s1) = worker_sub_ranges[w_idx];
                apply_worker_subdomains(a, &subdomains[s0..s1], group_r0, r, z_chunk, w_scratch);
            },
        );
    }

    #[inline]
    fn nnz(&self) -> usize {
        self.total_nnz
    }

    #[inline]
    fn scratch_len(&self) -> usize {
        self.scratch_size
    }
}
