//! Zero-dependency, deterministic multithreading helpers built on [`std::thread::scope`].
//!
//! On `wasm32` targets every helper degrades cleanly to single-threaded execution without
//! spawning threads.

/// Default upper bound for automatic thread selection (`num_threads == 0`).
///
/// Sparse iterative kernels are primarily DRAM-bandwidth-bound, so capping automatic
/// parallelism avoids oversubscription and synchronization overhead on high-core-count CPUs
/// while still saturating memory channels. Callers can pass an explicit `num_threads` on
/// [`super::Config`] to override this cap.
#[cfg(not(target_arch = "wasm32"))]
const AUTO_MAX_THREADS: usize = 8;

/// Minimum matrix nonzeros required before spawning worker threads.
#[cfg(not(target_arch = "wasm32"))]
const MIN_PAR_NNZ: usize = 65_536;

/// Target minimum nonzeros per worker thread.
#[cfg(not(target_arch = "wasm32"))]
const MIN_PAR_NNZ_PER_THREAD: usize = 32_768;

/// Minimum vector length required before spawning worker threads for vector kernels.
#[cfg(not(target_arch = "wasm32"))]
const MIN_PAR_VEC: usize = 65_536;

/// Resolves the requested thread count (`0` = automatic) into a concrete positive thread count.
#[inline]
pub(crate) fn resolve_threads(requested: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = requested;
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if requested == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(AUTO_MAX_THREADS)
        } else {
            requested
        }
    }
}

/// Returns the effective thread count for a sparse matrix kernel with `nnz` nonzeros.
#[inline]
pub(crate) fn effective_threads_for_nnz(nnz: usize, threads: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (nnz, threads);
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if threads <= 1 || nnz < MIN_PAR_NNZ {
            1
        } else {
            (nnz / MIN_PAR_NNZ_PER_THREAD).clamp(1, threads)
        }
    }
}

/// Returns the effective thread count for a dense vector kernel of length `len`.
#[inline]
pub(crate) fn effective_threads_for_len(len: usize, threads: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (len, threads);
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if threads <= 1 || len < MIN_PAR_VEC {
            1
        } else {
            (len / (MIN_PAR_VEC / 2)).clamp(1, threads)
        }
    }
}

/// Partitions `0..nrows` into up to `max_chunks` contiguous non-empty row ranges balanced by
/// CSR nonzeros (`row_ptr`).
pub(crate) fn nnz_row_ranges(row_ptr: &[usize], max_chunks: usize) -> Vec<(usize, usize)> {
    let nrows = row_ptr.len().saturating_sub(1);
    if nrows == 0 {
        return Vec::new();
    }
    let chunks = max_chunks.max(1).min(nrows);
    let total_nnz = row_ptr[nrows];
    if chunks == 1 || total_nnz == 0 {
        return vec![(0, nrows)];
    }

    let mut ranges = Vec::with_capacity(chunks);
    let mut start = 0usize;
    for t in 1..chunks {
        let target_nnz = (total_nnz * t) / chunks;
        let mut end = row_ptr.partition_point(|&p| p < target_nnz);
        if end > nrows {
            end = nrows;
        }
        if end > start {
            ranges.push((start, end));
            start = end;
        }
    }
    if start < nrows {
        ranges.push((start, nrows));
    }
    ranges
}

/// Partitions `0..nrows` into up to `max_chunks` contiguous non-empty row ranges balanced by
/// CSR nonzeros (`row_ptr`) while keeping every split aligned to `block_size` boundaries.
pub(crate) fn nnz_block_row_ranges(row_ptr: &[usize], block_size: usize, max_chunks: usize) -> Vec<(usize, usize)> {
    let nrows = row_ptr.len().saturating_sub(1);
    if nrows == 0 {
        return Vec::new();
    }
    let bs = block_size.max(1);
    if bs == 1 || nrows % bs != 0 {
        return nnz_row_ranges(row_ptr, max_chunks);
    }
    let n_blocks = nrows / bs;
    let chunks = max_chunks.max(1).min(n_blocks);
    let total_nnz = row_ptr[nrows];
    if chunks == 1 || total_nnz == 0 {
        return vec![(0, nrows)];
    }

    let mut ranges = Vec::with_capacity(chunks);
    let mut start = 0usize;
    for t in 1..chunks {
        let target_nnz = (total_nnz * t) / chunks;
        let raw_end = row_ptr.partition_point(|&p| p < target_nnz).min(nrows);
        // Round to nearest block boundary >= start + bs (if possible).
        let mut end = ((raw_end + bs / 2) / bs) * bs;
        if end <= start {
            end = (start + bs).min(nrows);
        }
        if end > nrows {
            end = nrows;
        }
        if end > start {
            ranges.push((start, end));
            start = end;
        }
        if start >= nrows {
            break;
        }
    }
    if start < nrows {
        ranges.push((start, nrows));
    }
    ranges
}

/// Partitions `0..len` into up to `max_chunks` contiguous ranges aligned to `align` (except
/// possibly the final range if `len` is not a multiple of `align`).
pub(crate) fn aligned_ranges(len: usize, max_chunks: usize, align: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let step = align.max(1);
    let n_blocks = len.div_ceil(step);
    let chunks = max_chunks.max(1).min(n_blocks);
    let mut ranges = Vec::with_capacity(chunks);
    for t in 0..chunks {
        let b0 = (n_blocks * t) / chunks;
        let b1 = (n_blocks * (t + 1)) / chunks;
        let r0 = (b0 * step).min(len);
        let r1 = (b1 * step).min(len);
        if r0 < r1 {
            ranges.push((r0, r1));
        }
    }
    ranges
}

/// Executes `f(chunk_idx, r0, r1, slice_chunk)` across disjoint mutable sub-slices defined by
/// contiguous, ordered `ranges` covering `0..slice.len()`.
///
/// Chunk `0` runs on the calling thread; chunks `1..k` run in parallel via [`std::thread::scope`].
pub(crate) fn par_chunks_mut_ranges<T, F>(slice: &mut [T], ranges: &[(usize, usize)], f: F)
where
    T: Send,
    F: Fn(usize, usize, usize, &mut [T]) + Sync,
{
    if ranges.is_empty() {
        return;
    }
    if ranges.len() == 1 {
        let (r0, r1) = ranges[0];
        f(0, r0, r1, &mut slice[r0..r1]);
        return;
    }

    #[cfg(target_arch = "wasm32")]
    {
        for (idx, &(r0, r1)) in ranges.iter().enumerate() {
            f(idx, r0, r1, &mut slice[r0..r1]);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut pieces: Vec<(usize, usize, usize, &mut [T])> = Vec::with_capacity(ranges.len());
        let mut cursor = 0usize;
        let mut rest = slice;
        for (idx, &(r0, r1)) in ranges.iter().enumerate() {
            debug_assert!(r0 >= cursor && r1 >= r0);
            let (_, after_gap) = rest.split_at_mut(r0 - cursor);
            let (chunk, tail) = after_gap.split_at_mut(r1 - r0);
            pieces.push((idx, r0, r1, chunk));
            cursor = r1;
            rest = tail;
        }

        let mut iter = pieces.into_iter();
        let first = iter.next().unwrap();
        let f_ref = &f;
        std::thread::scope(|s| {
            for (idx, r0, r1, chunk) in iter {
                s.spawn(move || f_ref(idx, r0, r1, chunk));
            }
            f_ref(first.0, first.1, first.2, first.3);
        });
    }
}

/// Executes `f(chunk_idx, r0, r1, chunk_a, chunk_b)` across disjoint mutable sub-slices of two
/// buffers (`slice_a` indexed by `ranges_a` and `slice_b` indexed by `ranges_b`) in parallel via
/// [`std::thread::scope`], returning per-chunk results in deterministic order.
pub(crate) fn par_chunks_mut2_map<T, U, R, F>(
    slice_a: &mut [T],
    ranges_a: &[(usize, usize)],
    slice_b: &mut [U],
    ranges_b: &[(usize, usize)],
    f: F,
) -> Vec<R>
where
    T: Send,
    U: Send,
    R: Send,
    F: Fn(usize, usize, usize, &mut [T], &mut [U]) -> R + Sync,
{
    debug_assert_eq!(ranges_a.len(), ranges_b.len());
    if ranges_a.is_empty() {
        return Vec::new();
    }
    if ranges_a.len() == 1 {
        let (a0, a1) = ranges_a[0];
        let (b0, b1) = ranges_b[0];
        return vec![f(0, a0, a1, &mut slice_a[a0..a1], &mut slice_b[b0..b1])];
    }

    #[cfg(target_arch = "wasm32")]
    {
        ranges_a
            .iter()
            .zip(ranges_b.iter())
            .enumerate()
            .map(|(idx, (&(a0, a1), &(b0, b1)))| f(idx, a0, a1, &mut slice_a[a0..a1], &mut slice_b[b0..b1]))
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut pieces: Vec<(usize, usize, usize, &mut [T], &mut [U])> = Vec::with_capacity(ranges_a.len());
        let mut cur_a = 0usize;
        let mut cur_b = 0usize;
        let mut rest_a = slice_a;
        let mut rest_b = slice_b;
        for (idx, (&(a0, a1), &(b0, b1))) in ranges_a.iter().zip(ranges_b.iter()).enumerate() {
            debug_assert!(a0 >= cur_a && a1 >= a0);
            debug_assert!(b0 >= cur_b && b1 >= b0);
            let (_, after_a) = rest_a.split_at_mut(a0 - cur_a);
            let (chunk_a, tail_a) = after_a.split_at_mut(a1 - a0);
            let (_, after_b) = rest_b.split_at_mut(b0 - cur_b);
            let (chunk_b, tail_b) = after_b.split_at_mut(b1 - b0);
            pieces.push((idx, a0, a1, chunk_a, chunk_b));
            cur_a = a1;
            cur_b = b1;
            rest_a = tail_a;
            rest_b = tail_b;
        }

        let mut iter = pieces.into_iter();
        let first = iter.next().unwrap();
        let f_ref = &f;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(ranges_a.len() - 1);
            for (idx, a0, a1, chunk_a, chunk_b) in iter {
                handles.push(s.spawn(move || f_ref(idx, a0, a1, chunk_a, chunk_b)));
            }
            let first_res = f_ref(first.0, first.1, first.2, first.3, first.4);
            let mut out = Vec::with_capacity(ranges_a.len());
            out.push(first_res);
            for h in handles {
                out.push(h.join().expect("scoped worker thread panicked"));
            }
            out
        })
    }
}

/// Evaluates `f(r0, r1)` for every range in `ranges` in parallel via [`std::thread::scope`] and
/// returns the results in the exact order of `ranges`.
pub(crate) fn par_map_ranges<R, F>(ranges: &[(usize, usize)], f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize, usize) -> R + Sync,
{
    if ranges.is_empty() {
        return Vec::new();
    }
    if ranges.len() == 1 {
        let (r0, r1) = ranges[0];
        return vec![f(r0, r1)];
    }

    #[cfg(target_arch = "wasm32")]
    {
        ranges.iter().map(|&(r0, r1)| f(r0, r1)).collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let (first_r0, first_r1) = ranges[0];
        let f_ref = &f;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(ranges.len() - 1);
            for &(r0, r1) in &ranges[1..] {
                handles.push(s.spawn(move || f_ref(r0, r1)));
            }
            let first_res = f_ref(first_r0, first_r1);
            let mut out = Vec::with_capacity(ranges.len());
            out.push(first_res);
            for h in handles {
                out.push(h.join().expect("scoped worker thread panicked"));
            }
            out
        })
    }
}
