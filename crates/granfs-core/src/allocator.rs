use crate::error::{FsError, FsResult};
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug)]
struct RefRun {
    len: u64,
    refcount: u32,
}

struct AllocGroup {
    start_block: u64,
    total_blocks: u64,
    free_blocks: u64,
    /// Free extents indexed by start block -> length (for O(log N) neighbor coalescing).
    free_by_offset: BTreeMap<u64, u64>,
    /// Free extents indexed by (length, start_block) (for O(log N) best-fit contiguous allocation).
    free_by_len: BTreeSet<(u64, u64)>,
    /// Allocated physical block runs with CoW reference counts (supports O(log N) sub-range splitting!).
    ref_runs: BTreeMap<u64, RefRun>,
}

impl AllocGroup {
    fn new(start_block: u64, total_blocks: u64) -> Self {
        let mut free_by_offset = BTreeMap::new();
        let mut free_by_len = BTreeSet::new();
        if total_blocks > 0 {
            free_by_offset.insert(start_block, total_blocks);
            free_by_len.insert((total_blocks, start_block));
        }
        Self {
            start_block,
            total_blocks,
            free_blocks: total_blocks,
            free_by_offset,
            free_by_len,
            ref_runs: BTreeMap::new(),
        }
    }

    fn reset_empty(&mut self) {
        self.free_by_offset.clear();
        self.free_by_len.clear();
        self.ref_runs.clear();
        self.free_blocks = self.total_blocks;
        if self.total_blocks > 0 {
            self.free_by_offset.insert(self.start_block, self.total_blocks);
            self.free_by_len.insert((self.total_blocks, self.start_block));
        }
    }

    /// Allocate `count` contiguous blocks (best-fit) with initial refcount = 1.
    fn alloc_contiguous(&mut self, count: u64) -> Option<u64> {
        if count == 0 || self.free_blocks < count {
            return None;
        }
        let &(ext_len, ext_start) = self.free_by_len.range((count, 0)..).next()?;
        self.free_by_len.remove(&(ext_len, ext_start));
        self.free_by_offset.remove(&ext_start);

        if ext_len > count {
            let rem_start = ext_start + count;
            let rem_len = ext_len - count;
            self.free_by_offset.insert(rem_start, rem_len);
            self.free_by_len.insert((rem_len, rem_start));
        }

        self.free_blocks -= count;
        self.ref_runs.insert(
            ext_start,
            RefRun {
                len: count,
                refcount: 1,
            },
        );
        Some(ext_start)
    }

    /// Remove `[start .. start + count)` from the free list (used when rebuilding state on mount).
    fn mark_allocated_from_free(&mut self, start: u64, count: u64) {
        let mut cur = start;
        let end = start + count;
        while cur < end {
            if let Some((&f_start, &f_len)) = self.free_by_offset.range(..=cur).next_back() {
                let f_end = f_start + f_len;
                if f_end > cur {
                    let take_end = end.min(f_end);
                    self.free_by_offset.remove(&f_start);
                    self.free_by_len.remove(&(f_len, f_start));

                    if f_start < cur {
                        let left_len = cur - f_start;
                        self.free_by_offset.insert(f_start, left_len);
                        self.free_by_len.insert((left_len, f_start));
                    }
                    if take_end < f_end {
                        let right_len = f_end - take_end;
                        self.free_by_offset.insert(take_end, right_len);
                        self.free_by_len.insert((right_len, take_end));
                    }
                    self.free_blocks -= take_end - cur;
                    cur = take_end;
                    continue;
                }
            }
            // Already allocated (e.g. shared extent refcount > 1); advance past current ref run or 1 block.
            if let Some((&r_start, &run)) = self.ref_runs.range(..=cur).next_back() {
                let r_end = r_start + run.len;
                if r_end > cur {
                    cur = end.min(r_end);
                    continue;
                }
            }
            cur += 1;
        }
    }

    /// Return `[start .. start + count)` to free trees, coalescing with adjacent free runs.
    fn free_range_raw(&mut self, mut start: u64, mut count: u64) {
        if count == 0 {
            return;
        }
        self.free_blocks += count;

        // Coalesce with preceding free extent.
        if let Some((&prev_start, &prev_len)) = self.free_by_offset.range(..start).next_back() {
            if prev_start + prev_len == start {
                self.free_by_offset.remove(&prev_start);
                self.free_by_len.remove(&(prev_len, prev_start));
                start = prev_start;
                count += prev_len;
            }
        }

        // Coalesce with following free extent.
        let end = start + count;
        if let Some(&next_len) = self.free_by_offset.get(&end) {
            self.free_by_offset.remove(&end);
            self.free_by_len.remove(&(next_len, end));
            count += next_len;
        }

        self.free_by_offset.insert(start, count);
        self.free_by_len.insert((count, start));
    }

    /// Ensure any existing `RefRun` overlapping `split_at` is split cleanly at `split_at`.
    fn split_ref_at(&mut self, split_at: u64) {
        if let Some((&r_start, &run)) = self.ref_runs.range(..split_at).next_back() {
            let r_end = r_start + run.len;
            if r_end > split_at {
                let left_len = split_at - r_start;
                let right_len = r_end - split_at;
                self.ref_runs.insert(
                    r_start,
                    RefRun {
                        len: left_len,
                        refcount: run.refcount,
                    },
                );
                self.ref_runs.insert(
                    split_at,
                    RefRun {
                        len: right_len,
                        refcount: run.refcount,
                    },
                );
            }
        }
    }

    /// Increment refcount across `[start .. start + count)`.
    /// Also supports mount-time reconstruction where runs may not exist yet in `ref_runs`.
    fn inc_ref_range(&mut self, start: u64, count: u64, mark_from_free: bool) {
        if count == 0 {
            return;
        }
        let end = start + count;
        if mark_from_free {
            self.mark_allocated_from_free(start, count);
        }
        self.split_ref_at(start);
        self.split_ref_at(end);

        let mut cur = start;
        while cur < end {
            if let Some(&run) = self.ref_runs.get(&cur) {
                let seg_end = (cur + run.len).min(end);
                let seg_len = seg_end - cur;
                self.ref_runs.insert(
                    cur,
                    RefRun {
                        len: seg_len,
                        refcount: run.refcount.saturating_add(1),
                    },
                );
                cur = seg_end;
            } else {
                let next_key = self
                    .ref_runs
                    .range(cur..end)
                    .next()
                    .map(|(&k, _)| k)
                    .unwrap_or(end);
                let seg_len = next_key - cur;
                self.ref_runs.insert(
                    cur,
                    RefRun {
                        len: seg_len,
                        refcount: 1,
                    },
                );
                cur = next_key;
            }
        }
    }

    /// Check whether every block in `[start .. start + count)` is exclusively owned (`refcount == 1`).
    fn is_exclusive_range(&self, start: u64, count: u64) -> bool {
        if count == 0 {
            return true;
        }
        let end = start + count;
        let mut cur = start;
        while cur < end {
            let Some((&r_start, &run)) = self.ref_runs.range(..=cur).next_back() else {
                return false;
            };
            let r_end = r_start + run.len;
            if r_end <= cur || run.refcount != 1 {
                return false;
            }
            cur = end.min(r_end);
        }
        true
    }

    /// Decrement refcount across `[start .. start + count)`.
    /// Any sub-range whose refcount reaches 0 is immediately freed and returned for optional TRIM.
    fn dec_ref_range(&mut self, start: u64, count: u64) -> Vec<(u64, u64)> {
        let mut freed = Vec::new();
        if count == 0 {
            return freed;
        }
        let end = start + count;
        self.split_ref_at(start);
        self.split_ref_at(end);

        let keys: Vec<u64> = self
            .ref_runs
            .range(start..end)
            .map(|(&k, _)| k)
            .collect();

        for k in keys {
            if let Some(mut run) = self.ref_runs.remove(&k) {
                if run.refcount <= 1 {
                    self.free_range_raw(k, run.len);
                    freed.push((k, run.len));
                } else {
                    run.refcount -= 1;
                    self.ref_runs.insert(k, run);
                }
            }
        }
        freed
    }
}

/// Sharded Allocation Group extent allocator with CoW refcount range-splitting.
pub struct ExtentAllocator {
    data_start_block: u64,
    total_data_blocks: u64,
    ag_size_blocks: u64,
    groups: Vec<Mutex<AllocGroup>>,
    free_blocks_total: AtomicU64,
}

impl ExtentAllocator {
    pub fn new(data_start_block: u64, total_blocks: u64, num_groups: u32) -> Self {
        let total_data_blocks = total_blocks.saturating_sub(data_start_block);
        let num_groups = (num_groups as usize).clamp(1, 64);
        let ag_size = (total_data_blocks / num_groups as u64).max(1);

        let mut groups = Vec::with_capacity(num_groups);
        let mut cur = data_start_block;
        for i in 0..num_groups {
            let remaining = (data_start_block + total_data_blocks).saturating_sub(cur);
            let len = if i + 1 == num_groups {
                remaining
            } else {
                ag_size.min(remaining)
            };
            groups.push(Mutex::new(AllocGroup::new(cur, len)));
            cur += len;
        }

        Self {
            data_start_block,
            total_data_blocks,
            ag_size_blocks: ag_size,
            groups,
            free_blocks_total: AtomicU64::new(total_data_blocks),
        }
    }

    pub fn reset_empty(&self) {
        for g in &self.groups {
            g.lock().reset_empty();
        }
        self.free_blocks_total
            .store(self.total_data_blocks, Ordering::Relaxed);
    }

    #[inline]
    pub fn total_data_blocks(&self) -> u64 {
        self.total_data_blocks
    }

    #[inline]
    pub fn free_blocks(&self) -> u64 {
        self.free_blocks_total.load(Ordering::Relaxed)
    }

    #[inline]
    fn ag_index_for_block(&self, block: u64) -> usize {
        if block < self.data_start_block {
            return 0;
        }
        let rel = block - self.data_start_block;
        let idx = (rel / self.ag_size_blocks) as usize;
        idx.min(self.groups.len() - 1)
    }

    /// Allocate `count` contiguous 4 KiB blocks, preferring AG `hint % num_groups`.
    pub fn alloc_contiguous(&self, hint: u64, count: u64) -> FsResult<u64> {
        if count == 0 {
            return Err(FsError::InvalidArg("cannot allocate 0 blocks"));
        }
        let n = self.groups.len();
        let start_ag = (hint as usize) % n;
        for i in 0..n {
            let ag = &self.groups[(start_ag + i) % n];
            let mut guard = ag.lock();
            if let Some(blk) = guard.alloc_contiguous(count) {
                self.free_blocks_total.fetch_sub(count, Ordering::Relaxed);
                return Ok(blk);
            }
        }
        Err(FsError::NoSpace)
    }

    /// Check whether every physical block in `[phys_block .. phys_block + count)` has `refcount == 1`
    /// (not shared by any CoW reflink or snapshot — safe for zero-fragmentation in-place overwrite!).
    pub fn is_exclusive(&self, phys_block: u64, count: u64) -> bool {
        if count == 0 {
            return true;
        }
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index_for_block(cur);
            let guard = self.groups[idx].lock();
            let ag_end = guard.start_block + guard.total_blocks;
            let seg_end = end.min(ag_end);
            if !guard.is_exclusive_range(cur, seg_end - cur) {
                return false;
            }
            cur = seg_end;
        }
        true
    }

    /// Increment refcount of `[phys_block .. phys_block + count)`.
    pub fn inc_ref(&self, phys_block: u64, count: u64) {
        self.inc_ref_internal(phys_block, count, false);
    }

    /// Register an existing on-disk extent during mount/recovery (removes from free list + increments refcount).
    pub fn register_existing_extent(&self, phys_block: u64, count: u64) {
        self.inc_ref_internal(phys_block, count, true);
    }

    fn inc_ref_internal(&self, phys_block: u64, count: u64, mark_from_free: bool) {
        if count == 0 {
            return;
        }
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index_for_block(cur);
            let mut guard = self.groups[idx].lock();
            let ag_end = guard.start_block + guard.total_blocks;
            let seg_end = end.min(ag_end);
            let before_free = guard.free_blocks;
            guard.inc_ref_range(cur, seg_end - cur, mark_from_free);
            let delta = before_free.saturating_sub(guard.free_blocks);
            if delta > 0 {
                self.free_blocks_total.fetch_sub(delta, Ordering::Relaxed);
            }
            cur = seg_end;
        }
    }

    /// Decrement refcount of `[phys_block .. phys_block + count)`.
    /// Returns any newly freed physical `(start_block, count)` ranges.
    pub fn dec_ref(&self, phys_block: u64, count: u64) -> Vec<(u64, u64)> {
        let mut freed_all = Vec::new();
        if count == 0 {
            return freed_all;
        }
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index_for_block(cur);
            let mut guard = self.groups[idx].lock();
            let ag_end = guard.start_block + guard.total_blocks;
            let seg_end = end.min(ag_end);
            let before_free = guard.free_blocks;
            let mut freed = guard.dec_ref_range(cur, seg_end - cur);
            let delta = guard.free_blocks.saturating_sub(before_free);
            if delta > 0 {
                self.free_blocks_total.fetch_add(delta, Ordering::Relaxed);
            }
            freed_all.append(&mut freed);
            cur = seg_end;
        }
        freed_all
    }
}
