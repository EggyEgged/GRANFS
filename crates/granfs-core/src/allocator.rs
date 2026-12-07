use crate::error::{FsError, FsResult};
use parking_lot::Mutex;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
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
    /// Quarantined physical runs owned by this AG, min-heap keyed by `(wal_seq, start_block, count)`
    /// for zero per-write heap allocation and O(reaped) draining.
    deferred: BinaryHeap<Reverse<(u64, u64, u64)>>,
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
            deferred: BinaryHeap::new(),
        }
    }

    fn reset_empty(&mut self) {
        self.free_by_offset.clear();
        self.free_by_len.clear();
        self.ref_runs.clear();
        self.deferred.clear();
        self.free_blocks = self.total_blocks;
        if self.total_blocks > 0 {
            self.free_by_offset
                .insert(self.start_block, self.total_blocks);
            self.free_by_len
                .insert((self.total_blocks, self.start_block));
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
    ///
    /// Works on whole free *runs* (O(runs overlapped * log n)), never block by block, so mounting a
    /// volume with huge extents cannot be turned into a CPU-bound hang by crafted metadata. Parts
    /// of the range that are already allocated (shared extents) simply are not in the free tree.
    fn mark_allocated_from_free(&mut self, start: u64, count: u64) {
        let end = start + count;
        let mut hits: Vec<(u64, u64)> = Vec::new();
        if let Some((&f_start, &f_len)) = self.free_by_offset.range(..start).next_back() {
            if f_start + f_len > start {
                hits.push((f_start, f_len));
            }
        }
        for (&f_start, &f_len) in self.free_by_offset.range(start..end) {
            hits.push((f_start, f_len));
        }
        for (f_start, f_len) in hits {
            let f_end = f_start + f_len;
            self.free_by_offset.remove(&f_start);
            self.free_by_len.remove(&(f_len, f_start));
            if f_start < start {
                let left_len = start - f_start;
                self.free_by_offset.insert(f_start, left_len);
                self.free_by_len.insert((left_len, f_start));
            }
            if f_end > end {
                let right_len = f_end - end;
                self.free_by_offset.insert(end, right_len);
                self.free_by_len.insert((right_len, end));
            }
            self.free_blocks -= f_end.min(end) - f_start.max(start);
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
    /// When `defer_seq` is `None`, zero-ref sub-ranges are put straight back on the free lists and
    /// returned. When `defer_seq` is `Some(seq)`, zero-ref sub-ranges are queued inside this AG's
    /// `deferred` map under `seq` (avoiding any extra lock or heap return vector) and the total
    /// newly quarantined block count is returned.
    fn dec_ref_range_internal(
        &mut self,
        start: u64,
        count: u64,
        defer_seq: Option<u64>,
        freed_out: &mut Vec<(u64, u64)>,
    ) -> u64 {
        if count == 0 {
            return 0;
        }
        let end = start + count;
        self.split_ref_at(start);
        self.split_ref_at(end);

        // Common single-run CoW overwrite path avoids any Vec allocation for `keys`.
        let mut stack_keys = [0u64; 8];
        let mut stack_len = 0usize;
        let mut overflow_keys: Option<Vec<u64>> = None;
        for (&k, _) in self.ref_runs.range(start..end) {
            if let Some(ref mut v) = overflow_keys {
                v.push(k);
            } else if stack_len < stack_keys.len() {
                stack_keys[stack_len] = k;
                stack_len += 1;
            } else {
                let mut v = Vec::with_capacity(16);
                v.extend_from_slice(&stack_keys);
                v.push(k);
                overflow_keys = Some(v);
            }
        }
        let keys_slice: &[u64] = match overflow_keys.as_ref() {
            Some(v) => v.as_slice(),
            None => &stack_keys[..stack_len],
        };

        let mut deferred_added = 0u64;
        for &k in keys_slice {
            if let Some(mut run) = self.ref_runs.remove(&k) {
                if run.refcount <= 1 {
                    if let Some(seq) = defer_seq {
                        self.deferred.push(Reverse((seq, k, run.len)));
                        deferred_added += run.len;
                    } else {
                        self.free_range_raw(k, run.len);
                        freed_out.push((k, run.len));
                    }
                } else {
                    run.refcount -= 1;
                    self.ref_runs.insert(k, run);
                }
            }
        }
        deferred_added
    }
}

/// Sharded Allocation Group extent allocator with CoW refcount range-splitting.
pub struct ExtentAllocator {
    data_start_block: u64,
    total_data_blocks: u64,
    ag_size_blocks: u64,
    groups: Vec<Mutex<AllocGroup>>,
    group_min_seq: Vec<AtomicU64>,
    free_blocks_total: AtomicU64,
    deferred_blocks: AtomicU64,
    /// Lowest WAL sequence currently buffered in any AG's `deferred` map (`u64::MAX` if empty).
    global_min_seq: AtomicU64,
    defer_gen: AtomicU64,
    reap_mutex: Mutex<()>,
}

impl ExtentAllocator {
    pub fn new(data_start_block: u64, total_blocks: u64, num_groups: u32) -> Self {
        let total_data_blocks = total_blocks.saturating_sub(data_start_block);
        let num_groups = (num_groups as usize).clamp(1, 64);
        let ag_size = (total_data_blocks / num_groups as u64).max(1);

        let mut groups = Vec::with_capacity(num_groups);
        let mut group_min_seq = Vec::with_capacity(num_groups);
        let mut cur = data_start_block;
        for i in 0..num_groups {
            let remaining = (data_start_block + total_data_blocks).saturating_sub(cur);
            let len = if i + 1 == num_groups {
                remaining
            } else {
                ag_size.min(remaining)
            };
            groups.push(Mutex::new(AllocGroup::new(cur, len)));
            group_min_seq.push(AtomicU64::new(u64::MAX));
            cur += len;
        }

        Self {
            data_start_block,
            total_data_blocks,
            ag_size_blocks: ag_size,
            groups,
            group_min_seq,
            free_blocks_total: AtomicU64::new(total_data_blocks),
            deferred_blocks: AtomicU64::new(0),
            global_min_seq: AtomicU64::new(u64::MAX),
            defer_gen: AtomicU64::new(0),
            reap_mutex: Mutex::new(()),
        }
    }

    pub fn reset_empty(&self) {
        let _reap = self.reap_mutex.lock();
        self.defer_gen.fetch_add(1, Ordering::SeqCst);
        self.global_min_seq.store(u64::MAX, Ordering::Release);
        self.deferred_blocks.store(0, Ordering::Release);
        for (i, g) in self.groups.iter().enumerate() {
            g.lock().reset_empty();
            self.group_min_seq[i].store(u64::MAX, Ordering::Release);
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

    /// Reject any `[phys_block, phys_block + count)` that is not entirely inside the data area.
    /// Metadata (superblocks, WAL, checkpoints) and anything past the end of the device can never
    /// be allocated, referenced or freed through this allocator.
    pub fn check_range(&self, phys_block: u64, count: u64) -> FsResult<()> {
        let data_end = self.data_start_block + self.total_data_blocks;
        match phys_block.checked_add(count) {
            Some(end) if phys_block >= self.data_start_block && end <= data_end => Ok(()),
            _ => Err(FsError::Corrupt(format!(
                "extent [{phys_block}, +{count}) lies outside the data area [{}, {data_end})",
                self.data_start_block
            ))),
        }
    }

    /// Allocation group owning an in-range block (the last group absorbs the remainder).
    #[inline]
    fn ag_index_for_block(&self, block: u64) -> usize {
        let rel = block.saturating_sub(self.data_start_block);
        ((rel / self.ag_size_blocks) as usize).min(self.groups.len() - 1)
    }

    /// Allocate `count` contiguous 4 KiB blocks, preferring AG `hint % num_groups`.
    /// First tries non-blocking `try_lock` across AGs to eliminate contention under parallel writers,
    /// falling back to blocking locks if every AG is momentarily held.
    pub fn alloc_contiguous(&self, hint: u64, count: u64) -> FsResult<u64> {
        if count == 0 {
            return Err(FsError::InvalidArg("cannot allocate 0 blocks"));
        }
        let n = self.groups.len();
        let start_ag = (hint as usize) % n;
        for pass in 0..2 {
            for i in 0..n {
                let ag = &self.groups[(start_ag + i) % n];
                let guard_opt = if pass == 0 {
                    ag.try_lock()
                } else {
                    Some(ag.lock())
                };
                if let Some(mut guard) = guard_opt {
                    if let Some(blk) = guard.alloc_contiguous(count) {
                        self.free_blocks_total.fetch_sub(count, Ordering::Relaxed);
                        return Ok(blk);
                    }
                }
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
        if self.check_range(phys_block, count).is_err() {
            return false;
        }
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index_for_block(cur);
            let guard = self.groups[idx].lock();
            let ag_end = guard.start_block + guard.total_blocks;
            let seg_end = end.min(ag_end);
            if seg_end <= cur || !guard.is_exclusive_range(cur, seg_end - cur) {
                return false;
            }
            cur = seg_end;
        }
        true
    }

    /// Increment refcount of `[phys_block .. phys_block + count)`.
    ///
    /// Fails (without side effects) if the range is not entirely inside the data area.
    pub fn inc_ref(&self, phys_block: u64, count: u64) -> FsResult<()> {
        self.inc_ref_internal(phys_block, count, false)
    }

    /// Register an existing on-disk extent during mount/recovery (removes from free list + increments refcount).
    pub fn register_existing_extent(&self, phys_block: u64, count: u64) -> FsResult<()> {
        self.inc_ref_internal(phys_block, count, true)
    }

    fn inc_ref_internal(&self, phys_block: u64, count: u64, mark_from_free: bool) -> FsResult<()> {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index_for_block(cur);
            let mut guard = self.groups[idx].lock();
            let ag_end = guard.start_block + guard.total_blocks;
            let seg_end = end.min(ag_end);
            if seg_end <= cur {
                return Err(FsError::Corrupt("allocator range does not advance".into()));
            }
            let before_free = guard.free_blocks;
            guard.inc_ref_range(cur, seg_end - cur, mark_from_free);
            let delta = before_free.saturating_sub(guard.free_blocks);
            if delta > 0 {
                self.free_blocks_total.fetch_sub(delta, Ordering::Relaxed);
            }
            cur = seg_end;
        }
        Ok(())
    }

    /// Number of blocks currently quarantined by `dec_ref_deferred`.
    #[inline]
    pub fn deferred_blocks(&self) -> u64 {
        self.deferred_blocks.load(Ordering::Relaxed)
    }

    /// Like `dec_ref`, but blocks whose refcount reaches zero are quarantined instead of being
    /// returned to the free lists. `seq` is the WAL sequence number of the record that dropped the
    /// reference; the blocks stay unavailable until `release_deferred(durable >= seq)`.
    ///
    /// This is what makes "free then reuse" crash-safe: until the record is durable, the previous
    /// checkpoint + WAL still describe the old extent, so its blocks must not be overwritten.
    pub fn dec_ref_deferred(&self, phys_block: u64, count: u64, seq: u64) -> FsResult<()> {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        let mut scratch = Vec::new();
        while cur < end {
            let idx = self.ag_index_for_block(cur);
            let mut guard = self.groups[idx].lock();
            let ag_end = guard.start_block + guard.total_blocks;
            let seg_end = end.min(ag_end);
            if seg_end <= cur {
                return Err(FsError::Corrupt("allocator range does not advance".into()));
            }
            let added = guard.dec_ref_range_internal(cur, seg_end - cur, Some(seq), &mut scratch);
            if added > 0 {
                // Bump defer_gen while still holding `groups[idx].lock()` so any concurrent
                // `release_deferred` scan either observes this entry under lock or sees the
                // updated `defer_gen` afterwards and refuses to advance `global_min_seq`.
                self.defer_gen.fetch_add(1, Ordering::SeqCst);
                self.group_min_seq[idx].fetch_min(seq, Ordering::SeqCst);
                self.global_min_seq.fetch_min(seq, Ordering::SeqCst);
                self.deferred_blocks.fetch_add(added, Ordering::Release);
            }
            cur = seg_end;
        }
        Ok(())
    }

    /// Return every quarantined run whose `seq <= durable_seq` to the free lists.
    /// Returns the released `(start_block, count)` runs (for optional TRIM).
    ///
    /// Lock-free O(1) fast path when nothing in `deferred` is durable yet.
    pub fn release_deferred(&self, durable_seq: u64) -> Vec<(u64, u64)> {
        if self.deferred_blocks.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let observed = self.global_min_seq.load(Ordering::Acquire);
        if observed == u64::MAX || durable_seq < observed {
            return Vec::new();
        }

        let _reap = self.reap_mutex.lock();
        let observed = self.global_min_seq.load(Ordering::Acquire);
        if observed == u64::MAX || durable_seq < observed {
            return Vec::new();
        }
        let gen_before = self.defer_gen.load(Ordering::SeqCst);

        let mut ready = Vec::new();
        let mut next_global = u64::MAX;
        for idx in 0..self.groups.len() {
            let gmin = self.group_min_seq[idx].load(Ordering::Acquire);
            if gmin <= durable_seq {
                let mut guard = self.groups[idx].lock();
                let mut freed_cnt = 0u64;
                while let Some(&Reverse((seq, start, n))) = guard.deferred.peek() {
                    if seq <= durable_seq {
                        guard.deferred.pop();
                        guard.free_range_raw(start, n);
                        ready.push((start, n));
                        freed_cnt += n;
                    } else {
                        break;
                    }
                }
                if freed_cnt > 0 {
                    self.free_blocks_total
                        .fetch_add(freed_cnt, Ordering::Relaxed);
                    self.deferred_blocks.fetch_sub(freed_cnt, Ordering::Release);
                }
                let new_gmin = guard
                    .deferred
                    .peek()
                    .map(|&Reverse((seq, _, _))| seq)
                    .unwrap_or(u64::MAX);
                self.group_min_seq[idx].store(new_gmin, Ordering::Release);
                next_global = next_global.min(new_gmin);
            } else {
                next_global = next_global.min(gmin);
            }
        }
        if self.defer_gen.load(Ordering::SeqCst) == gen_before {
            let _ = self.global_min_seq.compare_exchange(
                observed,
                next_global,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        ready
    }

    /// Decrement refcount of `[phys_block .. phys_block + count)`.
    /// Returns any newly freed physical `(start_block, count)` ranges (freed immediately).
    ///
    /// Only use this for blocks that were never referenced by durable metadata (rollback of a
    /// failed allocation); everything else must go through `dec_ref_deferred`.
    pub fn dec_ref(&self, phys_block: u64, count: u64) -> FsResult<Vec<(u64, u64)>> {
        let mut freed_all = Vec::new();
        if count == 0 {
            return Ok(freed_all);
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index_for_block(cur);
            let mut guard = self.groups[idx].lock();
            let ag_end = guard.start_block + guard.total_blocks;
            let seg_end = end.min(ag_end);
            if seg_end <= cur {
                return Err(FsError::Corrupt("allocator range does not advance".into()));
            }
            let before_free = guard.free_blocks;
            let _ = guard.dec_ref_range_internal(cur, seg_end - cur, None, &mut freed_all);
            let delta = guard.free_blocks.saturating_sub(before_free);
            if delta > 0 {
                self.free_blocks_total.fetch_add(delta, Ordering::Relaxed);
            }
            cur = seg_end;
        }
        Ok(freed_all)
    }
}
