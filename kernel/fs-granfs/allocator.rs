// SPDX-License-Identifier: GPL-2.0
//! Sharded per-AG contiguous extent allocator with split-capable CoW refcounts
//! and H1 crash-safe deferred block reclamation keyed by WAL sequence number.

use crate::format::{kvec_insert, NofsGuard, BLOCK_SIZE_U64};
use crate::wal::KernelWal;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU64, Ordering};
use kernel::alloc::KVec;
use kernel::bindings;
use kernel::prelude::*;

#[derive(Clone, Copy)]
struct FreeRun {
    start: u64,
    len: u64,
}

#[derive(Clone, Copy)]
struct RefRun {
    start: u64,
    len: u64,
    refcount: u32,
}

struct AllocGroupInner {
    start_block: u64,
    total_blocks: u64,
    free_blocks: u64,
    /// Sorted by `start` for O(log N) binary-search coalescing.
    free_runs: KVec<FreeRun>,
    /// Sorted by `start` for O(log N) CoW refcount lookup/split/merge!
    ref_runs: KVec<RefRun>,
    /// Binary min-heap of quarantined runs `(wal_seq, start_block, count)` (H1).
    deferred: KVec<(u64, u64, u64)>,
}

impl AllocGroupInner {
    fn new(start_block: u64, total_blocks: u64) -> Result<Self> {
        let mut free_runs = KVec::with_capacity(64, GFP_KERNEL)?;
        if total_blocks > 0 {
            free_runs.push(
                FreeRun {
                    start: start_block,
                    len: total_blocks,
                },
                GFP_KERNEL,
            )?;
        }
        let ref_runs = KVec::with_capacity(64, GFP_KERNEL)?;
        let deferred = KVec::with_capacity(64, GFP_KERNEL)?;
        Ok(Self {
            start_block,
            total_blocks,
            free_blocks: total_blocks,
            free_runs,
            ref_runs,
            deferred,
        })
    }

    #[inline]
    fn heap_peek(&self) -> Option<(u64, u64, u64)> {
        self.deferred.first().copied()
    }

    fn heap_push(&mut self, item: (u64, u64, u64)) -> Result {
        self.deferred.push(item, GFP_KERNEL)?;
        let mut i = self.deferred.len() - 1;
        while i > 0 {
            let p = (i - 1) / 2;
            if self.deferred[i].0 < self.deferred[p].0 {
                self.deferred.swap(i, p);
                i = p;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn heap_pop(&mut self) -> Option<(u64, u64, u64)> {
        if self.deferred.is_empty() {
            return None;
        }
        let n = self.deferred.len();
        self.deferred.swap(0, n - 1);
        let top = self.deferred.pop();
        let len = self.deferred.len();
        let mut i = 0usize;
        loop {
            let l = 2 * i + 1;
            let r = 2 * i + 2;
            let mut smallest = i;
            if l < len && self.deferred[l].0 < self.deferred[smallest].0 {
                smallest = l;
            }
            if r < len && self.deferred[r].0 < self.deferred[smallest].0 {
                smallest = r;
            }
            if smallest == i {
                break;
            }
            self.deferred.swap(i, smallest);
            i = smallest;
        }
        top
    }

    /// Allocate `count` contiguous 4 KiB blocks (first/best fit) with refcount = 1.
    fn alloc_contiguous(&mut self, count: u64) -> Result<Option<u64>> {
        if count == 0 || self.free_blocks < count {
            return Ok(None);
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len: u64 = u64::MAX;
        for (i, r) in self.free_runs.iter().enumerate() {
            if r.len >= count && r.len < best_len {
                best_idx = Some(i);
                best_len = r.len;
                if r.len == count {
                    break;
                }
            }
        }
        let Some(idx) = best_idx else {
            return Ok(None);
        };
        let saved = self.free_runs[idx];
        let start = saved.start;
        // Reserve ref_run slot BEFORE mutating free_runs so ENOMEM cannot leave partial state.
        self.ref_runs.reserve(1, GFP_KERNEL)?;

        if saved.len == count {
            let _ = self.free_runs.remove(idx);
        } else {
            self.free_runs[idx].start += count;
            self.free_runs[idx].len -= count;
        }
        self.free_blocks -= count;
        self.insert_ref_run(start, count, 1)?;
        Ok(Some(start))
    }

    fn insert_ref_run(&mut self, start: u64, len: u64, refcount: u32) -> Result {
        let pos = self
            .ref_runs
            .binary_search_by_key(&start, |r| r.start)
            .unwrap_or_else(|p| p);
        if pos > 0 {
            let prev = &mut self.ref_runs[pos - 1];
            if prev.start + prev.len == start && prev.refcount == refcount {
                prev.len += len;
                if pos < self.ref_runs.len() {
                    let next = self.ref_runs[pos];
                    if self.ref_runs[pos - 1].start + self.ref_runs[pos - 1].len == next.start
                        && next.refcount == refcount
                    {
                        self.ref_runs[pos - 1].len += next.len;
                        let _ = self.ref_runs.remove(pos);
                    }
                }
                return Ok(());
            }
        }
        if pos < self.ref_runs.len() {
            let next = &mut self.ref_runs[pos];
            if start + len == next.start && next.refcount == refcount {
                next.start = start;
                next.len += len;
                return Ok(());
            }
        }
        kvec_insert(&mut self.ref_runs, pos, RefRun { start, len, refcount }, GFP_KERNEL)
    }

    fn free_range_raw(&mut self, start: u64, len: u64) -> Result {
        if len == 0 {
            return Ok(());
        }
        let pos = self
            .free_runs
            .binary_search_by_key(&start, |r| r.start)
            .unwrap_or_else(|p| p);

        let merge_left =
            pos > 0 && self.free_runs[pos - 1].start + self.free_runs[pos - 1].len == start;
        let merge_right = pos < self.free_runs.len() && start + len == self.free_runs[pos].start;

        match (merge_left, merge_right) {
            (true, true) => {
                let right_len = self.free_runs[pos].len;
                self.free_runs[pos - 1].len += len + right_len;
                let _ = self.free_runs.remove(pos);
            }
            (true, false) => {
                self.free_runs[pos - 1].len += len;
            }
            (false, true) => {
                self.free_runs[pos].start = start;
                self.free_runs[pos].len += len;
            }
            (false, false) => {
                kvec_insert(&mut self.free_runs, pos, FreeRun { start, len }, GFP_KERNEL)?;
            }
        }
        self.free_blocks += len;
        Ok(())
    }

    fn mark_allocated_from_free(&mut self, start: u64, count: u64) -> Result {
        let end = start.checked_add(count).ok_or(EINVAL)?;
        let mut i = self
            .free_runs
            .binary_search_by_key(&start, |r| r.start)
            .unwrap_or_else(|p| p.saturating_sub(1));

        while i < self.free_runs.len() {
            let r = self.free_runs[i];
            if r.start >= end {
                break;
            }
            let r_end = r.start + r.len;
            if r_end <= start {
                i += 1;
                continue;
            }
            let ov_s = start.max(r.start);
            let ov_e = end.min(r_end);

            if ov_s > r.start && ov_e < r_end {
                kvec_insert(
                    &mut self.free_runs,
                    i + 1,
                    FreeRun {
                        start: ov_e,
                        len: r_end - ov_e,
                    },
                    GFP_KERNEL,
                )?;
                self.free_runs[i].len = ov_s - r.start;
                i += 2;
            } else if ov_s > r.start {
                self.free_runs[i].len = ov_s - r.start;
                i += 1;
            } else if ov_e < r_end {
                self.free_runs[i].start = ov_e;
                self.free_runs[i].len = r_end - ov_e;
                i += 1;
            } else {
                let _ = self.free_runs.remove(i);
            }
            self.free_blocks -= ov_e - ov_s;
        }
        Ok(())
    }

    fn split_ref_at(&mut self, split_at: u64) -> Result {
        let pos = match self.ref_runs.binary_search_by_key(&split_at, |r| r.start) {
            Ok(_) => return Ok(()),
            Err(p) => p,
        };
        if pos == 0 {
            return Ok(());
        }
        let r = self.ref_runs[pos - 1];
        let r_end = r.start + r.len;
        if r_end > split_at {
            kvec_insert(
                &mut self.ref_runs,
                pos,
                RefRun {
                    start: split_at,
                    len: r_end - split_at,
                    refcount: r.refcount,
                },
                GFP_KERNEL,
            )?;
            self.ref_runs[pos - 1].len = split_at - r.start;
        }
        Ok(())
    }

    fn is_exclusive_range(&self, start: u64, count: u64) -> bool {
        if count == 0 {
            return true;
        }
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        let mut cur = start;
        let mut idx = match self.ref_runs.binary_search_by_key(&cur, |r| r.start) {
            Ok(i) => i,
            Err(0) => return false,
            Err(i) => i - 1,
        };
        while cur < end {
            if idx >= self.ref_runs.len() {
                return false;
            }
            let r = self.ref_runs[idx];
            if r.start > cur || r.start + r.len <= cur || r.refcount != 1 {
                return false;
            }
            cur = end.min(r.start + r.len);
            idx += 1;
        }
        true
    }

    fn inc_ref_range(&mut self, start: u64, count: u64, mark_from_free: bool) -> Result {
        if count == 0 {
            return Ok(());
        }
        let end = start.checked_add(count).ok_or(EINVAL)?;
        if mark_from_free {
            self.mark_allocated_from_free(start, count)?;
        }
        self.split_ref_at(start)?;
        self.split_ref_at(end)?;

        let mut cur = start;
        while cur < end {
            match self.ref_runs.binary_search_by_key(&cur, |r| r.start) {
                Ok(idx) => {
                    self.ref_runs[idx].refcount = self.ref_runs[idx].refcount.saturating_add(1);
                    cur = self.ref_runs[idx].start + self.ref_runs[idx].len;
                }
                Err(idx) => {
                    let next_s = if idx < self.ref_runs.len() {
                        self.ref_runs[idx].start.min(end)
                    } else {
                        end
                    };
                    let seg_len = next_s - cur;
                    kvec_insert(
                        &mut self.ref_runs,
                        idx,
                        RefRun {
                            start: cur,
                            len: seg_len,
                            refcount: 1,
                        },
                        GFP_KERNEL,
                    )?;
                    cur = next_s;
                }
            }
        }
        Ok(())
    }

    /// Decrement refcount across `[start .. start + count)`.
    /// Returns quarantined blocks added when `defer_seq` is `Some(seq)`.
    fn dec_ref_range_internal(
        &mut self,
        start: u64,
        count: u64,
        defer_seq: Option<u64>,
    ) -> Result<u64> {
        if count == 0 {
            return Ok(0);
        }
        let end = start.checked_add(count).ok_or(EINVAL)?;
        self.split_ref_at(start)?;
        self.split_ref_at(end)?;

        let start_idx = self
            .ref_runs
            .binary_search_by_key(&start, |r| r.start)
            .unwrap_or_else(|p| p);

        // Count zero-ref segments and pre-reserve capacity so we cannot fail mid-mutation.
        let mut zero_runs = 0usize;
        let mut scan = start_idx;
        while scan < self.ref_runs.len() && self.ref_runs[scan].start < end {
            if self.ref_runs[scan].refcount <= 1 {
                zero_runs += 1;
            }
            scan += 1;
        }
        if zero_runs > 0 {
            if defer_seq.is_some() {
                self.deferred.reserve(zero_runs, GFP_KERNEL)?;
            } else {
                self.free_runs.reserve(zero_runs, GFP_KERNEL)?;
            }
        }

        let mut idx = start_idx;
        let mut deferred_added = 0u64;
        while idx < self.ref_runs.len() && self.ref_runs[idx].start < end {
            if self.ref_runs[idx].refcount <= 1 {
                if let Ok(r) = self.ref_runs.remove(idx) {
                    if let Some(seq) = defer_seq {
                        self.heap_push((seq, r.start, r.len))?;
                        deferred_added += r.len;
                    } else {
                        self.free_range_raw(r.start, r.len)?;
                    }
                }
            } else {
                self.ref_runs[idx].refcount -= 1;
                idx += 1;
            }
        }
        Ok(deferred_added)
    }
}

struct AllocGroup {
    lock: UnsafeCell<bindings::mutex>,
    inner: UnsafeCell<AllocGroupInner>,
}

unsafe impl Send for AllocGroup {}
unsafe impl Sync for AllocGroup {}

impl AllocGroup {
    fn new(start_block: u64, total_blocks: u64) -> Result<Self> {
        let lock = UnsafeCell::new(unsafe { core::mem::zeroed() });
        Ok(Self {
            lock,
            inner: UnsafeCell::new(AllocGroupInner::new(start_block, total_blocks)?),
        })
    }

    #[inline]
    fn with_lock<R>(&self, f: impl FnOnce(&mut AllocGroupInner) -> R) -> R {
        let _nofs = NofsGuard::new();
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let res = f(&mut *self.inner.get());
            bindings::granfs_mutex_unlock(self.lock.get());
            res
        }
    }
}

/// Sharded Allocation Group extent allocator with O(log N) CoW refcounts and H1 deferred-free queues.
pub struct ExtentAllocator {
    data_start_block: u64,
    total_data_blocks: u64,
    ag_size_blocks: u64,
    groups: KVec<AllocGroup>,
    group_min_seq: KVec<AtomicU64>,
    free_blocks_total: AtomicU64,
    deferred_blocks: AtomicU64,
    global_min_seq: AtomicU64,
    defer_gen: AtomicU64,
    reap_mutex: UnsafeCell<bindings::mutex>,
}

unsafe impl Send for ExtentAllocator {}
unsafe impl Sync for ExtentAllocator {}

impl ExtentAllocator {
    pub fn new(data_start_block: u64, total_blocks: u64, num_groups: u32) -> Result<Self> {
        let total_data_blocks = total_blocks.saturating_sub(data_start_block);
        let num_groups = (num_groups as usize).clamp(1, 64);
        let ag_size = (total_data_blocks / num_groups as u64).max(1);

        let mut groups = KVec::with_capacity(num_groups, GFP_KERNEL)?;
        let mut group_min_seq = KVec::with_capacity(num_groups, GFP_KERNEL)?;
        let mut cur = data_start_block;
        for i in 0..num_groups {
            let rem = (data_start_block + total_data_blocks).saturating_sub(cur);
            let len = if i + 1 == num_groups {
                rem
            } else {
                ag_size.min(rem)
            };
            groups.push(AllocGroup::new(cur, len)?, GFP_KERNEL)?;
            group_min_seq.push(AtomicU64::new(u64::MAX), GFP_KERNEL)?;
            cur += len;
        }
        // `groups` heap buffer will never reallocate; initialize per-AG mutexes in-place.
        for ag in groups.iter() {
            unsafe { bindings::granfs_mutex_init(ag.lock.get()) };
        }

        Ok(Self {
            data_start_block,
            total_data_blocks,
            ag_size_blocks: ag_size,
            groups,
            group_min_seq,
            free_blocks_total: AtomicU64::new(total_data_blocks),
            deferred_blocks: AtomicU64::new(0),
            global_min_seq: AtomicU64::new(u64::MAX),
            defer_gen: AtomicU64::new(0),
            reap_mutex: UnsafeCell::new(unsafe { core::mem::zeroed() }),
        })
    }

    /// Initialize `reap_mutex` in-place after `ExtentAllocator` is pinned in `GranfsSb`.
    pub unsafe fn init_locks(&self) {
        unsafe { bindings::granfs_mutex_init(self.reap_mutex.get()) };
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
    pub fn deferred_blocks(&self) -> u64 {
        self.deferred_blocks.load(Ordering::Relaxed)
    }

    /// H5: Reject any `[phys_block, phys_block + count)` not wholly inside `[data_start, data_end)`.
    #[inline]
    pub fn check_range(&self, phys_block: u64, count: u64) -> Result {
        let data_end = self
            .data_start_block
            .checked_add(self.total_data_blocks)
            .ok_or(EINVAL)?;
        match phys_block.checked_add(count) {
            Some(end) if phys_block >= self.data_start_block && end <= data_end => Ok(()),
            _ => Err(EINVAL),
        }
    }

    #[inline]
    fn ag_index(&self, block: u64) -> usize {
        let rel = block.saturating_sub(self.data_start_block);
        let idx = (rel / self.ag_size_blocks) as usize;
        idx.min(self.groups.len() - 1)
    }

    pub fn alloc_contiguous(&self, hint: u64, count: u64) -> Result<u64> {
        if count == 0 {
            return Err(EINVAL);
        }
        let n = self.groups.len();
        let start_ag = (hint as usize) % n;
        for i in 0..n {
            let ag = &self.groups[(start_ag + i) % n];
            if let Some(blk) = ag.with_lock(|g| g.alloc_contiguous(count))? {
                self.free_blocks_total.fetch_sub(count, Ordering::Relaxed);
                return Ok(blk);
            }
        }
        Err(ENOSPC)
    }

    /// Allocate `count` blocks; if space is tied up in not-yet-durable deferred frees (H1),
    /// flush the WAL up to `current_seq` (without waiting for checkpoint capture), reap, and retry.
    pub fn alloc_contiguous_with_reclaim(
        &self,
        hint: u64,
        count: u64,
        wal: &KernelWal,
        discard_bdev: *mut bindings::block_device,
    ) -> Result<u64> {
        match self.alloc_contiguous(hint, count) {
            Err(e) if e == ENOSPC && self.deferred_blocks() > 0 => {
                let seq = wal.current_seq();
                wal.sync_to_with(seq, false)?;
                self.release_deferred(wal.durable_seq(), discard_bdev);
                self.alloc_contiguous(hint, count)
            }
            r => r,
        }
    }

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
            let idx = self.ag_index(cur);
            let (ok, next_cur) = self.groups[idx].with_lock(|g| {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                let ok = seg_end > cur && g.is_exclusive_range(cur, seg_end - cur);
                (ok, seg_end)
            });
            if !ok {
                return false;
            }
            cur = next_cur;
        }
        true
    }

    pub fn inc_ref(&self, phys_block: u64, count: u64) -> Result {
        self.inc_ref_internal(phys_block, count, false)
    }

    pub fn register_existing(&self, phys_block: u64, count: u64) -> Result {
        self.inc_ref_internal(phys_block, count, true)
    }

    fn inc_ref_internal(&self, phys_block: u64, count: u64, mark_from_free: bool) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (delta, next_cur) = self.groups[idx].with_lock(|g| -> Result<(u64, u64)> {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                let before = g.free_blocks;
                g.inc_ref_range(cur, seg_end - cur, mark_from_free)?;
                Ok((before.saturating_sub(g.free_blocks), seg_end))
            })?;
            if delta > 0 {
                self.free_blocks_total.fetch_sub(delta, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

    /// Quarantine freed blocks until `wal_seq` is durable on disk (H1).
    pub fn dec_ref_deferred(&self, phys_block: u64, count: u64, wal_seq: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let next_cur = self.groups[idx].with_lock(|g| -> Result<u64> {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                let added = g.dec_ref_range_internal(cur, seg_end - cur, Some(wal_seq))?;
                if added > 0 {
                    self.defer_gen.fetch_add(1, Ordering::SeqCst);
                    self.group_min_seq[idx].fetch_min(wal_seq, Ordering::SeqCst);
                    self.global_min_seq.fetch_min(wal_seq, Ordering::SeqCst);
                    self.deferred_blocks.fetch_add(added, Ordering::Release);
                }
                Ok(seg_end)
            })?;
            cur = next_cur;
        }
        Ok(())
    }

    /// Reap all quarantined runs with `seq <= durable_seq`, issuing discard only AFTER durability!
    pub fn release_deferred(
        &self,
        durable_seq: u64,
        discard_bdev: *mut bindings::block_device,
    ) -> u64 {
        if self.deferred_blocks.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let observed = self.global_min_seq.load(Ordering::Acquire);
        if observed == u64::MAX || durable_seq < observed {
            return 0;
        }

        let _nofs = NofsGuard::new();
        let mut to_discard: KVec<(u64, u64)> = KVec::new();
        let mut total_released = 0u64;

        unsafe { bindings::granfs_mutex_lock(self.reap_mutex.get()) };
        let observed = self.global_min_seq.load(Ordering::Acquire);
        if observed != u64::MAX && durable_seq >= observed {
            let gen_before = self.defer_gen.load(Ordering::SeqCst);
            let mut next_global = u64::MAX;

            for idx in 0..self.groups.len() {
                let gmin = self.group_min_seq[idx].load(Ordering::Acquire);
                if gmin <= durable_seq {
                    let (freed_cnt, new_gmin) = self.groups[idx].with_lock(|g| {
                        let mut freed_cnt = 0u64;
                        while let Some((seq, start, n)) = g.heap_peek() {
                            if seq > durable_seq {
                                break;
                            }
                            if g.free_runs.reserve(1, GFP_KERNEL).is_err() {
                                break;
                            }
                            let _ = g.heap_pop();
                            let _ = g.free_range_raw(start, n);
                            freed_cnt += n;
                            if !discard_bdev.is_null() {
                                let _ = to_discard.push((start, n), GFP_KERNEL);
                            }
                        }
                        if freed_cnt > 0 {
                            self.free_blocks_total
                                .fetch_add(freed_cnt, Ordering::Relaxed);
                            self.deferred_blocks.fetch_sub(freed_cnt, Ordering::Release);
                        }
                        let ng = g.heap_peek().map(|(s, _, _)| s).unwrap_or(u64::MAX);
                        (freed_cnt, ng)
                    });
                    total_released += freed_cnt;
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
        }
        unsafe { bindings::granfs_mutex_unlock(self.reap_mutex.get()) };

        if !discard_bdev.is_null() {
            for &(blk, cnt) in to_discard.iter() {
                unsafe {
                    let _ = bindings::granfs_bdev_discard(
                        discard_bdev,
                        blk * BLOCK_SIZE_U64,
                        cnt * BLOCK_SIZE_U64,
                    );
                }
            }
        }
        total_released
    }

    /// Immediate decrement ONLY for rolling back allocations that were NEVER published to metadata.
    pub fn dec_ref(&self, phys_block: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (delta, next_cur) = self.groups[idx].with_lock(|g| -> Result<(u64, u64)> {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                let before = g.free_blocks;
                let _ = g.dec_ref_range_internal(cur, seg_end - cur, None)?;
                Ok((g.free_blocks.saturating_sub(before), seg_end))
            })?;
            if delta > 0 {
                self.free_blocks_total.fetch_add(delta, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

    /// `FITRIM` ioctl: issue `blkdev_issue_discard` for all currently free (non-quarantined) extents.
    pub fn trim_free_extents(
        &self,
        bdev: *mut bindings::block_device,
        start_byte: u64,
        len_bytes: u64,
        minlen_bytes: u64,
    ) -> Result<u64> {
        let end_byte = start_byte.saturating_add(len_bytes);
        let min_blks = ((minlen_bytes + BLOCK_SIZE_U64 - 1) / BLOCK_SIZE_U64).max(1);
        let mut trimmed_bytes = 0u64;

        for ag in self.groups.iter() {
            let mut runs: KVec<(u64, u64)> = KVec::new();
            let cap_res = ag.with_lock(|g| -> Result {
                for r in g.free_runs.iter() {
                    if r.len >= min_blks {
                        let rs = r.start * BLOCK_SIZE_U64;
                        let re = (r.start + r.len) * BLOCK_SIZE_U64;
                        let cs = rs.max(start_byte);
                        let ce = re.min(end_byte);
                        if ce > cs && (ce - cs) >= minlen_bytes.max(BLOCK_SIZE_U64) {
                            runs.push((cs, ce - cs), GFP_KERNEL)?;
                        }
                    }
                }
                Ok(())
            });
            cap_res?;
            for &(off, bytes) in runs.iter() {
                let rc = unsafe { bindings::granfs_bdev_discard(bdev, off, bytes) };
                if rc == 0 {
                    trimmed_bytes = trimmed_bytes.saturating_add(bytes);
                }
            }
        }
        Ok(trimmed_bytes)
    }
}
