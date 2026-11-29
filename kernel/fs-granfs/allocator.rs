// SPDX-License-Identifier: GPL-2.0
//! Sharded per-AG contiguous extent allocator with split-capable CoW refcounts.

use crate::format::{kvec_insert, BLOCK_SIZE_U64};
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
        Ok(Self {
            start_block,
            total_blocks,
            free_blocks: total_blocks,
            free_runs,
            ref_runs,
        })
    }

    /// Allocate `count` contiguous 4 KiB blocks (first/best fit) with refcount = 1.
    fn alloc_contiguous(&mut self, count: u64) -> Option<u64> {
        if count == 0 || self.free_blocks < count {
            return None;
        }
        // Pick smallest run >= count (or first exact fit for O(1) fast path!).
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
        let idx = best_idx?;
        let start = self.free_runs[idx].start;
        if self.free_runs[idx].len == count {
            let _ = self.free_runs.remove(idx);
        } else {
            self.free_runs[idx].start += count;
            self.free_runs[idx].len -= count;
        }
        self.free_blocks -= count;
        self.insert_ref_run(start, count, 1);
        Some(start)
    }

    fn insert_ref_run(&mut self, start: u64, len: u64, refcount: u32) {
        let pos = self
            .ref_runs
            .binary_search_by_key(&start, |r| r.start)
            .unwrap_or_else(|p| p);
        // Try coalescing with left neighbor if adjacent & identical refcount!
        if pos > 0 {
            let prev = &mut self.ref_runs[pos - 1];
            if prev.start + prev.len == start && prev.refcount == refcount {
                prev.len += len;
                // Also coalesce with right neighbor if adjacent & identical refcount!
                if pos < self.ref_runs.len() {
                    let next = self.ref_runs[pos];
                    if self.ref_runs[pos - 1].start + self.ref_runs[pos - 1].len == next.start
                        && next.refcount == refcount
                    {
                        self.ref_runs[pos - 1].len += next.len;
                        let _ = self.ref_runs.remove(pos);
                    }
                }
                return;
            }
        }
        if pos < self.ref_runs.len() {
            let next = &mut self.ref_runs[pos];
            if start + len == next.start && next.refcount == refcount {
                next.start = start;
                next.len += len;
                return;
            }
        }
        let _ = kvec_insert(&mut self.ref_runs, pos, RefRun { start, len, refcount }, GFP_ATOMIC);
    }

    fn free_range_raw(&mut self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        self.free_blocks += len;
        let pos = self
            .free_runs
            .binary_search_by_key(&start, |r| r.start)
            .unwrap_or_else(|p| p);

        let merge_left = pos > 0 && self.free_runs[pos - 1].start + self.free_runs[pos - 1].len == start;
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
                let _ = kvec_insert(&mut self.free_runs, pos, FreeRun { start, len }, GFP_ATOMIC);
            }
        }
    }

    fn mark_allocated_from_free(&mut self, start: u64, count: u64) {
        let end = start + count;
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
            self.free_blocks -= ov_e - ov_s;

            if ov_s > r.start && ov_e < r_end {
                self.free_runs[i].len = ov_s - r.start;
                let _ = kvec_insert(
                    &mut self.free_runs,
                    i + 1,
                    FreeRun {
                        start: ov_e,
                        len: r_end - ov_e,
                    },
                    GFP_ATOMIC,
                );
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
        }
    }

    fn split_ref_at(&mut self, split_at: u64) {
        let pos = match self.ref_runs.binary_search_by_key(&split_at, |r| r.start) {
            Ok(_) => return,
            Err(p) => p,
        };
        if pos == 0 {
            return;
        }
        let r = self.ref_runs[pos - 1];
        let r_end = r.start + r.len;
        if r_end > split_at {
            self.ref_runs[pos - 1].len = split_at - r.start;
            let _ = kvec_insert(
                &mut self.ref_runs,
                pos,
                RefRun {
                    start: split_at,
                    len: r_end - split_at,
                    refcount: r.refcount,
                },
                GFP_ATOMIC,
            );
        }
    }

    fn is_exclusive_range(&self, start: u64, count: u64) -> bool {
        if count == 0 {
            return true;
        }
        let end = start + count;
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

    fn inc_ref_range(&mut self, start: u64, count: u64, mark_from_free: bool) {
        if count == 0 {
            return;
        }
        if mark_from_free {
            self.mark_allocated_from_free(start, count);
        }
        let end = start + count;
        self.split_ref_at(start);
        self.split_ref_at(end);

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
                    let _ = kvec_insert(
                        &mut self.ref_runs,
                        idx,
                        RefRun {
                            start: cur,
                            len: seg_len,
                            refcount: 1,
                        },
                        GFP_ATOMIC,
                    );
                    cur = next_s;
                }
            }
        }
    }

    fn dec_ref_range(&mut self, start: u64, count: u64) {
        if count == 0 {
            return;
        }
        let end = start + count;
        self.split_ref_at(start);
        self.split_ref_at(end);

        let mut idx = self
            .ref_runs
            .binary_search_by_key(&start, |r| r.start)
            .unwrap_or_else(|p| p);

        while idx < self.ref_runs.len() && self.ref_runs[idx].start < end {
            if self.ref_runs[idx].refcount <= 1 {
                if let Ok(r) = self.ref_runs.remove(idx) {
                    self.free_range_raw(r.start, r.len);
                }
            } else {
                self.ref_runs[idx].refcount -= 1;
                idx += 1;
            }
        }
    }
}

struct AllocGroup {
    lock: UnsafeCell<bindings::spinlock_t>,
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
        unsafe {
            bindings::granfs_spin_lock(self.lock.get());
            let res = f(&mut *self.inner.get());
            bindings::granfs_spin_unlock(self.lock.get());
            res
        }
    }
}

/// 16-way sharded Allocation Group extent allocator with O(log N) CoW refcounts.
pub struct ExtentAllocator {
    data_start_block: u64,
    total_data_blocks: u64,
    ag_size_blocks: u64,
    groups: KVec<AllocGroup>,
    free_blocks_total: AtomicU64,
}

impl ExtentAllocator {
    pub fn new(data_start_block: u64, total_blocks: u64, num_groups: u32) -> Result<Self> {
        let total_data_blocks = total_blocks.saturating_sub(data_start_block);
        let num_groups = (num_groups as usize).clamp(1, 64);
        let ag_size = (total_data_blocks / num_groups as u64).max(1);

        let mut groups = KVec::with_capacity(num_groups, GFP_KERNEL)?;
        let mut cur = data_start_block;
        for i in 0..num_groups {
            let rem = (data_start_block + total_data_blocks).saturating_sub(cur);
            let len = if i + 1 == num_groups {
                rem
            } else {
                ag_size.min(rem)
            };
            groups.push(AllocGroup::new(cur, len)?, GFP_KERNEL)?;
            cur += len;
        }
        // Initialize spinlocks in-place now that `groups` heap buffer will never reallocate.
        for ag in groups.iter() {
            unsafe { bindings::granfs_spin_init(ag.lock.get()) };
        }

        Ok(Self {
            data_start_block,
            total_data_blocks,
            ag_size_blocks: ag_size,
            groups,
            free_blocks_total: AtomicU64::new(total_data_blocks),
        })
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
    fn ag_index(&self, block: u64) -> usize {
        if block < self.data_start_block {
            return 0;
        }
        let idx = ((block - self.data_start_block) / self.ag_size_blocks) as usize;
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
            if let Some(blk) = ag.with_lock(|g| g.alloc_contiguous(count)) {
                self.free_blocks_total.fetch_sub(count, Ordering::Relaxed);
                return Ok(blk);
            }
        }
        Err(ENOSPC)
    }

    pub fn is_exclusive(&self, phys_block: u64, count: u64) -> bool {
        if count == 0 {
            return true;
        }
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (ok, next_cur) = self.groups[idx].with_lock(|g| {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                (g.is_exclusive_range(cur, seg_end - cur), seg_end)
            });
            if !ok {
                return false;
            }
            cur = next_cur;
        }
        true
    }

    pub fn inc_ref(&self, phys_block: u64, count: u64) {
        self.inc_ref_internal(phys_block, count, false);
    }

    pub fn register_existing(&self, phys_block: u64, count: u64) {
        self.inc_ref_internal(phys_block, count, true);
    }

    fn inc_ref_internal(&self, phys_block: u64, count: u64, mark_from_free: bool) {
        if count == 0 {
            return;
        }
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (delta, next_cur) = self.groups[idx].with_lock(|g| {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                let before = g.free_blocks;
                g.inc_ref_range(cur, seg_end - cur, mark_from_free);
                (before.saturating_sub(g.free_blocks), seg_end)
            });
            if delta > 0 {
                self.free_blocks_total.fetch_sub(delta, Ordering::Relaxed);
            }
            cur = next_cur;
        }
    }

    pub fn dec_ref(&self, phys_block: u64, count: u64) {
        self.dec_ref_maybe_discard(phys_block, count, core::ptr::null_mut());
    }

    /// Decrement refcount and optionally issue TRIM/discard when blocks become completely free.
    pub fn dec_ref_maybe_discard(
        &self,
        phys_block: u64,
        count: u64,
        discard_bdev: *mut bindings::block_device,
    ) {
        if count == 0 {
            return;
        }
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (delta, next_cur) = self.groups[idx].with_lock(|g| {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                let before = g.free_blocks;
                g.dec_ref_range(cur, seg_end - cur);
                (g.free_blocks.saturating_sub(before), seg_end)
            });
            if delta > 0 {
                self.free_blocks_total.fetch_add(delta, Ordering::Relaxed);
                if !discard_bdev.is_null() && delta == (next_cur - cur) {
                    unsafe {
                        let _ = bindings::granfs_bdev_discard(
                            discard_bdev,
                            cur * BLOCK_SIZE_U64,
                            delta * BLOCK_SIZE_U64,
                        );
                    }
                }
            }
            cur = next_cur;
        }
    }

    /// `FITRIM` ioctl: issue `blkdev_issue_discard` for all free extents matching `[start, start+len)`
    /// with length >= `minlen`, returning total bytes trimmed.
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
            ag.with_lock(|g| {
                for r in g.free_runs.iter() {
                    if r.len >= min_blks {
                        let rs = r.start * BLOCK_SIZE_U64;
                        let re = (r.start + r.len) * BLOCK_SIZE_U64;
                        let cs = rs.max(start_byte);
                        let ce = re.min(end_byte);
                        if ce > cs && (ce - cs) >= minlen_bytes.max(BLOCK_SIZE_U64) {
                            let _ = runs.push((cs, ce - cs), GFP_ATOMIC);
                        }
                    }
                }
            });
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
