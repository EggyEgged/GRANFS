// SPDX-License-Identifier: GPL-2.0
//! Sharded per-AG contiguous extent allocator with split-capable CoW refcounts
//! and H1 crash-safe deferred block reclamation keyed by WAL sequence number.

use crate::format::{NofsGuard, BLOCK_SIZE_U64};
use crate::wal::KernelWal;
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use kernel::alloc::KVec;
use kernel::bindings;
use kernel::prelude::*;
use kernel::rbtree::{RBTree, RBTreeNodeReservation};

#[derive(Clone, Copy)]
struct RefRun {
    len: u64,
    refcount: u32,
}

#[inline]
fn rb_find_le<V: Copy>(tree: &mut RBTree<u64, V>, key: u64) -> Option<(u64, V)> {
    if let Some(cur) = tree.cursor_lower_bound(&key) {
        let (&k, &v) = cur.current();
        if k == key {
            return Some((k, v));
        }
        return cur.peek_prev().map(|(&pk, &pv)| (pk, pv));
    }
    tree.cursor_back().map(|cur| {
        let (&k, &v) = cur.current();
        (k, v)
    })
}

#[inline]
fn rb_find_lt<V: Copy>(tree: &mut RBTree<u64, V>, key: u64) -> Option<(u64, V)> {
    if let Some(cur) = tree.cursor_lower_bound(&key) {
        return cur.peek_prev().map(|(&pk, &pv)| (pk, pv));
    }
    tree.cursor_back().map(|cur| {
        let (&k, &v) = cur.current();
        (k, v)
    })
}

struct AllocGroupInner {
    start_block: u64,
    total_blocks: u64,
    free_blocks: u64,
    /// Free runs indexed by `start_block -> len` for O(log N) coalescing.
    free_by_offset: RBTree<u64, u64>,
    /// Free runs indexed by `(len, start_block)` for O(log N) best-fit allocation.
    free_by_len: RBTree<(u64, u64), ()>,
    /// Allocated physical runs indexed by `start_block -> RefRun` for O(log N) CoW split/merge.
    ref_runs: RBTree<u64, RefRun>,
    /// Binary min-heap of quarantined runs `(wal_seq, start_block, count)` (H1).
    deferred: KVec<(u64, u64, u64)>,
}

impl AllocGroupInner {
    fn new(start_block: u64, total_blocks: u64) -> Result<Self> {
        let _nofs = NofsGuard::new();
        let mut free_by_offset = RBTree::new();
        let mut free_by_len = RBTree::new();
        if total_blocks > 0 {
            free_by_offset.try_create_and_insert(start_block, total_blocks, GFP_KERNEL)?;
            free_by_len.try_create_and_insert((total_blocks, start_block), (), GFP_KERNEL)?;
        }
        let ref_runs = RBTree::new();
        let deferred = KVec::with_capacity(64, GFP_KERNEL)?;
        Ok(Self {
            start_block,
            total_blocks,
            free_blocks: total_blocks,
            free_by_offset,
            free_by_len,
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

    /// Allocate `count` contiguous 4 KiB blocks (best-fit O(log N)) with refcount = 1.
    fn alloc_contiguous(&mut self, count: u64) -> Result<Option<u64>> {
        if count == 0 || self.free_blocks < count {
            return Ok(None);
        }
        let Some((ext_len, ext_start)) = self
            .free_by_len
            .cursor_lower_bound(&(count, 0))
            .map(|c| *c.current().0)
        else {
            return Ok(None);
        };

        // Pre-allocate RefRun node BEFORE mutating free trees so ENOMEM cannot leave partial state.
        let _nofs = NofsGuard::new();
        let ref_res = RBTreeNodeReservation::<u64, RefRun>::new(GFP_KERNEL)?;

        let len_node = self.free_by_len.remove_node(&(ext_len, ext_start));
        let off_node = self.free_by_offset.remove_node(&ext_start);

        if ext_len > count {
            let rem_start = ext_start + count;
            let rem_len = ext_len - count;
            if let Some(n) = off_node {
                let _ = self
                    .free_by_offset
                    .insert(n.into_reservation().into_node(rem_start, rem_len));
            } else {
                self.free_by_offset
                    .try_create_and_insert(rem_start, rem_len, GFP_KERNEL)?;
            }
            if let Some(n) = len_node {
                let _ = self
                    .free_by_len
                    .insert(n.into_reservation().into_node((rem_len, rem_start), ()));
            } else {
                self.free_by_len
                    .try_create_and_insert((rem_len, rem_start), (), GFP_KERNEL)?;
            }
        }

        self.free_blocks -= count;
        self.insert_ref_run_with_res(ext_start, count, 1, ref_res);
        Ok(Some(ext_start))
    }

    fn insert_ref_run_with_res(
        &mut self,
        mut start: u64,
        mut len: u64,
        refcount: u32,
        mut res: RBTreeNodeReservation<u64, RefRun>,
    ) {
        if let Some((prev_start, prev_run)) = rb_find_lt(&mut self.ref_runs, start) {
            if prev_start + prev_run.len == start && prev_run.refcount == refcount {
                if let Some(prev_mut) = self.ref_runs.get_mut(&prev_start) {
                    prev_mut.len += len;
                }
                start = prev_start;
                len += prev_run.len;
                let end = start + len;
                if let Some(&next_run) = self.ref_runs.get(&end) {
                    if next_run.refcount == refcount {
                        let _ = self.ref_runs.remove(&end);
                        if let Some(prev_mut) = self.ref_runs.get_mut(&start) {
                            prev_mut.len += next_run.len;
                        }
                    }
                }
                return;
            }
        }

        let end = start + len;
        if let Some(&next_run) = self.ref_runs.get(&end) {
            if next_run.refcount == refcount {
                if let Some(next_node) = self.ref_runs.remove_node(&end) {
                    res = next_node.into_reservation();
                }
                len += next_run.len;
            }
        }

        let _ = self.ref_runs.insert(res.into_node(start, RefRun { len, refcount }));
    }

    fn free_range_raw_with_res(
        &mut self,
        mut start: u64,
        mut len: u64,
        mut off_res: RBTreeNodeReservation<u64, u64>,
        mut len_res: RBTreeNodeReservation<(u64, u64), ()>,
    ) {
        if len == 0 {
            return;
        }
        self.free_blocks += len;

        if let Some((prev_start, prev_len)) = rb_find_lt(&mut self.free_by_offset, start) {
            if prev_start + prev_len == start {
                if let Some(n) = self.free_by_offset.remove_node(&prev_start) {
                    off_res = n.into_reservation();
                }
                if let Some(n) = self.free_by_len.remove_node(&(prev_len, prev_start)) {
                    len_res = n.into_reservation();
                }
                start = prev_start;
                len += prev_len;
            }
        }

        let end = start + len;
        if let Some(&next_len) = self.free_by_offset.get(&end) {
            if let Some(n) = self.free_by_offset.remove_node(&end) {
                off_res = n.into_reservation();
            }
            if let Some(n) = self.free_by_len.remove_node(&(next_len, end)) {
                len_res = n.into_reservation();
            }
            len += next_len;
        }

        let _ = self.free_by_offset.insert(off_res.into_node(start, len));
        let _ = self.free_by_len.insert(len_res.into_node((len, start), ()));
    }

    fn mark_allocated_from_free(&mut self, start: u64, count: u64) -> Result {
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        let mut hits: KVec<(u64, u64)> = KVec::new();

        if let Some((f_start, f_len)) = rb_find_lt(&mut self.free_by_offset, start) {
            if f_start + f_len > start {
                hits.push((f_start, f_len), GFP_KERNEL)?;
            }
        }
        let mut cur_opt = self.free_by_offset.cursor_lower_bound(&start);
        while let Some(cur) = cur_opt {
            let (&f_start, &f_len) = cur.current();
            if f_start >= end {
                break;
            }
            hits.push((f_start, f_len), GFP_KERNEL)?;
            cur_opt = cur.move_next();
        }

        for &(f_start, f_len) in hits.iter() {
            let f_end = f_start + f_len;
            let _ = self.free_by_offset.remove(&f_start);
            let _ = self.free_by_len.remove(&(f_len, f_start));
            if f_start < start {
                let left_len = start - f_start;
                self.free_by_offset
                    .try_create_and_insert(f_start, left_len, GFP_KERNEL)?;
                self.free_by_len
                    .try_create_and_insert((left_len, f_start), (), GFP_KERNEL)?;
            }
            if f_end > end {
                let right_len = f_end - end;
                self.free_by_offset
                    .try_create_and_insert(end, right_len, GFP_KERNEL)?;
                self.free_by_len
                    .try_create_and_insert((right_len, end), (), GFP_KERNEL)?;
            }
            self.free_blocks -= f_end.min(end) - f_start.max(start);
        }
        Ok(())
    }

    fn split_ref_at_with_res(
        &mut self,
        split_at: u64,
        res: Option<RBTreeNodeReservation<u64, RefRun>>,
    ) -> Option<RBTreeNodeReservation<u64, RefRun>> {
        let Some((r_start, r_run)) = rb_find_lt(&mut self.ref_runs, split_at) else {
            return res;
        };
        let r_end = r_start + r_run.len;
        if r_end > split_at {
            if let Some(r_mut) = self.ref_runs.get_mut(&r_start) {
                r_mut.len = split_at - r_start;
            }
            let right_run = RefRun {
                len: r_end - split_at,
                refcount: r_run.refcount,
            };
            if let Some(r) = res {
                let _ = self.ref_runs.insert(r.into_node(split_at, right_run));
                return None;
            } else {
                let _ = self
                    .ref_runs
                    .try_create_and_insert(split_at, right_run, GFP_KERNEL);
                return None;
            }
        }
        res
    }

    fn split_ref_at(&mut self, split_at: u64) -> Result {
        let Some((r_start, r_run)) = rb_find_lt(&mut self.ref_runs, split_at) else {
            return Ok(());
        };
        let r_end = r_start + r_run.len;
        if r_end > split_at {
            let _nofs = NofsGuard::new();
            let res = RBTreeNodeReservation::<u64, RefRun>::new(GFP_KERNEL)?;
            if let Some(r_mut) = self.ref_runs.get_mut(&r_start) {
                r_mut.len = split_at - r_start;
            }
            let _ = self.ref_runs.insert(res.into_node(
                split_at,
                RefRun {
                    len: r_end - split_at,
                    refcount: r_run.refcount,
                },
            ));
        }
        Ok(())
    }

    fn is_exclusive_range(&mut self, start: u64, count: u64) -> bool {
        if count == 0 {
            return true;
        }
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        let mut cur = start;
        while cur < end {
            let Some((r_start, r_run)) = rb_find_le(&mut self.ref_runs, cur) else {
                return false;
            };
            let r_end = r_start + r_run.len;
            if r_end <= cur || r_run.refcount != 1 {
                return false;
            }
            cur = end.min(r_end);
        }
        true
    }

    fn inc_ref_range(&mut self, start: u64, count: u64, mark_from_free: bool) -> Result {
        if count == 0 {
            return Ok(());
        }
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        if mark_from_free {
            self.mark_allocated_from_free(start, count)?;
        }
        self.split_ref_at(start)?;
        self.split_ref_at(end)?;

        let mut cur = start;
        while cur < end {
            if let Some(r_mut) = self.ref_runs.get_mut(&cur) {
                let seg_end = (cur + r_mut.len).min(end);
                r_mut.refcount = r_mut.refcount.saturating_add(1);
                cur = seg_end;
            } else {
                let next_s = self
                    .ref_runs
                    .cursor_lower_bound(&cur)
                    .map(|c| (*c.current().0).min(end))
                    .unwrap_or(end);
                let seg_len = next_s - cur;
                self.ref_runs.try_create_and_insert(
                    cur,
                    RefRun {
                        len: seg_len,
                        refcount: 1,
                    },
                    GFP_KERNEL,
                )?;
                cur = next_s;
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
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;

        // Pre-reserve 2 split nodes BEFORE mutating so ENOMEM cannot leave partial state.
        let mut split_res1 = if rb_find_lt(&mut self.ref_runs, start)
            .is_some_and(|(rs, rr)| rs + rr.len > start)
        {
            Some(RBTreeNodeReservation::<u64, RefRun>::new(GFP_KERNEL)?)
        } else {
            None
        };
        let mut split_res2 = if rb_find_lt(&mut self.ref_runs, end)
            .is_some_and(|(rs, rr)| rs + rr.len > end)
        {
            Some(RBTreeNodeReservation::<u64, RefRun>::new(GFP_KERNEL)?)
        } else {
            None
        };

        // Pre-collect affected keys/counts BEFORE mutating so deferred/free reservations precede mutation.
        let mut stack_keys = [0u64; 8];
        let mut stack_len = 0usize;
        let mut overflow_keys: Option<KVec<u64>> = None;
        let mut zero_runs = 0usize;

        if let Some((rs, rr)) = rb_find_lt(&mut self.ref_runs, start) {
            if rs + rr.len > start && rr.refcount <= 1 {
                zero_runs += 1;
            }
        }
        let mut cur_opt = self.ref_runs.cursor_lower_bound(&start);
        while let Some(cur) = cur_opt {
            let (&k, &v) = cur.current();
            if k >= end {
                break;
            }
            if v.refcount <= 1 {
                zero_runs += 1;
            }
            if let Some(ref mut ov) = overflow_keys {
                ov.push(k, GFP_KERNEL)?;
            } else if stack_len < stack_keys.len() {
                stack_keys[stack_len] = k;
                stack_len += 1;
            } else {
                let mut ov = KVec::with_capacity(16, GFP_KERNEL)?;
                ov.extend_from_slice(&stack_keys, GFP_KERNEL)?;
                ov.push(k, GFP_KERNEL)?;
                overflow_keys = Some(ov);
            }
            cur_opt = cur.move_next();
        }

        let mut free_res_pairs: KVec<(
            RBTreeNodeReservation<u64, u64>,
            RBTreeNodeReservation<(u64, u64), ()>,
        )> = KVec::new();
        if zero_runs > 0 {
            if defer_seq.is_some() {
                self.deferred.reserve(zero_runs, GFP_KERNEL)?;
            } else {
                free_res_pairs.reserve(zero_runs, GFP_KERNEL)?;
                for _ in 0..zero_runs {
                    let r1 = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
                    let r2 = RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?;
                    free_res_pairs.push((r1, r2), GFP_KERNEL)?;
                }
            }
        }

        // Now perform all mutations infallibly using pre-reserved nodes/buffers.
        let mut had_split_start = false;
        if let Some(r) = split_res1.take() {
            let leftover = self.split_ref_at_with_res(start, Some(r));
            had_split_start = leftover.is_none();
        }
        let mut had_split_end = false;
        if let Some(r) = split_res2.take() {
            let leftover = self.split_ref_at_with_res(end, Some(r));
            had_split_end = leftover.is_none();
        }

        let mut deferred_added = 0u64;
        if had_split_start {
            // `start` was newly created by splitting `[rs..rs+len)` at `start`.
            let _ = self.process_dec_key(start, defer_seq, &mut free_res_pairs, &mut deferred_added);
        }
        let _ = had_split_end;
        let keys_slice: &[u64] = match overflow_keys.as_ref() {
            Some(v) => v.as_slice(),
            None => &stack_keys[..stack_len],
        };
        for &k in keys_slice {
            if k >= start && k < end {
                let _ = self.process_dec_key(k, defer_seq, &mut free_res_pairs, &mut deferred_added);
            }
        }
        Ok(deferred_added)
    }

    fn process_dec_key(
        &mut self,
        k: u64,
        defer_seq: Option<u64>,
        free_res_pairs: &mut KVec<(
            RBTreeNodeReservation<u64, u64>,
            RBTreeNodeReservation<(u64, u64), ()>,
        )>,
        deferred_added: &mut u64,
    ) -> bool {
        let Some(entry) = self.ref_runs.find_mut(&k) else {
            return false;
        };
        let run = *entry.get();
        if run.refcount <= 1 {
            let _ = entry.remove();
            if let Some(seq) = defer_seq {
                let _ = self.heap_push((seq, k, run.len));
                *deferred_added += run.len;
            } else if let Some((off_r, len_r)) = free_res_pairs.pop() {
                self.free_range_raw_with_res(k, run.len, off_r, len_r);
            }
            true
        } else {
            entry.into_mut().refcount -= 1;
            false
        }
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
        // SAFETY: `self.lock` is initialized at mount; `self.inner` is solely guarded by `self.lock`.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let res = f(&mut *self.inner.get());
            bindings::granfs_mutex_unlock(self.lock.get());
            res
        }
    }

    #[inline]
    fn try_with_lock<R>(&self, f: impl FnOnce(&mut AllocGroupInner) -> R) -> Option<R> {
        let _nofs = NofsGuard::new();
        // SAFETY: `self.lock` is initialized at mount; `self.inner` is solely guarded by `self.lock`.
        if unsafe { bindings::granfs_mutex_trylock(self.lock.get()) } {
            let res = f(unsafe { &mut *self.inner.get() });
            unsafe { bindings::granfs_mutex_unlock(self.lock.get()) };
            Some(res)
        } else {
            None
        }
    }
}

pub const MAX_ALLOC_GROUPS: usize = 64;

/// Pre-allocated, rollback-safe online grow plan built under `GFP_NOFS` before mutating state.
pub struct GrowPlan {
    pub new_total_data_blocks: u64,
    pub added_blocks: u64,
    pub old_groups: usize,
    pub new_groups: usize,
    extend_last: Option<(
        u64,
        u64,
        RBTreeNodeReservation<u64, u64>,
        RBTreeNodeReservation<(u64, u64), ()>,
    )>,
    new_ags: KVec<(u64, KBox<AllocGroup>)>,
}

/// Sharded Allocation Group extent allocator with O(log N) CoW refcounts, H1 deferred-free queues,
/// and lock-free-safe online expansion up to `MAX_ALLOC_GROUPS` (64).
pub struct ExtentAllocator {
    data_start_block: u64,
    total_data_blocks: AtomicU64,
    ag_size_blocks: u64,
    active_groups: AtomicUsize,
    groups: [AtomicPtr<AllocGroup>; MAX_ALLOC_GROUPS],
    ag_starts: [AtomicU64; MAX_ALLOC_GROUPS],
    group_min_seq: [AtomicU64; MAX_ALLOC_GROUPS],
    free_blocks_total: AtomicU64,
    deferred_blocks: AtomicU64,
    global_min_seq: AtomicU64,
    defer_gen: AtomicU64,
    reap_mutex: UnsafeCell<bindings::mutex>,
}

unsafe impl Send for ExtentAllocator {}
unsafe impl Sync for ExtentAllocator {}

impl Drop for ExtentAllocator {
    fn drop(&mut self) {
        for slot in self.groups.iter() {
            let ptr = slot.swap(ptr::null_mut(), Ordering::AcqRel);
            if !ptr.is_null() {
                // SAFETY: Every non-null slot in `self.groups` was allocated via `KBox::into_raw`
                // and is owned exclusively by this `ExtentAllocator`.
                drop(unsafe { KBox::from_raw(ptr) });
            }
        }
    }
}

impl ExtentAllocator {
    pub fn new(data_start_block: u64, total_blocks: u64, num_groups: u32) -> Result<Self> {
        let total_data_blocks = total_blocks.saturating_sub(data_start_block);
        let num_groups = (num_groups as usize).clamp(1, MAX_ALLOC_GROUPS);
        let ag_size = (total_data_blocks / num_groups as u64).max(1);

        let alloc = Self {
            data_start_block,
            total_data_blocks: AtomicU64::new(total_data_blocks),
            ag_size_blocks: ag_size,
            active_groups: AtomicUsize::new(num_groups),
            groups: [const { AtomicPtr::new(ptr::null_mut()) }; MAX_ALLOC_GROUPS],
            ag_starts: [const { AtomicU64::new(0) }; MAX_ALLOC_GROUPS],
            group_min_seq: [const { AtomicU64::new(u64::MAX) }; MAX_ALLOC_GROUPS],
            free_blocks_total: AtomicU64::new(total_data_blocks),
            deferred_blocks: AtomicU64::new(0),
            global_min_seq: AtomicU64::new(u64::MAX),
            defer_gen: AtomicU64::new(0),
            reap_mutex: UnsafeCell::new(unsafe { core::mem::zeroed() }),
        };

        let mut cur = data_start_block;
        for i in 0..num_groups {
            let rem = (data_start_block + total_data_blocks).saturating_sub(cur);
            let len = if i + 1 == num_groups {
                rem
            } else {
                ag_size.min(rem)
            };
            let ag = KBox::new(AllocGroup::new(cur, len)?, GFP_KERNEL)?;
            // SAFETY: `ag` is heap-pinned in `KBox` and will never move; `ag.lock` is initialized in-place.
            unsafe { bindings::granfs_mutex_init_class(ag.lock.get(), 0) };
            alloc.ag_starts[i].store(cur, Ordering::Relaxed);
            alloc.groups[i].store(KBox::into_raw(ag), Ordering::Release);
            cur += len;
        }

        Ok(alloc)
    }

    #[inline]
    fn group(&self, idx: usize) -> &AllocGroup {
        let ptr = self.groups[idx].load(Ordering::Acquire);
        // SAFETY: `idx < active_groups` (or published prior to `active_groups` Release store)
        // and the `AllocGroup` lives until `ExtentAllocator::drop`.
        unsafe { &*ptr }
    }

    /// Initialize `reap_mutex` in-place after `ExtentAllocator` is pinned in `GranfsSb`.
    pub unsafe fn init_locks(&self) {
        unsafe { bindings::granfs_mutex_init_class(self.reap_mutex.get(), 1) };
    }

    #[inline]
    pub fn total_data_blocks(&self) -> u64 {
        self.total_data_blocks.load(Ordering::Acquire)
    }

    #[inline]
    pub fn free_blocks(&self) -> u64 {
        self.free_blocks_total.load(Ordering::Acquire)
    }

    #[inline]
    pub fn deferred_blocks(&self) -> u64 {
        self.deferred_blocks.load(Ordering::Relaxed)
    }

    /// Pre-allocate all new `AllocGroup`s and RBTree node reservations required to expand
    /// the data region to `new_total_data_blocks` without mutating any live state.
    pub fn prepare_grow(&self, new_total_data_blocks: u64) -> Result<GrowPlan> {
        let _nofs = NofsGuard::new();
        let old_total_data = self.total_data_blocks.load(Ordering::Acquire);
        if new_total_data_blocks <= old_total_data {
            return Err(EINVAL);
        }
        let added_blocks = new_total_data_blocks - old_total_data;
        let old_groups = self.active_groups.load(Ordering::Acquire);
        let mut cur = self.data_start_block.checked_add(old_total_data).ok_or(EINVAL)?;
        let target_end = self
            .data_start_block
            .checked_add(new_total_data_blocks)
            .ok_or(EINVAL)?;

        let mut new_ags: KVec<(u64, KBox<AllocGroup>)> = KVec::new();
        while old_groups + new_ags.len() < MAX_ALLOC_GROUPS {
            let rem = target_end.saturating_sub(cur);
            if rem < self.ag_size_blocks {
                break;
            }
            let is_last_possible = old_groups + new_ags.len() + 1 == MAX_ALLOC_GROUPS;
            let len = if is_last_possible || rem < self.ag_size_blocks.saturating_mul(2) {
                rem
            } else {
                self.ag_size_blocks
            };
            let ag = KBox::new(AllocGroup::new(cur, len)?, GFP_KERNEL)?;
            // SAFETY: `ag` is heap-pinned in `KBox`; initialize `ag.lock` before publishing.
            unsafe { bindings::granfs_mutex_init_class(ag.lock.get(), 0) };
            new_ags.push((cur, ag), GFP_KERNEL)?;
            cur += len;
        }

        let extend_last = if cur < target_end {
            let ext_len = target_end - cur;
            let off_res = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
            let len_res = RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?;
            Some((cur, ext_len, off_res, len_res))
        } else {
            None
        };

        let new_groups = old_groups + new_ags.len();
        Ok(GrowPlan {
            new_total_data_blocks,
            added_blocks,
            old_groups,
            new_groups,
            extend_last,
            new_ags,
        })
    }

    /// Infallibly expose a prepared grow plan to live allocators, `statfs`, and `FITRIM`.
    /// Must be called ONLY after the expanded superblock + checkpoint are durable on disk.
    pub fn commit_grow(&self, plan: GrowPlan) {
        let mut idx = plan.old_groups;
        for (start, ag) in plan.new_ags {
            self.ag_starts[idx].store(start, Ordering::Relaxed);
            self.group_min_seq[idx].store(u64::MAX, Ordering::Relaxed);
            self.groups[idx].store(KBox::into_raw(ag), Ordering::Release);
            idx += 1;
        }

        // Publish total_data_blocks and free_blocks_total BEFORE extending the old final AG or
        // bumping active_groups so concurrent allocators never underflow `free_blocks_total`.
        self.total_data_blocks
            .store(plan.new_total_data_blocks, Ordering::Release);
        self.free_blocks_total
            .fetch_add(plan.added_blocks, Ordering::Release);

        if let Some((ext_start, ext_len, off_res, len_res)) = plan.extend_last {
            self.group(plan.old_groups - 1).with_lock(|g| {
                g.total_blocks += ext_len;
                g.free_range_raw_with_res(ext_start, ext_len, off_res, len_res);
            });
        }

        self.active_groups.store(plan.new_groups, Ordering::Release);
    }

    /// H5: Reject any `[phys_block, phys_block + count)` not wholly inside `[data_start, data_end)`.
    #[inline]
    pub fn check_range(&self, phys_block: u64, count: u64) -> Result {
        let data_end = self
            .data_start_block
            .checked_add(self.total_data_blocks.load(Ordering::Acquire))
            .ok_or(EINVAL)?;
        match phys_block.checked_add(count) {
            Some(end) if phys_block >= self.data_start_block && end <= data_end => Ok(()),
            _ => Err(EINVAL),
        }
    }

    #[inline]
    fn ag_index(&self, block: u64) -> usize {
        let n = self.active_groups.load(Ordering::Acquire);
        let rel = block.saturating_sub(self.data_start_block);
        let mut idx = ((rel / self.ag_size_blocks) as usize).min(n - 1);
        while idx > 0 && block < self.ag_starts[idx].load(Ordering::Acquire) {
            idx -= 1;
        }
        while idx + 1 < n && block >= self.ag_starts[idx + 1].load(Ordering::Acquire) {
            idx += 1;
        }
        idx
    }

    pub fn alloc_contiguous(&self, hint: u64, count: u64) -> Result<u64> {
        if count == 0 {
            return Err(EINVAL);
        }
        let n = self.active_groups.load(Ordering::Acquire);
        let start_ag = (hint as usize) % n;
        for pass in 0..2 {
            for i in 0..n {
                let ag = self.group((start_ag + i) % n);
                let res_opt = if pass == 0 {
                    ag.try_with_lock(|g| g.alloc_contiguous(count))
                } else {
                    Some(ag.with_lock(|g| g.alloc_contiguous(count)))
                };
                if let Some(res) = res_opt {
                    if let Some(blk) = res? {
                        self.free_blocks_total.fetch_sub(count, Ordering::Relaxed);
                        return Ok(blk);
                    }
                }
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
            let (ok, next_cur) = self.group(idx).with_lock(|g| {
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

    /// Return `(is_shared, run_blks)` for the prefix starting at `phys_block` up to `max_blks`.
    pub fn shared_run_len(&self, phys_block: u64, max_blks: u64) -> (bool, u64) {
        if max_blks == 0 || self.check_range(phys_block, 1).is_err() {
            return (false, max_blks.max(1));
        }
        let first_shared = !self.is_exclusive(phys_block, 1);
        let data_end = self
            .data_start_block
            .saturating_add(self.total_data_blocks.load(Ordering::Acquire));
        let cap = max_blks.min(data_end.saturating_sub(phys_block));
        let mut run = 1u64;
        while run < cap {
            let cur = phys_block + run;
            let idx = self.ag_index(cur);
            let step = self.group(idx).with_lock(|g| {
                let ag_end = g.start_block + g.total_blocks;
                if let Some((r_start, r_run)) = rb_find_le(&mut g.ref_runs, cur) {
                    let r_end = (r_start + r_run.len).min(ag_end);
                    if r_end > cur {
                        let shared = r_run.refcount != 1;
                        return (shared == first_shared, r_end - cur);
                    }
                }
                (!first_shared, 1)
            });
            if !step.0 {
                break;
            }
            run = (run + step.1).min(cap);
        }
        (first_shared, run)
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
            let (delta, next_cur) = self.group(idx).with_lock(|g| -> Result<(u64, u64)> {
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
            let next_cur = self.group(idx).with_lock(|g| -> Result<u64> {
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

            let n = self.active_groups.load(Ordering::Acquire);
            for idx in 0..n {
                let gmin = self.group_min_seq[idx].load(Ordering::Acquire);
                if gmin <= durable_seq {
                    let (freed_cnt, new_gmin) = self.group(idx).with_lock(|g| {
                        let mut freed_cnt = 0u64;
                        while let Some((seq, start, n)) = g.heap_peek() {
                            if seq > durable_seq {
                                break;
                            }
                            let Ok(off_res) = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)
                            else {
                                break;
                            };
                            let Ok(len_res) =
                                RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)
                            else {
                                break;
                            };
                            let _ = g.heap_pop();
                            g.free_range_raw_with_res(start, n, off_res, len_res);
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
            let (delta, next_cur) = self.group(idx).with_lock(|g| -> Result<(u64, u64)> {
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
        if !unsafe { bindings::granfs_bdev_discard_supported(bdev) } {
            return Err(Error::from_errno(-(bindings::EOPNOTSUPP as c_int)));
        }
        let data_bytes = self
            .total_data_blocks
            .load(Ordering::Acquire)
            .saturating_mul(BLOCK_SIZE_U64);
        if start_byte >= data_bytes || len_bytes < BLOCK_SIZE_U64 {
            return Err(EINVAL);
        }
        let end_byte = start_byte.saturating_add(len_bytes).min(data_bytes);
        if end_byte <= start_byte {
            return Err(EINVAL);
        }
        let data_off = self.data_start_block.saturating_mul(BLOCK_SIZE_U64);
        let min_blks = minlen_bytes.div_ceil(BLOCK_SIZE_U64).max(1);
        let eff_minlen = minlen_bytes.max(BLOCK_SIZE_U64);
        let mut trimmed_bytes = 0u64;

        let n = self.active_groups.load(Ordering::Acquire);
        for idx in 0..n {
            let ag = self.group(idx);
            let mut runs: KVec<(u64, u64)> = KVec::new();
            let cap_res = ag.with_lock(|g| -> Result {
                for (&r_start, &r_len) in g.free_by_offset.iter() {
                    if r_len >= min_blks {
                        let rs = r_start.saturating_sub(self.data_start_block) * BLOCK_SIZE_U64;
                        let re = rs + r_len * BLOCK_SIZE_U64;
                        let cs = rs.max(start_byte);
                        let ce = re.min(end_byte);
                        if ce > cs && (ce - cs) >= eff_minlen {
                            runs.push((data_off + cs, ce - cs), GFP_KERNEL)?;
                        }
                    }
                }
                Ok(())
            });
            cap_res?;
            for &(off, bytes) in runs.iter() {
                let rc = unsafe { bindings::granfs_bdev_discard(bdev, off, bytes) };
                if rc < 0 {
                    return Err(Error::from_errno(rc));
                }
                trimmed_bytes = trimmed_bytes.saturating_add(bytes);
            }
        }
        Ok(trimmed_bytes)
    }
}
