// SPDX-License-Identifier: GPL-2.0
//! Sharded per-AG contiguous extent allocator with split-capable CoW refcounts
//! (implicit refcount = 1; `ref_runs` stores ONLY shared runs with refcount >= 2),
//! H1 deferred block reclamation keyed by WAL sequence number, and v3 `AllocTree`
//! dirty-AG incremental persistence.

use crate::format::{NofsGuard, BLOCK_SIZE_U64};
use crate::wal::KernelWal;
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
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
    dirty: bool,
    /// Free runs indexed by `start_block -> len` for O(log N) coalescing.
    free_by_offset: RBTree<u64, u64>,
    /// Free runs indexed by `(len, start_block)` for O(log N) best-fit allocation.
    free_by_len: RBTree<(u64, u64), ()>,
    /// Shared allocated physical runs (`refcount >= 2`) indexed by `start_block -> RefRun`.
    /// Allocated blocks absent from both `free_by_offset` and `ref_runs` have implicit `refcount = 1`.
    ref_runs: RBTree<u64, RefRun>,
    /// RAM-only volatile allocations for `granfs.ephemeral` subtrees (`start_block -> len`).
    /// Subtracted from `free_by_offset`/`free_by_len` in RAM so durable writes never collide,
    /// and re-merged into `free_runs` during `AllocTree` commits so disk remains blind to them.
    ephemeral_runs: RBTree<u64, u64>,
    ephemeral_blocks: u64,
    /// RAM-only isolated allocations for uncommitted transactions and in-progress verity builds.
    /// Subtracted from `free_by_offset`/`free_by_len` in RAM and re-merged into `free_runs`
    /// during `AllocTree` commits until atomically promoted via `promote_tx_range`.
    tx_runs: RBTree<u64, u64>,
    tx_blocks: u64,
    /// RAM-only refcount pins held by open transactions that `FICLONERANGE`-reflinked live
    /// source extents (`start_block -> RefRun { len, refcount }`). Prevents live writers from
    /// overwriting in place (`is_exclusive_range` returns `false`) and intercepts implicit
    /// `1 -> 0` drops into `tx_runs` so live-source unlink never frees or discards pinned blocks.
    tx_pins: RBTree<u64, RefRun>,
    /// Binary min-heap of quarantined runs `(wal_seq, start_block, count)` (H1).
    deferred: KVec<(u64, u64, u64)>,
}

impl AllocGroupInner {
    fn new(start_block: u64, total_blocks: u64, populate_free: bool) -> Result<Self> {
        let _nofs = NofsGuard::new();
        let mut free_by_offset = RBTree::new();
        let mut free_by_len = RBTree::new();
        let mut free_blocks = 0u64;
        if populate_free && total_blocks > 0 {
            free_by_offset.try_create_and_insert(start_block, total_blocks, GFP_KERNEL)?;
            free_by_len.try_create_and_insert((total_blocks, start_block), (), GFP_KERNEL)?;
            free_blocks = total_blocks;
        }
        let ref_runs = RBTree::new();
        let ephemeral_runs = RBTree::new();
        let tx_runs = RBTree::new();
        let tx_pins = RBTree::new();
        let deferred = KVec::with_capacity(64, GFP_KERNEL)?;
        Ok(Self {
            start_block,
            total_blocks,
            free_blocks,
            dirty: false,
            free_by_offset,
            free_by_len,
            ref_runs,
            ephemeral_runs,
            ephemeral_blocks: 0,
            tx_runs,
            tx_blocks: 0,
            tx_pins,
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

    /// Allocate `count` contiguous 4 KiB blocks (best-fit O(log N)) with implicit refcount = 1.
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
                let _nofs = NofsGuard::new();
                self.free_by_offset
                    .try_create_and_insert(rem_start, rem_len, GFP_KERNEL)?;
            }
            if let Some(n) = len_node {
                let _ = self
                    .free_by_len
                    .insert(n.into_reservation().into_node((rem_len, rem_start), ()));
            } else {
                let _nofs = NofsGuard::new();
                self.free_by_len
                    .try_create_and_insert((rem_len, rem_start), (), GFP_KERNEL)?;
            }
        }

        self.free_blocks -= count;
        self.dirty = true;
        Ok(Some(ext_start))
    }

    /// Allocate `count` contiguous blocks strictly in RAM for `granfs.ephemeral` without dirtying `AllocTree`.
    fn alloc_ephemeral(&mut self, count: u64) -> Result<Option<u64>> {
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

        let _nofs = NofsGuard::new();
        let mut eph_res = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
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

        let mut run_start = ext_start;
        let mut run_len = count;
        if let Some((prev_start, prev_len)) = rb_find_lt(&mut self.ephemeral_runs, run_start) {
            if prev_start + prev_len == run_start {
                if let Some(n) = self.ephemeral_runs.remove_node(&prev_start) {
                    eph_res = n.into_reservation();
                }
                run_start = prev_start;
                run_len += prev_len;
            }
        }
        let run_end = run_start + run_len;
        if let Some(&next_len) = self.ephemeral_runs.get(&run_end) {
            if let Some(n) = self.ephemeral_runs.remove_node(&run_end) {
                eph_res = n.into_reservation();
            }
            run_len += next_len;
        }
        let _ = self
            .ephemeral_runs
            .insert(eph_res.into_node(run_start, run_len));

        self.free_blocks -= count;
        self.ephemeral_blocks += count;
        Ok(Some(ext_start))
    }

    fn alloc_tx(&mut self, count: u64) -> Result<Option<u64>> {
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

        let _nofs = NofsGuard::new();
        let mut tx_res = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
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

        let mut run_start = ext_start;
        let mut run_len = count;
        if let Some((prev_start, prev_len)) = rb_find_lt(&mut self.tx_runs, run_start) {
            if prev_start + prev_len == run_start {
                if let Some(n) = self.tx_runs.remove_node(&prev_start) {
                    tx_res = n.into_reservation();
                }
                run_start = prev_start;
                run_len += prev_len;
            }
        }
        let run_end = run_start + run_len;
        if let Some(&next_len) = self.tx_runs.get(&run_end) {
            if let Some(n) = self.tx_runs.remove_node(&run_end) {
                tx_res = n.into_reservation();
            }
            run_len += next_len;
        }
        let _ = self.tx_runs.insert(tx_res.into_node(run_start, run_len));

        self.free_blocks -= count;
        self.tx_blocks += count;
        Ok(Some(ext_start))
    }

    fn insert_tx_run_coalesced(&mut self, start: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        let _nofs = NofsGuard::new();
        let mut tx_res = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
        let mut run_start = start;
        let mut run_len = count;
        if let Some((prev_start, prev_len)) = rb_find_lt(&mut self.tx_runs, run_start) {
            if prev_start + prev_len == run_start {
                if let Some(n) = self.tx_runs.remove_node(&prev_start) {
                    tx_res = n.into_reservation();
                }
                run_start = prev_start;
                run_len += prev_len;
            }
        }
        let run_end = run_start + run_len;
        if let Some(&next_len) = self.tx_runs.get(&run_end) {
            if let Some(n) = self.tx_runs.remove_node(&run_end) {
                tx_res = n.into_reservation();
            }
            run_len += next_len;
        }
        let _ = self.tx_runs.insert(tx_res.into_node(run_start, run_len));
        self.tx_blocks = self.tx_blocks.saturating_add(count);
        Ok(())
    }

    fn remove_tx_range(&mut self, start: u64, count: u64, return_to_free: bool) -> Result<u64> {
        if count == 0 {
            return Ok(0);
        }
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        if !return_to_free {
            if let Some((r_start, r_len)) = rb_find_le(&mut self.tx_runs, start) {
                let r_end = r_start.checked_add(r_len).ok_or(EINVAL)?;
                if r_start <= start && r_end >= end {
                    if r_start == start && r_len == count {
                        let _ = self.tx_runs.remove_node(&r_start);
                        self.dirty = true;
                        self.tx_blocks = self.tx_blocks.saturating_sub(count);
                        return Ok(count);
                    } else if r_start == start && r_end > end {
                        if let Some(n) = self.tx_runs.remove_node(&r_start) {
                            let _ = self
                                .tx_runs
                                .insert(n.into_reservation().into_node(end, r_end - end));
                            self.dirty = true;
                            self.tx_blocks = self.tx_blocks.saturating_sub(count);
                            return Ok(count);
                        }
                    } else if r_start < start && r_end == end {
                        if let Some(n) = self.tx_runs.remove_node(&r_start) {
                            let _ = self
                                .tx_runs
                                .insert(n.into_reservation().into_node(r_start, start - r_start));
                            self.dirty = true;
                            self.tx_blocks = self.tx_blocks.saturating_sub(count);
                            return Ok(count);
                        }
                    }
                }
            }
        }
        let mut hits: KVec<(u64, u64)> = KVec::new();
        if let Some((r_start, r_len)) = rb_find_lt(&mut self.tx_runs, start) {
            if r_start + r_len > start {
                hits.push((r_start, r_len), GFP_KERNEL)?;
            }
        }
        let mut cur_opt = self.tx_runs.cursor_lower_bound(&start);
        while let Some(cur) = cur_opt {
            let (&r_start, &r_len) = cur.current();
            if r_start >= end {
                break;
            }
            hits.push((r_start, r_len), GFP_KERNEL)?;
            cur_opt = cur.move_next();
        }
        if hits.is_empty() {
            return Ok(0);
        }

        let mut total_removed = 0u64;
        for &(r_start, r_len) in hits.iter() {
            let r_end = r_start + r_len;
            let ov_s = r_start.max(start);
            let ov_e = r_end.min(end);
            if ov_e <= ov_s {
                continue;
            }
            let free_pair = if return_to_free {
                Some((
                    RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?,
                    RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?,
                ))
            } else {
                None
            };
            let extra_res = if r_start < ov_s && r_end > ov_e {
                Some(RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?)
            } else {
                None
            };

            let removed = self.tx_runs.remove_node(&r_start);
            let mut reusable = removed.map(|n| n.into_reservation());
            if r_start < ov_s {
                if let Some(res) = reusable.take() {
                    let _ = self
                        .tx_runs
                        .insert(res.into_node(r_start, ov_s - r_start));
                }
            }
            if r_end > ov_e {
                if let Some(res) = reusable.take().or(extra_res) {
                    let _ = self.tx_runs.insert(res.into_node(ov_e, r_end - ov_e));
                }
            }

            let span = ov_e - ov_s;
            if let Some((off_res, len_res)) = free_pair {
                let was_dirty = self.dirty;
                let _ = self.free_range_raw_with_res(ov_s, span, off_res, len_res);
                self.dirty = was_dirty;
            } else {
                self.dirty = true;
            }
            self.tx_blocks = self.tx_blocks.saturating_sub(span);
            total_removed += span;
        }
        Ok(total_removed)
    }

    /// Return `[start .. start + count)` from `ephemeral_runs` directly to `free_by_offset`/`free_by_len`
    /// without H1 quarantine or dirtying `AllocTree`.
    fn free_ephemeral_range(&mut self, start: u64, count: u64) -> Result<u64> {
        if count == 0 {
            return Ok(0);
        }
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        let mut hits: KVec<(u64, u64)> = KVec::new();
        if let Some((r_start, r_len)) = rb_find_lt(&mut self.ephemeral_runs, start) {
            if r_start + r_len > start {
                hits.push((r_start, r_len), GFP_KERNEL)?;
            }
        }
        let mut cur_opt = self.ephemeral_runs.cursor_lower_bound(&start);
        while let Some(cur) = cur_opt {
            let (&r_start, &r_len) = cur.current();
            if r_start >= end {
                break;
            }
            hits.push((r_start, r_len), GFP_KERNEL)?;
            cur_opt = cur.move_next();
        }
        if hits.is_empty() {
            return Ok(0);
        }

        let mut total_freed = 0u64;
        for &(r_start, r_len) in hits.iter() {
            let r_end = r_start + r_len;
            let ov_s = r_start.max(start);
            let ov_e = r_end.min(end);
            if ov_e <= ov_s {
                continue;
            }
            let off_res = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
            let len_res = RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?;
            let extra_res = if r_start < ov_s && r_end > ov_e {
                Some(RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?)
            } else {
                None
            };

            let removed = self.ephemeral_runs.remove_node(&r_start);
            let mut reusable = removed.map(|n| n.into_reservation());
            if r_start < ov_s {
                if let Some(res) = reusable.take() {
                    let _ = self
                        .ephemeral_runs
                        .insert(res.into_node(r_start, ov_s - r_start));
                }
            }
            if r_end > ov_e {
                if let Some(res) = reusable.take().or(extra_res) {
                    let _ = self
                        .ephemeral_runs
                        .insert(res.into_node(ov_e, r_end - ov_e));
                }
            }

            let freed = ov_e - ov_s;
            let was_dirty = self.dirty;
            let _ = self.free_range_raw_with_res(ov_s, freed, off_res, len_res);
            self.dirty = was_dirty;
            self.ephemeral_blocks = self.ephemeral_blocks.saturating_sub(freed);
            total_freed += freed;
        }
        Ok(total_freed)
    }

    /// Reserve `count` contiguous blocks from the **tail** of a free run `[S .. S + L)` with `L > count`
    /// so key `S` stays unchanged in `AllocTree`. Returns `(pool_start, old_len)` if found.
    fn tail_reserve(&mut self, count: u64) -> Result<Option<(u64, u64)>> {
        if count == 0 || self.free_blocks <= count {
            return Ok(None);
        }
        // Prefer strictly larger free run (`>= count + 1`) so key `ext_start` stays in `AllocTree`.
        let found = self
            .free_by_len
            .cursor_lower_bound(&(count + 1, 0))
            .map(|c| *c.current().0);
        let Some((ext_len, ext_start)) = found else {
            return Ok(None);
        };

        let _nofs = NofsGuard::new();
        let len_node = self.free_by_len.remove_node(&(ext_len, ext_start));
        let new_len = ext_len - count;
        if let Some(o_mut) = self.free_by_offset.get_mut(&ext_start) {
            *o_mut = new_len;
        }
        if let Some(n) = len_node {
            let _ = self
                .free_by_len
                .insert(n.into_reservation().into_node((new_len, ext_start), ()));
        } else {
            self.free_by_len
                .try_create_and_insert((new_len, ext_start), (), GFP_KERNEL)?;
        }
        self.free_blocks -= count;
        self.dirty = true;
        Ok(Some((ext_start + new_len, ext_len)))
    }

    fn tail_reserve_up_to(&mut self, max_count: u64) -> Result<Option<(u64, u64)>> {
        if max_count == 0 {
            return Ok(None);
        }
        let Some((ext_len, _)) = self.free_by_len.cursor_back().map(|c| *c.current().0) else {
            return Ok(None);
        };
        if ext_len < 2 {
            return Ok(None);
        }
        let take = max_count.min(ext_len - 1);
        let Some((pool_start, _)) = self.tail_reserve(take)? else {
            return Ok(None);
        };
        Ok(Some((pool_start, take)))
    }

    fn heap_rebuild(&mut self) {
        let len = self.deferred.len();
        if len <= 1 {
            return;
        }
        let mut start = len / 2;
        while start > 0 {
            start -= 1;
            let mut i = start;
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
        }
    }

    fn undo_dec_ref_checkpoint_range(&mut self, start: u64, count: u64) -> Result<u64> {
        if count == 0 {
            return Ok(0);
        }
        let end = start.checked_add(count).ok_or(EINVAL)?;
        let mut cur = start;
        let mut removed_deferred = 0u64;
        let mut modified_heap = false;
        while cur < end {
            let mut best: Option<(usize, u64, u64)> = None;
            for (i, &(seq, ds, dl)) in self.deferred.iter().enumerate() {
                if seq == u64::MAX && dl > 0 && ds < end && ds.saturating_add(dl) > cur {
                    if best.map_or(true, |(_, bds, _)| ds < bds) {
                        best = Some((i, ds, dl));
                    }
                }
            }
            let Some((idx, ds, dl)) = best else {
                self.inc_ref_allocated_range(cur, end - cur)?;
                break;
            };
            if cur < ds {
                self.inc_ref_allocated_range(cur, ds - cur)?;
            }
            let ov_s = cur.max(ds);
            let ov_e = end.min(ds + dl);
            let last = self.deferred.len() - 1;
            self.deferred.swap(idx, last);
            let _ = self.deferred.pop();
            if ov_s > ds {
                self.deferred.push((u64::MAX, ds, ov_s - ds), GFP_KERNEL)?;
            }
            if ds + dl > ov_e {
                self.deferred
                    .push((u64::MAX, ov_e, ds + dl - ov_e), GFP_KERNEL)?;
            }
            removed_deferred += ov_e - ov_s;
            modified_heap = true;
            cur = ov_e;
        }
        if modified_heap {
            self.heap_rebuild();
        }
        Ok(removed_deferred)
    }

    fn alloc_one_excluding(&mut self, skip_blks: &[u64]) -> Result<Option<u64>> {
        if self.free_blocks == 0 {
            return Ok(None);
        }
        let mut cur_opt = self.free_by_len.cursor_lower_bound(&(1, 0));
        let mut picked: Option<(u64, u64)> = None;
        while let Some(cur) = cur_opt {
            let &(ext_len, ext_start) = cur.current().0;
            if ext_len == 1 && skip_blks.iter().any(|&s| s == ext_start) {
                cur_opt = cur.move_next();
                continue;
            }
            picked = Some((ext_len, ext_start));
            break;
        }
        let Some((ext_len, ext_start)) = picked else {
            return Ok(None);
        };

        let len_node = self.free_by_len.remove_node(&(ext_len, ext_start));
        let off_node = self.free_by_offset.remove_node(&ext_start);
        if ext_len > 1 {
            let rem_start = ext_start + 1;
            let rem_len = ext_len - 1;
            if let Some(n) = off_node {
                let _ = self
                    .free_by_offset
                    .insert(n.into_reservation().into_node(rem_start, rem_len));
            } else {
                let _nofs = NofsGuard::new();
                self.free_by_offset
                    .try_create_and_insert(rem_start, rem_len, GFP_KERNEL)?;
            }
            if let Some(n) = len_node {
                let _ = self
                    .free_by_len
                    .insert(n.into_reservation().into_node((rem_len, rem_start), ()));
            } else {
                let _nofs = NofsGuard::new();
                self.free_by_len
                    .try_create_and_insert((rem_len, rem_start), (), GFP_KERNEL)?;
            }
        }

        self.free_blocks = self.free_blocks.saturating_sub(1);
        self.dirty = true;
        Ok(Some(ext_start))
    }

    fn free_range_raw_with_res(
        &mut self,
        mut start: u64,
        len: u64,
        mut off_res: RBTreeNodeReservation<u64, u64>,
        mut len_res: RBTreeNodeReservation<(u64, u64), ()>,
    ) -> u64 {
        if len == 0 {
            return 0;
        }
        static OVERLAP_WARNED: AtomicBool = AtomicBool::new(false);
        let mut end = start.saturating_add(len);
        let mut existing_covered = 0u64;

        if let Some((prev_start, prev_len)) = rb_find_lt(&mut self.free_by_offset, start) {
            let prev_end = prev_start.saturating_add(prev_len);
            if prev_end >= start {
                if prev_end > start && !OVERLAP_WARNED.swap(true, Ordering::Relaxed) {
                    pr_warn!(
                        "granfs: free_range_raw_with_res overlap with prev [{}, {}) vs [{}, {})\n",
                        prev_start,
                        prev_end,
                        start,
                        end
                    );
                }
                if let Some(n) = self.free_by_offset.remove_node(&prev_start) {
                    off_res = n.into_reservation();
                }
                if let Some(n) = self.free_by_len.remove_node(&(prev_len, prev_start)) {
                    len_res = n.into_reservation();
                }
                existing_covered = existing_covered.saturating_add(prev_len);
                start = prev_start;
                end = end.max(prev_end);
            }
        }

        while let Some((next_start, next_len)) = self
            .free_by_offset
            .cursor_lower_bound(&start)
            .map(|c| (*c.current().0, *c.current().1))
        {
            if next_start > end {
                break;
            }
            let next_end = next_start.saturating_add(next_len);
            if next_start < end && !OVERLAP_WARNED.swap(true, Ordering::Relaxed) {
                pr_warn!(
                    "granfs: free_range_raw_with_res overlap with next [{}, {}) vs [{}, {})\n",
                    next_start,
                    next_end,
                    start,
                    end
                );
            }
            if let Some(n) = self.free_by_offset.remove_node(&next_start) {
                off_res = n.into_reservation();
            }
            if let Some(n) = self.free_by_len.remove_node(&(next_len, next_start)) {
                len_res = n.into_reservation();
            }
            existing_covered = existing_covered.saturating_add(next_len);
            end = end.max(next_end);
        }

        let merged_len = end.saturating_sub(start);
        let net_added = merged_len.saturating_sub(existing_covered);
        self.free_blocks = self.free_blocks.saturating_add(net_added);
        self.dirty = true;

        let _ = self
            .free_by_offset
            .insert(off_res.into_node(start, merged_len));
        let _ = self
            .free_by_len
            .insert(len_res.into_node((merged_len, start), ()));
        net_added
    }

    fn insert_free_run_direct(&mut self, start: u64, len: u64) -> Result<u64> {
        if len == 0 {
            return Ok(0);
        }
        let _nofs = NofsGuard::new();
        let off_res = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
        let len_res = RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?;
        Ok(self.free_range_raw_with_res(start, len, off_res, len_res))
    }

    /// Remove any overlap of `[start .. start + count)` from `free_by_offset` and return the
    /// sub-ranges that WERE free (newly allocated `0 -> 1`).
    fn mark_allocated_from_free_collect(
        &mut self,
        start: u64,
        count: u64,
    ) -> Result<KVec<(u64, u64)>> {
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        let mut hits: KVec<(u64, u64)> = KVec::new();
        let mut newly_allocated: KVec<(u64, u64)> = KVec::new();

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
            let ov_s = f_start.max(start);
            let ov_e = f_end.min(end);
            if ov_e > ov_s {
                self.free_blocks -= ov_e - ov_s;
                self.dirty = true;
                newly_allocated.push((ov_s, ov_e - ov_s), GFP_KERNEL)?;
            }
        }
        Ok(newly_allocated)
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

    fn split_tx_pin_at(&mut self, split_at: u64) -> Result {
        let Some((r_start, r_run)) = rb_find_lt(&mut self.tx_pins, split_at) else {
            return Ok(());
        };
        let r_end = r_start + r_run.len;
        if r_end > split_at {
            let _nofs = NofsGuard::new();
            let res = RBTreeNodeReservation::<u64, RefRun>::new(GFP_KERNEL)?;
            if let Some(r_mut) = self.tx_pins.get_mut(&r_start) {
                r_mut.len = split_at - r_start;
            }
            let _ = self.tx_pins.insert(res.into_node(
                split_at,
                RefRun {
                    len: r_end - split_at,
                    refcount: r_run.refcount,
                },
            ));
        }
        Ok(())
    }

    fn coalesce_tx_pins_around(&mut self, start: u64, end: u64) {
        let prev_start = rb_find_lt(&mut self.tx_pins, start)
            .map(|(s, _)| s)
            .unwrap_or(start);
        let mut to_merge: KVec<(u64, RefRun)> = KVec::new();
        let mut cur_opt = self.tx_pins.cursor_lower_bound(&prev_start);
        while let Some(cur) = cur_opt {
            let (&s, &r) = cur.current();
            if s > end {
                break;
            }
            if to_merge.push((s, r), GFP_KERNEL).is_err() {
                return;
            }
            cur_opt = cur.move_next();
        }
        if to_merge.len() <= 1 {
            return;
        }
        let mut prev = to_merge[0];
        for i in 1..to_merge.len() {
            let cur = to_merge[i];
            if prev.0 + prev.1.len == cur.0 && prev.1.refcount == cur.1.refcount {
                let _ = self.tx_pins.remove(&cur.0);
                if let Some(pm) = self.tx_pins.get_mut(&prev.0) {
                    pm.len += cur.1.len;
                }
                prev.1.len += cur.1.len;
            } else {
                prev = cur;
            }
        }
    }

    fn overlaps_tx_pins(&mut self, start: u64, end: u64) -> bool {
        if let Some((r_start, r_run)) = rb_find_lt(&mut self.tx_pins, start) {
            if r_start + r_run.len > start {
                return true;
            }
        }
        if let Some(cur) = self.tx_pins.cursor_lower_bound(&start) {
            if *cur.current().0 < end {
                return true;
            }
        }
        false
    }

    fn pin_tx_ref_range(&mut self, start: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        self.split_tx_pin_at(start)?;
        self.split_tx_pin_at(end)?;
        let mut cur = start;
        while cur < end {
            if let Some(r_mut) = self.tx_pins.get_mut(&cur) {
                let seg_end = (cur + r_mut.len).min(end);
                r_mut.refcount = r_mut.refcount.saturating_add(1);
                cur = seg_end;
            } else {
                let next_s = self
                    .tx_pins
                    .cursor_lower_bound(&cur)
                    .map(|c| (*c.current().0).min(end))
                    .unwrap_or(end);
                let seg_len = next_s - cur;
                self.tx_pins.try_create_and_insert(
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
        self.coalesce_tx_pins_around(start, end);
        Ok(())
    }

    /// Release an implicit `1 -> 0` drop of `[start .. start + count)`:
    /// sub-ranges overlapping `tx_pins` move into `tx_runs` instead of being freed/discarded.
    /// Returns `(freed_to_free_list, moved_to_tx_runs)`.
    fn release_implicit_zero_to_free_or_tx(&mut self, start: u64, count: u64) -> Result<(u64, u64)> {
        if count == 0 {
            return Ok((0, 0));
        }
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        let mut pinned_segs: KVec<(u64, u64)> = KVec::new();
        if let Some((rs, rr)) = rb_find_lt(&mut self.tx_pins, start) {
            let ov_e = (rs + rr.len).min(end);
            if ov_e > start {
                pinned_segs.push((start, ov_e - start), GFP_KERNEL)?;
            }
        }
        let mut cur_opt = self.tx_pins.cursor_lower_bound(&start);
        while let Some(cur) = cur_opt {
            let (&rs, &rr) = cur.current();
            if rs >= end {
                break;
            }
            let ov_e = (rs + rr.len).min(end);
            if ov_e > rs {
                pinned_segs.push((rs, ov_e - rs), GFP_KERNEL)?;
            }
            cur_opt = cur.move_next();
        }
        let mut freed = 0u64;
        let mut moved = 0u64;
        let mut cursor = start;
        for &(ps, plen) in pinned_segs.iter() {
            if ps > cursor {
                let fl = ps - cursor;
                let off_r = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
                let len_r = RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?;
                freed = freed.saturating_add(self.free_range_raw_with_res(cursor, fl, off_r, len_r));
            }
            self.insert_tx_run_coalesced(ps, plen)?;
            moved += plen;
            cursor = ps + plen;
        }
        if cursor < end {
            let fl = end - cursor;
            let off_r = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
            let len_r = RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?;
            freed = freed.saturating_add(self.free_range_raw_with_res(cursor, fl, off_r, len_r));
        }
        Ok((freed, moved))
    }

    /// Collect overlapping sub-ranges of `tx_runs` inside `[start .. end)`.
    fn collect_tx_run_overlaps(&mut self, start: u64, end: u64) -> Result<KVec<(u64, u64)>> {
        let mut ovs: KVec<(u64, u64)> = KVec::new();
        if let Some((rs, rlen)) = rb_find_lt(&mut self.tx_runs, start) {
            let ov_e = (rs + rlen).min(end);
            if ov_e > start {
                ovs.push((start, ov_e - start), GFP_KERNEL)?;
            }
        }
        let mut cur_opt = self.tx_runs.cursor_lower_bound(&start);
        while let Some(cur) = cur_opt {
            let (&rs, &rlen) = cur.current();
            if rs >= end {
                break;
            }
            let ov_e = (rs + rlen).min(end);
            if ov_e > rs {
                ovs.push((rs, ov_e - rs), GFP_KERNEL)?;
            }
            cur_opt = cur.move_next();
        }
        Ok(ovs)
    }

    /// Decrement `tx_pins` across `[start .. start + count)`. Any sub-range that drops to 0 pins
    /// AND currently resides in `tx_runs` (from an unlinked live source) is freed back to free list.
    /// Returns `(freed_to_free, removed_from_tx)`.
    fn release_tx_pinned_range_inner(&mut self, start: u64, count: u64) -> Result<(u64, u64)> {
        if count == 0 {
            return Ok((0, 0));
        }
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        self.split_tx_pin_at(start)?;
        self.split_tx_pin_at(end)?;
        let mut dropped: KVec<(u64, u64)> = KVec::new();
        let mut cur = start;
        while cur < end {
            let Some(entry) = self.tx_pins.find_mut(&cur) else {
                let next_s = self
                    .tx_pins
                    .cursor_lower_bound(&cur)
                    .map(|c| (*c.current().0).min(end))
                    .unwrap_or(end);
                cur = next_s;
                continue;
            };
            let len = entry.get().len;
            let rc = entry.get().refcount;
            let seg_end = (cur + len).min(end);
            if rc <= 1 {
                let _ = entry.remove();
                dropped.push((cur, seg_end - cur), GFP_KERNEL)?;
            } else {
                entry.into_mut().refcount = rc - 1;
            }
            cur = seg_end;
        }
        let mut freed_total = 0u64;
        let mut tx_rem_total = 0u64;
        for &(ds, dl) in dropped.iter() {
            let ovs = self.collect_tx_run_overlaps(ds, ds + dl)?;
            for &(os, ol) in ovs.iter() {
                let before = self.free_blocks;
                let rem = self.remove_tx_range(os, ol, true)?;
                freed_total += self.free_blocks.saturating_sub(before);
                tx_rem_total += rem;
            }
        }
        self.coalesce_tx_pins_around(start, end);
        Ok((freed_total, tx_rem_total))
    }

    /// Promote a `tx_pins` range during `TX_COMMIT` Phase 1:
    /// sub-ranges transferred to `tx_runs` (live source unlinked) are promoted to implicit refcount 1;
    /// still-live sub-ranges get `inc_ref_allocated_range` (refcount >= 2); then `tx_pins` is decremented.
    fn promote_tx_pinned_range_inner(
        &mut self,
        start: u64,
        count: u64,
        tx_promoted_out: &mut KVec<(u64, u64)>,
        inc_ref_out: &mut KVec<(u64, u64)>,
    ) -> Result<u64> {
        if count == 0 {
            return Ok(0);
        }
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
        let tx_ovs = self.collect_tx_run_overlaps(start, end)?;
        let mut tx_removed = 0u64;
        let mut cursor = start;
        for &(os, ol) in tx_ovs.iter() {
            if os > cursor {
                let seg_len = os - cursor;
                self.inc_ref_allocated_range(cursor, seg_len)?;
                inc_ref_out.push((cursor, seg_len), GFP_KERNEL)?;
            }
            let r = self.remove_tx_range(os, ol, false)?;
            tx_removed += r;
            tx_promoted_out.push((os, ol), GFP_KERNEL)?;
            cursor = os + ol;
        }
        if cursor < end {
            let seg_len = end - cursor;
            self.inc_ref_allocated_range(cursor, seg_len)?;
            inc_ref_out.push((cursor, seg_len), GFP_KERNEL)?;
        }
        // Decrement `tx_pins` now that ownership moved into `AllocTree` (without freeing `tx_runs`).
        self.split_tx_pin_at(start)?;
        self.split_tx_pin_at(end)?;
        let mut cur = start;
        while cur < end {
            let Some(entry) = self.tx_pins.find_mut(&cur) else {
                let next_s = self
                    .tx_pins
                    .cursor_lower_bound(&cur)
                    .map(|c| (*c.current().0).min(end))
                    .unwrap_or(end);
                cur = next_s;
                continue;
            };
            let len = entry.get().len;
            let rc = entry.get().refcount;
            let seg_end = (cur + len).min(end);
            if rc <= 1 {
                let _ = entry.remove();
            } else {
                entry.into_mut().refcount = rc - 1;
            }
            cur = seg_end;
        }
        self.coalesce_tx_pins_around(start, end);
        Ok(tx_removed)
    }

    /// True iff no entry in `ref_runs` (refcount >= 2) OR `tx_pins` overlaps `[start .. start + count)`.
    fn is_exclusive_range(&mut self, start: u64, count: u64) -> bool {
        if count == 0 {
            return true;
        }
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        if let Some((r_start, r_run)) = rb_find_lt(&mut self.ref_runs, start) {
            if r_start + r_run.len > start {
                return false;
            }
        }
        if let Some(cur) = self.ref_runs.cursor_lower_bound(&start) {
            if *cur.current().0 < end {
                return false;
            }
        }
        if self.overlaps_tx_pins(start, end) {
            return false;
        }
        true
    }

    fn refcount_of_block(&mut self, blk: u64) -> u32 {
        if let Some((r_start, r_run)) = rb_find_le(&mut self.ref_runs, blk) {
            if r_start + r_run.len > blk {
                return r_run.refcount;
            }
        }
        if let Some((f_start, f_len)) = rb_find_le(&mut self.free_by_offset, blk) {
            if f_start + f_len > blk {
                return 0;
            }
        }
        1
    }

    fn coalesce_ref_around(&mut self, start: u64, end: u64) {
        let prev_start = rb_find_lt(&mut self.ref_runs, start)
            .map(|(s, _)| s)
            .unwrap_or(start);
        let mut to_merge: KVec<(u64, RefRun)> = KVec::new();
        let mut cur_opt = self.ref_runs.cursor_lower_bound(&prev_start);
        while let Some(cur) = cur_opt {
            let (&s, &r) = cur.current();
            if s > end {
                break;
            }
            if to_merge.push((s, r), GFP_KERNEL).is_err() {
                return;
            }
            cur_opt = cur.move_next();
        }
        if to_merge.len() <= 1 {
            return;
        }
        let mut prev = to_merge[0];
        for i in 1..to_merge.len() {
            let cur = to_merge[i];
            if prev.0 + prev.1.len == cur.0 && prev.1.refcount == cur.1.refcount {
                let _ = self.ref_runs.remove(&cur.0);
                if let Some(pm) = self.ref_runs.get_mut(&prev.0) {
                    pm.len += cur.1.len;
                }
                prev.1.len += cur.1.len;
            } else {
                prev = cur;
            }
        }
    }

    fn overlaps_free_or_volatile_or_deferred(&mut self, start: u64, end: u64) -> bool {
        if let Some((rs, rlen)) = rb_find_lt(&mut self.free_by_offset, start) {
            if rs.saturating_add(rlen) > start {
                return true;
            }
        }
        if let Some(cur) = self.free_by_offset.cursor_lower_bound(&start) {
            if *cur.current().0 < end {
                return true;
            }
        }
        if let Some((rs, rlen)) = rb_find_lt(&mut self.ephemeral_runs, start) {
            if rs.saturating_add(rlen) > start {
                return true;
            }
        }
        if let Some(cur) = self.ephemeral_runs.cursor_lower_bound(&start) {
            if *cur.current().0 < end {
                return true;
            }
        }
        if let Some((rs, rlen)) = rb_find_lt(&mut self.tx_runs, start) {
            if rs.saturating_add(rlen) > start {
                return true;
            }
        }
        if let Some(cur) = self.tx_runs.cursor_lower_bound(&start) {
            if *cur.current().0 < end {
                return true;
            }
        }
        for &(_seq, ds, dl) in self.deferred.iter() {
            if dl > 0 && ds < end && ds.saturating_add(dl) > start {
                return true;
            }
        }
        if let Some((rs, rr)) = rb_find_lt(&mut self.ref_runs, start) {
            if rs.saturating_add(rr.len) > start && rr.refcount >= u32::MAX - 1 {
                return true;
            }
        }
        let mut cur_opt = self.ref_runs.cursor_lower_bound(&start);
        while let Some(cur) = cur_opt {
            let (&rs, &rr) = cur.current();
            if rs >= end {
                break;
            }
            if rr.refcount >= u32::MAX - 1 {
                return true;
            }
            cur_opt = cur.move_next();
        }
        false
    }

    fn try_inc_ref_live_durable_range(&mut self, start: u64, count: u64) -> Result<bool> {
        if count == 0 {
            return Ok(true);
        }
        let end = start.checked_add(count).ok_or(EINVAL)?;
        if self.overlaps_free_or_volatile_or_deferred(start, end) {
            return Ok(false);
        }
        self.inc_ref_allocated_range(start, count)?;
        Ok(true)
    }

    /// Increment refcount of already-allocated `[start .. start + count)`:
    /// implicit `1 -> 2` (inserts into `ref_runs`) or `k -> k + 1`!
    fn inc_ref_allocated_range(&mut self, start: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        let _nofs = NofsGuard::new();
        let end = start.checked_add(count).ok_or(EINVAL)?;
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
                        refcount: 2,
                    },
                    GFP_KERNEL,
                )?;
                cur = next_s;
            }
        }
        self.coalesce_ref_around(start, end);
        self.dirty = true;
        Ok(())
    }

    /// Replay `AddExtent`: sub-ranges in free list become allocated (`0 -> 1`);
    /// sub-ranges already allocated get `inc_ref` (`k -> k + 1`).
    fn replay_add_extent_range(&mut self, start: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        let end = start + count;
        let freed_segs = self.mark_allocated_from_free_collect(start, count)?;
        // Any complement of `freed_segs` inside `[start .. end)` was already allocated -> inc_ref!
        let mut cursor = start;
        for &(fs, fl) in freed_segs.iter() {
            if fs > cursor {
                self.inc_ref_allocated_range(cursor, fs - cursor)?;
            }
            cursor = cursor.max(fs + fl);
        }
        if cursor < end {
            self.inc_ref_allocated_range(cursor, end - cursor)?;
        }
        Ok(())
    }

    /// Decrement refcount across `[start .. start + count)`.
    /// Sub-ranges with `refcount > 2` become `refcount - 1`; `refcount == 2` drops to implicit `1`;
    /// implicit `refcount == 1` drops to `0` (deferred or freed).
    fn dec_ref_range_internal(
        &mut self,
        start: u64,
        count: u64,
        defer_seq: Option<u64>,
        moved_to_tx: &mut u64,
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

        // Plan segments across [start .. end) AFTER conceptual split:
        // collect `(seg_start, seg_len, is_shared_ref_entry)`.
        let mut segs: KVec<(u64, u64, bool)> = KVec::new();
        let mut cursor = start;
        if let Some((rs, rr)) = rb_find_lt(&mut self.ref_runs, start) {
            let re = (rs + rr.len).min(end);
            if re > start {
                segs.push((start, re - start, true), GFP_KERNEL)?;
                cursor = re;
            }
        }
        let mut cur_opt = self.ref_runs.cursor_lower_bound(&cursor);
        while let Some(cur) = cur_opt {
            let (&rs, &rr) = cur.current();
            if rs >= end {
                break;
            }
            if rs > cursor {
                segs.push((cursor, rs - cursor, false), GFP_KERNEL)?;
            }
            let re = (rs + rr.len).min(end);
            segs.push((rs, re - rs, true), GFP_KERNEL)?;
            cursor = re;
            cur_opt = cur.move_next();
        }
        if cursor < end {
            segs.push((cursor, end - cursor, false), GFP_KERNEL)?;
        }

        let implicit_count = segs.iter().filter(|&&(_, _, is_shared)| !is_shared).count();
        let mut free_res_pairs: KVec<(
            RBTreeNodeReservation<u64, u64>,
            RBTreeNodeReservation<(u64, u64), ()>,
        )> = KVec::new();
        if implicit_count > 0 {
            if defer_seq.is_some() {
                self.deferred.reserve(implicit_count, GFP_KERNEL)?;
            } else {
                free_res_pairs.reserve(implicit_count, GFP_KERNEL)?;
                for _ in 0..implicit_count {
                    let r1 = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
                    let r2 = RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?;
                    free_res_pairs.push((r1, r2), GFP_KERNEL)?;
                }
            }
        }

        // Apply splits infallibly using pre-reserved nodes.
        if let Some(r) = split_res1.take() {
            let _ = self.split_ref_at_with_res(start, Some(r));
        }
        if let Some(r) = split_res2.take() {
            let _ = self.split_ref_at_with_res(end, Some(r));
        }

        let mut deferred_added = 0u64;
        for &(seg_s, seg_len, is_shared) in segs.iter() {
            if is_shared {
                if let Some(entry) = self.ref_runs.find_mut(&seg_s) {
                    let rc = entry.get().refcount;
                    if rc <= 2 {
                        let _ = entry.remove();
                    } else {
                        entry.into_mut().refcount = rc - 1;
                    }
                }
            } else if let Some(seq) = defer_seq {
                let _ = self.heap_push((seq, seg_s, seg_len));
                deferred_added += seg_len;
            } else if self.overlaps_tx_pins(seg_s, seg_s + seg_len) {
                if let Ok((_, mv)) = self.release_implicit_zero_to_free_or_tx(seg_s, seg_len) {
                    *moved_to_tx += mv;
                }
            } else if let Some((off_r, len_r)) = free_res_pairs.pop() {
                let _ = self.free_range_raw_with_res(seg_s, seg_len, off_r, len_r);
            }
        }
        self.coalesce_ref_around(start, end);
        self.dirty = true;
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
    fn new(start_block: u64, total_blocks: u64, populate_free: bool) -> Result<Self> {
        let lock = UnsafeCell::new(unsafe { core::mem::zeroed() });
        Ok(Self {
            lock,
            inner: UnsafeCell::new(AllocGroupInner::new(
                start_block,
                total_blocks,
                populate_free,
            )?),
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

    #[inline]
    fn try_with_lock<R>(&self, f: impl FnOnce(&mut AllocGroupInner) -> R) -> Option<R> {
        let _nofs = NofsGuard::new();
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

/// Snapshot of a dirty AG's exact `AllocTree` items for atomic checkpointing.
pub struct DirtyAgSnapshot {
    pub ag_id: u64,
    pub start_block: u64,
    pub total_blocks: u64,
    pub free_runs: KVec<(u64, u64)>,
    pub shared_runs: KVec<(u64, u64, u32)>,
}

/// Pre-allocated, rollback-safe online grow plan built under `GFP_NOFS` before mutating state.
pub struct GrowPlan {
    pub new_total_data_blocks: u64,
    pub added_blocks: u64,
    pub old_groups: usize,
    pub new_groups: usize,
    pub extend_last_range: Option<(u64, u64)>,
    extend_last: Option<(
        u64,
        u64,
        RBTreeNodeReservation<u64, u64>,
        RBTreeNodeReservation<(u64, u64), ()>,
    )>,
    new_ags: KVec<(u64, KBox<AllocGroup>)>,
}

impl GrowPlan {
    pub fn collect_new_ag_bounds(&self) -> Result<KVec<(u64, u64, u64)>> {
        let mut out = KVec::with_capacity(self.new_ags.len(), GFP_KERNEL)?;
        for (i, &(_start, ref ag)) in self.new_ags.iter().enumerate() {
            let (s, l) = ag.with_lock(|g| (g.start_block, g.total_blocks));
            out.push(((self.old_groups + i) as u64, s, l), GFP_KERNEL)?;
        }
        Ok(out)
    }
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
    ephemeral_blocks_total: AtomicU64,
    tx_blocks_total: AtomicU64,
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
                drop(unsafe { KBox::from_raw(ptr) });
            }
        }
    }
}

impl ExtentAllocator {
    /// Load allocator directly from v3 `AllocTree` items (`O(free_runs + shared_runs)`).
    pub fn from_alloc_tree(
        data_start_block: u64,
        total_blocks: u64,
        num_groups: u32,
        ag_size_blocks: u64,
        ag_descs: &[(u64, u64, u64)],        // (ag_id, start, total)
        free_runs: &[(u64, u64, u64)],       // (ag_id, start, len)
        shared_runs: &[(u64, u64, u64, u32)], // (ag_id, start, len, refcount)
    ) -> Result<KBox<Self>> {
        let total_data_blocks = total_blocks.saturating_sub(data_start_block);
        let num_groups = (num_groups as usize).clamp(1, MAX_ALLOC_GROUPS);
        let ag_size = ag_size_blocks.max(1);

        let mut alloc_box = KBox::<Self>::new_uninit(GFP_KERNEL)?;
        let alloc = unsafe {
            let p = alloc_box.as_mut_ptr();
            ptr::write_bytes(p, 0, 1);
            ptr::write(ptr::addr_of_mut!((*p).data_start_block), data_start_block);
            ptr::write(
                ptr::addr_of_mut!((*p).total_data_blocks),
                AtomicU64::new(total_data_blocks),
            );
            ptr::write(ptr::addr_of_mut!((*p).ag_size_blocks), ag_size);
            ptr::write(
                ptr::addr_of_mut!((*p).active_groups),
                AtomicUsize::new(num_groups),
            );
            for slot in (*p).group_min_seq.iter_mut() {
                *slot.get_mut() = u64::MAX;
            }
            ptr::write(
                ptr::addr_of_mut!((*p).global_min_seq),
                AtomicU64::new(u64::MAX),
            );
            alloc_box.assume_init()
        };

        // Determine AG boundaries from `ag_descs` if complete, else deterministic `ag_size`.
        let mut cur = data_start_block;
        for i in 0..num_groups {
            let (ag_start, ag_len) = if let Some(&(_, s, l)) =
                ag_descs.iter().find(|&&(id, _, _)| id == i as u64)
            {
                (s, l)
            } else {
                let rem = total_blocks.saturating_sub(cur);
                let len = if i + 1 == num_groups {
                    rem
                } else {
                    ag_size.min(rem)
                };
                cur += len;
                (cur - len, len)
            };
            let ag = KBox::new(AllocGroup::new(ag_start, ag_len, false)?, GFP_KERNEL)?;
            unsafe { bindings::granfs_mutex_init_class(ag.lock.get(), 0) };
            alloc.ag_starts[i].store(ag_start, Ordering::Relaxed);
            alloc.groups[i].store(KBox::into_raw(ag), Ordering::Release);
        }

        let mut total_free = 0u64;
        for &(ag_id, f_start, f_len) in free_runs {
            let idx = ag_id as usize;
            if idx >= num_groups {
                return Err(EINVAL);
            }
            alloc.check_range(f_start, f_len)?;
            let added = alloc.group(idx).with_lock(|g| -> Result<u64> {
                if f_start < g.start_block || f_start + f_len > g.start_block + g.total_blocks {
                    return Err(EINVAL);
                }
                let net = g.insert_free_run_direct(f_start, f_len)?;
                g.dirty = false;
                Ok(net)
            })?;
            total_free = total_free.saturating_add(added);
        }
        alloc.free_blocks_total.store(total_free, Ordering::Release);

        for &(ag_id, s_start, s_len, rc) in shared_runs {
            let idx = ag_id as usize;
            if idx >= num_groups || rc < 2 || s_len == 0 {
                return Err(EINVAL);
            }
            alloc.check_range(s_start, s_len)?;
            alloc.group(idx).with_lock(|g| -> Result {
                if s_start < g.start_block || s_start + s_len > g.start_block + g.total_blocks {
                    return Err(EINVAL);
                }
                let _nofs = NofsGuard::new();
                g.ref_runs.try_create_and_insert(
                    s_start,
                    RefRun {
                        len: s_len,
                        refcount: rc,
                    },
                    GFP_KERNEL,
                )?;
                Ok(())
            })?;
        }

        Ok(alloc)
    }

    #[inline]
    fn group(&self, idx: usize) -> &AllocGroup {
        let ptr = self.groups[idx].load(Ordering::Acquire);
        unsafe { &*ptr }
    }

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
    pub fn ephemeral_blocks(&self) -> u64 {
        self.ephemeral_blocks_total.load(Ordering::Acquire)
    }

    #[inline]
    pub fn tx_blocks(&self) -> u64 {
        self.tx_blocks_total.load(Ordering::Acquire)
    }

    #[inline]
    pub fn deferred_blocks(&self) -> u64 {
        self.deferred_blocks.load(Ordering::Relaxed)
    }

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
    pub fn ag_index_of(&self, block: u64) -> usize {
        self.ag_index(block)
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

    pub fn alloc_ephemeral(&self, hint: u64, count: u64) -> Result<u64> {
        if count == 0 {
            return Err(EINVAL);
        }
        let n = self.active_groups.load(Ordering::Acquire);
        let start_ag = (hint as usize) % n;
        for pass in 0..2 {
            for i in 0..n {
                let ag = self.group((start_ag + i) % n);
                let res_opt = if pass == 0 {
                    ag.try_with_lock(|g| g.alloc_ephemeral(count))
                } else {
                    Some(ag.with_lock(|g| g.alloc_ephemeral(count)))
                };
                if let Some(res) = res_opt {
                    if let Some(blk) = res? {
                        self.free_blocks_total.fetch_sub(count, Ordering::Relaxed);
                        self.ephemeral_blocks_total.fetch_add(count, Ordering::Relaxed);
                        return Ok(blk);
                    }
                }
            }
        }
        Err(ENOSPC)
    }

    pub fn alloc_ephemeral_with_reclaim(
        &self,
        hint: u64,
        count: u64,
        wal: &KernelWal,
        discard_bdev: *mut bindings::block_device,
    ) -> Result<u64> {
        match self.alloc_ephemeral(hint, count) {
            Err(e) if e == ENOSPC && self.deferred_blocks() > 0 => {
                let seq = wal.current_seq();
                wal.sync_to_with(seq, false)?;
                self.release_deferred(wal.durable_seq(), discard_bdev);
                self.alloc_ephemeral(hint, count)
            }
            r => r,
        }
    }

    pub fn free_ephemeral(&self, phys_block: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (freed, removed, next_cur) =
                self.group(idx).with_lock(|g| -> Result<(u64, u64, u64)> {
                    let ag_end = g.start_block + g.total_blocks;
                    let seg_end = end.min(ag_end);
                    if seg_end <= cur {
                        return Err(EINVAL);
                    }
                    let before = g.free_blocks;
                    let r = g.free_ephemeral_range(cur, seg_end - cur)?;
                    Ok((g.free_blocks.saturating_sub(before), r, seg_end))
                })?;
            if freed > 0 {
                self.free_blocks_total.fetch_add(freed, Ordering::Relaxed);
            }
            if removed > 0 {
                self.ephemeral_blocks_total
                    .fetch_sub(removed, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

    pub fn alloc_tx(&self, hint: u64, count: u64) -> Result<u64> {
        if count == 0 {
            return Err(EINVAL);
        }
        let n = self.active_groups.load(Ordering::Acquire);
        let start_ag = (hint as usize) % n;
        for pass in 0..2 {
            for i in 0..n {
                let ag = self.group((start_ag + i) % n);
                let res_opt = if pass == 0 {
                    ag.try_with_lock(|g| g.alloc_tx(count))
                } else {
                    Some(ag.with_lock(|g| g.alloc_tx(count)))
                };
                if let Some(res) = res_opt {
                    if let Some(blk) = res? {
                        self.free_blocks_total.fetch_sub(count, Ordering::Relaxed);
                        self.tx_blocks_total.fetch_add(count, Ordering::Relaxed);
                        return Ok(blk);
                    }
                }
            }
        }
        Err(ENOSPC)
    }

    pub fn alloc_tx_with_reclaim(
        &self,
        hint: u64,
        count: u64,
        wal: &KernelWal,
        discard_bdev: *mut bindings::block_device,
    ) -> Result<u64> {
        match self.alloc_tx(hint, count) {
            Err(e) if e == ENOSPC && self.deferred_blocks() > 0 => {
                let seq = wal.current_seq();
                wal.sync_to_with(seq, false)?;
                self.release_deferred(wal.durable_seq(), discard_bdev);
                self.alloc_tx(hint, count)
            }
            r => r,
        }
    }

    pub fn free_tx_range(&self, phys_block: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (freed, removed, next_cur) =
                self.group(idx).with_lock(|g| -> Result<(u64, u64, u64)> {
                    let ag_end = g.start_block + g.total_blocks;
                    let seg_end = end.min(ag_end);
                    if seg_end <= cur {
                        return Err(EINVAL);
                    }
                    let before = g.free_blocks;
                    let r = g.remove_tx_range(cur, seg_end - cur, true)?;
                    Ok((g.free_blocks.saturating_sub(before), r, seg_end))
                })?;
            if freed > 0 {
                self.free_blocks_total.fetch_add(freed, Ordering::Relaxed);
            }
            if removed > 0 {
                self.tx_blocks_total.fetch_sub(removed, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

    /// Atomically transition `[phys_block .. phys_block + count)` from `tx_runs` to durable
    /// allocated blocks (implicit refcount = 1). Returns how many blocks were promoted.
    pub fn promote_tx_range(&self, phys_block: u64, count: u64) -> Result<u64> {
        if count == 0 {
            return Ok(0);
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        let mut promoted_total = 0u64;
        while cur < end {
            let idx = self.ag_index(cur);
            let (promoted, next_cur) = self.group(idx).with_lock(|g| -> Result<(u64, u64)> {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                let p = g.remove_tx_range(cur, seg_end - cur, false)?;
                Ok((p, seg_end))
            })?;
            if promoted > 0 {
                self.tx_blocks_total.fetch_sub(promoted, Ordering::Relaxed);
                promoted_total += promoted;
            }
            cur = next_cur;
        }
        Ok(promoted_total)
    }

    /// Roll back a `promote_tx_range` call before Superblock FUA commit.
    pub fn rollback_tx_promote(&self, phys_block: u64, count: u64) -> Result {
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
                g.insert_tx_run_coalesced(cur, seg_end - cur)?;
                self.tx_blocks_total
                    .fetch_add(seg_end - cur, Ordering::Relaxed);
                Ok(seg_end)
            })?;
            cur = next_cur;
        }
        Ok(())
    }

    /// Pin `[phys_block .. phys_block + count)` so live writers CoW and live unlinks move
    /// implicit `1 -> 0` drops into `tx_runs` while an open TX holds a reflink on these blocks.
    pub fn pin_tx_ref(&self, phys_block: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        let mut pinned_end = phys_block;
        while cur < end {
            let idx = self.ag_index(cur);
            let res = self.group(idx).with_lock(|g| -> Result<u64> {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                g.pin_tx_ref_range(cur, seg_end - cur)?;
                Ok(seg_end)
            });
            match res {
                Ok(next_cur) => {
                    pinned_end = next_cur;
                    cur = next_cur;
                }
                Err(e) => {
                    if pinned_end > phys_block {
                        let _ = self.release_tx_pinned_range(phys_block, pinned_end - phys_block);
                    }
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Release a `tx_pins` hold on abort/evict, returning any orphaned `tx_runs` sub-ranges
    /// back to the free list once their pin count drops to 0.
    pub fn release_tx_pinned_range(&self, phys_block: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (freed, tx_rem, next_cur) =
                self.group(idx).with_lock(|g| -> Result<(u64, u64, u64)> {
                    let ag_end = g.start_block + g.total_blocks;
                    let seg_end = end.min(ag_end);
                    if seg_end <= cur {
                        return Err(EINVAL);
                    }
                    let (f, r) = g.release_tx_pinned_range_inner(cur, seg_end - cur)?;
                    Ok((f, r, seg_end))
                })?;
            if freed > 0 {
                self.free_blocks_total.fetch_add(freed, Ordering::Relaxed);
            }
            if tx_rem > 0 {
                self.tx_blocks_total.fetch_sub(tx_rem, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

    /// Alias for callers that only need to decrement `tx_pins` on clean abort/cleanup.
    #[inline]
    pub fn unpin_tx_ref(&self, phys_block: u64, count: u64) -> Result {
        self.release_tx_pinned_range(phys_block, count)
    }

    /// Promote `[phys_block .. phys_block + count)` from `tx_pins` during `TX_COMMIT` Phase 1.
    /// Records exact `(tx_promoted, inc_refd)` sub-ranges so errors roll back cleanly.
    pub fn promote_tx_pinned_range(
        &self,
        phys_block: u64,
        count: u64,
        tx_promoted_out: &mut KVec<(u64, u64)>,
        inc_ref_out: &mut KVec<(u64, u64)>,
    ) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (tx_rem, next_cur) = self.group(idx).with_lock(|g| -> Result<(u64, u64)> {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                let r = g.promote_tx_pinned_range_inner(
                    cur,
                    seg_end - cur,
                    tx_promoted_out,
                    inc_ref_out,
                )?;
                Ok((r, seg_end))
            })?;
            if tx_rem > 0 {
                self.tx_blocks_total.fetch_sub(tx_rem, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

    /// Roll back a `promote_tx_pinned_range` on pre-FUA `TX_COMMIT` failure.
    pub fn rollback_tx_pinned_promote(&self, tx_promoted: &[(u64, u64)], inc_refd: &[(u64, u64)]) {
        for &(s, l) in inc_refd.iter().rev() {
            let _ = self.pin_tx_ref(s, l);
            let _ = self.dec_ref(s, l);
        }
        for &(s, l) in tx_promoted.iter().rev() {
            let _ = self.pin_tx_ref(s, l);
            let _ = self.rollback_tx_promote(s, l);
        }
    }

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

    /// Reserve `count` contiguous blocks from the tail of a free run `[S .. S + L)` (`L > count`).
    /// Returns `(ag_id, pool_start)` on success.
    pub fn tail_reserve_pool(&self, count: u64) -> Result<(usize, u64)> {
        if count == 0 {
            return Err(EINVAL);
        }
        let n = self.active_groups.load(Ordering::Acquire);
        for idx in 0..n {
            if let Some((pool_start, _)) = self.group(idx).with_lock(|g| g.tail_reserve(count))? {
                self.free_blocks_total.fetch_sub(count, Ordering::Relaxed);
                return Ok((idx, pool_start));
            }
        }
        Err(ENOSPC)
    }

    /// Reserve up to `count` metadata pool blocks across AGs: tries single contiguous tail run
    /// first (`tail_reserve_pool`), falling back to largest tail chunks (`L >= 2`) and single
    /// isolated blocks under heavy fragmentation. Returns `(ag, start, len, is_tail)`.
    pub fn tail_reserve_chunks(&self, count: u64) -> Result<KVec<(usize, u64, u64, bool)>> {
        if count == 0 {
            return Err(EINVAL);
        }
        let _nofs = NofsGuard::new();
        let mut chunks: KVec<(usize, u64, u64, bool)> = KVec::new();
        if let Ok((ag, start)) = self.tail_reserve_pool(count) {
            chunks.push((ag, start, count, true), GFP_KERNEL)?;
            return Ok(chunks);
        }

        let n = self.active_groups.load(Ordering::Acquire);
        let mut rem = count;
        while rem > 0 {
            let mut progressed = false;
            for idx in 0..n {
                if rem == 0 {
                    break;
                }
                if let Some((pstart, take)) =
                    self.group(idx).with_lock(|g| g.tail_reserve_up_to(rem))?
                {
                    self.free_blocks_total.fetch_sub(take, Ordering::Relaxed);
                    if let Err(e) = chunks.push((idx, pstart, take, true), GFP_KERNEL) {
                        let _ = self.release_pool_tail(idx, pstart, take);
                        for &(cag, cstart, clen, _) in chunks.iter() {
                            let _ = self.release_pool_tail(cag, cstart, clen);
                        }
                        return Err(e.into());
                    }
                    rem -= take;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        // Pass 2a: allocate isolated 1-block chunks skipping Pass 1 tail-run anchors.
        let mut anchors: KVec<(usize, u64)> = KVec::new();
        for &(cag, cstart, _, is_tail) in chunks.iter() {
            if is_tail && cstart > 0 {
                let _ = anchors.push((cag, cstart - 1), GFP_KERNEL);
            }
        }
        let mut skip_buf: KVec<u64> = KVec::new();
        while rem > 0 {
            let mut allocated_one = false;
            for idx in 0..n {
                if rem == 0 {
                    break;
                }
                skip_buf.clear();
                for &(a_ag, a_blk) in anchors.iter() {
                    if a_ag == idx {
                        let _ = skip_buf.push(a_blk, GFP_KERNEL);
                    }
                }
                if let Some(blk) = self
                    .group(idx)
                    .with_lock(|g| g.alloc_one_excluding(skip_buf.as_slice()))?
                {
                    self.free_blocks_total.fetch_sub(1, Ordering::Relaxed);
                    if let Err(e) = chunks.push((idx, blk, 1, false), GFP_KERNEL) {
                        let _ = self.release_pool_tail(idx, blk, 1);
                        for &(cag, cstart, clen, _) in chunks.iter() {
                            let _ = self.release_pool_tail(cag, cstart, clen);
                        }
                        return Err(e.into());
                    }
                    rem -= 1;
                    allocated_one = true;
                }
            }
            if !allocated_one {
                break;
            }
        }
        // Pass 2b: last-resort fallback allowing anchor consumption; merge into existing chunk
        // with `is_tail = false` so no chunk falsely claims an intact anchor ahead of it.
        while rem > 0 {
            let mut allocated_one = false;
            for idx in 0..n {
                if rem == 0 {
                    break;
                }
                if let Some(blk) = self.group(idx).with_lock(|g| g.alloc_contiguous(1))? {
                    self.free_blocks_total.fetch_sub(1, Ordering::Relaxed);
                    if let Some(pos) = chunks
                        .iter()
                        .position(|&(cag, cstart, _, _)| cag == idx && cstart == blk.saturating_add(1))
                    {
                        chunks[pos].1 = blk;
                        chunks[pos].2 = chunks[pos].2.saturating_add(1);
                        chunks[pos].3 = false;
                    } else if let Err(e) = chunks.push((idx, blk, 1, false), GFP_KERNEL) {
                        let _ = self.release_pool_tail(idx, blk, 1);
                        for &(cag, cstart, clen, _) in chunks.iter() {
                            let _ = self.release_pool_tail(cag, cstart, clen);
                        }
                        return Err(e.into());
                    }
                    rem -= 1;
                    allocated_one = true;
                }
            }
            if !allocated_one {
                break;
            }
        }
        if chunks.is_empty() {
            return Err(ENOSPC);
        }
        Ok(chunks)
    }

    /// Return unused blocks from a tail-reserved pool back to its AG free run.
    pub fn release_pool_tail(&self, ag_idx: usize, start: u64, len: u64) -> Result {
        if len == 0 {
            return Ok(());
        }
        let added = self.group(ag_idx).with_lock(|g| -> Result<u64> {
            let was_dirty = g.dirty;
            let net = g.insert_free_run_direct(start, len)?;
            g.dirty = was_dirty;
            Ok(net)
        })?;
        if added > 0 {
            self.free_blocks_total.fetch_add(added, Ordering::Relaxed);
        }
        Ok(())
    }

    pub fn coalesce_runs(runs: &mut KVec<(u64, u64)>) {
        if runs.len() <= 1 {
            return;
        }
        crate::format::heap_sort_by(runs.as_mut_slice(), |a, b| a.0.cmp(&b.0));
        let mut w = 0usize;
        for i in 0..runs.len() {
            let (s, l) = runs[i];
            if l == 0 {
                continue;
            }
            if w > 0 {
                let prev_end = runs[w - 1].0.saturating_add(runs[w - 1].1);
                if prev_end >= s {
                    let new_end = prev_end.max(s.saturating_add(l));
                    runs[w - 1].1 = new_end.saturating_sub(runs[w - 1].0);
                    continue;
                }
            }
            runs[w] = (s, l);
            w += 1;
        }
        runs.truncate(w);
    }

    fn snapshot_group_commit(g: &mut AllocGroupInner, ag_id: u64, commit_seq: u64) -> Result<DirtyAgSnapshot> {
        let mut free_runs = KVec::new();
        for (&s, &l) in g.free_by_offset.iter() {
            free_runs.push((s, l), GFP_KERNEL)?;
        }
        for (&s, &l) in g.ephemeral_runs.iter() {
            free_runs.push((s, l), GFP_KERNEL)?;
        }
        for (&s, &l) in g.tx_runs.iter() {
            free_runs.push((s, l), GFP_KERNEL)?;
        }
        for &(seq, s, cnt) in g.deferred.iter() {
            if seq <= commit_seq || seq == u64::MAX {
                free_runs.push((s, cnt), GFP_KERNEL)?;
            }
        }
        Self::coalesce_runs(&mut free_runs);
        let mut shared_runs = KVec::new();
        for (&s, &r) in g.ref_runs.iter() {
            shared_runs.push((s, r.len, r.refcount), GFP_KERNEL)?;
        }
        g.dirty = false;
        Ok(DirtyAgSnapshot {
            ag_id,
            start_block: g.start_block,
            total_blocks: g.total_blocks,
            free_runs,
            shared_runs,
        })
    }

    pub fn collect_commit_ag(&self, idx: usize, commit_seq: u64) -> Result<DirtyAgSnapshot> {
        let _nofs = NofsGuard::new();
        self.group(idx)
            .with_lock(|g| Self::snapshot_group_commit(g, idx as u64, commit_seq))
    }

    /// Snapshot all AGs that are dirty OR hold deferred frees (`seq <= commit_seq` or `u64::MAX`)
    /// so `AllocTree(gen)` on disk matches post-checkpoint free state without exposing those
    /// blocks to live RAM allocation until after the superblock FUA completes.
    pub fn collect_commit_ags(&self, commit_seq: u64) -> Result<KVec<DirtyAgSnapshot>> {
        let _nofs = NofsGuard::new();
        let n = self.active_groups.load(Ordering::Acquire);
        let mut out: KVec<DirtyAgSnapshot> = KVec::new();
        for idx in 0..n {
            let snap_opt = self.group(idx).with_lock(|g| -> Result<Option<DirtyAgSnapshot>> {
                let has_commit_def = g
                    .deferred
                    .iter()
                    .any(|&(seq, _, _)| seq <= commit_seq || seq == u64::MAX);
                if !g.dirty && !has_commit_def {
                    return Ok(None);
                }
                Ok(Some(Self::snapshot_group_commit(g, idx as u64, commit_seq)?))
            })?;
            if let Some(s) = snap_opt {
                out.push(s, GFP_KERNEL)?;
            }
        }
        Ok(out)
    }

    /// Snapshot all dirty AGs (`dirty == true`) and clear their dirty flags.
    pub fn collect_dirty_ags(&self) -> Result<KVec<DirtyAgSnapshot>> {
        let _nofs = NofsGuard::new();
        let n = self.active_groups.load(Ordering::Acquire);
        let mut out: KVec<DirtyAgSnapshot> = KVec::new();
        for idx in 0..n {
            let snap_opt = self.group(idx).with_lock(|g| -> Result<Option<DirtyAgSnapshot>> {
                if !g.dirty {
                    return Ok(None);
                }
                let mut free_runs = KVec::new();
                for (&s, &l) in g.free_by_offset.iter() {
                    free_runs.push((s, l), GFP_KERNEL)?;
                }
                for (&s, &l) in g.ephemeral_runs.iter() {
                    free_runs.push((s, l), GFP_KERNEL)?;
                }
                for (&s, &l) in g.tx_runs.iter() {
                    free_runs.push((s, l), GFP_KERNEL)?;
                }
                Self::coalesce_runs(&mut free_runs);
                let mut shared_runs = KVec::new();
                for (&s, &r) in g.ref_runs.iter() {
                    shared_runs.push((s, r.len, r.refcount), GFP_KERNEL)?;
                }
                g.dirty = false;
                Ok(Some(DirtyAgSnapshot {
                    ag_id: idx as u64,
                    start_block: g.start_block,
                    total_blocks: g.total_blocks,
                    free_runs,
                    shared_runs,
                }))
            })?;
            if let Some(s) = snap_opt {
                out.push(s, GFP_KERNEL)?;
            }
        }
        Ok(out)
    }

    pub fn mark_ags_dirty(&self, ag_ids: &[u64]) {
        let n = self.active_groups.load(Ordering::Acquire);
        for &id in ag_ids {
            let idx = id as usize;
            if idx < n {
                self.group(idx).with_lock(|g| g.dirty = true);
            }
        }
    }

    pub fn mark_all_ags_dirty(&self) {
        let n = self.active_groups.load(Ordering::Acquire);
        for idx in 0..n {
            self.group(idx).with_lock(|g| g.dirty = true);
        }
    }

    pub fn refcount_of(&self, phys_block: u64) -> u32 {
        if self.check_range(phys_block, 1).is_err() {
            return 0;
        }
        let idx = self.ag_index(phys_block);
        self.group(idx).with_lock(|g| g.refcount_of_block(phys_block))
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
        let mut run = 0u64;
        while run < cap {
            let cur = phys_block + run;
            let idx = self.ag_index(cur);
            let step = self.group(idx).with_lock(|g| {
                let ag_end = (g.start_block + g.total_blocks).min(phys_block + cap);
                if let Some((r_start, r_run)) = rb_find_le(&mut g.ref_runs, cur) {
                    let r_end = (r_start + r_run.len).min(ag_end);
                    if r_end > cur {
                        return (first_shared, r_end - cur);
                    }
                }
                if let Some((p_start, p_run)) = rb_find_le(&mut g.tx_pins, cur) {
                    let p_end = (p_start + p_run.len).min(ag_end);
                    if p_end > cur {
                        return (first_shared, p_end - cur);
                    }
                }
                let next_shared = g
                    .ref_runs
                    .cursor_lower_bound(&cur)
                    .map(|c| (*c.current().0).min(ag_end))
                    .unwrap_or(ag_end);
                let next_pin = g
                    .tx_pins
                    .cursor_lower_bound(&cur)
                    .map(|c| (*c.current().0).min(ag_end))
                    .unwrap_or(ag_end);
                let next_edge = next_shared.min(next_pin);
                (!first_shared, next_edge.saturating_sub(cur).max(1))
            });
            if !step.0 {
                break;
            }
            run = (run + step.1).min(cap);
        }
        (first_shared, run.max(1))
    }

    pub fn inc_ref(&self, phys_block: u64, count: u64) -> Result {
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
                g.inc_ref_allocated_range(cur, seg_end - cur)?;
                Ok(seg_end)
            })?;
            cur = next_cur;
        }
        Ok(())
    }

    /// Atomically pin `[phys_block .. phys_block + count)` ONLY if every block in the span is
    /// live and durable (not free, ephemeral, tx-staged, H1-deferred, or near refcount overflow).
    pub fn try_inc_ref_live_durable(&self, phys_block: u64, count: u64) -> Result<bool> {
        if count == 0 {
            return Ok(true);
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block.checked_add(count).ok_or(EINVAL)?;
        let mut pinned_len = 0u64;
        while cur < end {
            let idx = self.ag_index(cur);
            let res = self.group(idx).with_lock(|g| -> Result<(bool, u64)> {
                let ag_end = g.start_block.saturating_add(g.total_blocks);
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                let ok = g.try_inc_ref_live_durable_range(cur, seg_end - cur)?;
                Ok((ok, seg_end))
            });
            match res {
                Ok((true, next_cur)) => {
                    pinned_len = pinned_len.saturating_add(next_cur.saturating_sub(cur));
                    cur = next_cur;
                }
                Ok((false, _)) => {
                    if pinned_len > 0 {
                        let _ = self.dec_ref(phys_block, pinned_len);
                    }
                    return Ok(false);
                }
                Err(e) => {
                    if pinned_len > 0 {
                        let _ = self.dec_ref(phys_block, pinned_len);
                    }
                    return Err(e);
                }
            }
        }
        Ok(true)
    }

    pub fn replay_add_extent(&self, phys_block: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block.checked_add(count).ok_or(EINVAL)?;
        while cur < end {
            let idx = self.ag_index(cur);
            let (delta, next_cur) = self.group(idx).with_lock(|g| -> Result<(u64, u64)> {
                let ag_end = g.start_block.saturating_add(g.total_blocks);
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                let before = g.free_blocks;
                g.replay_add_extent_range(cur, seg_end - cur)?;
                Ok((before.saturating_sub(g.free_blocks), seg_end))
            })?;
            if delta > 0 {
                self.free_blocks_total.fetch_sub(delta, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

    pub fn replay_mark_allocated(&self, phys_block: u64, count: u64) -> Result {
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
                let _ = g.mark_allocated_from_free_collect(cur, seg_end - cur)?;
                Ok((before.saturating_sub(g.free_blocks), seg_end))
            })?;
            if delta > 0 {
                self.free_blocks_total.fetch_sub(delta, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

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
                let mut moved = 0u64;
                let added =
                    g.dec_ref_range_internal(cur, seg_end - cur, Some(wal_seq), &mut moved)?;
                if moved > 0 {
                    self.tx_blocks_total.fetch_add(moved, Ordering::Relaxed);
                }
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
                        let mut moved_cnt = 0u64;
                        let mut popped_cnt = 0u64;
                        while let Some((seq, start, cnt)) = g.heap_peek() {
                            if seq > durable_seq {
                                break;
                            }
                            if g.overlaps_tx_pins(start, start.saturating_add(cnt)) {
                                let _ = g.heap_pop();
                                match g.release_implicit_zero_to_free_or_tx(start, cnt) {
                                    Ok((f, mv)) => {
                                        freed_cnt += f;
                                        moved_cnt += mv;
                                        popped_cnt += cnt;
                                        // Only discard ranges that are actually freed (not moved to tx_runs).
                                        if f == cnt && mv == 0 && !discard_bdev.is_null() {
                                            let _ = to_discard.push((start, cnt), GFP_KERNEL);
                                        }
                                    }
                                    Err(_) => {
                                        let _ = g.heap_push((seq, start, cnt));
                                        break;
                                    }
                                }
                                continue;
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
                            let added = g.free_range_raw_with_res(start, cnt, off_res, len_res);
                            freed_cnt += added;
                            popped_cnt += cnt;
                            if added == cnt && !discard_bdev.is_null() {
                                let _ = to_discard.push((start, cnt), GFP_KERNEL);
                            }
                        }
                        if popped_cnt > 0 || freed_cnt > 0 || moved_cnt > 0 {
                            g.dirty = true;
                        }
                        if freed_cnt > 0 {
                            self.free_blocks_total
                                .fetch_add(freed_cnt, Ordering::Relaxed);
                        }
                        if moved_cnt > 0 {
                            self.tx_blocks_total.fetch_add(moved_cnt, Ordering::Relaxed);
                        }
                        if popped_cnt > 0 {
                            self.deferred_blocks
                                .fetch_sub(popped_cnt, Ordering::Release);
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

    /// Release all deferred frees (`seq <= commit_seq` or `u64::MAX`) after checkpoint SB FUA
    /// WITHOUT marking `g.dirty = true` (already committed into on-disk `AllocTree`).
    pub fn release_checkpoint_deferred(
        &self,
        commit_seq: u64,
        discard_bdev: *mut bindings::block_device,
    ) -> u64 {
        if self.deferred_blocks.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let _nofs = NofsGuard::new();
        let mut to_discard: KVec<(u64, u64)> = KVec::new();
        let mut total_released = 0u64;

        unsafe { bindings::granfs_mutex_lock(self.reap_mutex.get()) };
        let gen_before = self.defer_gen.load(Ordering::SeqCst);
        let mut next_global = u64::MAX;
        let n = self.active_groups.load(Ordering::Acquire);

        for idx in 0..n {
            let (freed_cnt, new_gmin) = self.group(idx).with_lock(|g| {
                if g.deferred.is_empty() {
                    return (0u64, u64::MAX);
                }
                let mut freed_cnt = 0u64;
                let mut moved_cnt = 0u64;
                let mut popped_cnt = 0u64;
                let mut kept: KVec<(u64, u64, u64)> = KVec::new();
                let old_def = core::mem::take(&mut g.deferred);
                for (seq, start, cnt) in old_def.into_iter() {
                    if seq <= commit_seq || seq == u64::MAX {
                        if g.overlaps_tx_pins(start, start.saturating_add(cnt)) {
                            if let Ok((f, mv)) = g.release_implicit_zero_to_free_or_tx(start, cnt) {
                                freed_cnt += f;
                                moved_cnt += mv;
                                popped_cnt += cnt;
                                if f == cnt && mv == 0 && !discard_bdev.is_null() {
                                    let _ = to_discard.push((start, cnt), GFP_KERNEL);
                                }
                            } else {
                                let _ = kept.push((seq, start, cnt), GFP_KERNEL);
                            }
                        } else if let (Ok(off_res), Ok(len_res)) = (
                            RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL),
                            RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL),
                        ) {
                            let added = g.free_range_raw_with_res(start, cnt, off_res, len_res);
                            freed_cnt += added;
                            popped_cnt += cnt;
                            if added == cnt && !discard_bdev.is_null() {
                                let _ = to_discard.push((start, cnt), GFP_KERNEL);
                            }
                        } else {
                            let _ = kept.push((seq, start, cnt), GFP_KERNEL);
                        }
                    } else {
                        let _ = kept.push((seq, start, cnt), GFP_KERNEL);
                    }
                }
                for item in kept {
                    let _ = g.heap_push(item);
                }
                if freed_cnt > 0 {
                    self.free_blocks_total
                        .fetch_add(freed_cnt, Ordering::Relaxed);
                }
                if moved_cnt > 0 {
                    self.tx_blocks_total.fetch_add(moved_cnt, Ordering::Relaxed);
                }
                if popped_cnt > 0 {
                    self.deferred_blocks
                        .fetch_sub(popped_cnt, Ordering::Release);
                }
                let ng = g.heap_peek().map(|(s, _, _)| s).unwrap_or(u64::MAX);
                (freed_cnt, ng)
            });
            total_released += freed_cnt;
            self.group_min_seq[idx].store(new_gmin, Ordering::Release);
            next_global = next_global.min(new_gmin);
        }

        if self.defer_gen.load(Ordering::SeqCst) == gen_before {
            self.global_min_seq.store(next_global, Ordering::Release);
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

    pub fn undo_dec_ref_checkpoint(&self, phys_block: u64, count: u64) -> Result {
        if count == 0 {
            return Ok(());
        }
        self.check_range(phys_block, count)?;
        let mut cur = phys_block;
        let end = phys_block + count;
        while cur < end {
            let idx = self.ag_index(cur);
            let (rem_def, next_cur) = self.group(idx).with_lock(|g| -> Result<(u64, u64)> {
                let ag_end = g.start_block + g.total_blocks;
                let seg_end = end.min(ag_end);
                if seg_end <= cur {
                    return Err(EINVAL);
                }
                let rem = g.undo_dec_ref_checkpoint_range(cur, seg_end - cur)?;
                Ok((rem, seg_end))
            })?;
            if rem_def > 0 {
                self.deferred_blocks.fetch_sub(rem_def, Ordering::Release);
            }
            cur = next_cur;
        }
        Ok(())
    }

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
                let mut moved = 0u64;
                let _ = g.dec_ref_range_internal(cur, seg_end - cur, None, &mut moved)?;
                if moved > 0 {
                    self.tx_blocks_total.fetch_add(moved, Ordering::Relaxed);
                }
                Ok((g.free_blocks.saturating_sub(before), seg_end))
            })?;
            if delta > 0 {
                self.free_blocks_total.fetch_add(delta, Ordering::Relaxed);
            }
            cur = next_cur;
        }
        Ok(())
    }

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
            let ag = KBox::new(AllocGroup::new(cur, len, true)?, GFP_KERNEL)?;
            unsafe { bindings::granfs_mutex_init_class(ag.lock.get(), 0) };
            ag.with_lock(|g| g.dirty = true);
            new_ags.push((cur, ag), GFP_KERNEL)?;
            cur += len;
        }

        let mut extend_last_range = None;
        let extend_last = if cur < target_end {
            let ext_len = target_end - cur;
            let off_res = RBTreeNodeReservation::<u64, u64>::new(GFP_KERNEL)?;
            let len_res = RBTreeNodeReservation::<(u64, u64), ()>::new(GFP_KERNEL)?;
            extend_last_range = Some((cur, ext_len));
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
            extend_last_range,
            extend_last,
            new_ags,
        })
    }

    pub fn commit_grow(&self, plan: GrowPlan) {
        let mut idx = plan.old_groups;
        for (start, ag) in plan.new_ags {
            self.ag_starts[idx].store(start, Ordering::Relaxed);
            self.group_min_seq[idx].store(u64::MAX, Ordering::Relaxed);
            self.groups[idx].store(KBox::into_raw(ag), Ordering::Release);
            idx += 1;
        }

        self.total_data_blocks
            .store(plan.new_total_data_blocks, Ordering::Release);
        let ext_planned = plan.extend_last.as_ref().map_or(0, |x| x.1);
        let new_ags_added = plan.added_blocks.saturating_sub(ext_planned);
        if new_ags_added > 0 {
            self.free_blocks_total
                .fetch_add(new_ags_added, Ordering::Release);
        }

        if let Some((ext_start, ext_len, off_res, len_res)) = plan.extend_last {
            let added = self.group(plan.old_groups - 1).with_lock(|g| {
                g.total_blocks += ext_len;
                g.free_range_raw_with_res(ext_start, ext_len, off_res, len_res)
            });
            if added > 0 {
                self.free_blocks_total.fetch_add(added, Ordering::Release);
            }
        }

        self.active_groups.store(plan.new_groups, Ordering::Release);
    }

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
