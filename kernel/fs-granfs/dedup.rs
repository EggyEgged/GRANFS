// SPDX-License-Identifier: GPL-2.0
//! Bounded-RAM opportunistic CoW deduplication (zero-DDT fixed power-of-two sharded hash ring).
//!
//! Foreground writes perform an O(1), non-blocking probe over 16 KiB fixed chunks (with `<16 KiB`
//! whole-extent fallback) and enqueue hits into a fixed 1024-entry ring buffer. When full, hints
//! are dropped silently (`dedup_dropped`) so foreground write latency never stalls. The single-
//! threaded background worker reads both candidate and target extents from disk, performs 100%
//! byte-for-byte verification (plus CRC32C check when `checksum=on`), and swaps the target via
//! `try_inc_ref_live_durable` + `WalOp::CloneExtent` + H1 deferred-free.

use crate::format::{NofsGuard, VmallocBuf, BLOCK_SIZE_U64, MAX_REAL_INO};
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use kernel::bindings;
use kernel::prelude::*;

pub const DEDUP_SHARDS: usize = 64;
pub const DEDUP_MIN_MB: u32 = 1;
pub const DEDUP_MAX_MB: u32 = 16;
pub const DEDUP_DEFAULT_MB: u32 = 8;
pub const DEDUP_CHUNK_BLOCKS: usize = 4; // 16 KiB fixed chunks
pub const DEDUP_MAX_COALESCE_BLOCKS: u32 = 32; // 128 KiB max per verify/swap job
pub const DEDUP_QUEUE_CAP: usize = 1024;
pub const DEDUP_SCRATCH_BYTES: usize = (DEDUP_MAX_COALESCE_BLOCKS as usize) * (BLOCK_SIZE_U64 as usize);
pub const DEDUP_MAX_DEFER_RETRIES: u8 = 8;
pub const DEDUP_DEFER_DELAY_MS: kernel::ffi::c_ulong = 50;

const DEDUP_INO_MASK: u64 = (1u64 << 40) - 1;
const DEDUP_LEN_SHIFT: u32 = 40;
const DEDUP_LEN_MASK: u64 = 0xFFFF;
const DEDUP_BATCH_LIMIT: usize = 64;

#[inline]
pub fn is_valid_dedup_mb(mb: u32) -> bool {
    matches!(mb, 1 | 2 | 4 | 8 | 16)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Mix a slice of per-4 KiB block CRC32Cs and chunk block count into a nonzero 64-bit hash.
#[inline]
pub fn chunk_fingerprint(crcs: &[u32]) -> u64 {
    let mut h = splitmix64(crcs.len() as u64);
    for &c in crcs {
        h = splitmix64(h ^ (c as u64));
    }
    if h == 0 { 1 } else { h }
}

/// Fixed 32-byte ring slot (2 slots per 64-byte cache line).
#[repr(C)]
#[derive(Clone, Copy)]
struct DedupSlot {
    hash64: u64,      // 0 = empty
    ino_and_len: u64, // bits 0..40 = cand_ino, bits 40..56 = len_blocks (u16)
    logical_blk: u64, // cand_loff / 4096
    phys_block: u64,  // cand_phys_block
}

const _: () = assert!(core::mem::size_of::<DedupSlot>() == 32);

impl DedupSlot {
    #[inline]
    fn pack_ino_len(ino: u64, len_blocks: u16) -> u64 {
        (ino & DEDUP_INO_MASK) | ((len_blocks as u64) << DEDUP_LEN_SHIFT)
    }

    #[inline]
    fn cand_ino(self) -> u64 {
        self.ino_and_len & DEDUP_INO_MASK
    }

    #[inline]
    fn len_blocks(self) -> u32 {
        ((self.ino_and_len >> DEDUP_LEN_SHIFT) & DEDUP_LEN_MASK) as u32
    }
}

#[derive(Clone, Copy)]
pub struct DedupCandidate {
    pub cand_ino: u64,
    pub cand_loff: u64,
    pub cand_phys: u64,
    pub target_ino: u64,
    pub target_loff: u64,
    pub target_phys: u64,
    pub len_blocks: u32,
    pub retries: u8,
    pub hash64: u64,
}

impl DedupCandidate {
    pub const ZERO: Self = Self {
        cand_ino: 0,
        cand_loff: 0,
        cand_phys: 0,
        target_ino: 0,
        target_loff: 0,
        target_phys: 0,
        len_blocks: 0,
        retries: 0,
        hash64: 0,
    };
}

struct DedupShard {
    lock: UnsafeCell<bindings::spinlock_t>,
    slots_ptr: UnsafeCell<*mut DedupSlot>,
    bucket_mask: UnsafeCell<usize>,
    evict_rr: UnsafeCell<u64>,
}

// SAFETY: Access to `slots_ptr`, `bucket_mask`, and `evict_rr` is strictly serialized by `lock`.
unsafe impl Send for DedupShard {}
unsafe impl Sync for DedupShard {}

impl DedupShard {
    const fn zeroed() -> Self {
        Self {
            // SAFETY: `spinlock_t` is initialized via `granfs_spin_init_class` in `DedupTable::init`.
            lock: UnsafeCell::new(unsafe { core::mem::zeroed() }),
            slots_ptr: UnsafeCell::new(ptr::null_mut()),
            bucket_mask: UnsafeCell::new(0),
            evict_rr: UnsafeCell::new(0),
        }
    }
}

struct DedupQueueInner {
    buf: Option<KBox<[DedupCandidate; DEDUP_QUEUE_CAP]>>,
    head: usize,
    tail: usize,
    len: usize,
}

#[repr(C)]
pub struct DedupWork {
    pub dwork: UnsafeCell<bindings::delayed_work>,
    pub gsb: AtomicUsize,
}

// SAFETY: `DedupWork` is pinned inside `DedupTable` and accessed via kernel workqueue APIs.
unsafe impl Send for DedupWork {}
unsafe impl Sync for DedupWork {}

pub struct DedupStats {
    pub enabled: bool,
    pub mb: u32,
    pub probes: u64,
    pub hits: u64,
    pub blocks_saved: u64,
    pub collisions: u64,
    pub dropped: u64,
}

pub struct DedupTable {
    enabled: AtomicBool,
    stopping: AtomicBool,
    configured_mb: AtomicU32,
    ctrl_mutex: UnsafeCell<bindings::mutex>,
    ring_buf: UnsafeCell<Option<VmallocBuf>>,
    shards: KBox<[DedupShard; DEDUP_SHARDS]>,
    queue_lock: UnsafeCell<bindings::spinlock_t>,
    queue: UnsafeCell<DedupQueueInner>,
    dedup_wq: AtomicPtr<bindings::workqueue_struct>,
    pub work: DedupWork,
    scratch_cand: UnsafeCell<Option<VmallocBuf>>,
    scratch_tgt: UnsafeCell<Option<VmallocBuf>>,
    work_fn: bindings::work_func_t,
    pub probes: AtomicU64,
    pub hits: AtomicU64,
    pub blocks_saved: AtomicU64,
    pub collisions: AtomicU64,
    pub dropped: AtomicU64,
}

// SAFETY: All interior-mutable fields are synchronized by `ctrl_mutex`, per-shard `spinlock_t`,
// `queue_lock`, or single-threaded `dedup_wq` execution invariant (draining before free/resize).
unsafe impl Send for DedupTable {}
unsafe impl Sync for DedupTable {}

impl DedupTable {
    pub fn new(work_fn: bindings::work_func_t) -> Result<KBox<Self>> {
        let _nofs = NofsGuard::new();
        let mut shards_box = KBox::<[DedupShard; DEDUP_SHARDS]>::new_uninit(GFP_KERNEL)?;
        // SAFETY: Initialize each `DedupShard` element in place before `assume_init`.
        let shards = unsafe {
            let p = shards_box.as_mut_ptr() as *mut DedupShard;
            for i in 0..DEDUP_SHARDS {
                ptr::write(p.add(i), DedupShard::zeroed());
            }
            shards_box.assume_init()
        };

        let table = KBox::new(
            Self {
                enabled: AtomicBool::new(false),
                stopping: AtomicBool::new(true),
                configured_mb: AtomicU32::new(0),
                // SAFETY: initialized in place by `init_locks` once pinned.
                ctrl_mutex: UnsafeCell::new(unsafe { core::mem::zeroed() }),
                ring_buf: UnsafeCell::new(None),
                shards,
                // SAFETY: initialized in place by `init_locks` once pinned.
                queue_lock: UnsafeCell::new(unsafe { core::mem::zeroed() }),
                queue: UnsafeCell::new(DedupQueueInner {
                    buf: None,
                    head: 0,
                    tail: 0,
                    len: 0,
                }),
                dedup_wq: AtomicPtr::new(ptr::null_mut()),
                work: DedupWork {
                    // SAFETY: initialized in place by `init_locks` once pinned.
                    dwork: UnsafeCell::new(unsafe { core::mem::zeroed() }),
                    gsb: AtomicUsize::new(0),
                },
                scratch_cand: UnsafeCell::new(None),
                scratch_tgt: UnsafeCell::new(None),
                work_fn,
                probes: AtomicU64::new(0),
                hits: AtomicU64::new(0),
                blocks_saved: AtomicU64::new(0),
                collisions: AtomicU64::new(0),
                dropped: AtomicU64::new(0),
            },
            GFP_KERNEL,
        )?;
        Ok(table)
    }

    /// Initialize kernel synchronization primitives and `work_struct` in-place once pinned.
    pub unsafe fn init_locks(&self, gsb_ptr: usize) {
        self.work.gsb.store(gsb_ptr, Ordering::Release);
        // SAFETY: `self` is heap-pinned inside `GranfsSb` and not yet shared across threads.
        unsafe {
            bindings::granfs_mutex_init_class(self.ctrl_mutex.get(), 6);
            bindings::granfs_spin_init_class(self.queue_lock.get(), 2);
            for shard in self.shards.iter() {
                bindings::granfs_spin_init_class(shard.lock.get(), 1);
            }
            bindings::granfs_delayed_work_init(self.work.dwork.get(), self.work_fn);
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire) && !self.stopping.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    #[inline]
    pub fn configured_mb(&self) -> u32 {
        self.configured_mb.load(Ordering::Acquire)
    }

    pub fn stats(&self) -> DedupStats {
        DedupStats {
            enabled: self.enabled.load(Ordering::Relaxed),
            mb: self.configured_mb.load(Ordering::Relaxed),
            probes: self.probes.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            blocks_saved: self.blocks_saved.load(Ordering::Relaxed),
            collisions: self.collisions.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
        }
    }

    /// Stop the worker and synchronously cancel/drain any pending dedup work (idempotent).
    /// Safe to call from `granfs_kill_sb`, `granfs_put_super`, `FS_IOC_SHUTDOWN`, and `remount,ro`.
    pub fn stop_and_drain(&self) {
        self.enabled.store(false, Ordering::Release);
        self.stopping.store(true, Ordering::Release);
        let wq = self.dedup_wq.load(Ordering::Acquire);
        if !wq.is_null() {
            // SAFETY: `dwork` is pinned for the lifetime of `DedupTable` and `wq` is destroyed only in `Drop`.
            unsafe {
                let _ = bindings::granfs_cancel_delayed_work_sync(self.work.dwork.get());
                bindings::granfs_flush_wq(wq);
            }
        }
    }

    /// Dynamically configure dedup RAM ring (`None` disables and frees to 0 B; `Some(mb)` requires `1|2|4|8|16`).
    /// Maintains lockdep max depth == 1 by updating one shard spinlock at a time and freeing outside spinlocks.
    pub fn configure(&self, mb: Option<u32>, gsb_ptr: usize) -> Result {
        if let Some(n) = mb {
            if !is_valid_dedup_mb(n) {
                return Err(EINVAL);
            }
        }
        let _nofs = NofsGuard::new();
        // SAFETY: `ctrl_mutex` serializes ring allocation/teardown and worker restart.
        unsafe { bindings::granfs_mutex_lock(self.ctrl_mutex.get()) };
        let res = (|| -> Result {
            // Step A: quiesce ring probes and worker before detaching or replacing buffers.
            self.enabled.store(false, Ordering::Release);
            self.stopping.store(true, Ordering::Release);
            self.work.gsb.store(gsb_ptr, Ordering::Release);

            for shard in self.shards.iter() {
                // SAFETY: leaf spinlock acquired one shard at a time (lock depth 1 under `ctrl_mutex`).
                unsafe {
                    bindings::granfs_spin_lock(shard.lock.get());
                    *shard.slots_ptr.get() = ptr::null_mut();
                    *shard.bucket_mask.get() = 0;
                    *shard.evict_rr.get() = 0;
                    bindings::granfs_spin_unlock(shard.lock.get());
                }
            }

            let wq = self.dedup_wq.load(Ordering::Acquire);
            if !wq.is_null() {
                // SAFETY: draining `dedup_wq` guarantees no worker holds scratch buffer pointers.
                unsafe {
                    let _ = bindings::granfs_cancel_delayed_work_sync(self.work.dwork.get());
                    bindings::granfs_flush_wq(wq);
                }
            }

            let old_queue_buf = {
                // SAFETY: `queue_lock` guards `self.queue`.
                unsafe {
                    bindings::granfs_spin_lock(self.queue_lock.get());
                    let q = &mut *self.queue.get();
                    q.head = 0;
                    q.tail = 0;
                    q.len = 0;
                    let taken = if mb.is_none() { q.buf.take() } else { None };
                    bindings::granfs_spin_unlock(self.queue_lock.get());
                    taken
                }
            };
            drop(old_queue_buf);

            // SAFETY: `ctrl_mutex` held and `dedup_wq` fully drained.
            let old_ring = unsafe { (*self.ring_buf.get()).take() };
            let old_sc = unsafe { (*self.scratch_cand.get()).take() };
            let old_st = unsafe { (*self.scratch_tgt.get()).take() };
            drop(old_ring);
            drop(old_sc);
            drop(old_st);
            self.configured_mb.store(0, Ordering::Release);

            let Some(new_mb) = mb else {
                return Ok(());
            };

            // Step B: allocate fixed ring, reusable 128 KiB worker scratch buffers, queue, and wq.
            let bytes = (new_mb as usize)
                .checked_mul(1024 * 1024)
                .ok_or(EINVAL)?;
            let total_slots = bytes / core::mem::size_of::<DedupSlot>();
            let slots_per_shard = total_slots / DEDUP_SHARDS;
            let buckets_per_shard = slots_per_shard / 2;
            if buckets_per_shard == 0 || !buckets_per_shard.is_power_of_two() {
                return Err(EINVAL);
            }
            let bucket_mask = buckets_per_shard - 1;

            let mut new_ring = VmallocBuf::new_zeroed(bytes)?;
            let new_sc = VmallocBuf::new_zeroed(DEDUP_SCRATCH_BYTES)?;
            let new_st = VmallocBuf::new_zeroed(DEDUP_SCRATCH_BYTES)?;

            // Allocate queue ring buffer if not already present.
            let need_qbuf = unsafe {
                bindings::granfs_spin_lock(self.queue_lock.get());
                let empty = (*self.queue.get()).buf.is_none();
                bindings::granfs_spin_unlock(self.queue_lock.get());
                empty
            };
            if need_qbuf {
                let mut qb = KBox::<[DedupCandidate; DEDUP_QUEUE_CAP]>::new_uninit(GFP_KERNEL)?;
                // SAFETY: zero-initializing `Copy` POD array in place avoids 48 KiB stack temp.
                let qb_init = unsafe {
                    ptr::write_bytes(qb.as_mut_ptr(), 0, 1);
                    qb.assume_init()
                };
                // SAFETY: `queue_lock` guards `self.queue`.
                unsafe {
                    bindings::granfs_spin_lock(self.queue_lock.get());
                    (*self.queue.get()).buf = Some(qb_init);
                    bindings::granfs_spin_unlock(self.queue_lock.get());
                }
            }

            if self.dedup_wq.load(Ordering::Acquire).is_null() {
                // SAFETY: creates single-threaded unbound workqueue for background dedup verification.
                let new_wq = unsafe { bindings::granfs_alloc_dedup_wq() };
                if new_wq.is_null() {
                    return Err(ENOMEM);
                }
                self.dedup_wq.store(new_wq, Ordering::Release);
            }

            let base_ptr = new_ring.as_mut_ptr() as *mut DedupSlot;
            for (s, shard) in self.shards.iter().enumerate() {
                // SAFETY: `base_ptr` spans `DEDUP_SHARDS * slots_per_shard` initialized `DedupSlot`s.
                let shard_ptr = unsafe { base_ptr.add(s * slots_per_shard) };
                // SAFETY: install one shard at a time (lock depth 1 under `ctrl_mutex`).
                unsafe {
                    bindings::granfs_spin_lock(shard.lock.get());
                    *shard.slots_ptr.get() = shard_ptr;
                    *shard.bucket_mask.get() = bucket_mask;
                    *shard.evict_rr.get() = 0;
                    bindings::granfs_spin_unlock(shard.lock.get());
                }
            }

            // SAFETY: `ctrl_mutex` held and worker is currently stopped.
            unsafe {
                *self.ring_buf.get() = Some(new_ring);
                *self.scratch_cand.get() = Some(new_sc);
                *self.scratch_tgt.get() = Some(new_st);
            }
            self.configured_mb.store(new_mb, Ordering::Release);
            self.stopping.store(false, Ordering::Release);
            self.enabled.store(true, Ordering::Release);
            Ok(())
        })();
        // SAFETY: paired with `granfs_mutex_lock(self.ctrl_mutex.get())`.
        unsafe { bindings::granfs_mutex_unlock(self.ctrl_mutex.get()) };
        res
    }

    #[inline]
    fn enqueue_candidate(&self, cand: DedupCandidate) {
        if self.stopping.load(Ordering::Acquire) || !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let mut queued = false;
        // SAFETY: `queue_lock` guards `self.queue`; never sleeps or blocks.
        unsafe {
            bindings::granfs_spin_lock(self.queue_lock.get());
            let q = &mut *self.queue.get();
            if let Some(ref mut buf) = q.buf {
                if q.len < DEDUP_QUEUE_CAP {
                    buf[q.tail] = cand;
                    q.tail = (q.tail + 1) & (DEDUP_QUEUE_CAP - 1);
                    q.len += 1;
                    queued = true;
                } else {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
            bindings::granfs_spin_unlock(self.queue_lock.get());
        }
        if queued && !self.stopping.load(Ordering::Acquire) {
            let wq = self.dedup_wq.load(Ordering::Acquire);
            if !wq.is_null() {
                // SAFETY: `wq` and `self.work.dwork` remain valid until `DedupTable::drop`.
                unsafe {
                    let _ = bindings::granfs_queue_delayed_work(wq, self.work.dwork.get(), 0);
                }
            }
        }
    }

    /// O(1), non-blocking foreground probe called after write completion (`drop(q)`).
    /// Zero sleep, zero heap allocation; drops silently (`dedup_dropped`) on queue saturation.
    pub fn probe_and_enqueue(
        &self,
        ino: u64,
        logical_start: u64,
        phys_start: u64,
        crcs: &[u32],
    ) {
        if !self.enabled.load(Ordering::Acquire)
            || self.stopping.load(Ordering::Acquire)
            || crcs.is_empty()
            || ino == 0
            || ino > MAX_REAL_INO
        {
            return;
        }

        let mut pending: Option<DedupCandidate> = None;
        let mut off = 0usize;
        while off < crcs.len() {
            if !self.enabled.load(Ordering::Relaxed) || self.stopping.load(Ordering::Relaxed) {
                break;
            }
            let cur_loff = match logical_start.checked_add((off as u64).saturating_mul(BLOCK_SIZE_U64)) {
                Some(v) => v,
                None => break,
            };
            let cur_lblk = cur_loff / BLOCK_SIZE_U64;
            let rem_to_align =
                DEDUP_CHUNK_BLOCKS - ((cur_lblk as usize) & (DEDUP_CHUNK_BLOCKS - 1));
            let take = (crcs.len() - off).min(rem_to_align);
            let sub = &crcs[off..off + take];
            let hash64 = chunk_fingerprint(sub);
            let cur_phys = match phys_start.checked_add(off as u64) {
                Some(v) => v,
                None => break,
            };
            let chunk_blks = take as u32;
            self.probes.fetch_add(1, Ordering::Relaxed);

            let shard_idx = (hash64 as usize) & (DEDUP_SHARDS - 1);
            let shard = &self.shards[shard_idx];
            let mut hit: Option<(u64, u64, u64)> = None;
            // SAFETY: leaf shard spinlock guards `slots_ptr`, `bucket_mask`, and `evict_rr`.
            unsafe {
                bindings::granfs_spin_lock(shard.lock.get());
                let base = *shard.slots_ptr.get();
                let mask = *shard.bucket_mask.get();
                if !base.is_null() {
                    let bucket = ((hash64 >> 6) as usize) & mask;
                    let s0 = base.add(bucket * 2);
                    let s1 = base.add(bucket * 2 + 1);
                    let slot0 = *s0;
                    let slot1 = *s1;
                    if slot0.hash64 == hash64 && slot0.len_blocks() == chunk_blks {
                        if slot0.phys_block != cur_phys {
                            hit = Some((slot0.cand_ino(), slot0.logical_blk * BLOCK_SIZE_U64, slot0.phys_block));
                        }
                    } else if slot1.hash64 == hash64 && slot1.len_blocks() == chunk_blks {
                        if slot1.phys_block != cur_phys {
                            hit = Some((slot1.cand_ino(), slot1.logical_blk * BLOCK_SIZE_U64, slot1.phys_block));
                        }
                    } else {
                        let new_slot = DedupSlot {
                            hash64,
                            ino_and_len: DedupSlot::pack_ino_len(ino, chunk_blks as u16),
                            logical_blk: cur_lblk,
                            phys_block: cur_phys,
                        };
                        if slot0.hash64 == 0 {
                            *s0 = new_slot;
                        } else if slot1.hash64 == 0 {
                            *s1 = new_slot;
                        } else {
                            let rr = *shard.evict_rr.get();
                            *shard.evict_rr.get() = rr ^ 1;
                            if (rr & 1) == 0 {
                                *s0 = new_slot;
                            } else {
                                *s1 = new_slot;
                            }
                        }
                    }
                }
                bindings::granfs_spin_unlock(shard.lock.get());
            }

            if let Some((cand_ino, cand_loff, cand_phys)) = hit {
                if cand_ino > 0 && cand_ino <= MAX_REAL_INO {
                    let merged = if let Some(ref mut p) = pending {
                        let p_len_b = p.len_blocks as u64;
                        let p_len_bytes = p_len_b.saturating_mul(BLOCK_SIZE_U64);
                        if p.cand_ino == cand_ino
                            && p.target_ino == ino
                            && p.cand_loff.checked_add(p_len_bytes) == Some(cand_loff)
                            && p.cand_phys.checked_add(p_len_b) == Some(cand_phys)
                            && p.target_loff.checked_add(p_len_bytes) == Some(cur_loff)
                            && p.target_phys.checked_add(p_len_b) == Some(cur_phys)
                            && p.len_blocks.saturating_add(chunk_blks) <= DEDUP_MAX_COALESCE_BLOCKS
                        {
                            p.len_blocks += chunk_blks;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !merged {
                        if let Some(prev) = pending.take() {
                            self.enqueue_candidate(prev);
                        }
                        pending = Some(DedupCandidate {
                            cand_ino,
                            cand_loff,
                            cand_phys,
                            target_ino: ino,
                            target_loff: cur_loff,
                            target_phys: cur_phys,
                            len_blocks: chunk_blks,
                            retries: 0,
                            hash64,
                        });
                    }
                }
            } else if let Some(prev) = pending.take() {
                self.enqueue_candidate(prev);
            }
            off += take;
        }
        if let Some(last) = pending.take() {
            self.enqueue_candidate(last);
        }
    }

    /// Evict a colliding/stale ring slot matching `(hash64, cand_phys)`.
    pub fn invalidate_slot(&self, hash64: u64, cand_phys: u64) {
        if hash64 == 0 {
            return;
        }
        let shard_idx = (hash64 as usize) & (DEDUP_SHARDS - 1);
        let shard = &self.shards[shard_idx];
        // SAFETY: leaf shard spinlock guards slot array reads/writes.
        unsafe {
            bindings::granfs_spin_lock(shard.lock.get());
            let base = *shard.slots_ptr.get();
            let mask = *shard.bucket_mask.get();
            if !base.is_null() {
                let bucket = ((hash64 >> 6) as usize) & mask;
                for way in 0..2usize {
                    let sp = base.add(bucket * 2 + way);
                    if (*sp).hash64 == hash64 && (*sp).phys_block == cand_phys {
                        *sp = DedupSlot {
                            hash64: 0,
                            ino_and_len: 0,
                            logical_blk: 0,
                            phys_block: 0,
                        };
                    }
                }
            }
            bindings::granfs_spin_unlock(shard.lock.get());
        }
    }

    /// Pop one queued candidate with O(1) stack usage; returns `(candidate, has_more)`.
    pub fn pop_one(&self) -> Option<(DedupCandidate, bool)> {
        let mut out = None;
        // SAFETY: `queue_lock` guards `self.queue`.
        unsafe {
            bindings::granfs_spin_lock(self.queue_lock.get());
            let q = &mut *self.queue.get();
            if let Some(ref buf) = q.buf {
                if q.len > 0 {
                    let item = buf[q.head];
                    q.head = (q.head + 1) & (DEDUP_QUEUE_CAP - 1);
                    q.len -= 1;
                    out = Some((item, q.len > 0));
                }
            }
            bindings::granfs_spin_unlock(self.queue_lock.get());
        }
        out
    }

    /// Return the current number of queued dedup candidates.
    pub fn queue_len(&self) -> usize {
        // SAFETY: `queue_lock` guards `self.queue`.
        unsafe {
            bindings::granfs_spin_lock(self.queue_lock.get());
            let len = (*self.queue.get()).len;
            bindings::granfs_spin_unlock(self.queue_lock.get());
            len
        }
    }

    /// Re-enqueue a deferred candidate at the tail of the queue without arming the work item;
    /// drops silently (`dropped`) if the queue is saturated.
    pub fn requeue_deferred(&self, cand: DedupCandidate) {
        if self.stopping.load(Ordering::Acquire) || !self.enabled.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: `queue_lock` guards `self.queue`; never sleeps or blocks.
        unsafe {
            bindings::granfs_spin_lock(self.queue_lock.get());
            let q = &mut *self.queue.get();
            if let Some(ref mut buf) = q.buf {
                if q.len < DEDUP_QUEUE_CAP {
                    buf[q.tail] = cand;
                    q.tail = (q.tail + 1) & (DEDUP_QUEUE_CAP - 1);
                    q.len += 1;
                } else {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
            bindings::granfs_spin_unlock(self.queue_lock.get());
        }
    }

    /// Re-queue the single worker item after `delay_ms` when entries remain and dedup is not stopping.
    pub fn requeue_if_active(&self, delay_ms: kernel::ffi::c_ulong) {
        if self.stopping.load(Ordering::Acquire) || !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let wq = self.dedup_wq.load(Ordering::Acquire);
        if !wq.is_null() {
            // SAFETY: `wq` and `self.work.dwork` stay valid until `DedupTable::drop`.
            unsafe {
                let _ = bindings::granfs_queue_delayed_work(wq, self.work.dwork.get(), delay_ms);
            }
        }
    }

    /// Access both pre-allocated 128 KiB worker scratch buffers.
    /// SAFETY: MUST only be called from the single-threaded `dedup_wq` worker while `!stopping`.
    pub unsafe fn with_scratch<R>(&self, f: impl FnOnce(&mut [u8], &mut [u8]) -> R) -> Option<R> {
        if self.stopping.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: `dedup_wq` has `max_active == 1` and `configure()` drains it before mutating scratch.
        unsafe {
            let c_opt = &mut *self.scratch_cand.get();
            let t_opt = &mut *self.scratch_tgt.get();
            match (c_opt.as_mut(), t_opt.as_mut()) {
                (Some(cb), Some(tb)) => Some(f(cb.as_mut_slice(), tb.as_mut_slice())),
                _ => None,
            }
        }
    }
}

impl Drop for DedupTable {
    fn drop(&mut self) {
        self.stop_and_drain();
        let wq = self.dedup_wq.swap(ptr::null_mut(), Ordering::AcqRel);
        if !wq.is_null() {
            // SAFETY: `wq` is uniquely owned here and already flushed.
            unsafe { bindings::granfs_destroy_wq(wq) };
        }
    }
}

pub const DEDUP_WORKER_BATCH_LIMIT: usize = DEDUP_BATCH_LIMIT;
