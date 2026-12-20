// SPDX-License-Identifier: GPL-2.0
//! Page-fault-order binary packing (`GRANFS_IOC_PACK_HOT`) and bounded shrinker-backed
//! cross-file prefetch cache (`HotPackCache`).
//!
//! Packing is a physical-only CoW repack: logical file bytes, `i_size`, timestamps (`atime`,
//! `mtime`, `ctime`), `ITEM_BLOCK_CRC`, and `ITEM_VERITY_ROOT` remain 100% unchanged.
//! Every 4 KiB folio served from `HotPackCache` MUST still pass `verify_verity_data_block`
//! (for `INODE_F_VERITY`) or hardware CRC32C (for `checksum=on`) before `folio_mark_uptodate`.

use super::{alloc_zeroed_4k, get_gi, verify_verity_data_block, GranfsSb};
use crate::format::{
    hw_crc32c, nonzero_crc, NofsGuard, Timestamp, VmallocBuf, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE,
    MAX_REAL_INO,
};
use crate::inode::{Extent, ExtentList, GranfsInode, DIRTY_EXTENTS, DIRTY_HOT_PACK};
use crate::ondisk_btree::{
    MetaHotPackItem, EXTENT_F_HOT_PACK, HOT_PACK_VERSION, MAX_HOT_PACK_BLOCKS,
};
use crate::v3_meta::CapturedDirtyInode;
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::ffi::{c_char, c_uint, c_ulong, c_void};
use kernel::prelude::*;

pub const GRANFS_IOC_PACK_HOT: c_uint = 0xC040_470B; // _IOWR('G', 0x0B, 64)
pub const MAX_HOT_PACK_PAGES: usize = MAX_HOT_PACK_BLOCKS as usize; // 4096 (16 MiB)
pub const MAX_HOT_PACK_INODES: usize = 256;
const HOT_PACK_COPY_CHUNK_BLOCKS: usize = 64; // 256 KiB staging chunk
const HOT_PACK_MIN_CAP_BYTES: usize = 4 * 1024 * 1024;
const HOT_PACK_MAX_CAP_BYTES: usize = 32 * 1024 * 1024;
const SHRINK_STOP_VAL: c_ulong = c_ulong::MAX;
const SHRINK_EMPTY_VAL: c_ulong = c_ulong::MAX - 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GranfsPackHotEntry {
    pub fd: i32,
    pub flags: u32,
    pub page_offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GranfsPackHotArgs {
    pub entries_ptr: u64,
    pub entry_count: u32,
    pub flags: u32,
    pub out_pack_id: u64,
    pub out_pack_phys_start: u64,
    pub out_pack_blocks: u32,
    pub out_inodes_packed: u32,
    pub reserved: [u64; 3],
}

const _: () = assert!(core::mem::size_of::<GranfsPackHotEntry>() == 16);
const _: () = assert!(core::mem::size_of::<GranfsPackHotArgs>() == 64);

// =============================================================================
// Bounded Shrinker-Backed `HotPackCache`
// =============================================================================

struct HotPackEntry {
    pack_id: u64,
    pack_phys_start: u64,
    pack_blocks: u32,
    data: VmallocBuf,
    lru_prev: *mut HotPackEntry,
    lru_next: *mut HotPackEntry,
    refs: AtomicU32, // 1 for cache residency + 1 per active `HotPackGuard`
}

impl HotPackEntry {
    #[inline]
    unsafe fn release(ptr: *mut Self) {
        if ptr.is_null() {
            return;
        }
        // SAFETY: paired with initial refcount or `fetch_add(1)` before returning guard.
        if unsafe { (*ptr).refs.fetch_sub(1, Ordering::AcqRel) } == 1 {
            // SAFETY: last reference dropped; free heap allocation (calls `vfree` outside lock).
            unsafe { drop(KBox::from_raw(ptr)) };
        }
    }
}

pub struct HotPackGuard {
    entry: *mut HotPackEntry,
}

impl HotPackGuard {
    #[inline]
    pub fn pack_id(&self) -> u64 {
        // SAFETY: `self.entry` is pinned alive by our refcount until `Drop`.
        unsafe { (*self.entry).pack_id }
    }

    #[inline]
    pub fn block_slice(&self, block_idx: u64) -> Option<&[u8; BLOCK_SIZE_USIZE]> {
        // SAFETY: `self.entry` and its immutable `data` buffer live for the guard's lifetime.
        let e = unsafe { &*self.entry };
        if block_idx >= e.pack_blocks as u64 {
            return None;
        }
        let start = (block_idx as usize).checked_mul(BLOCK_SIZE_USIZE)?;
        let end = start.checked_add(BLOCK_SIZE_USIZE)?;
        let s = e.data.as_slice().get(start..end)?;
        s.try_into().ok()
    }
}

impl Drop for HotPackGuard {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: balances the refcount acquired in `get_or_prefetch`.
        unsafe { HotPackEntry::release(self.entry) };
    }
}

struct HotPackCacheInner {
    head: *mut HotPackEntry, // MRU
    tail: *mut HotPackEntry, // LRU
    used_bytes: usize,
    in_flight: KVec<u64>,
    inval_gen: u64,
}

impl HotPackCacheInner {
    #[inline]
    unsafe fn find(&self, pack_id: u64) -> *mut HotPackEntry {
        let mut cur = self.head;
        while !cur.is_null() {
            // SAFETY: mutex held; list links are consistent.
            if unsafe { (*cur).pack_id } == pack_id {
                return cur;
            }
            cur = unsafe { (*cur).lru_next };
        }
        ptr::null_mut()
    }

    #[inline]
    unsafe fn unlink(&mut self, e: *mut HotPackEntry) {
        // SAFETY: caller holds cache mutex and `e` is linked in `[head..tail]`.
        unsafe {
            let prev = (*e).lru_prev;
            let next = (*e).lru_next;
            if !prev.is_null() {
                (*prev).lru_next = next;
            } else {
                self.head = next;
            }
            if !next.is_null() {
                (*next).lru_prev = prev;
            } else {
                self.tail = prev;
            }
            (*e).lru_prev = ptr::null_mut();
            (*e).lru_next = ptr::null_mut();
        }
    }

    #[inline]
    unsafe fn push_front(&mut self, e: *mut HotPackEntry) {
        // SAFETY: caller holds cache mutex and `e` is currently unlinked.
        unsafe {
            (*e).lru_prev = ptr::null_mut();
            (*e).lru_next = self.head;
            if !self.head.is_null() {
                (*self.head).lru_prev = e;
            } else {
                self.tail = e;
            }
            self.head = e;
        }
    }

    #[inline]
    unsafe fn pop_tail(&mut self) -> *mut HotPackEntry {
        let t = self.tail;
        if t.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `t` is linked at `self.tail`.
        unsafe {
            self.unlink(t);
            let bytes = ((*t).pack_blocks as usize).saturating_mul(BLOCK_SIZE_USIZE);
            self.used_bytes = self.used_bytes.saturating_sub(bytes);
        }
        t
    }
}

pub struct HotPackStats {
    pub packs_created: u64,
    pub prefetch_reads: u64,
    pub prefetch_hits: u64,
}

pub struct HotPackCache {
    cap_bytes: usize,
    lock: UnsafeCell<bindings::mutex>,
    inner: UnsafeCell<HotPackCacheInner>,
    cached_blocks: AtomicUsize,
    shrinker_handle: AtomicPtr<c_void>,
    pub packs_created: AtomicU64,
    pub prefetch_reads: AtomicU64,
    pub prefetch_hits: AtomicU64,
}

// SAFETY: mutable LRU/in_flight state is serialized by `lock` (mutex class 7).
unsafe impl Send for HotPackCache {}
unsafe impl Sync for HotPackCache {}

#[inline]
unsafe fn free_detached_list(mut head: *mut HotPackEntry) {
    while !head.is_null() {
        // SAFETY: nodes were unlinked from LRU and chained exclusively via `lru_next`.
        let next = unsafe { (*head).lru_next };
        unsafe { (*head).lru_next = ptr::null_mut() };
        unsafe { HotPackEntry::release(head) };
        head = next;
    }
}

unsafe extern "C" fn granfs_hotpack_shrink_count(priv_ptr: *mut c_void) -> c_ulong {
    if priv_ptr.is_null() {
        return SHRINK_EMPTY_VAL;
    }
    // SAFETY: `priv_ptr` points to live `HotPackCache` until `granfs_shrinker_destroy`.
    let cache = unsafe { &*(priv_ptr as *const HotPackCache) };
    let blks = cache.cached_blocks.load(Ordering::Relaxed);
    if blks == 0 {
        SHRINK_EMPTY_VAL
    } else {
        blks as c_ulong
    }
}

unsafe extern "C" fn granfs_hotpack_shrink_scan(
    priv_ptr: *mut c_void,
    nr_to_scan: c_ulong,
) -> c_ulong {
    if priv_ptr.is_null() {
        return SHRINK_STOP_VAL;
    }
    // SAFETY: `priv_ptr` points to live `HotPackCache` until `granfs_shrinker_destroy`.
    let cache = unsafe { &*(priv_ptr as *const HotPackCache) };
    // Never block in direct reclaim: return SHRINK_STOP if contended.
    if !unsafe { bindings::granfs_mutex_trylock(cache.lock.get()) } {
        return SHRINK_STOP_VAL;
    }
    let target = (nr_to_scan as usize).max(1);
    let mut freed_blks = 0usize;
    let mut dead_head: *mut HotPackEntry = ptr::null_mut();
    // SAFETY: mutex is held exclusively.
    unsafe {
        let inner = &mut *cache.inner.get();
        while freed_blks < target {
            let e = inner.pop_tail();
            if e.is_null() {
                break;
            }
            freed_blks = freed_blks.saturating_add((*e).pack_blocks as usize);
            (*e).lru_next = dead_head;
            dead_head = e;
        }
        cache
            .cached_blocks
            .store(inner.used_bytes / BLOCK_SIZE_USIZE, Ordering::Release);
        bindings::granfs_mutex_unlock(cache.lock.get());
    }
    // Release refcounts (and potentially `vfree`) strictly outside the mutex.
    unsafe { free_detached_list(dead_head) };
    freed_blks as c_ulong
}

impl HotPackCache {
    pub fn new() -> Result<KBox<Self>> {
        let ram_bytes = unsafe { bindings::granfs_totalram_bytes() };
        let cap_u64 = (ram_bytes / 16).clamp(
            HOT_PACK_MIN_CAP_BYTES as u64,
            HOT_PACK_MAX_CAP_BYTES as u64,
        );
        let cap_bytes = (cap_u64 as usize) & !(BLOCK_SIZE_USIZE - 1);

        let cache = KBox::new(
            Self {
                cap_bytes,
                // SAFETY: initialized via `granfs_mutex_init_class(..., 7)` immediately below.
                lock: UnsafeCell::new(unsafe { core::mem::zeroed() }),
                inner: UnsafeCell::new(HotPackCacheInner {
                    head: ptr::null_mut(),
                    tail: ptr::null_mut(),
                    used_bytes: 0,
                    in_flight: KVec::new(),
                    inval_gen: 0,
                }),
                cached_blocks: AtomicUsize::new(0),
                shrinker_handle: AtomicPtr::new(ptr::null_mut()),
                packs_created: AtomicU64::new(0),
                prefetch_reads: AtomicU64::new(0),
                prefetch_hits: AtomicU64::new(0),
            },
            GFP_KERNEL,
        )?;
        // SAFETY: mutex class 7 is `granfs_hotpack_cache_mutex` in `granfs.c`.
        unsafe { bindings::granfs_mutex_init_class(cache.lock.get(), 7) };

        let priv_ptr = (&*cache as *const Self) as *mut c_void;
        let name = b"granfs-hotpack\0";
        // SAFETY: `shrinker_destroy` runs before `cache` memory is freed.
        let sh = unsafe {
            bindings::granfs_shrinker_create(
                name.as_ptr() as *const c_char,
                priv_ptr,
                Some(granfs_hotpack_shrink_count),
                Some(granfs_hotpack_shrink_scan),
            )
        };
        if !sh.is_null() {
            cache.shrinker_handle.store(sh, Ordering::Release);
        }
        Ok(cache)
    }

    #[inline]
    pub fn stats(&self) -> HotPackStats {
        HotPackStats {
            packs_created: self.packs_created.load(Ordering::Relaxed),
            prefetch_reads: self.prefetch_reads.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
        }
    }

    /// Return a pinned `HotPackGuard` on cache hit, or perform a single-flight contiguous
    /// sequential read of `[hp.pack_phys_start .. +hp.pack_blocks)` outside the mutex.
    pub fn get_or_prefetch(
        &self,
        bdev: *mut bindings::block_device,
        hp: &MetaHotPackItem,
    ) -> Option<HotPackGuard> {
        let nblks = hp.pack_blocks as usize;
        let bytes = nblks.checked_mul(BLOCK_SIZE_USIZE)?;
        if hp.pack_id == 0 || bytes == 0 || bytes > self.cap_bytes {
            return None;
        }
        let phys_off = hp.pack_phys_start.checked_mul(BLOCK_SIZE_U64)?;

        let mut gen0 = 0u64;
        let mut hit_ptr: *mut HotPackEntry = ptr::null_mut();
        let mut proceed_load = false;

        // SAFETY: mutex class 7 is a leaf lock (never held across I/O or vmalloc).
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let inner = &mut *self.inner.get();
            let found = inner.find(hp.pack_id);
            if !found.is_null() {
                if (*found).pack_phys_start == hp.pack_phys_start
                    && (*found).pack_blocks == hp.pack_blocks
                {
                    inner.unlink(found);
                    inner.push_front(found);
                    (*found).refs.fetch_add(1, Ordering::Relaxed);
                    hit_ptr = found;
                }
            } else if !inner.in_flight.iter().any(|&id| id == hp.pack_id) {
                let _nofs = NofsGuard::new();
                if inner.in_flight.push(hp.pack_id, GFP_KERNEL).is_ok() {
                    gen0 = inner.inval_gen;
                    proceed_load = true;
                }
            }
            bindings::granfs_mutex_unlock(self.lock.get());
        }

        if !hit_ptr.is_null() {
            self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
            return Some(HotPackGuard { entry: hit_ptr });
        }
        if !proceed_load {
            return None;
        }

        // Perform allocation and full sequential disk read strictly outside the mutex.
        let loaded_entry: Option<KBox<HotPackEntry>> = (|| {
            let _nofs = NofsGuard::new();
            let mut buf = VmallocBuf::new_zeroed(bytes).ok()?;
            // SAFETY: `buf` spans `bytes` writable bytes; `granfs_bdev_read` handles vmalloc in 1 MiB chunks.
            let rc = unsafe {
                bindings::granfs_bdev_read(bdev, phys_off, buf.as_mut_ptr().cast(), bytes)
            };
            if rc < 0 {
                return None;
            }
            KBox::new(
                HotPackEntry {
                    pack_id: hp.pack_id,
                    pack_phys_start: hp.pack_phys_start,
                    pack_blocks: hp.pack_blocks,
                    data: buf,
                    lru_prev: ptr::null_mut(),
                    lru_next: ptr::null_mut(),
                    refs: AtomicU32::new(2), // 1 cache + 1 caller guard
                },
                GFP_KERNEL,
            )
            .ok()
        })();

        let mut dead_head: *mut HotPackEntry = ptr::null_mut();
        let mut out_guard: Option<HotPackGuard> = None;

        // SAFETY: mutex held strictly for in-memory LRU/in_flight update.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let inner = &mut *self.inner.get();
            if let Some(pos) = inner.in_flight.iter().position(|&id| id == hp.pack_id) {
                let last = inner.in_flight.len() - 1;
                inner.in_flight.swap(pos, last);
                inner.in_flight.pop();
            }

            if let Some(entry_box) = loaded_entry {
                let existing = inner.find(hp.pack_id);
                if inner.inval_gen == gen0 && existing.is_null() {
                    while inner.used_bytes.saturating_add(bytes) > self.cap_bytes {
                        let e = inner.pop_tail();
                        if e.is_null() {
                            break;
                        }
                        (*e).lru_next = dead_head;
                        dead_head = e;
                    }
                    let raw = KBox::into_raw(entry_box);
                    inner.push_front(raw);
                    inner.used_bytes = inner.used_bytes.saturating_add(bytes);
                    self.cached_blocks
                        .store(inner.used_bytes / BLOCK_SIZE_USIZE, Ordering::Release);
                    self.prefetch_reads.fetch_add(1, Ordering::Relaxed);
                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    out_guard = Some(HotPackGuard { entry: raw });
                } else {
                    // Invalidated while reading or raced with an entry already cached; drop outside lock.
                    let raw = KBox::into_raw(entry_box);
                    (*raw).refs.store(1, Ordering::Release);
                    (*raw).lru_next = dead_head;
                    dead_head = raw;
                }
            }
            bindings::granfs_mutex_unlock(self.lock.get());
        }

        // SAFETY: free detached/superseded entries outside mutex.
        unsafe { free_detached_list(dead_head) };
        out_guard
    }

    pub fn invalidate(&self, pack_id: u64) {
        if pack_id == 0 {
            return;
        }
        let mut detached: *mut HotPackEntry = ptr::null_mut();
        // SAFETY: mutex held strictly for unlink and generation bump.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let inner = &mut *self.inner.get();
            inner.inval_gen = inner.inval_gen.wrapping_add(1);
            let found = inner.find(pack_id);
            if !found.is_null() {
                inner.unlink(found);
                let bytes = ((*found).pack_blocks as usize).saturating_mul(BLOCK_SIZE_USIZE);
                inner.used_bytes = inner.used_bytes.saturating_sub(bytes);
                self.cached_blocks
                    .store(inner.used_bytes / BLOCK_SIZE_USIZE, Ordering::Release);
                detached = found;
            }
            bindings::granfs_mutex_unlock(self.lock.get());
        }
        if !detached.is_null() {
            // SAFETY: release cache residency reference outside mutex (live guards stay valid).
            unsafe { HotPackEntry::release(detached) };
        }
    }

    pub fn clear_all(&self) {
        let sh = self.shrinker_handle.swap(ptr::null_mut(), Ordering::AcqRel);
        if !sh.is_null() {
            // SAFETY: unregisters shrinker before tearing down entries.
            unsafe { bindings::granfs_shrinker_destroy(sh) };
        }
        let mut dead_head: *mut HotPackEntry = ptr::null_mut();
        // SAFETY: mutex held while detaching all cached entries.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let inner = &mut *self.inner.get();
            inner.inval_gen = inner.inval_gen.wrapping_add(1);
            loop {
                let e = inner.pop_tail();
                if e.is_null() {
                    break;
                }
                (*e).lru_next = dead_head;
                dead_head = e;
            }
            self.cached_blocks.store(0, Ordering::Release);
            bindings::granfs_mutex_unlock(self.lock.get());
        }
        // SAFETY: release all detached entries outside mutex.
        unsafe { free_detached_list(dead_head) };
    }
}

impl Drop for HotPackCache {
    fn drop(&mut self) {
        self.clear_all();
    }
}

// =============================================================================
// `GRANFS_IOC_PACK_HOT` 3-Phase Atomic Commit
// =============================================================================

struct FileRefGuard(*mut bindings::file);

impl Drop for FileRefGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: balances successful `granfs_fget`.
            unsafe { bindings::granfs_fput(self.0) };
        }
    }
}

struct TxAllocGuard<'a> {
    gsb: &'a GranfsSb,
    phys_start: u64,
    blocks: u64,
    armed: bool,
}

impl Drop for TxAllocGuard<'_> {
    fn drop(&mut self) {
        if self.armed && self.blocks > 0 {
            let _ = self.gsb.allocator.free_tx_range(self.phys_start, self.blocks);
        }
    }
}

pub struct PackPageReq {
    pub target_idx: usize,
    pub ino: u64,
    pub page_offset: u64,
    pub old_phys: u64,
    pub old_birth_gen: u64,
    pub expected_crc: u32,
    pub is_verity: bool,
    pub pack_slot: u32,
}

pub struct PackTarget {
    pub vfs_inode: *mut bindings::inode,
    pub gi: *mut GranfsInode,
    pub ino: u64,
    pub snap_size: u64,
    pub snap_mtime: Timestamp,
    pub is_verity: bool,
    pub new_extents: Option<ExtentList>,
    pub old_pack_id: Option<u64>,
}

pub struct HotPackCommitPlan {
    pub pack_phys_start: u64,
    pub pack_blocks: u64,
    pub targets: KVVec<PackTarget>,
    pub pages: KVVec<PackPageReq>,
    pub out_pack_id: u64,
    pub promoted: bool,
    pub dec_refd: KVec<(u64, u64)>,
}

fn clone_kvec_u8(src: &[u8]) -> Result<KVec<u8>> {
    let mut v = KVec::with_capacity(src.len(), GFP_KERNEL)?;
    v.extend_from_slice(src, GFP_KERNEL)?;
    Ok(v)
}

/// Phase 1 (executed strictly inside `write_checkpoint_locked_full_inner` under
/// `sb_meta_lock -> checkpoint_quiesce(write)`, with ZERO `i_rwsem` held).
#[inline(never)]
pub fn prepare_hot_pack_in_checkpoint(
    gsb: &GranfsSb,
    plan: &mut HotPackCommitPlan,
    new_gen: u64,
    all_deleted: &[u64],
    captured_inos: &mut KVVec<u64>,
    captured: &mut KVVec<CapturedDirtyInode>,
) -> Result {
    let _nofs = NofsGuard::new();

    // 1. Re-verify every target inode has not changed since Phase 0 snapshot.
    for t in plan.targets.iter() {
        if all_deleted.iter().any(|&d| d == t.ino) {
            return Err(EAGAIN);
        }
        // SAFETY: `FileRefGuard` pins `t.vfs_inode` and `t.gi` across the entire ioctl.
        let has_dirty = unsafe { bindings::granfs_inode_has_dirty_pages(t.vfs_inode) };
        if has_dirty {
            return Err(EAGAIN);
        }
        let gi = unsafe { &*t.gi };
        if gi.is_ephemeral() || gi.is_tx_staged() {
            return Err(EAGAIN);
        }
        let ok_hdr = gi.read(|m| {
            m.nlink > 0
                && !m.is_inline
                && m.size == t.snap_size
                && m.mtime == t.snap_mtime
                && gi.is_verity.load(Ordering::Acquire) == t.is_verity
        });
        if !ok_hdr {
            return Err(EAGAIN);
        }
    }

    for pg in plan.pages.iter() {
        let Some(t) = plan.targets.get(pg.target_idx) else {
            return Err(EINVAL);
        };
        // SAFETY: pinned by `FileRefGuard`.
        let gi = unsafe { &*t.gi };
        let still_same = gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(pg.page_offset) {
                let ext_end = match ext.logical_offset.checked_add(ext.logical_len) {
                    Some(v) => v,
                    None => return false,
                };
                if ext_end < pg.page_offset.saturating_add(BLOCK_SIZE_U64) {
                    return false;
                }
                let rel = (pg.page_offset - ext.logical_offset) / BLOCK_SIZE_U64;
                ext.phys_block.checked_add(rel) == Some(pg.old_phys)
                    && ext.birth_gen == pg.old_birth_gen
            } else {
                false
            }
        });
        if !still_same {
            return Err(EAGAIN);
        }
    }

    // 2. Allocate monotonic non-zero `pack_id` and promote the contiguous pack extent.
    let mut pack_id = gsb.next_pack_seq.fetch_add(1, Ordering::AcqRel);
    if pack_id == 0 {
        pack_id = gsb.next_pack_seq.fetch_add(1, Ordering::AcqRel).max(1);
    }
    plan.out_pack_id = pack_id;
    let pack_blocks_u32 = u32::try_from(plan.pack_blocks).map_err(|_| EINVAL)?;
    let hp_item = MetaHotPackItem {
        version: HOT_PACK_VERSION,
        flags: EXTENT_F_HOT_PACK,
        pad: 0,
        pack_blocks: pack_blocks_u32,
        pack_id,
        pack_phys_start: plan.pack_phys_start,
        reserved: 0,
    };

    gsb.allocator
        .promote_tx_range(plan.pack_phys_start, plan.pack_blocks)?;
    plan.promoted = true;

    // 3. Build updated `ExtentList` per target inode and collect superseded blocks.
    let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
    let new_birth_gen = new_gen.saturating_add(1);
    for t in plan.targets.iter_mut() {
        // SAFETY: pinned by `FileRefGuard`.
        let gi = unsafe { &*t.gi };
        t.new_extents = Some(gi.read(|m| m.extents.clone_list())?);
    }
    for pg in plan.pages.iter() {
        let Some(t) = plan.targets.get_mut(pg.target_idx) else {
            return Err(EINVAL);
        };
        let Some(ref mut new_list) = t.new_extents else {
            return Err(EIO);
        };
        let end_off = pg.page_offset.checked_add(BLOCK_SIZE_U64).ok_or(EINVAL)?;
        let phys_blk = plan
            .pack_phys_start
            .checked_add(pg.pack_slot as u64)
            .ok_or(EINVAL)?;
        new_list.splice_range_collect(
            pg.page_offset,
            end_off,
            Some(Extent {
                logical_offset: pg.page_offset,
                logical_len: BLOCK_SIZE_U64,
                phys_block: phys_blk,
                phys_blocks: 1,
                birth_gen: new_birth_gen,
            }),
            Some(&mut old_freed),
        )?;
    }

    // 4. Quarantine ONLY non-snapshot-protected superseded blocks (`apply_ops_cow` handles snap ones).
    plan.dec_refd.reserve(old_freed.len(), GFP_KERNEL)?;
    for &(op, ob, obg) in old_freed.iter() {
        if ob > 0 && !gsb.is_extent_protected_by_snap(obg) {
            gsb.allocator.dec_ref_deferred(op, ob, u64::MAX)?;
            plan.dec_refd.push((op, ob), GFP_KERNEL)?;
        }
    }

    // 5. Merge/deduplicate updated extents + `META_ITEM_HOT_PACK` into `captured`.
    for t in plan.targets.iter() {
        let Some(ref new_list) = t.new_extents else {
            return Err(EIO);
        };
        let mut ext_vec: KVec<Extent> = KVec::with_capacity(new_list.len(), GFP_KERNEL)?;
        for ext in new_list.iter() {
            ext_vec.push(ext, GFP_KERNEL)?;
        }
        let hint = u32::try_from(new_list.len()).unwrap_or(u32::MAX);

        if let Some(existing) = captured.iter_mut().find(|c| c.ino == t.ino) {
            existing.extents = ext_vec;
            existing.extent_count_hint = hint;
            existing.is_inline = false;
            existing.has_hot_pack = true;
            existing.hot_pack = Some(hp_item);
            existing.flags |= DIRTY_EXTENTS | DIRTY_HOT_PACK;
        } else {
            // SAFETY: pinned by `FileRefGuard`.
            let gi = unsafe { &*t.gi };
            let cap = gi.read(|m| -> Result<CapturedDirtyInode> {
                let has_xattrs = if gi.xattrs_loaded.load(Ordering::Acquire) {
                    !m.xattrs.is_empty()
                } else {
                    true
                };
                let has_crcs = if gi.crcs_loaded.load(Ordering::Acquire) {
                    !m.block_crcs.is_empty()
                } else {
                    true
                };
                Ok(CapturedDirtyInode {
                    ino: gi.ino,
                    flags: DIRTY_EXTENTS | DIRTY_HOT_PACK,
                    mode: m.mode,
                    uid: m.uid,
                    gid: m.gid,
                    nlink: m.nlink,
                    rdev: m.rdev,
                    fs_flags: m.fs_flags,
                    size: m.size,
                    atime: m.atime,
                    mtime: m.mtime,
                    ctime: m.ctime,
                    is_inline: false,
                    has_xattrs,
                    has_crcs,
                    has_verity: m.verity_root.is_some(),
                    has_hot_pack: true,
                    dir_next_seq: m.dir.next_seq,
                    extent_count_hint: hint,
                    inline_data: KVec::new(),
                    extents: ext_vec,
                    crc_dirty_all: false,
                    dirty_crc_chunks: KVec::new(),
                    dir_deltas: KVVec::new(),
                    symlink: clone_kvec_u8(&[])?,
                    xattrs: KVec::new(),
                    verity_root: m.verity_root,
                    verity_extents: KVec::new(),
                    hot_pack: Some(hp_item),
                })
            })?;
            captured_inos.push(t.ino, GFP_KERNEL)?;
            captured.push(cap, GFP_KERNEL)?;
        }
    }

    Ok(())
}

/// Infallible post-FUA finalize: swap in-RAM extents + hot-pack descriptor without touching
/// logical bytes, `i_size`, timestamps, `block_crcs`, or `verity_root`.
pub fn finalize_hot_pack_in_ram(gsb: &GranfsSb, plan: &mut HotPackCommitPlan) {
    let pack_blocks_u32 = plan.pack_blocks as u32;
    let hp_item = MetaHotPackItem::new(plan.out_pack_id, plan.pack_phys_start, pack_blocks_u32);
    for t in plan.targets.iter_mut() {
        let Some(new_list) = t.new_extents.take() else {
            continue;
        };
        // SAFETY: pinned by `FileRefGuard`.
        let gi = unsafe { &*t.gi };
        let old_id = gi.write(|m| {
            let prev = m.hot_pack.map(|h| h.pack_id);
            m.extents = new_list;
            m.hot_pack = Some(hp_item);
            prev
        });
        gi.has_hot_pack.store(true, Ordering::Release);
        t.old_pack_id = old_id;
    }
    for t in plan.targets.iter() {
        if let Some(old_id) = t.old_pack_id {
            if old_id != plan.out_pack_id {
                gsb.hot_pack_cache.invalidate(old_id);
            }
        }
    }
    gsb.hot_pack_cache
        .packs_created
        .fetch_add(1, Ordering::Relaxed);
}

/// Roll back allocator changes if checkpoint FUA failed before committing the superblock.
pub fn rollback_hot_pack_in_checkpoint(gsb: &GranfsSb, plan: &mut HotPackCommitPlan) {
    for &(op, ob) in plan.dec_refd.iter().rev() {
        let _ = gsb.allocator.undo_dec_ref_checkpoint(op, ob);
    }
    plan.dec_refd.clear();
    if plan.promoted {
        let _ = gsb
            .allocator
            .rollback_tx_promote(plan.pack_phys_start, plan.pack_blocks);
        plan.promoted = false;
    }
}

/// Handle `GRANFS_IOC_PACK_HOT`.
pub unsafe fn granfs_ioctl_pack_hot(
    _file: *mut bindings::file,
    inode: *mut bindings::inode,
    gsb: &GranfsSb,
    arg: c_ulong,
) -> c_long {
    let _nofs = NofsGuard::new();
    // SAFETY: caller holds open file on `gsb`'s superblock.
    let sb = unsafe { (*inode).i_sb };
    if !unsafe { bindings::granfs_capable_sys_admin() } {
        return EPERM.to_errno() as c_long;
    }
    if unsafe { bindings::granfs_sb_rdonly(sb) } || gsb.norecovery.load(Ordering::Acquire) {
        return EROFS.to_errno() as c_long;
    }
    if gsb.is_shutdown() {
        return EIO.to_errno() as c_long;
    }

    let mut req: GranfsPackHotArgs = unsafe { core::mem::zeroed() };
    // SAFETY: copies fixed 64-byte args struct from user pointer `arg`.
    let rem = unsafe {
        bindings::granfs_copy_from_user(
            (&mut req as *mut GranfsPackHotArgs).cast(),
            arg as *const c_void,
            core::mem::size_of::<GranfsPackHotArgs>(),
        )
    };
    if rem != 0 {
        return EFAULT.to_errno() as c_long;
    }
    if req.flags != 0
        || req.reserved != [0; 3]
        || req.entry_count == 0
        || req.entry_count as usize > MAX_HOT_PACK_PAGES
        || req.entries_ptr == 0
    {
        return EINVAL.to_errno() as c_long;
    }

    let entry_count = req.entry_count as usize;
    let entry_bytes = match entry_count.checked_mul(core::mem::size_of::<GranfsPackHotEntry>()) {
        Some(v) => v,
        None => return EINVAL.to_errno() as c_long,
    };
    let mut entries: KVVec<GranfsPackHotEntry> = KVVec::new();
    let zentry = GranfsPackHotEntry {
        fd: -1,
        flags: 0,
        page_offset: 0,
    };
    if entries.resize(entry_count, zentry, GFP_KERNEL).is_err() {
        return ENOMEM.to_errno() as c_long;
    }
    // SAFETY: `entries` holds `entry_bytes` writable bytes; copies from validated non-null user ptr.
    let rem_e = unsafe {
        bindings::granfs_copy_from_user(
            entries.as_mut_ptr().cast(),
            req.entries_ptr as *const c_void,
            entry_bytes,
        )
    };
    if rem_e != 0 {
        return EFAULT.to_errno() as c_long;
    }

    // 1. Validate entries, acquire file refs, and deduplicate distinct target inodes (`<= 256`).
    let mut file_refs: KVVec<FileRefGuard> = KVVec::new();
    let mut fd_map: KVec<(i32, usize)> = KVec::new();
    let mut targets: KVVec<PackTarget> = KVVec::new();
    let mut ordered_raw: KVec<(u64, u64)> = KVec::new(); // (ino, page_offset) in execution order

    for e in entries.iter() {
        if e.flags != 0 || e.fd < 0 || (e.page_offset & (BLOCK_SIZE_U64 - 1)) != 0 {
            return EINVAL.to_errno() as c_long;
        }
        let target_ino = if let Some(&(_, t_ino_idx)) = fd_map.iter().find(|&&(fd, _)| fd == e.fd) {
            match targets.get(t_ino_idx) {
                Some(t) => t.ino,
                None => return EINVAL.to_errno() as c_long,
            }
        } else {
            // SAFETY: `e.fd >= 0`; returned file is released by `FileRefGuard`.
            let f = unsafe { bindings::granfs_fget(e.fd as c_uint) };
            if f.is_null() {
                return EBADF.to_errno() as c_long;
            }
            if file_refs.push(FileRefGuard(f), GFP_KERNEL).is_err() {
                unsafe { bindings::granfs_fput(f) };
                return ENOMEM.to_errno() as c_long;
            }
            // SAFETY: `f` is pinned by `file_refs`.
            let vfs_ino = unsafe { bindings::granfs_file_inode(f) };
            if vfs_ino.is_null() {
                return EINVAL.to_errno() as c_long;
            }
            let (same_sb, is_reg, has_priv, nlink_ok) = unsafe {
                (
                    (*vfs_ino).i_sb == sb,
                    ((*vfs_ino).i_mode as u32 & (bindings::S_IFMT as u32))
                        == (bindings::S_IFREG as u32),
                    !(*vfs_ino).i_private.is_null(),
                    (*vfs_ino).__bindgen_anon_1.i_nlink > 0,
                )
            };
            if !same_sb || !is_reg || !has_priv {
                return EINVAL.to_errno() as c_long;
            }
            if !nlink_ok {
                return ENOENT.to_errno() as c_long;
            }
            let gi_ptr = unsafe { get_gi(vfs_ino) as *const GranfsInode as *mut GranfsInode };
            let gi = unsafe { &*gi_ptr };
            if gi.ino == 0
                || gi.ino > MAX_REAL_INO
                || gi.is_ephemeral()
                || gi.is_tx_staged()
            {
                return EINVAL.to_errno() as c_long;
            }

            let t_idx = if let Some(pos) = targets.iter().position(|t| t.ino == gi.ino) {
                pos
            } else {
                if targets.len() >= MAX_HOT_PACK_INODES {
                    return EINVAL.to_errno() as c_long;
                }
                let idx = targets.len();
                if targets
                    .push(
                        PackTarget {
                            vfs_inode: vfs_ino,
                            gi: gi_ptr,
                            ino: gi.ino,
                            snap_size: 0,
                            snap_mtime: Timestamp { sec: 0, nsec: 0 },
                            is_verity: false,
                            new_extents: None,
                            old_pack_id: None,
                        },
                        GFP_KERNEL,
                    )
                    .is_err()
                {
                    return ENOMEM.to_errno() as c_long;
                }
                idx
            };
            if fd_map.push((e.fd, t_idx), GFP_KERNEL).is_err() {
                return ENOMEM.to_errno() as c_long;
            }
            gi.ino
        };

        // Deduplicate `(ino, page_offset)` while preserving exact first-seen execution order.
        if !ordered_raw
            .iter()
            .any(|&(ino, off)| ino == target_ino && off == e.page_offset)
        {
            if ordered_raw.push((target_ino, e.page_offset), GFP_KERNEL).is_err() {
                return ENOMEM.to_errno() as c_long;
            }
        }
    }

    if targets.is_empty() || ordered_raw.is_empty() {
        return EINVAL.to_errno() as c_long;
    }

    // Sort distinct target inodes ascending by `ino` for deterministic processing order.
    crate::format::heap_sort_by(targets.as_mut_slice(), |a, b| a.ino.cmp(&b.ino));

    let mut ordered_pages: KVVec<PackPageReq> = KVVec::new();
    if ordered_pages.reserve(ordered_raw.len(), GFP_KERNEL).is_err() {
        return ENOMEM.to_errno() as c_long;
    }
    for (slot, &(ino, page_offset)) in ordered_raw.iter().enumerate() {
        let Some(target_idx) = targets.iter().position(|t| t.ino == ino) else {
            return EINVAL.to_errno() as c_long;
        };
        let slot_u32 = match u32::try_from(slot) {
            Ok(v) => v,
            Err(_) => return EINVAL.to_errno() as c_long,
        };
        if ordered_pages
            .push(
                PackPageReq {
                    target_idx,
                    ino,
                    page_offset,
                    old_phys: 0,
                    old_birth_gen: 0,
                    expected_crc: 0,
                    is_verity: false,
                    pack_slot: slot_u32,
                },
                GFP_KERNEL,
            )
            .is_err()
        {
            return ENOMEM.to_errno() as c_long;
        }
    }

    // 2. Flush & snapshot each distinct target inode ONE `i_rwsem` at a time.
    let checksum_on = gsb.checksum_enabled.load(Ordering::Relaxed);
    for (t_idx, t) in targets.iter_mut().enumerate() {
        // SAFETY: `t.vfs_inode` is pinned by `file_refs`; max 1 `i_rwsem` held at any time.
        unsafe { bindings::granfs_inode_lock(t.vfs_inode) };
        let flush_res = unsafe {
            let r1 = bindings::granfs_filemap_write_and_wait_range(
                (*t.vfs_inode).i_mapping,
                0,
                i64::MAX,
            );
            bindings::granfs_inode_dio_wait(t.vfs_inode);
            r1
        };
        let gi = unsafe { &*t.gi };
        let snap_res: Result = (|| {
            if flush_res < 0 {
                return Err(Error::from_errno(flush_res));
            }
            if gi.is_ephemeral() || gi.is_tx_staged() {
                return Err(EINVAL);
            }
            if checksum_on {
                let _ = gsb.ensure_gi_crcs_loaded(gi);
            }
            let is_verity = gi.is_verity.load(Ordering::Acquire);
            t.is_verity = is_verity;
            gi.read(|m| -> Result {
                if m.nlink == 0 {
                    return Err(ENOENT);
                }
                if m.is_inline {
                    return Err(EINVAL);
                }
                t.snap_size = m.size;
                t.snap_mtime = m.mtime;
                for pg in ordered_pages.iter_mut() {
                    if pg.target_idx != t_idx {
                        continue;
                    }
                    if pg.page_offset >= m.size {
                        return Err(EINVAL);
                    }
                    let Some((_, ext)) = m.extents.find_covering(pg.page_offset) else {
                        return Err(EINVAL);
                    };
                    let ext_end = ext.logical_offset.checked_add(ext.logical_len).ok_or(EINVAL)?;
                    if ext_end < pg.page_offset.checked_add(BLOCK_SIZE_U64).ok_or(EINVAL)? {
                        return Err(EINVAL);
                    }
                    let rel = (pg.page_offset - ext.logical_offset) / BLOCK_SIZE_U64;
                    pg.old_phys = ext.phys_block.checked_add(rel).ok_or(EINVAL)?;
                    pg.old_birth_gen = ext.birth_gen;
                    pg.is_verity = is_verity;
                    pg.expected_crc = if checksum_on {
                        m.get_block_crc(pg.page_offset / BLOCK_SIZE_U64).unwrap_or(0)
                    } else {
                        0
                    };
                }
                Ok(())
            })
        })();
        // SAFETY: balances `granfs_inode_lock(t.vfs_inode)`.
        unsafe { bindings::granfs_inode_unlock(t.vfs_inode) };
        if let Err(e) = snap_res {
            return e.to_errno() as c_long;
        }
    }

    // 3. Allocate ONE contiguous `N`-block extent in `tx_runs` (isolated from concurrent checkpoints).
    let nblks = ordered_pages.len() as u64;
    let ag_hint = targets.first().map(|t| t.ino).unwrap_or(1);
    let pack_phys_start = match gsb.allocator.alloc_tx_with_reclaim(
        ag_hint,
        nblks,
        &gsb.wal,
        gsb.discard_bdev(),
    ) {
        Ok(b) => b,
        Err(e) => return e.to_errno() as c_long,
    };
    let mut tx_guard = TxAllocGuard {
        gsb,
        phys_start: pack_phys_start,
        blocks: nblks,
        armed: true,
    };

    // 4. Copy & verify all pages in `<= 64`-page sequential chunks via heap `VmallocBuf`.
    let max_chunk = ordered_pages.len().min(HOT_PACK_COPY_CHUNK_BLOCKS);
    let chunk_cap_bytes = match max_chunk.checked_mul(BLOCK_SIZE_USIZE) {
        Some(v) => v,
        None => return EINVAL.to_errno() as c_long,
    };
    let mut stage_buf = match VmallocBuf::new_zeroed(chunk_cap_bytes) {
        Ok(b) => b,
        Err(e) => return e.to_errno() as c_long,
    };
    let mut blk4k = match alloc_zeroed_4k() {
        Ok(b) => b,
        Err(e) => return e.to_errno() as c_long,
    };

    let mut idx = 0usize;
    while idx < ordered_pages.len() {
        let take = (ordered_pages.len() - idx).min(HOT_PACK_COPY_CHUNK_BLOCKS);
        for k in 0..take {
            let Some(pg) = ordered_pages.get(idx + k) else {
                return EINVAL.to_errno() as c_long;
            };
            let Some(old_byte_off) = pg.old_phys.checked_mul(BLOCK_SIZE_U64) else {
                return EINVAL.to_errno() as c_long;
            };
            // SAFETY: reads 4 KiB from verified extent into heap `blk4k`.
            let rc = unsafe {
                bindings::granfs_bdev_read(
                    gsb.bdev,
                    old_byte_off,
                    blk4k.as_mut_ptr().cast(),
                    BLOCK_SIZE_USIZE,
                )
            };
            if rc < 0 {
                return rc as c_long;
            }
            if pg.is_verity {
                let Some(t) = targets.get(pg.target_idx) else {
                    return EINVAL.to_errno() as c_long;
                };
                // SAFETY: pinned by `file_refs`.
                let gi = unsafe { &*t.gi };
                if let Err(e) = verify_verity_data_block(
                    gsb,
                    gi,
                    pg.page_offset / BLOCK_SIZE_U64,
                    Some(&blk4k),
                ) {
                    return e.to_errno() as c_long;
                }
            } else if checksum_on && pg.expected_crc != 0 {
                let actual = nonzero_crc(hw_crc32c(&*blk4k));
                if actual != pg.expected_crc {
                    pr_err!(
                        "granfs: hot-pack CRC mismatch ino={} loff={} expected={:#x} actual={:#x}\n",
                        pg.ino,
                        pg.page_offset,
                        pg.expected_crc,
                        actual
                    );
                    return EIO.to_errno() as c_long;
                }
            }
            let dst_off = k * BLOCK_SIZE_USIZE;
            if let Some(dst) = stage_buf
                .as_mut_slice()
                .get_mut(dst_off..dst_off + BLOCK_SIZE_USIZE)
            {
                dst.copy_from_slice(&*blk4k);
            } else {
                return EINVAL.to_errno() as c_long;
            }
        }
        let Some(write_blk) = pack_phys_start.checked_add(idx as u64) else {
            return EINVAL.to_errno() as c_long;
        };
        let Some(write_off) = write_blk.checked_mul(BLOCK_SIZE_U64) else {
            return EINVAL.to_errno() as c_long;
        };
        let write_len = take * BLOCK_SIZE_USIZE;
        // SAFETY: `stage_buf` holds `write_len` verified contiguous pack bytes.
        let wrc = unsafe {
            bindings::granfs_bdev_write(
                gsb.bdev,
                write_off,
                stage_buf.as_ptr().cast(),
                write_len,
                false,
            )
        };
        if wrc < 0 {
            return wrc as c_long;
        }
        idx += take;
    }

    // M6 durability barrier: ensure all pack blocks hit stable media before MetaTree swap.
    let frc = unsafe { bindings::granfs_bdev_flush(gsb.bdev) };
    if frc < 0 {
        return frc as c_long;
    }

    // 5. Phase 1: single atomic checkpoint commit under `sb_meta_lock -> checkpoint_quiesce(write)`.
    let mut plan = HotPackCommitPlan {
        pack_phys_start,
        pack_blocks: nblks,
        targets,
        pages: ordered_pages,
        out_pack_id: 0,
        promoted: false,
        dec_refd: KVec::new(),
    };
    let inodes_packed = plan.targets.len() as u32;

    // SAFETY: zero `i_rwsem` held here; lock order matches `checkpoint` (`sb_meta_lock -> quiesce`).
    unsafe { bindings::granfs_mutex_lock(gsb.sb_meta_lock.get()) };
    let ckpt_res = gsb.write_checkpoint_locked_with_hot_pack(&mut plan);
    unsafe { bindings::granfs_mutex_unlock(gsb.sb_meta_lock.get()) };

    if let Err(e) = ckpt_res {
        // `tx_guard` frees `tx_runs` if Phase 1 returned before promotion or rolled back promotion.
        return e.to_errno() as c_long;
    }
    tx_guard.armed = false;

    // 6. Phase 2: return pack descriptor to userspace.
    req.out_pack_id = plan.out_pack_id;
    req.out_pack_phys_start = pack_phys_start;
    req.out_pack_blocks = nblks as u32;
    req.out_inodes_packed = inodes_packed;
    // SAFETY: copies fixed 64-byte result struct back to user pointer `arg`.
    let rem_out = unsafe {
        bindings::granfs_copy_to_user(
            arg as *mut c_void,
            (&req as *const GranfsPackHotArgs).cast(),
            core::mem::size_of::<GranfsPackHotArgs>(),
        )
    };
    if rem_out != 0 {
        return EFAULT.to_errno() as c_long;
    }
    0
}
