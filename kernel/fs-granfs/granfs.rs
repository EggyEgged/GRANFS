// SPDX-License-Identifier: GPL-2.0
//! GRANFS (Granola Filesystem) — Pure-Rust in-kernel Linux 6.18 filesystem.
//!
//! Architecture:
//! - Linux `iomap` zero-copy buffered (`iomap_readahead` / `iomap_file_buffered_write` / `iomap_writepages`)
//!   and direct (`iomap_dio_rw` with shared-lock parallel `O_DIRECT` overwrites) I/O.
//! - Inline small files (<= 3.5 KiB) bypassing folio allocation & block I/O completely.
//! - 64-way sharded inode table + 16-way sharded Allocation Groups with CoW refcounts.
//! - Sequential Group-Commit WAL (`REQ_OP_WRITE | REQ_SYNC | REQ_FUA`) + dual CoW checkpoints.
//! - O(1) CoW reflinks (`remap_file_range`) & instant read-only CoW snapshots (`.granfs/snapshots`).

#![allow(dead_code, unreachable_pub, clippy::missing_safety_doc)]

mod allocator;
mod btree;
mod format;
mod inode;
mod wal;

use allocator::ExtentAllocator;
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use format::{
    align_down_u64, align_up, align_up_u64, hw_crc32c, kvec_insert, nonzero_crc, validate_name,
    BinReader, BinWriter, NofsGuard, Superblock, Timestamp, VmallocBuf, BLOCK_SIZE, BLOCK_SIZE_U64,
    BLOCK_SIZE_USIZE, GRANFS_SUPER_MAGIC, INLINE_MAX_SIZE, MAX_CHECKPOINT_RAW_BYTES,
    MAX_INLINE_RAM_BUDGET, MAX_SNAPSHOTS, MAX_SYMLINK_LEN, MAX_XATTRS_PER_INODE,
    MAX_XATTR_NAME_LEN, MAX_XATTR_VALUE_LEN, ROOT_INO, VIRTUAL_CTL_INO, VIRTUAL_GRANFS_DIR_INO,
    VIRTUAL_SNAPSHOTS_DIR_INO, VIRTUAL_STATS_INO,
};
use inode::{
    stat_blocks_from_meta, validate_extent, Extent, GranfsInode, PendingDioExtent, SnapEntry,
    Snapshot,
};
use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
use kernel::prelude::*;
use wal::{KernelWal, WalOp, CKPT_NONE, CKPT_PENDING, CKPT_PERSISTING};

struct SyncFops(bindings::file_operations);
unsafe impl Sync for SyncFops {}

struct SyncXattr(bindings::xattr_handler);
unsafe impl Sync for SyncXattr {}

#[inline]
const fn cstr_ptr(s: &'static core::ffi::CStr) -> *const c_char {
    s.as_ptr().cast()
}

module! {
    type: GranfsModule,
    name: "granfs",
    authors: ["GRANFS (Granola Filesystem) Contributors"],
    description: "GRANFS (Granola Filesystem) — High-performance pure-Rust in-kernel filesystem",
    license: "GPL",
}

const INODE_SHARDS: usize = 64;
const DIO_INFLIGHT_SHARDS: usize = 16;
const KERNEL_CKPT_MAGIC_V1: [u8; 4] = *b"GKCP";
const KERNEL_CKPT_MAGIC_V2: [u8; 4] = *b"GKC2";
const KERNEL_CKPT_HDR_LEN: usize = 32;
const BG_CKPT_INTERVAL_MS: c_ulong = 30_000;
const SNAP_INO_BIT: u64 = 1u64 << 61;
const SNAP_ID_SHIFT: u32 = 40;
const SNAP_INO_MASK: u64 = (1u64 << 40) - 1;

// Linux ioctl numbers (FITRIM = _IOWR('X', 121, struct fstrim_range), FS_IOC_GETVERSION = _IOR('v', 1, long))
const GRANFS_FITRIM_IOCTL: c_uint = 0xC018_5879;
const GRANFS_FS_IOC_GETVERSION: c_uint = 0x8008_7601;

// Supported Linux FS_*_FL file attribute flags
const GRANFS_SUPPORTED_FS_FLAGS: u32 = (bindings::FS_IMMUTABLE_FL
    | bindings::FS_APPEND_FL
    | bindings::FS_NOATIME_FL
    | bindings::FS_SYNC_FL
    | bindings::FS_NODUMP_FL) as u32;

const XATTR_POSIX_ACL_ACCESS: &[u8] = b"system.posix_acl_access";
const XATTR_POSIX_ACL_DEFAULT: &[u8] = b"system.posix_acl_default";

/// Parsed mount options carried on `fs_context->fs_private`.
struct GranfsMountOpts {
    discard: Option<bool>,
    checksum: Option<bool>,
    max_inodes: Option<u64>,
}

impl GranfsMountOpts {
    fn new() -> Self {
        Self {
            discard: None,
            checksum: None,
            max_inodes: None,
        }
    }
}

fn default_max_inodes() -> u64 {
    let ram_pages = unsafe { bindings::granfs_totalram_pages() } as u64;
    // Allow ~1 inode per 4 KiB of RAM (clamped to [100k, 2M]) to prevent unprivileged RAM DoS.
    ram_pages.clamp(100_000, 2_000_000)
}

#[inline]
fn encode_snap_ino(snap_id: u64, orig_ino: u64) -> u64 {
    SNAP_INO_BIT | ((snap_id & format::MAX_SNAPSHOT_ID) << SNAP_ID_SHIFT) | (orig_ino & SNAP_INO_MASK)
}

#[inline]
fn decode_snap_ino(ino: u64) -> Option<(u64, u64)> {
    if (ino & SNAP_INO_BIT) != 0 {
        Some(((ino >> SNAP_ID_SHIFT) & format::MAX_SNAPSHOT_ID, ino & SNAP_INO_MASK))
    } else {
        None
    }
}

struct InodeShard {
    lock: UnsafeCell<bindings::rw_semaphore>,
    entries: UnsafeCell<KVec<(u64, *mut GranfsInode)>>,
}

unsafe impl Send for InodeShard {}
unsafe impl Sync for InodeShard {}

impl InodeShard {
    fn new() -> Self {
        let lock = UnsafeCell::new(unsafe { core::mem::zeroed() });
        Self {
            lock,
            entries: UnsafeCell::new(KVec::new()),
        }
    }

    unsafe fn init_lock(&self) {
        unsafe {
            bindings::granfs_rwsem_init(self.lock.get());
        }
    }

    fn get(&self, ino: u64) -> Option<*mut GranfsInode> {
        unsafe {
            bindings::granfs_rwsem_down_read(self.lock.get());
            let vec = &*self.entries.get();
            let res = vec
                .binary_search_by_key(&ino, |&(k, _)| k)
                .ok()
                .map(|i| {
                    let p = vec[i].1;
                    (*p).inc_ref();
                    p
                });
            bindings::granfs_rwsem_up_read(self.lock.get());
            res
        }
    }

    fn insert(&self, ino: u64, ptr: *mut GranfsInode) -> Result {
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            let vec = &mut *self.entries.get();
            let res = match vec.binary_search_by_key(&ino, |&(k, _)| k) {
                Ok(i) => {
                    let old = vec[i].1;
                    (*ptr).inc_ref();
                    vec[i].1 = ptr;
                    GranfsInode::dec_ref(old);
                    Ok(())
                }
                Err(pos) => {
                    (*ptr).inc_ref();
                    match kvec_insert(vec, pos, (ino, ptr), GFP_KERNEL) {
                        Ok(()) => Ok(()),
                        Err(_) => {
                            GranfsInode::dec_ref(ptr);
                            Err(ENOMEM)
                        }
                    }
                }
            };
            bindings::granfs_rwsem_up_write(self.lock.get());
            res
        }
    }

    fn remove(&self, ino: u64) -> Option<*mut GranfsInode> {
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            let vec = &mut *self.entries.get();
            let res = vec
                .binary_search_by_key(&ino, |&(k, _)| k)
                .ok()
                .and_then(|i| vec.remove(i).ok())
                .map(|(_, p)| p);
            bindings::granfs_rwsem_up_write(self.lock.get());
            res
        }
    }
}

/// Per-`kiocb` CoW DIO descriptor (zero secondary heap alloc for <= 64 KiB aligned DIO).
struct GranfsDioReq {
    is_shared_lock: bool,
    crc_failed: bool,
    ext_inline: [PendingDioExtent; 2],
    ext_inline_len: usize,
    ext_overflow: KVec<PendingDioExtent>,
    crc_inline: [(u64, u32); 16],
    crc_inline_len: usize,
    crc_overflow: KVec<(u64, u32)>,
}

impl GranfsDioReq {
    fn new(is_shared_lock: bool) -> Result<KBox<Self>> {
        let _nofs = NofsGuard::new();
        const ZERO_PEND: PendingDioExtent = PendingDioExtent {
            logical_offset: 0,
            logical_len: 0,
            phys_block: 0,
            phys_blocks: 0,
        };
        Ok(KBox::new(
            Self {
                is_shared_lock,
                crc_failed: false,
                ext_inline: [ZERO_PEND; 2],
                ext_inline_len: 0,
                ext_overflow: KVec::new(),
                crc_inline: [(0, 0); 16],
                crc_inline_len: 0,
                crc_overflow: KVec::new(),
            },
            GFP_KERNEL,
        )?)
    }

    #[inline]
    fn push_ext(&mut self, ext: PendingDioExtent) -> Result {
        if self.ext_inline_len < self.ext_inline.len() {
            self.ext_inline[self.ext_inline_len] = ext;
            self.ext_inline_len += 1;
            Ok(())
        } else {
            let _nofs = NofsGuard::new();
            self.ext_overflow.push(ext, GFP_KERNEL).map_err(Into::into)
        }
    }

    #[inline]
    fn push_crc(&mut self, off: u64, crc: u32) -> Result {
        if self.crc_inline_len < self.crc_inline.len() {
            self.crc_inline[self.crc_inline_len] = (off, crc);
            self.crc_inline_len += 1;
            Ok(())
        } else {
            let _nofs = NofsGuard::new();
            self.crc_overflow
                .push((off, crc), GFP_KERNEL)
                .map_err(Into::into)
        }
    }

    #[inline]
    fn ext_len(&self) -> usize {
        self.ext_inline_len + self.ext_overflow.len()
    }

    #[inline]
    fn ext_at(&self, idx: usize) -> Option<PendingDioExtent> {
        if idx < self.ext_inline_len {
            Some(self.ext_inline[idx])
        } else {
            self.ext_overflow.get(idx - self.ext_inline_len).copied()
        }
    }

    #[inline]
    fn crc_len(&self) -> usize {
        self.crc_inline_len + self.crc_overflow.len()
    }

    #[inline]
    fn crc_at(&self, idx: usize) -> Option<(u64, u32)> {
        if idx < self.crc_inline_len {
            Some(self.crc_inline[idx])
        } else {
            self.crc_overflow.get(idx - self.crc_inline_len).copied()
        }
    }
}

struct DioInflightShard {
    lock: UnsafeCell<bindings::spinlock_t>,
    entries: UnsafeCell<KVec<(usize, *mut GranfsDioReq)>>,
}

unsafe impl Send for DioInflightShard {}
unsafe impl Sync for DioInflightShard {}

impl DioInflightShard {
    fn new() -> Result<Self> {
        Ok(Self {
            lock: UnsafeCell::new(unsafe { core::mem::zeroed() }),
            entries: UnsafeCell::new(KVec::with_capacity(16, GFP_KERNEL)?),
        })
    }

    unsafe fn init_lock(&self) {
        // SAFETY: `self.lock` is pinned in `GranfsSb` before any concurrent access.
        unsafe { bindings::granfs_spin_init(self.lock.get()) };
    }

    fn insert(&self, key: usize, ptr: *mut GranfsDioReq) -> Result {
        // SAFETY: `self.lock` guards `self.entries`; `GFP_ATOMIC` never sleeps under spinlock.
        unsafe {
            bindings::granfs_spin_lock(self.lock.get());
            let vec = &mut *self.entries.get();
            let r = vec.push((key, ptr), GFP_ATOMIC);
            bindings::granfs_spin_unlock(self.lock.get());
            r.map_err(Into::into)
        }
    }

    fn take(&self, key: usize) -> Option<KBox<GranfsDioReq>> {
        // SAFETY: `self.lock` guards `self.entries`; each pointer was produced by `KBox::into_raw`
        // and is removed at most once.
        unsafe {
            bindings::granfs_spin_lock(self.lock.get());
            let vec = &mut *self.entries.get();
            let mut found: *mut GranfsDioReq = ptr::null_mut();
            let mut i = 0usize;
            while i < vec.len() {
                if vec[i].0 == key {
                    found = vec[i].1;
                    let last = vec.len() - 1;
                    if i != last {
                        vec[i] = vec[last];
                    }
                    let _ = vec.pop();
                    break;
                }
                i += 1;
            }
            bindings::granfs_spin_unlock(self.lock.get());
            if found.is_null() {
                None
            } else {
                Some(KBox::from_raw(found))
            }
        }
    }
}

/// Per-mount GRANFS superblock runtime state (`sb->s_fs_info`).
/// `#[repr(C)]` with `ckpt_work` at offset 0 so `work_struct *` converts directly to `*const GranfsSb`.
#[repr(C)]
struct GranfsSb {
    ckpt_work: UnsafeCell<bindings::delayed_work>,
    sb_ptr: *mut bindings::super_block,
    bdev: *mut bindings::block_device,
    sb_meta_lock: UnsafeCell<bindings::mutex>,
    checkpoint_quiesce: UnsafeCell<bindings::rw_semaphore>,
    ioend_wq: *mut bindings::workqueue_struct,
    sb_disk: UnsafeCell<Superblock>,
    shards: KVec<InodeShard>,
    dio_inflight: KVec<DioInflightShard>,
    allocator: ExtentAllocator,
    wal: KernelWal,
    snap_lock: UnsafeCell<bindings::rw_semaphore>,
    snapshots: UnsafeCell<KVec<Snapshot>>,
    next_ino: AtomicU64,
    next_snap_id: AtomicU64,
    reflinks: AtomicU64,
    checkpoints: AtomicU64,
    cp_latch: AtomicI32,
    cp_last_attempt_jiffies: AtomicU64,
    last_ckpt_jiffies: AtomicU64,
    // Security, integrity, and resource-governance mount state:
    discard_enabled: AtomicBool,
    checksum_enabled: AtomicBool,
    unmounting: AtomicBool,
    max_inodes: AtomicU64,
    approx_inodes: AtomicU64,
    inline_ram_used: AtomicU64,
    inline_ram_budget: AtomicU64,
}

unsafe impl Send for GranfsSb {}
unsafe impl Sync for GranfsSb {}

struct QuiesceReadGuard<'a>(&'a UnsafeCell<bindings::rw_semaphore>);

impl Drop for QuiesceReadGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        unsafe { bindings::granfs_rwsem_up_read(self.0.get()) };
    }
}

unsafe extern "C" fn granfs_ckpt_work_fn(work: *mut bindings::work_struct) {
    let gsb = unsafe { &*(work as *const GranfsSb) };
    if gsb.unmounting.load(Ordering::Acquire) {
        return;
    }
    if !unsafe { bindings::granfs_sb_rdonly(gsb.sb_ptr) } && gsb.wal.has_dirty_wal() {
        let now_j = unsafe { bindings::granfs_jiffies() } as u64;
        let last_j = gsb.last_ckpt_jiffies.load(Ordering::Acquire);
        let interval = unsafe { bindings::granfs_msecs_to_jiffies(BG_CKPT_INTERVAL_MS) } as u64;
        let time_due = unsafe {
            bindings::granfs_time_after_eq(now_j as c_ulong, last_j.wrapping_add(interval) as c_ulong)
        };
        let _ = gsb.write_checkpoint_if_needed(time_due);
    }
    if !gsb.unmounting.load(Ordering::Acquire) {
        unsafe {
            bindings::granfs_schedule_delayed_work(gsb.ckpt_work.get(), BG_CKPT_INTERVAL_MS);
        }
    }
}

impl GranfsSb {
    #[inline]
    fn dio_shard_idx(iocb_key: usize) -> usize {
        ((iocb_key >> 6) ^ (iocb_key >> 13)) & (DIO_INFLIGHT_SHARDS - 1)
    }

    #[inline]
    fn insert_dio_req(&self, iocb_key: usize, req: *mut GranfsDioReq) -> Result {
        self.dio_inflight[Self::dio_shard_idx(iocb_key)].insert(iocb_key, req)
    }

    #[inline]
    fn take_dio_req(&self, iocb_key: usize) -> Option<KBox<GranfsDioReq>> {
        self.dio_inflight[Self::dio_shard_idx(iocb_key)].take(iocb_key)
    }

    #[inline]
    fn shard_idx(ino: u64) -> usize {
        ((ino.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize & (INODE_SHARDS - 1)
    }

    #[inline]
    fn get_inode(&self, ino: u64) -> Option<*mut GranfsInode> {
        self.shards[Self::shard_idx(ino)].get(ino)
    }

    fn insert_inode(&self, ino: u64, ptr: *mut GranfsInode) -> Result {
        self.shards[Self::shard_idx(ino)].insert(ino, ptr)?;
        self.approx_inodes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn remove_inode(&self, ino: u64) {
        if let Some(old) = self.shards[Self::shard_idx(ino)].remove(ino) {
            self.approx_inodes.fetch_sub(1, Ordering::Relaxed);
            unsafe { GranfsInode::dec_ref(old) };
        }
    }

    #[inline]
    fn check_inode_limit(&self) -> Result {
        let max = self.max_inodes.load(Ordering::Relaxed);
        if max > 0 && self.approx_inodes.load(Ordering::Relaxed) >= max {
            return Err(ENOSPC);
        }
        Ok(())
    }

    #[inline]
    fn discard_bdev(&self) -> *mut bindings::block_device {
        if self.discard_enabled.load(Ordering::Relaxed) {
            self.bdev
        } else {
            ptr::null_mut()
        }
    }

    #[inline]
    fn reap_deferred(&self, durable_seq: u64) {
        let _ = self.allocator.release_deferred(durable_seq, self.discard_bdev());
    }

    fn free_physical_ranges(&self, ranges: &[(u64, u64)], wal_seq: u64) -> Result {
        for &(phys, len) in ranges {
            self.allocator.dec_ref_deferred(phys, len, wal_seq)?;
        }
        Ok(())
    }

    /// Reap unlinked `nlink == 0` crash orphans (no live VFS inode ref, i.e. `refcount == 1`).
    /// Callers MUST ensure the filesystem is writable (never invoke on active `ro` mounts).
    fn reap_orphans(&self) -> Result {
        let mut orphans: KVVec<(u64, *mut GranfsInode)> = KVVec::new();
        for shard in self.shards.iter() {
            unsafe {
                bindings::granfs_rwsem_down_read(shard.lock.get());
                let vec = &*shard.entries.get();
                for &(ino, p) in vec.iter() {
                    if ino > ROOT_INO && (*p).refcount.load(Ordering::Acquire) == 1 {
                        let is_orphan = (*p).read(|m| m.nlink == 0);
                        if is_orphan {
                            (*p).inc_ref();
                            if orphans.push((ino, p), GFP_KERNEL).is_err() {
                                GranfsInode::dec_ref(p);
                                bindings::granfs_rwsem_up_read(shard.lock.get());
                                while let Some((_, op)) = orphans.pop() {
                                    GranfsInode::dec_ref(op);
                                }
                                return Err(ENOMEM);
                            }
                        }
                    }
                }
                bindings::granfs_rwsem_up_read(shard.lock.get());
            }
        }
        while let Some((ino, p)) = orphans.pop() {
            let mut res: Result = Ok(());
            if let Err(e) = self.wal.append(WalOp::DeleteInode { ino }) {
                res = Err(e);
            } else {
                let del_seq = self.wal.current_seq();
                unsafe {
                    (*p).write(|m| {
                        if m.is_inline && !m.inline_data.is_empty() {
                            self.inline_ram_used
                                .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                            m.inline_data.clear();
                        }
                        for ext in m.extents.iter() {
                            if let Err(e) = self.allocator.dec_ref_deferred(
                                ext.phys_block,
                                ext.phys_blocks,
                                del_seq,
                            ) {
                                res = Err(e);
                            }
                        }
                        m.extents.clear();
                        m.block_crcs.clear();
                    });
                }
                self.remove_inode(ino);
            }
            unsafe { GranfsInode::dec_ref(p) };
            res?;
        }
        Ok(())
    }

    fn check_cp_latch(&self) -> Result {
        let errno = self.cp_latch.load(Ordering::Acquire);
        if errno == 0 {
            return Ok(());
        }
        let now_j = unsafe { bindings::granfs_jiffies() } as u64;
        let prev_j = self.cp_last_attempt_jiffies.load(Ordering::Acquire);
        let interval = unsafe { bindings::granfs_msecs_to_jiffies(1000) } as u64;
        if prev_j != 0
            && !unsafe {
                bindings::granfs_time_after_eq(now_j as c_ulong, prev_j.wrapping_add(interval) as c_ulong)
            }
        {
            return Err(Error::from_errno(-errno.abs()));
        }
        self.cp_last_attempt_jiffies.store(now_j, Ordering::Release);
        self.write_checkpoint()
    }

    #[inline]
    fn begin_mutation(&self) -> Result<QuiesceReadGuard<'_>> {
        self.check_cp_latch()?;
        unsafe { bindings::granfs_rwsem_down_read(self.checkpoint_quiesce.get()) };
        Ok(QuiesceReadGuard(&self.checkpoint_quiesce))
    }

    /// Release `checkpoint_quiesce` read guard BEFORE auto-flushing WAL or running checkpoints
    /// so writers waiting on ring space (C2) can never deadlock a pending checkpoint!
    #[inline]
    fn finish_mutation(&self, q: QuiesceReadGuard<'_>) -> Result {
        drop(q);
        self.post_mutation_flush()
    }

    fn post_mutation_flush(&self) -> Result {
        let mut flushed = self.wal.auto_flush();
        for _ in 0..8 {
            if flushed != Err(ENOSPC) || self.write_checkpoint_if_needed(false).is_err() {
                break;
            }
            flushed = self.wal.auto_flush();
        }
        if self.wal.needs_urgent_checkpoint() {
            let _ = self.write_checkpoint_if_needed(false);
        } else if self.wal.should_checkpoint() && !self.unmounting.load(Ordering::Relaxed) {
            unsafe {
                bindings::granfs_schedule_delayed_work(self.ckpt_work.get(), 0);
            }
        }
        if flushed.is_ok() && self.allocator.deferred_blocks() > 0 {
            self.reap_deferred(self.wal.durable_seq());
        }
        flushed
    }

    /// Legacy helper for paths that do not hold a `QuiesceReadGuard` (must be called lock-free!).
    #[inline]
    fn maybe_checkpoint_backpressure(&self) {
        let mut flushed = self.wal.auto_flush();
        for _ in 0..8 {
            if flushed != Err(ENOSPC) || self.write_checkpoint_if_needed(false).is_err() {
                break;
            }
            flushed = self.wal.auto_flush();
        }
        if self.wal.needs_urgent_checkpoint() {
            let _ = self.write_checkpoint_if_needed(false);
        } else if self.wal.should_checkpoint() && !self.unmounting.load(Ordering::Relaxed) {
            unsafe {
                bindings::granfs_schedule_delayed_work(self.ckpt_work.get(), 0);
            }
        }
        if flushed.is_ok() && self.allocator.deferred_blocks() > 0 {
            self.reap_deferred(self.wal.durable_seq());
        }
    }

    fn total_live_inodes(&self) -> u64 {
        let mut total = 0u64;
        for shard in self.shards.iter() {
            unsafe {
                bindings::granfs_rwsem_down_read(shard.lock.get());
                total += (*shard.entries.get()).len() as u64;
                bindings::granfs_rwsem_up_read(shard.lock.get());
            }
        }
        total
    }

    fn alloc_ino(&self) -> u64 {
        self.next_ino.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    fn write_checkpoint(&self) -> Result {
        self.write_checkpoint_if_needed(true)
    }

    fn write_checkpoint_if_needed(&self, force: bool) -> Result {
        unsafe { bindings::granfs_mutex_lock(self.sb_meta_lock.get()) };
        let res = if !force
            && !self.wal.should_checkpoint()
            && self.cp_latch.load(Ordering::Acquire) == 0
        {
            Ok(())
        } else {
            self.write_checkpoint_locked()
        };
        unsafe { bindings::granfs_mutex_unlock(self.sb_meta_lock.get()) };
        match res {
            Ok(()) => {
                self.cp_latch.store(0, Ordering::Release);
                Ok(())
            }
            Err(e) => {
                let err = (-e.to_errno()).max(1);
                self.cp_latch.store(err, Ordering::Release);
                Err(e)
            }
        }
    }

    fn write_checkpoint_locked(&self) -> Result {
        if self.wal.has_pending_to_flush() {
            let _ = self.wal.flush_all(false);
        }
        self.wal.set_checkpoint_phase(CKPT_PENDING);
        unsafe { bindings::granfs_rwsem_down_write(self.checkpoint_quiesce.get()) };
        let cap_res = (|| -> Result<(u64, u64, BinWriter)> {
            self.wal.seal_checkpoint_frame()?;
            let wal_seq = self.wal.current_seq();
            let next_ino = self.next_ino.load(Ordering::Relaxed);

            let mut all_ptrs: KVVec<*mut GranfsInode> = KVVec::new();
            for shard in self.shards.iter() {
                unsafe {
                    bindings::granfs_rwsem_down_read(shard.lock.get());
                    let vec = &*shard.entries.get();
                    for &(_, p) in vec.iter() {
                        (*p).inc_ref();
                        if all_ptrs.push(p, GFP_KERNEL).is_err() {
                            GranfsInode::dec_ref(p);
                            bindings::granfs_rwsem_up_read(shard.lock.get());
                            for q in all_ptrs.into_iter() {
                                GranfsInode::dec_ref(q);
                            }
                            return Err(ENOMEM);
                        }
                    }
                    bindings::granfs_rwsem_up_read(shard.lock.get());
                }
            }

            let mut w = match BinWriter::with_capacity(all_ptrs.len() * 128 + 1024) {
                Ok(w) => w,
                Err(e) => {
                    for q in all_ptrs.into_iter() {
                        unsafe { GranfsInode::dec_ref(q) };
                    }
                    return Err(e);
                }
            };
            let enc_res = (|| -> Result {
                w.write_u64(next_ino)?;
                w.write_u32(all_ptrs.len() as u32)?;
                for &p in all_ptrs.iter() {
                    unsafe { (*p).encode(&mut w)? };
                }
                Ok(())
            })();
            for p in all_ptrs.into_iter() {
                unsafe { GranfsInode::dec_ref(p) };
            }
            enc_res?;

            unsafe { bindings::granfs_rwsem_down_read(self.snap_lock.get()) };
            let snap_res = (|| -> Result {
                let snaps = unsafe { &*self.snapshots.get() };
                w.write_u32(snaps.len() as u32)?;
                for s in snaps.iter() {
                    s.encode(&mut w)?;
                }
                Ok(())
            })();
            unsafe { bindings::granfs_rwsem_up_read(self.snap_lock.get()) };
            snap_res?;

            Ok((wal_seq, next_ino, w))
        })();
        unsafe { bindings::granfs_rwsem_up_write(self.checkpoint_quiesce.get()) };

        let (wal_seq, next_ino, w) = match cap_res {
            Ok(v) => v,
            Err(e) => {
                self.wal.set_checkpoint_phase(CKPT_NONE);
                return Err(e);
            }
        };

        self.wal.set_checkpoint_phase(CKPT_PERSISTING);
        let persist_res = (|| -> Result {
            self.wal.ensure_data_barrier()?;
            let raw = w.as_slice();
            let sb = unsafe { &mut *self.sb_disk.get() };
            let max_comp =
                unsafe { bindings::granfs_lz4_compress_bound(raw.len() as c_uint) } as usize;
            let wrk_sz = unsafe { bindings::granfs_lz4_mem_compress() } as usize;
            let mut wrk = VmallocBuf::new_zeroed(wrk_sz)?;
            let mut comp_buf = VmallocBuf::new_zeroed(max_comp)?;

            let comp_len = unsafe {
                bindings::LZ4_compress_default(
                    raw.as_ptr().cast(),
                    comp_buf.as_mut_ptr().cast(),
                    raw.len() as c_int,
                    max_comp as c_int,
                    wrk.as_mut_ptr().cast(),
                )
            };
            if comp_len <= 0 {
                return Err(EIO);
            }
            let comp_len = comp_len as usize;
            let total_len = KERNEL_CKPT_HDR_LEN + comp_len;
            let aligned_len = align_up(total_len, BLOCK_SIZE_USIZE);
            let needed_blocks = (aligned_len / BLOCK_SIZE_USIZE) as u64;
            if needed_blocks > sb.checkpoint_max_blocks {
                return Err(ENOSPC);
            }

            let target_block = sb.inactive_checkpoint_block();
            let new_gen = sb.generation + 1;
            let csum = hw_crc32c(&comp_buf.as_slice()[..comp_len]);

            let mut out_buf = VmallocBuf::new_zeroed(aligned_len)?;
            let o = out_buf.as_mut_slice();
            o[0..4].copy_from_slice(&KERNEL_CKPT_MAGIC_V2);
            o[4..8].copy_from_slice(&csum.to_le_bytes());
            o[8..16].copy_from_slice(&new_gen.to_le_bytes());
            o[16..24].copy_from_slice(&(raw.len() as u64).to_le_bytes());
            o[24..32].copy_from_slice(&(comp_len as u64).to_le_bytes());
            o[KERNEL_CKPT_HDR_LEN..KERNEL_CKPT_HDR_LEN + comp_len]
                .copy_from_slice(&comp_buf.as_slice()[..comp_len]);

            let rc = unsafe {
                bindings::granfs_bdev_write(
                    self.bdev,
                    target_block * BLOCK_SIZE_U64,
                    out_buf.as_ptr().cast(),
                    aligned_len,
                    true,
                )
            };
            if rc < 0 {
                return Err(Error::from_errno(rc));
            }

            // Build new superblock in a copy so `*sb` never runs ahead of disk on failure (C2).
            let mut new_sb = sb.clone();
            new_sb.generation = new_gen;
            new_sb.wal_head_seq = wal_seq;
            new_sb.wal_epoch = self.wal.epoch();
            new_sb.next_ino = next_ino;
            if new_sb.active_checkpoint == 0 {
                new_sb.active_checkpoint = 1;
                new_sb.checkpoint_b_bytes = total_len as u64;
            } else {
                new_sb.active_checkpoint = 0;
                new_sb.checkpoint_a_bytes = total_len as u64;
            }

            let mut sb_buf = VmallocBuf::new_zeroed(BLOCK_SIZE_USIZE * 2)?;
            let mut blk0 = [0u8; BLOCK_SIZE_USIZE];
            new_sb.encode(&mut blk0)?;
            sb_buf.as_mut_slice()[..BLOCK_SIZE_USIZE].copy_from_slice(&blk0);
            sb_buf.as_mut_slice()[BLOCK_SIZE_USIZE..].copy_from_slice(&blk0);

            let rc = unsafe {
                bindings::granfs_bdev_write(
                    self.bdev,
                    0,
                    sb_buf.as_ptr().cast(),
                    BLOCK_SIZE_USIZE * 2,
                    true,
                )
            };
            if rc < 0 {
                return Err(Error::from_errno(rc));
            }
            *sb = new_sb;
            Ok(())
        })();
        self.wal.set_checkpoint_phase(CKPT_NONE);
        persist_res?;

        self.wal.mark_checkpointed(wal_seq);
        self.reap_deferred(wal_seq);
        self.last_ckpt_jiffies.store(unsafe { bindings::granfs_jiffies() } as u64, Ordering::Release);
        self.checkpoints.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn rollback_snapshot_entries(&self, entries: &[SnapEntry]) {
        for prev in entries {
            for ext in prev.extents.iter() {
                let _ = self.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
            }
        }
    }

    fn build_snapshot_entries(&self) -> Result<KVVec<SnapEntry>> {
        let mut entries: KVVec<SnapEntry> = KVVec::new();
        for shard in self.shards.iter() {
            unsafe {
                bindings::granfs_rwsem_down_read(shard.lock.get());
                let vec = &*shard.entries.get();
                for &(_, p) in vec.iter() {
                    let se = (*p).read(|m| -> Result<SnapEntry> {
                        let mut inline_data = KVec::with_capacity(m.inline_data.len(), GFP_KERNEL)?;
                        inline_data.extend_from_slice(m.inline_data.as_slice(), GFP_KERNEL)?;
                        let extents = m.extents.clone_list()?;
                        let mut inc_done = 0usize;
                        for (idx, ext) in extents.iter().enumerate() {
                            if let Err(e) = self.allocator.inc_ref(ext.phys_block, ext.phys_blocks) {
                                for prev_ext in extents.iter().take(inc_done) {
                                    let _ = self
                                        .allocator
                                        .dec_ref(prev_ext.phys_block, prev_ext.phys_blocks);
                                }
                                return Err(e);
                            }
                            inc_done = idx + 1;
                        }
                        if !extents.is_empty() {
                            (*p).has_shared_extents.store(true, Ordering::Release);
                        }
                        let dir = match m.dir.clone_dir() {
                            Ok(d) => d,
                            Err(e) => {
                                for ext in extents.iter() {
                                    let _ = self.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                                }
                                return Err(e);
                            }
                        };
                        let mut symlink = match KVec::with_capacity(m.symlink.len(), GFP_KERNEL) {
                            Ok(s) => s,
                            Err(_) => {
                                for ext in extents.iter() {
                                    let _ = self.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                                }
                                return Err(ENOMEM);
                            }
                        };
                        if symlink.extend_from_slice(m.symlink.as_slice(), GFP_KERNEL).is_err() {
                            for ext in extents.iter() {
                                let _ = self.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                            }
                            return Err(ENOMEM);
                        }
                        Ok(SnapEntry {
                            ino: (*p).ino,
                            mode: m.mode,
                            uid: m.uid,
                            gid: m.gid,
                            rdev: m.rdev,
                            size: m.size,
                            is_inline: m.is_inline,
                            inline_data,
                            extents,
                            dir,
                            symlink,
                        })
                    });
                    let se = match se {
                        Ok(v) => v,
                        Err(e) => {
                            bindings::granfs_rwsem_up_read(shard.lock.get());
                            self.rollback_snapshot_entries(entries.as_slice());
                            return Err(e);
                        }
                    };
                    if entries.push(se, GFP_KERNEL).is_err() {
                        bindings::granfs_rwsem_up_read(shard.lock.get());
                        self.rollback_snapshot_entries(entries.as_slice());
                        return Err(ENOMEM);
                    }
                }
                bindings::granfs_rwsem_up_read(shard.lock.get());
            }
        }
        entries.sort_unstable_by_key(|e| e.ino);
        Ok(entries)
    }

    fn create_snapshot(&self, name: &[u8]) -> Result {
        validate_name(name)?;
        self.check_cp_latch()?;
        unsafe { bindings::granfs_rwsem_down_write(self.checkpoint_quiesce.get()) };
        unsafe { bindings::granfs_rwsem_down_write(self.snap_lock.get()) };
        let res = (|| -> Result {
            let snaps = unsafe { &mut *self.snapshots.get() };
            if snaps.len() >= MAX_SNAPSHOTS {
                return Err(ENOSPC);
            }
            for s in snaps.iter() {
                if s.name.as_slice() == name {
                    return Err(EEXIST);
                }
            }
            if self.next_snap_id.load(Ordering::Relaxed) > format::MAX_SNAPSHOT_ID {
                return Err(ENOSPC);
            }
            snaps.reserve(1, GFP_KERNEL)?;

            let entries = self.build_snapshot_entries()?;
            let mut sname = match KVec::with_capacity(name.len(), GFP_KERNEL) {
                Ok(v) => v,
                Err(_) => {
                    self.rollback_snapshot_entries(entries.as_slice());
                    return Err(ENOMEM);
                }
            };
            if sname.extend_from_slice(name, GFP_KERNEL).is_err() {
                self.rollback_snapshot_entries(entries.as_slice());
                return Err(ENOMEM);
            }

            let id = self.next_snap_id.load(Ordering::Relaxed);
            snaps.push(
                Snapshot {
                    id,
                    name: sname,
                    entries,
                },
                GFP_KERNEL,
            )?;

            if let Err(e) = self.wal.append(WalOp::CreateSnapshot { id, name }) {
                if let Some(popped) = snaps.pop() {
                    self.rollback_snapshot_entries(popped.entries.as_slice());
                }
                return Err(e);
            }
            self.next_snap_id.store(id + 1, Ordering::Relaxed);
            Ok(())
        })();
        unsafe { bindings::granfs_rwsem_up_write(self.snap_lock.get()) };
        unsafe { bindings::granfs_rwsem_up_write(self.checkpoint_quiesce.get()) };
        if res.is_ok() {
            self.maybe_checkpoint_backpressure();
        }
        res
    }
}

impl Drop for GranfsSb {
    fn drop(&mut self) {
        if !self.ioend_wq.is_null() {
            unsafe {
                bindings::granfs_flush_wq(self.ioend_wq);
                bindings::granfs_destroy_wq(self.ioend_wq);
            }
            self.ioend_wq = ptr::null_mut();
        }
        for shard in self.dio_inflight.iter() {
            unsafe {
                bindings::granfs_spin_lock(shard.lock.get());
                let vec = &mut *shard.entries.get();
                while let Some((_, p)) = vec.pop() {
                    if !p.is_null() {
                        drop(KBox::from_raw(p));
                    }
                }
                bindings::granfs_spin_unlock(shard.lock.get());
            }
        }
        for shard in self.shards.iter() {
            unsafe {
                bindings::granfs_rwsem_down_write(shard.lock.get());
                let vec = &mut *shard.entries.get();
                while let Some((_, p)) = vec.pop() {
                    GranfsInode::dec_ref(p);
                }
                bindings::granfs_rwsem_up_write(shard.lock.get());
            }
        }
    }
}

#[inline]
unsafe fn get_gsb<'a>(sb: *mut bindings::super_block) -> &'a GranfsSb {
    unsafe { &*((*sb).s_fs_info as *const GranfsSb) }
}

#[inline]
unsafe fn get_gi<'a>(inode: *mut bindings::inode) -> &'a GranfsInode {
    unsafe { &*((*inode).i_private as *const GranfsInode) }
}

// =============================================================================
// VFS Inode Instantiation Helper
// =============================================================================

unsafe fn apply_fs_flags_to_vfs(vfs_ino: *mut bindings::inode, fs_flags: u32) {
    let mut i_fl: c_uint = 0;
    if (fs_flags & (bindings::FS_IMMUTABLE_FL as u32)) != 0 {
        i_fl |= bindings::S_IMMUTABLE as c_uint;
    }
    if (fs_flags & (bindings::FS_APPEND_FL as u32)) != 0 {
        i_fl |= bindings::S_APPEND as c_uint;
    }
    if (fs_flags & (bindings::FS_NOATIME_FL as u32)) != 0 {
        i_fl |= bindings::S_NOATIME as c_uint;
    }
    if (fs_flags & (bindings::FS_SYNC_FL as u32)) != 0 {
        i_fl |= bindings::S_SYNC as c_uint;
    }
    let mask = (bindings::S_IMMUTABLE | bindings::S_APPEND | bindings::S_NOATIME | bindings::S_SYNC)
        as c_uint;
    unsafe { bindings::granfs_inode_set_flags(vfs_ino, i_fl, mask) };
}

unsafe fn populate_vfs_inode(
    sb: *mut bindings::super_block,
    vfs_ino: *mut bindings::inode,
    gi: *mut GranfsInode,
) {
    unsafe {
        (*gi).inc_ref();
        (*vfs_ino).i_private = gi.cast();
        (*vfs_ino).i_blkbits = 12; // 4096-byte block size
        (*gi).read(|m| {
            (*vfs_ino).i_mode = m.mode as u16;
            bindings::granfs_inode_set_uid_gid(vfs_ino, m.uid, m.gid);
            bindings::granfs_set_nlink(vfs_ino, m.nlink);
            bindings::granfs_i_size_write(vfs_ino, m.size as i64);
            (*vfs_ino).i_blocks = stat_blocks_from_meta(m);
            apply_fs_flags_to_vfs(vfs_ino, m.fs_flags);
            bindings::granfs_inode_set_times(
                vfs_ino,
                m.atime.sec,
                m.atime.nsec,
                m.mtime.sec,
                m.mtime.nsec,
                m.ctime.sec,
                m.ctime.nsec,
            );
            match m.mode & (bindings::S_IFMT as u32) {
                x if x == bindings::S_IFDIR as u32 => {
                    (*vfs_ino).i_op = &GRANFS_DIR_IOPS;
                    (*vfs_ino).__bindgen_anon_3.i_fop = &GRANFS_DIR_FOPS.0;
                }
                x if x == bindings::S_IFREG as u32 => {
                    (*vfs_ino).i_op = &GRANFS_FILE_IOPS;
                    (*vfs_ino).__bindgen_anon_3.i_fop = &GRANFS_FILE_FOPS.0;
                    (*(*vfs_ino).i_mapping).a_ops = &GRANFS_AOPS;
                }
                x if x == bindings::S_IFLNK as u32 => {
                    (*vfs_ino).i_op = &GRANFS_SYMLINK_IOPS;
                }
                _ => {
                    (*vfs_ino).i_op = &GRANFS_FILE_IOPS;
                    bindings::init_special_inode(vfs_ino, m.mode as u16, m.rdev);
                }
            }
        });
        let _ = sb;
    }
}

unsafe fn granfs_iget(sb: *mut bindings::super_block, ino: u64) -> *mut bindings::inode {
    unsafe {
        let vfs_ino = bindings::iget_locked(sb, ino as c_ulong);
        if vfs_ino.is_null() {
            return bindings::granfs_err_ptr(-(ENOMEM.to_errno() as c_long)).cast();
        }
        if !bindings::granfs_inode_is_new(vfs_ino) {
            return vfs_ino;
        }

        // Virtual `.granfs` control inodes
        if ino == VIRTUAL_GRANFS_DIR_INO || ino == VIRTUAL_SNAPSHOTS_DIR_INO {
            (*vfs_ino).i_mode = (bindings::S_IFDIR | 0o555) as u16;
            bindings::granfs_set_nlink(vfs_ino, 2);
            bindings::granfs_inode_init_ts(vfs_ino);
            (*vfs_ino).i_op = &GRANFS_DIR_IOPS;
            (*vfs_ino).__bindgen_anon_3.i_fop = &GRANFS_DIR_FOPS.0;
            bindings::unlock_new_inode(vfs_ino);
            return vfs_ino;
        }
        if ino == VIRTUAL_CTL_INO || ino == VIRTUAL_STATS_INO {
            (*vfs_ino).i_mode =
                (bindings::S_IFREG | if ino == VIRTUAL_CTL_INO { 0o600 } else { 0o444 }) as u16;
            bindings::granfs_set_nlink(vfs_ino, 1);
            bindings::granfs_inode_init_ts(vfs_ino);
            (*vfs_ino).i_op = &GRANFS_FILE_IOPS;
            (*vfs_ino).__bindgen_anon_3.i_fop = &GRANFS_VIRTUAL_FOPS.0;
            bindings::unlock_new_inode(vfs_ino);
            return vfs_ino;
        }

        let gsb = get_gsb(sb);
        if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
            bindings::granfs_rwsem_down_read(gsb.snap_lock.get());
            let mut found = false;
            for snap in (*gsb.snapshots.get()).iter() {
                if snap.id == snap_id {
                    if let Some(se) = snap.find(orig_ino) {
                        (*vfs_ino).i_mode = (se.mode & !0o222) as u16;
                        bindings::granfs_inode_set_uid_gid(vfs_ino, se.uid, se.gid);
                        bindings::granfs_set_nlink(vfs_ino, 1);
                        bindings::granfs_i_size_write(vfs_ino, se.size as i64);
                        bindings::granfs_inode_init_ts(vfs_ino);
                        if (se.mode & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32) {
                            (*vfs_ino).i_op = &GRANFS_DIR_IOPS;
                            (*vfs_ino).__bindgen_anon_3.i_fop = &GRANFS_DIR_FOPS.0;
                        } else if (se.mode & (bindings::S_IFMT as u32))
                            == (bindings::S_IFLNK as u32)
                        {
                            (*vfs_ino).i_op = &GRANFS_SYMLINK_IOPS;
                        } else {
                            (*vfs_ino).i_op = &GRANFS_FILE_IOPS;
                            (*vfs_ino).__bindgen_anon_3.i_fop = &GRANFS_VIRTUAL_FOPS.0;
                        }
                        found = true;
                        break;
                    }
                }
            }
            bindings::granfs_rwsem_up_read(gsb.snap_lock.get());
            if found {
                bindings::unlock_new_inode(vfs_ino);
                return vfs_ino;
            }
            bindings::iget_failed(vfs_ino);
            return bindings::granfs_err_ptr(-(ENOENT.to_errno() as c_long)).cast();
        }

        if let Some(gi) = gsb.get_inode(ino) {
            populate_vfs_inode(sb, vfs_ino, gi);
            GranfsInode::dec_ref(gi);
            bindings::unlock_new_inode(vfs_ino);
            vfs_ino
        } else {
            bindings::iget_failed(vfs_ino);
            bindings::granfs_err_ptr(-(ENOENT.to_errno() as c_long)).cast()
        }
    }
}

// =============================================================================
// Inline -> Extent Promotion & Linux `iomap` Zero-Copy Data Engine
// =============================================================================

/// Promote an inline file (<= 3.5 KiB) to a regular extent-backed file on disk so `iomap`
/// (buffered page cache, `O_DIRECT`, `mmap`, `remap_file_range`) can manage it seamlessly!
/// Caller MUST hold `granfs_inode_lock` exclusively and a `QuiesceReadGuard`.
unsafe fn promote_inline_to_extent(
    inode: *mut bindings::inode,
    gsb: &GranfsSb,
    gi: &GranfsInode,
) -> Result {
    // Stage inline payload WITHOUT mutating `m.is_inline` or `m.inline_data` until durable disk
    // write + extent insertion + WAL append all succeed (H3/M2 failure atomicity).
    enum Stage {
        Done,
        EmptyInline,
        HasData(VmallocBuf, usize),
    }
    let stage = gi.read(|m| -> Result<Stage> {
        if !m.is_inline {
            return Ok(Stage::Done);
        }
        if m.inline_data.is_empty() {
            return Ok(Stage::EmptyInline);
        }
        let mut blk = VmallocBuf::new_zeroed(BLOCK_SIZE_USIZE)?;
        let n = m.inline_data.len().min(BLOCK_SIZE_USIZE);
        blk.as_mut_slice()[..n].copy_from_slice(&m.inline_data.as_slice()[..n]);
        Ok(Stage::HasData(blk, m.inline_data.len()))
    })?;

    match stage {
        Stage::Done => return Ok(()),
        Stage::EmptyInline => {
            gi.write(|m| {
                if m.is_inline && m.inline_data.is_empty() {
                    m.is_inline = false;
                    gi.is_inline_atomic.store(false, Ordering::Release);
                }
            });
            return Ok(());
        }
        Stage::HasData(blk, inline_len) => {
            let phys_block = gsb.allocator.alloc_contiguous_with_reclaim(
                gi.ino,
                1,
                &gsb.wal,
                gsb.discard_bdev(),
            )?;
            let blk_crc = if gsb.checksum_enabled.load(Ordering::Relaxed) {
                Some(nonzero_crc(hw_crc32c(blk.as_slice())))
            } else {
                None
            };
            let rc = unsafe {
                bindings::granfs_bdev_write(
                    gsb.bdev,
                    phys_block * BLOCK_SIZE_U64,
                    blk.as_ptr().cast(),
                    BLOCK_SIZE_USIZE,
                    false,
                )
            };
            if rc < 0 {
                let _ = gsb.allocator.dec_ref(phys_block, 1);
                return Err(Error::from_errno(rc));
            }
            gsb.wal.note_data_write();
            let now = Timestamp::now();
            let cur_size = unsafe { bindings::granfs_i_size_read(inode) as u64 };
            let res = gi.write(|m| -> Result {
                if !m.is_inline {
                    let _ = gsb.allocator.dec_ref(phys_block, 1);
                    return Ok(());
                }
                m.extents.splice_range(
                    0,
                    BLOCK_SIZE_U64,
                    Some(Extent {
                        logical_offset: 0,
                        logical_len: BLOCK_SIZE_U64,
                        phys_block,
                        phys_blocks: 1,
                    }),
                )?;
                if let Some(c) = blk_crc {
                    if let Err(e) = m.set_block_crc(0, c) {
                        let _ = m.extents.splice_range(0, BLOCK_SIZE_U64, None);
                        return Err(e);
                    }
                }
                if let Err(e) = gsb.wal.append(WalOp::AddExtent {
                    ino: gi.ino,
                    logical_offset: 0,
                    logical_len: BLOCK_SIZE_U64,
                    phys_block,
                    phys_blocks: 1,
                    size: m.size.max(cur_size),
                    mtime: now,
                }) {
                    let _ = m.extents.splice_range(0, BLOCK_SIZE_U64, None);
                    m.block_crcs.clear();
                    return Err(e);
                }
                if let Some(c) = blk_crc {
                    let crc_arr = [c];
                    gsb.wal.append(WalOp::SetBlockCrcs {
                        ino: gi.ino,
                        start_blk: 0,
                        crcs: &crc_arr,
                    })?;
                }
                m.is_inline = false;
                gi.is_inline_atomic.store(false, Ordering::Release);
                m.inline_data.clear();
                gsb.inline_ram_used.fetch_sub(inline_len as u64, Ordering::Relaxed);
                m.mtime = now;
                unsafe {
                    (*inode).i_blocks = stat_blocks_from_meta(m);
                }
                Ok(())
            });
            if let Err(e) = res {
                let _ = gsb.allocator.dec_ref(phys_block, 1);
                return Err(e);
            }
        }
    }
    Ok(())
}

/// Read-mostly / `DELALLOC` buffered & `O_DIRECT` mapping for Linux `iomap`.
///
/// Design (M6 + H2):
/// - Buffered writes never allocate blocks ahead of writeback: holes return `IOMAP_DELALLOC`,
///   and mapped extents return `IOMAP_MAPPED` (for partial-edge reads only), with actual CoW
///   allocation, data bio submission, extent splicing, CRCs, WAL, and H1 deferred frees running
///   strictly on writeback completion (`ioend_wq`).
/// - When `!checksum_enabled && !has_shared_extents`, exclusive mapped `O_DIRECT` overwrites use
///   the lock-free in-place `IOMAP_MAPPED` fast path; all other DIO writes allocate CoW blocks
///   into per-`kiocb` `GranfsDioReq` and commit atomically inside `granfs_dio_end_io`.
unsafe extern "C" fn granfs_iomap_begin(
    inode: *mut bindings::inode,
    pos: bindings::loff_t,
    length: bindings::loff_t,
    flags: c_uint,
    iomap: *mut bindings::iomap,
    _srcmap: *mut bindings::iomap,
) -> c_int {
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    let pos_u = pos as u64;
    let len_u = length.max(1) as u64;
    let is_write = (flags & bindings::IOMAP_WRITE) != 0;
    let is_direct = (flags & bindings::IOMAP_DIRECT) != 0;

    let im = unsafe { &mut *iomap };
    im.bdev = gsb.bdev;
    im.flags = 0;

    if !is_write || (flags & bindings::IOMAP_ZERO) != 0 {
        gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(pos_u) {
                im.type_ = bindings::IOMAP_MAPPED as u16;
                im.offset = ext.logical_offset as i64;
                im.length = ext.logical_len;
                im.addr = ext.phys_block * BLOCK_SIZE_U64;
            } else {
                im.type_ = bindings::IOMAP_HOLE as u16;
                im.offset = pos;
                im.addr = u64::MAX;
                im.length = if let Some(next) = m.extents.next_extent_after(pos_u) {
                    next.logical_offset.saturating_sub(pos_u).max(BLOCK_SIZE_U64)
                } else {
                    len_u
                };
            }
        });
        return 0;
    }

    let blk_start = align_down_u64(pos_u, BLOCK_SIZE_U64);
    let blk_end = align_up_u64(pos_u.saturating_add(len_u), BLOCK_SIZE_U64);

    if !is_direct {
        // Buffered write (`iomap_file_buffered_write` / `page_mkwrite`):
        // Existing extents map cleanly for RMW; holes return `IOMAP_DELALLOC` with zero disk alloc!
        enum BufMap {
            Mapped(u64, u64, u64),
            Delalloc(u64),
        }
        let mapped = gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(blk_start) {
                BufMap::Mapped(ext.logical_offset, ext.logical_len, ext.phys_block)
            } else {
                let next_off = m
                    .extents
                    .next_extent_after(blk_start)
                    .map(|e| e.logical_offset)
                    .unwrap_or(u64::MAX);
                let span_end = blk_end.min(next_off);
                BufMap::Delalloc(span_end.saturating_sub(blk_start).max(BLOCK_SIZE_U64))
            }
        });
        match mapped {
            BufMap::Mapped(off, len, phys) => {
                im.type_ = bindings::IOMAP_MAPPED as u16;
                im.offset = off as i64;
                im.length = len;
                im.addr = phys * BLOCK_SIZE_U64;
            }
            BufMap::Delalloc(len) => {
                if gsb.allocator.free_blocks() == 0 {
                    gsb.reap_deferred(gsb.wal.durable_seq());
                    if gsb.allocator.free_blocks() == 0 {
                        return ENOSPC.to_errno();
                    }
                }
                im.type_ = bindings::IOMAP_DELALLOC as u16;
                im.offset = blk_start as i64;
                im.length = len;
                im.addr = u64::MAX;
                im.flags = bindings::IOMAP_F_NEW as u16;
            }
        }
        return 0;
    }

    // `O_DIRECT` write path:
    // SAFETY: `iomap` is embedded in `struct iomap_iter` during `iomap_dio_rw`.
    let req_raw = unsafe { bindings::granfs_iomap_iter_private(iomap) as *mut GranfsDioReq };
    let checksum_on = gsb.checksum_enabled.load(Ordering::Relaxed);
    let maybe_shared = gi.has_shared_extents.load(Ordering::Acquire);
    if !checksum_on && req_raw.is_null() {
        let fast_hit = gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(blk_start) {
                let ext_end = ext.logical_offset + ext.logical_len;
                let cov_end = blk_end.min(ext_end);
                let rel_blk = (blk_start - ext.logical_offset) / BLOCK_SIZE_U64;
                let cov_blks = ((cov_end - blk_start) / BLOCK_SIZE_U64).max(1);
                if !maybe_shared || gsb.allocator.is_exclusive(ext.phys_block + rel_blk, cov_blks) {
                    return Some((ext.logical_offset, ext.logical_len, ext.phys_block));
                }
            }
            None
        });
        if let Some((e_off, e_len, e_phys)) = fast_hit {
            im.type_ = bindings::IOMAP_MAPPED as u16;
            im.offset = e_off as i64;
            im.length = e_len;
            im.addr = e_phys * BLOCK_SIZE_U64;
            return 0;
        }
        return -(bindings::EAGAIN as c_int);
    }

    if req_raw.is_null() {
        return EINVAL.to_errno();
    }
    // SAFETY: `req_raw` was allocated and passed via `iomi.private` for the duration of `__iomap_dio_rw`.
    let req = unsafe { &mut *req_raw };

    // CoW / checksum=on / hole DIO allocation (stashed on per-kiocb `GranfsDioReq`; committed on `end_io`).
    let was_mapped = gi.read(|m| m.extents.find_covering(blk_start).is_some());
    let next_off = if req.is_shared_lock {
        // Shared-lock aligned overwrites allocate strictly up to `blk_end` so concurrent
        // same-offset writers don't skip past existing extents unnecessarily.
        blk_end
    } else {
        gi.read(|m| {
            m.extents
                .next_extent_after(blk_start)
                .map(|e| e.logical_offset)
                .unwrap_or(u64::MAX)
        })
    };
    let alloc_end = blk_end.min(next_off);
    let mut req_blks = ((alloc_end.saturating_sub(blk_start)) / BLOCK_SIZE_U64).clamp(1, 1024);
    let ag_hint = gi.ino ^ (blk_start >> 20);

    let phys_block = match gsb.allocator.alloc_contiguous_with_reclaim(
        ag_hint,
        req_blks,
        &gsb.wal,
        gsb.discard_bdev(),
    ) {
        Ok(b) => b,
        Err(_) => {
            req_blks = 1;
            match gsb.allocator.alloc_contiguous_with_reclaim(
                ag_hint,
                1,
                &gsb.wal,
                gsb.discard_bdev(),
            ) {
                Ok(b) => b,
                Err(e) => return e.to_errno(),
            }
        }
    };
    let alloc_len = req_blks * BLOCK_SIZE_U64;
    if req
        .push_ext(PendingDioExtent {
            logical_offset: blk_start,
            logical_len: alloc_len,
            phys_block,
            phys_blocks: req_blks,
        })
        .is_err()
    {
        let _ = gsb.allocator.dec_ref(phys_block, req_blks);
        return ENOMEM.to_errno();
    }

    im.type_ = bindings::IOMAP_MAPPED as u16;
    im.offset = blk_start as i64;
    im.length = alloc_len;
    im.addr = phys_block * BLOCK_SIZE_U64;
    if req.is_shared_lock {
        // Omit `IOMAP_F_NEW` on aligned in-bounds overwrites so `iomap_dio_rw` preserves
        // `IOMAP_DIO_CALLER_COMP` and skips unnecessary sub-block zeroing.
        im.flags = if was_mapped {
            bindings::IOMAP_F_SHARED as u16
        } else {
            0
        };
    } else {
        im.flags = bindings::IOMAP_F_NEW as u16;
        if was_mapped {
            im.flags |= bindings::IOMAP_F_SHARED as u16;
        }
    }
    0
}

unsafe extern "C" fn granfs_iomap_end(
    inode: *mut bindings::inode,
    pos: bindings::loff_t,
    _length: bindings::loff_t,
    written: isize,
    flags: c_uint,
    _iomap: *mut bindings::iomap,
) -> c_int {
    // DIO metadata & size commits atomically in `granfs_dio_end_io` after bio completion (M6/H3).
    if (flags & bindings::IOMAP_DIRECT) != 0 {
        return 0;
    }
    if (flags & bindings::IOMAP_WRITE) != 0 && written > 0 {
        let new_end = (pos as u64) + (written as u64);
        let cur_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        let gi = unsafe { get_gi(inode) };
        if new_end > cur_sz {
            unsafe { bindings::granfs_i_size_write(inode, new_end as i64) };
        }
        let now = Timestamp::now();
        let grew_existing = gi.write(|m| {
            let prev_sz = m.size;
            if new_end > m.size {
                m.size = new_end;
            }
            m.mtime = now;
            m.ctime = now;
            new_end > prev_sz
                && !gsb.checksum_enabled.load(Ordering::Relaxed)
                && m.extents.find_covering(pos as u64).is_some()
        });
        if grew_existing {
            let _ = gsb.wal.append(WalOp::Truncate {
                ino: gi.ino,
                new_size: new_end,
                mtime: now,
            });
        }
    }
    0
}

static GRANFS_IOMAP_OPS: bindings::iomap_ops = bindings::iomap_ops {
    iomap_begin: Some(granfs_iomap_begin),
    iomap_end: Some(granfs_iomap_end),
};

// ---- Address space operations (`iomap` CoW writeback -> `ioend_wq` & CRC32C verification) ----

#[repr(C)]
struct GranfsWritepageCtx {
    wpc: bindings::iomap_writepage_ctx,
    cur_need_commit: bool,
    cur_phys_start: u64,
    cur_blks: u64,
    cur_log_start: u64,
}

#[repr(C)]
struct GranfsIoendWork {
    work: bindings::work_struct,
    ioend: *mut bindings::iomap_ioend,
    phys_block: u64,
    blks: u64,
    crcs: KVec<u32>,
}

unsafe extern "C" fn granfs_ioend_work_fn(work: *mut bindings::work_struct) {
    let _nofs = NofsGuard::new();
    let wb = unsafe { KBox::from_raw(work as *mut GranfsIoendWork) };
    let ioend = wb.ioend;
    let bio_err = unsafe { (*ioend).io_error };
    let inode = unsafe { (*ioend).io_inode };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };

    if bio_err != 0 {
        let _ = gsb.allocator.dec_ref(wb.phys_block, wb.blks);
        unsafe { bindings::granfs_iomap_finish_ioends(ioend, bio_err) };
        return;
    }

    gsb.wal.note_data_write();
    let logical_start = align_down_u64(unsafe { (*ioend).io_offset as u64 }, BLOCK_SIZE_U64);
    let logical_len = wb.blks * BLOCK_SIZE_U64;
    let logical_end = logical_start + logical_len;
    let start_blk_idx = (logical_start / BLOCK_SIZE_U64) as usize;
    let io_end_pos =
        (unsafe { (*ioend).io_offset as u64 }).saturating_add(unsafe { (*ioend).io_size as u64 });
    let now = Timestamp::now();

    unsafe { bindings::granfs_rwsem_down_read(gsb.checkpoint_quiesce.get()) };
    let q = QuiesceReadGuard(&gsb.checkpoint_quiesce);

    let mut old_freed: KVec<(u64, u64)> = KVec::new();
    let commit_res: Result = (|| -> Result {
        let cur_size = gi.write(|m| -> Result<u64> {
            // Update CRC sizing first so ENOMEM cannot strand an extent splice.
            if !wb.crcs.is_empty() {
                m.set_block_crc_range(start_blk_idx, wb.crcs.as_slice())?;
            }
            m.extents.splice_range_collect(
                logical_start,
                logical_end,
                Some(Extent {
                    logical_offset: logical_start,
                    logical_len,
                    phys_block: wb.phys_block,
                    phys_blocks: wb.blks,
                }),
                Some(&mut old_freed),
            )?;
            m.mtime = now;
            unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
            Ok(m.size.max(io_end_pos))
        })?;

        gsb.wal.append(WalOp::AddExtent {
            ino: gi.ino,
            logical_offset: logical_start,
            logical_len,
            phys_block: wb.phys_block,
            phys_blocks: wb.blks,
            size: cur_size,
            mtime: now,
        })?;
        if !wb.crcs.is_empty() {
            gsb.wal.append(WalOp::SetBlockCrcs {
                ino: gi.ino,
                start_blk: start_blk_idx as u64,
                crcs: wb.crcs.as_slice(),
            })?;
        }
        let wal_seq = gsb.wal.current_seq();
        gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)?;
        Ok(())
    })();

    drop(q);

    let finish_err = match commit_res {
        Ok(()) => {
            if gsb.wal.should_checkpoint() && !gsb.unmounting.load(Ordering::Relaxed) {
                unsafe { bindings::granfs_schedule_delayed_work(gsb.ckpt_work.get(), 0) };
            }
            0
        }
        Err(e) => {
            let _ = gsb.allocator.dec_ref(wb.phys_block, wb.blks);
            e.to_errno()
        }
    };
    unsafe { bindings::granfs_iomap_finish_ioends(ioend, finish_err) };
}

unsafe extern "C" fn granfs_ioend_bio_end_io(bio: *mut bindings::bio) {
    // Runs in softirq/IRQ context: NEVER sleep, acquire mutex/rwsem, or allocate here!
    let ioend = unsafe { bindings::granfs_iomap_ioend_from_bio(bio) };
    let err = unsafe { bindings::granfs_blk_status_to_errno(bio) };
    unsafe { (*ioend).io_error = err };
    let work_raw = unsafe { (*ioend).io_private as *mut GranfsIoendWork };
    let inode = unsafe { (*ioend).io_inode };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    unsafe {
        let _ = bindings::granfs_queue_work(gsb.ioend_wq, &raw mut (*work_raw).work);
    }
}

unsafe extern "C" fn granfs_writeback_submit(
    wpc: *mut bindings::iomap_writepage_ctx,
    error: c_int,
) -> c_int {
    let gwpc = unsafe { &mut *(wpc as *mut GranfsWritepageCtx) };
    if !gwpc.cur_need_commit {
        return unsafe { bindings::iomap_ioend_writeback_submit(wpc, error) };
    }
    let ioend = gwpc.wpc.wb_ctx as *mut bindings::iomap_ioend;
    let phys_block = gwpc.cur_phys_start;
    let blks = gwpc.cur_blks;
    gwpc.cur_need_commit = false;
    gwpc.cur_blks = 0;

    let inode = gwpc.wpc.inode;
    let gsb = unsafe { get_gsb((*inode).i_sb) };

    if error != 0 {
        if blks > 0 {
            let _ = gsb.allocator.dec_ref(phys_block, blks);
        }
        unsafe { bindings::granfs_iomap_finish_ioends(ioend, error) };
        return error;
    }

    let mut crcs: KVec<u32> = KVec::new();
    if gsb.checksum_enabled.load(Ordering::Relaxed) && blks > 0 {
        let nblks = blks as usize;
        if crcs.resize(nblks, 0, GFP_KERNEL).is_err() {
            let _ = gsb.allocator.dec_ref(phys_block, blks);
            unsafe { bindings::granfs_iomap_finish_ioends(ioend, ENOMEM.to_errno()) };
            return ENOMEM.to_errno();
        }
        let mut actual_cnt: usize = 0;
        unsafe {
            bindings::granfs_bio_crc32c_blocks(
                &raw mut (*ioend).io_bio,
                crcs.as_mut_ptr(),
                nblks,
                &mut actual_cnt,
            );
        }
        crcs.truncate(actual_cnt);
    }

    let work_box = match KBox::new(
        GranfsIoendWork {
            work: unsafe { core::mem::zeroed() },
            ioend,
            phys_block,
            blks,
            crcs,
        },
        GFP_KERNEL,
    ) {
        Ok(b) => b,
        Err(_) => {
            let _ = gsb.allocator.dec_ref(phys_block, blks);
            unsafe { bindings::granfs_iomap_finish_ioends(ioend, ENOMEM.to_errno()) };
            return ENOMEM.to_errno();
        }
    };

    let work_raw = KBox::into_raw(work_box);
    unsafe {
        bindings::granfs_init_work(&raw mut (*work_raw).work, Some(granfs_ioend_work_fn));
        (*ioend).io_private = work_raw.cast();
        (*ioend).io_bio.bi_end_io = Some(granfs_ioend_bio_end_io);
        bindings::granfs_submit_bio(&raw mut (*ioend).io_bio);
    }
    0
}

fn rollback_dio_req(gsb: &GranfsSb, req: &GranfsDioReq) {
    for i in 0..req.ext_len() {
        if let Some(p) = req.ext_at(i) {
            let _ = gsb.allocator.dec_ref(p.phys_block, p.phys_blocks);
        }
    }
}

unsafe extern "C" fn granfs_dio_submit_io(
    iter: *const bindings::iomap_iter,
    bio: *mut bindings::bio,
    file_offset: bindings::loff_t,
) {
    let inode = unsafe { (*iter).inode };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    if gsb.checksum_enabled.load(Ordering::Relaxed) {
        let req_raw = unsafe { (*iter).private as *mut GranfsDioReq };
        if !req_raw.is_null() {
            // SAFETY: `GranfsDioReq` is exclusively owned by this `iomap_iter` during submission.
            let req = unsafe { &mut *req_raw };
            let off_u = file_offset as u64;
            let bio_bytes = unsafe { (*bio).bi_iter.bi_size } as usize;
            let bio_blks = (bio_bytes + BLOCK_SIZE_USIZE - 1) / BLOCK_SIZE_USIZE;
            let mut stack_crcs = [0u32; 16];
            let mut cnt: usize = 0;

            if bio_blks <= stack_crcs.len() {
                // SAFETY: `bio` is valid for reading user/direct pages before `submit_bio`.
                unsafe {
                    bindings::granfs_bio_crc32c_blocks(
                        bio,
                        stack_crcs.as_mut_ptr(),
                        stack_crcs.len(),
                        &mut cnt,
                    );
                }
                for (i, &c) in stack_crcs[..cnt].iter().enumerate() {
                    if req
                        .push_crc(off_u + (i as u64) * BLOCK_SIZE_U64, c)
                        .is_err()
                    {
                        req.crc_failed = true;
                        break;
                    }
                }
            } else {
                let _nofs = NofsGuard::new();
                let max_blks = bio_blks.clamp(1, 1024);
                let mut tmp: KVec<u32> = KVec::new();
                if tmp.resize(max_blks, 0, GFP_KERNEL).is_ok() {
                    // SAFETY: `bio` is valid for reading pages before `submit_bio`.
                    unsafe {
                        bindings::granfs_bio_crc32c_blocks(
                            bio,
                            tmp.as_mut_ptr(),
                            max_blks,
                            &mut cnt,
                        );
                    }
                    for (i, &c) in tmp.as_slice()[..cnt].iter().enumerate() {
                        if req
                            .push_crc(off_u + (i as u64) * BLOCK_SIZE_U64, c)
                            .is_err()
                        {
                            req.crc_failed = true;
                            break;
                        }
                    }
                } else {
                    req.crc_failed = true;
                }
            }
        }
    }
    unsafe { bindings::granfs_submit_bio(bio) };
}

unsafe extern "C" fn granfs_dio_end_io(
    iocb: *mut bindings::kiocb,
    size: isize,
    error: c_int,
    _flags: c_uint,
) -> c_int {
    let _nofs = NofsGuard::new();
    let file = unsafe { (*iocb).ki_filp };
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };

    let Some(req) = gsb.take_dio_req(iocb as usize) else {
        return error;
    };

    if error != 0 || size <= 0 || req.crc_failed || req.ext_len() == 0 {
        rollback_dio_req(gsb, &req);
        if error != 0 {
            return error;
        }
        return if req.crc_failed {
            ENOMEM.to_errno()
        } else {
            0
        };
    }

    let orig_pos = unsafe { (*iocb).ki_pos as u64 };
    let commit_end = orig_pos + (size as u64);
    let aligned_commit_end = align_up_u64(commit_end, BLOCK_SIZE_U64);
    let now = Timestamp::now();
    gsb.wal.note_data_write();

    // SAFETY: `i_rwsem` is NOT held during async/deferred `iomap_dio_complete` (H6 order preserved).
    unsafe { bindings::granfs_rwsem_down_read(gsb.checkpoint_quiesce.get()) };
    let q = QuiesceReadGuard(&gsb.checkpoint_quiesce);

    let mut old_freed: KVec<(u64, u64)> = KVec::new();
    let mut unused_tail: [(u64, u64); 4] = [(0, 0); 4];
    let mut unused_tail_len = 0usize;
    let mut unused_overflow: KVec<(u64, u64)> = KVec::new();
    let mut applied_ext_cnt = 0usize;

    let commit_res: Result<u64> = (|| -> Result<u64> {
        let mut max_crc_blk = 0usize;
        for i in 0..req.crc_len() {
            if let Some((off, _)) = req.crc_at(i) {
                if off < aligned_commit_end {
                    let need = ((off / BLOCK_SIZE_U64) as usize) + 1;
                    max_crc_blk = max_crc_blk.max(need);
                }
            }
        }

        gi.write(|m| -> Result<u64> {
            // Pre-size block_crcs BEFORE mutating extents so ENOMEM cannot strand an extent splice.
            if max_crc_blk > m.block_crcs.len() {
                m.block_crcs.resize(max_crc_blk, 0, GFP_KERNEL)?;
            }

            let mut kept_exts: [PendingDioExtent; 2] = [PendingDioExtent {
                logical_offset: 0,
                logical_len: 0,
                phys_block: 0,
                phys_blocks: 0,
            }; 2];
            let mut kept_len = 0usize;
            let mut kept_overflow: KVec<PendingDioExtent> = KVec::new();

            for i in 0..req.ext_len() {
                let Some(p) = req.ext_at(i) else {
                    continue;
                };
                let p_end = p.logical_offset + p.logical_len;
                let keep_end = p_end.min(aligned_commit_end);
                if keep_end <= p.logical_offset {
                    if unused_tail_len < unused_tail.len() {
                        unused_tail[unused_tail_len] = (p.phys_block, p.phys_blocks);
                        unused_tail_len += 1;
                    } else {
                        let _ = unused_overflow.push((p.phys_block, p.phys_blocks), GFP_KERNEL);
                    }
                    applied_ext_cnt = i + 1;
                    continue;
                }
                let keep_blks = (keep_end - p.logical_offset) / BLOCK_SIZE_U64;
                if keep_blks < p.phys_blocks {
                    let rem = (p.phys_block + keep_blks, p.phys_blocks - keep_blks);
                    if unused_tail_len < unused_tail.len() {
                        unused_tail[unused_tail_len] = rem;
                        unused_tail_len += 1;
                    } else {
                        let _ = unused_overflow.push(rem, GFP_KERNEL);
                    }
                }
                m.extents.splice_range_collect(
                    p.logical_offset,
                    p.logical_offset + keep_blks * BLOCK_SIZE_U64,
                    Some(Extent {
                        logical_offset: p.logical_offset,
                        logical_len: keep_blks * BLOCK_SIZE_U64,
                        phys_block: p.phys_block,
                        phys_blocks: keep_blks,
                    }),
                    Some(&mut old_freed),
                )?;
                applied_ext_cnt = i + 1;
                let kept = PendingDioExtent {
                    logical_offset: p.logical_offset,
                    logical_len: keep_blks * BLOCK_SIZE_U64,
                    phys_block: p.phys_block,
                    phys_blocks: keep_blks,
                };
                if kept_len < kept_exts.len() {
                    kept_exts[kept_len] = kept;
                    kept_len += 1;
                } else {
                    kept_overflow.push(kept, GFP_KERNEL)?;
                }
            }

            let mut crc_vals = [0u32; 16];
            let mut crc_cnt = 0usize;
            let mut crc_first_blk = 0u64;
            let mut crc_contiguous = true;
            for i in 0..req.crc_len() {
                if let Some((off, c)) = req.crc_at(i) {
                    if off < aligned_commit_end {
                        let blk_idx = (off / BLOCK_SIZE_U64) as usize;
                        m.block_crcs[blk_idx] = c;
                        if crc_contiguous && crc_cnt < crc_vals.len() {
                            if crc_cnt == 0 {
                                crc_first_blk = blk_idx as u64;
                                crc_vals[0] = c;
                                crc_cnt = 1;
                            } else if (blk_idx as u64) == crc_first_blk + (crc_cnt as u64) {
                                crc_vals[crc_cnt] = c;
                                crc_cnt += 1;
                            } else {
                                crc_contiguous = false;
                            }
                        } else {
                            crc_contiguous = false;
                        }
                    }
                }
            }

            let new_sz = m.size.max(commit_end);
            m.size = new_sz;
            m.mtime = now;
            m.ctime = now;
            unsafe {
                bindings::granfs_i_size_write(inode, new_sz as i64);
                (*inode).i_blocks = stat_blocks_from_meta(m);
            }

            // Stage WAL inside `gi.write()` (pure in-memory staging, zero blocking I/O) so
            // `(m.extents, m.block_crcs)` and WAL replay order are strictly linearized (M1/H2).
            if kept_len == 1 && kept_overflow.is_empty() && crc_contiguous && crc_cnt > 0 {
                let p = kept_exts[0];
                gsb.wal.append_batch(&[
                    WalOp::AddExtent {
                        ino: gi.ino,
                        logical_offset: p.logical_offset,
                        logical_len: p.logical_len,
                        phys_block: p.phys_block,
                        phys_blocks: p.phys_blocks,
                        size: new_sz,
                        mtime: now,
                    },
                    WalOp::SetBlockCrcs {
                        ino: gi.ino,
                        start_blk: crc_first_blk,
                        crcs: &crc_vals[..crc_cnt],
                    },
                ])
            } else {
                let mut wal_seq = gsb.wal.current_seq();
                for p in Iterator::chain(kept_exts[..kept_len].iter(), kept_overflow.iter()) {
                    wal_seq = gsb.wal.append(WalOp::AddExtent {
                        ino: gi.ino,
                        logical_offset: p.logical_offset,
                        logical_len: p.logical_len,
                        phys_block: p.phys_block,
                        phys_blocks: p.phys_blocks,
                        size: new_sz,
                        mtime: now,
                    })?;
                }
                if crc_contiguous && crc_cnt > 0 {
                    wal_seq = gsb.wal.append(WalOp::SetBlockCrcs {
                        ino: gi.ino,
                        start_blk: crc_first_blk,
                        crcs: &crc_vals[..crc_cnt],
                    })?;
                } else {
                    for i in 0..req.crc_len() {
                        if let Some((off, c)) = req.crc_at(i) {
                            if off < aligned_commit_end {
                                let arr = [c];
                                wal_seq = gsb.wal.append(WalOp::SetBlockCrcs {
                                    ino: gi.ino,
                                    start_blk: off / BLOCK_SIZE_U64,
                                    crcs: &arr,
                                })?;
                            }
                        }
                    }
                }
                Ok(wal_seq)
            }
        })
    })();

    for &(phys, blks) in Iterator::chain(
        unused_tail[..unused_tail_len].iter(),
        unused_overflow.iter(),
    ) {
        let _ = gsb.allocator.dec_ref(phys, blks);
    }

    let final_res = match commit_res {
        Ok(wal_seq) => gsb.free_physical_ranges(old_freed.as_slice(), wal_seq),
        Err(e) => {
            for i in applied_ext_cnt..req.ext_len() {
                if let Some(p) = req.ext_at(i) {
                    let _ = gsb.allocator.dec_ref(p.phys_block, p.phys_blocks);
                }
            }
            Err(e)
        }
    };

    drop(q);

    match final_res {
        Ok(()) => {
            gsb.maybe_checkpoint_backpressure();
            0
        }
        Err(e) => e.to_errno(),
    }
}

struct SyncDioOps(bindings::iomap_dio_ops);
unsafe impl Sync for SyncDioOps {}

static GRANFS_DIO_OPS: SyncDioOps = SyncDioOps(bindings::iomap_dio_ops {
    end_io: Some(granfs_dio_end_io),
    submit_io: Some(granfs_dio_submit_io),
    bio_set: ptr::null_mut(),
});

unsafe extern "C" fn granfs_read_folio(
    _file: *mut bindings::file,
    folio: *mut bindings::folio,
) -> c_int {
    let mapping = unsafe { (*folio).__bindgen_anon_1.__bindgen_anon_1.mapping };
    if mapping.is_null() {
        return unsafe { bindings::iomap_read_folio(folio, &GRANFS_IOMAP_OPS) };
    }
    let inode = unsafe { (*mapping).host };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    if !gsb.checksum_enabled.load(Ordering::Relaxed) {
        return unsafe { bindings::iomap_read_folio(folio, &GRANFS_IOMAP_OPS) };
    }

    let gi = unsafe { get_gi(inode) };
    let pos = unsafe { bindings::granfs_folio_pos(folio) as u64 };
    let fsz = unsafe { bindings::granfs_folio_size(folio) };
    let blk_idx = (pos / BLOCK_SIZE_U64) as usize;
    let map_info = gi.read(|m| {
        m.extents.find_covering(pos).map(|(_, ext)| {
            let rel = (pos - ext.logical_offset) / BLOCK_SIZE_U64;
            (ext.phys_block + rel, m.get_block_crc(blk_idx))
        })
    });

    match map_info {
        None => unsafe {
            bindings::granfs_folio_zero(folio);
            bindings::granfs_folio_mark_uptodate(folio);
            bindings::granfs_folio_unlock(folio);
            0
        },
        Some((phys_blk, expected_crc)) => {
            let mut fptr = folio;
            let rc = unsafe {
                bindings::granfs_bdev_read_folios(
                    gsb.bdev,
                    phys_blk * BLOCK_SIZE_U64,
                    &mut fptr,
                    1,
                )
            };
            if rc < 0 {
                unsafe {
                    bindings::granfs_folio_clear_uptodate(folio);
                    bindings::granfs_folio_unlock(folio);
                }
                return rc;
            }
            if let Some(exp) = expected_crc {
                let actual = nonzero_crc(unsafe {
                    bindings::granfs_folio_crc32c(folio, 0, fsz.min(BLOCK_SIZE_USIZE))
                });
                if actual != exp {
                    pr_err!(
                        "granfs: DATA CORRUPTION detected ino={} blk={} expected={:#x} actual={:#x}\n",
                        gi.ino,
                        blk_idx,
                        exp,
                        actual
                    );
                    unsafe {
                        bindings::granfs_folio_clear_uptodate(folio);
                        bindings::granfs_folio_unlock(folio);
                    }
                    return EIO.to_errno();
                }
            }
            unsafe {
                bindings::granfs_folio_mark_uptodate(folio);
                bindings::granfs_folio_unlock(folio);
            }
            0
        }
    }
}

unsafe extern "C" fn granfs_readahead(rac: *mut bindings::readahead_control) {
    let mapping = unsafe { (*rac).mapping };
    if mapping.is_null() {
        unsafe { bindings::iomap_readahead(rac, &GRANFS_IOMAP_OPS) };
        return;
    }
    let inode = unsafe { (*mapping).host };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    if !gsb.checksum_enabled.load(Ordering::Relaxed) {
        unsafe { bindings::iomap_readahead(rac, &GRANFS_IOMAP_OPS) };
        return;
    }

    let gi = unsafe { get_gi(inode) };
    // Cache extent mapping + up to 256 CRCs per rwsem acquisition (1 lock per MiB, 0 locks during submit_bio!)
    let mut cached_off = 0u64;
    let mut cached_end = 0u64;
    let mut cached_phys = 0u64;
    let mut cached_has_crcs = false;
    let mut crc_win_start_blk = 0usize;
    let mut crc_win_len = 0usize;
    let mut crc_win = [0u32; 256];

    let mut batch_f = [ptr::null_mut::<bindings::folio>(); 256];
    let mut batch_crc = [0u32; 256];
    let mut batch_len = 0usize;
    let mut any_nonzero_crc = false;
    let mut run_phys = 0u64;
    let mut next_phys = 0u64;

    loop {
        let f = unsafe { bindings::granfs_readahead_folio(rac) };
        if f.is_null() {
            break;
        }
        let pos = unsafe { bindings::granfs_folio_pos(f) as u64 };
        let blk_idx = (pos / BLOCK_SIZE_U64) as usize;

        if pos < cached_off || pos >= cached_end || (cached_has_crcs && (blk_idx < crc_win_start_blk || blk_idx >= crc_win_start_blk + crc_win_len)) {
            gi.read(|m| {
                cached_has_crcs = !m.block_crcs.is_empty();
                if let Some((_, ext)) = m.extents.find_covering(pos) {
                    cached_off = ext.logical_offset;
                    cached_end = ext.logical_offset + ext.logical_len;
                    cached_phys = ext.phys_block;
                    if cached_has_crcs && blk_idx < m.block_crcs.len() {
                        let take = (m.block_crcs.len() - blk_idx).min(256);
                        crc_win[..take].copy_from_slice(&m.block_crcs.as_slice()[blk_idx..blk_idx + take]);
                        crc_win_start_blk = blk_idx;
                        crc_win_len = take;
                    } else {
                        crc_win_start_blk = blk_idx;
                        crc_win_len = 0;
                    }
                } else {
                    cached_off = pos;
                    cached_end = m
                        .extents
                        .next_extent_after(pos)
                        .map(|e| e.logical_offset)
                        .unwrap_or(u64::MAX);
                    cached_phys = u64::MAX;
                    crc_win_len = 0;
                }
            });
        }

        if cached_phys == u64::MAX {
            if batch_len > 0 {
                let crc_ptr = if any_nonzero_crc { batch_crc.as_ptr() } else { ptr::null() };
                unsafe {
                    bindings::granfs_bdev_read_folios_async(
                        gsb.bdev,
                        run_phys * BLOCK_SIZE_U64,
                        gi.ino,
                        batch_f.as_mut_ptr(),
                        crc_ptr,
                        batch_len as c_uint,
                    );
                }
                batch_len = 0;
                any_nonzero_crc = false;
            }
            unsafe {
                bindings::granfs_folio_zero(f);
                bindings::granfs_folio_end_read(f, true);
            }
            continue;
        }

        let pblk = cached_phys + ((pos - cached_off) / BLOCK_SIZE_U64);
        let exp_crc = if blk_idx >= crc_win_start_blk && blk_idx < crc_win_start_blk + crc_win_len {
            crc_win[blk_idx - crc_win_start_blk]
        } else {
            0
        };

        if batch_len > 0 && (pblk != next_phys || batch_len == 256) {
            let crc_ptr = if any_nonzero_crc { batch_crc.as_ptr() } else { ptr::null() };
            unsafe {
                bindings::granfs_bdev_read_folios_async(
                    gsb.bdev,
                    run_phys * BLOCK_SIZE_U64,
                    gi.ino,
                    batch_f.as_mut_ptr(),
                    crc_ptr,
                    batch_len as c_uint,
                );
            }
            batch_len = 0;
            any_nonzero_crc = false;
        }
        if batch_len == 0 {
            run_phys = pblk;
        }
        batch_f[batch_len] = f;
        batch_crc[batch_len] = exp_crc;
        if exp_crc != 0 {
            any_nonzero_crc = true;
        }
        batch_len += 1;
        next_phys = pblk + 1;
    }

    if batch_len > 0 {
        let crc_ptr = if any_nonzero_crc { batch_crc.as_ptr() } else { ptr::null() };
        unsafe {
            bindings::granfs_bdev_read_folios_async(
                gsb.bdev,
                run_phys * BLOCK_SIZE_U64,
                gi.ino,
                batch_f.as_mut_ptr(),
                crc_ptr,
                batch_len as c_uint,
            );
        }
    }
}

unsafe extern "C" fn granfs_writeback_range(
    wpc: *mut bindings::iomap_writepage_ctx,
    folio: *mut bindings::folio,
    pos: u64,
    len: c_uint,
    end_pos: u64,
) -> isize {
    let gwpc = unsafe { &mut *(wpc as *mut GranfsWritepageCtx) };
    let inode = gwpc.wpc.inode;
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };

    let blk_start = align_down_u64(pos, BLOCK_SIZE_U64);
    let blk_end = align_up_u64(pos + (len as u64), BLOCK_SIZE_U64);
    let folio_blks = ((blk_end - blk_start) / BLOCK_SIZE_U64).max(1);

    let checksum_on = gsb.checksum_enabled.load(Ordering::Relaxed);
    let mut inplace_map: Option<(u64, u64, u64)> = None;
    if !checksum_on {
        let maybe_shared = gi.has_shared_extents.load(Ordering::Acquire);
        inplace_map = gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(blk_start) {
                if blk_end <= ext.logical_offset + ext.logical_len {
                    let rel_blk = (blk_start - ext.logical_offset) / BLOCK_SIZE_U64;
                    if !maybe_shared || gsb.allocator.is_exclusive(ext.phys_block + rel_blk, folio_blks) {
                        return Some((ext.logical_offset, ext.logical_len, ext.phys_block));
                    }
                }
            }
            None
        });
    }

    let need_commit = inplace_map.is_none();
    if !gwpc.wpc.wb_ctx.is_null() && gwpc.cur_need_commit != need_commit {
        let rc = unsafe { granfs_writeback_submit(wpc, 0) };
        gwpc.wpc.wb_ctx = ptr::null_mut();
        if rc < 0 {
            return rc as isize;
        }
    }

    if let Some((e_off, e_len, e_phys)) = inplace_map {
        gwpc.wpc.iomap.type_ = bindings::IOMAP_MAPPED as u16;
        gwpc.wpc.iomap.offset = e_off as i64;
        gwpc.wpc.iomap.length = e_len;
        gwpc.wpc.iomap.addr = e_phys * BLOCK_SIZE_U64;
        gwpc.wpc.iomap.bdev = gsb.bdev;
        gwpc.wpc.iomap.flags = 0;
        gwpc.cur_need_commit = false;
        return unsafe { bindings::iomap_add_to_ioend(wpc, folio, pos as i64, end_pos as i64, len) };
    }

    // CoW / hole allocation: allocate fresh physical blocks per folio so unwritten blocks
    // are never leaked if writeback stops early, while consecutive blocks still merge in ioend.
    let new_phys = match gsb.allocator.alloc_contiguous_with_reclaim(
        gi.ino,
        folio_blks,
        &gsb.wal,
        gsb.discard_bdev(),
    ) {
        Ok(p) => p,
        Err(e) => return e.to_errno() as isize,
    };

    gwpc.wpc.iomap.type_ = bindings::IOMAP_MAPPED as u16;
    gwpc.wpc.iomap.offset = blk_start as i64;
    gwpc.wpc.iomap.length = folio_blks * BLOCK_SIZE_U64;
    gwpc.wpc.iomap.addr = new_phys * BLOCK_SIZE_U64;
    gwpc.wpc.iomap.bdev = gsb.bdev;
    gwpc.wpc.iomap.flags = bindings::IOMAP_F_NEW as u16;

    // Ensure `cur_need_commit` matches any open `wb_ctx` that `iomap_add_to_ioend` might flush.
    let prev_wb_ctx = gwpc.wpc.wb_ctx;
    gwpc.cur_need_commit = true;
    let added = unsafe { bindings::iomap_add_to_ioend(wpc, folio, pos as i64, end_pos as i64, len) };
    if added < 0 {
        let _ = gsb.allocator.dec_ref(new_phys, folio_blks);
        return added;
    }
    if !prev_wb_ctx.is_null() && gwpc.wpc.wb_ctx == prev_wb_ctx {
        gwpc.cur_blks += folio_blks;
    } else {
        gwpc.cur_need_commit = true;
        gwpc.cur_log_start = blk_start;
        gwpc.cur_phys_start = new_phys;
        gwpc.cur_blks = folio_blks;
    }
    added
}

static GRANFS_WRITEBACK_OPS: bindings::iomap_writeback_ops = bindings::iomap_writeback_ops {
    writeback_range: Some(granfs_writeback_range),
    writeback_submit: Some(granfs_writeback_submit),
};

unsafe extern "C" fn granfs_writepages(
    mapping: *mut bindings::address_space,
    wbc: *mut bindings::writeback_control,
) -> c_int {
    let _nofs = NofsGuard::new();
    let mut gwpc: GranfsWritepageCtx = unsafe { core::mem::zeroed() };
    gwpc.wpc.inode = unsafe { (*mapping).host };
    gwpc.wpc.wbc = wbc;
    gwpc.wpc.ops = &GRANFS_WRITEBACK_OPS;
    let rc = unsafe { bindings::iomap_writepages(&mut gwpc.wpc) };
    if rc == 0 {
        let gsb = unsafe { get_gsb((*gwpc.wpc.inode).i_sb) };
        gsb.wal.note_data_write();
    }
    rc
}

static GRANFS_AOPS: bindings::address_space_operations = {
    let mut aops: bindings::address_space_operations = unsafe { core::mem::zeroed() };
    aops.read_folio = Some(granfs_read_folio);
    aops.readahead = Some(granfs_readahead);
    aops.writepages = Some(granfs_writepages);
    aops.dirty_folio = Some(bindings::iomap_dirty_folio);
    aops.release_folio = Some(bindings::iomap_release_folio);
    aops.invalidate_folio = Some(bindings::iomap_invalidate_folio);
    aops
};

// =============================================================================
// Regular File Operations (Inline Fast Path + iomap Buffered/Direct + CoW Reflink)
// =============================================================================

unsafe extern "C" fn granfs_file_read_iter(
    iocb: *mut bindings::kiocb,
    to: *mut bindings::iov_iter,
) -> isize {
    let file = unsafe { (*iocb).ki_filp };
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gi = unsafe { get_gi(inode) };
    let direct = unsafe { bindings::granfs_kiocb_is_direct(iocb) };
    let count = unsafe { bindings::granfs_iov_iter_count(to) };
    if count == 0 {
        return 0;
    }

    // ULTRA-FAST INLINE PATH: zero page cache allocation, zero bio, zero iomap!
    // Check lock-free `is_inline_atomic` first so extent files take ZERO extra rwsem!
    let is_inline = gi.is_inline_atomic.load(Ordering::Acquire);
    if !direct && is_inline {
        let pos = unsafe { (*iocb).ki_pos as u64 };
        let inline_res = gi.read(|m| {
            if !m.is_inline {
                return None;
            }
            if pos >= m.size {
                return Some(0isize);
            }
            let avail = ((m.size - pos) as usize).min(count);
            let src_end = ((pos as usize) + avail).min(m.inline_data.len());
            let copy_n = src_end.saturating_sub(pos as usize);
            let mut copied = 0usize;
            if copy_n > 0 {
                copied = unsafe {
                    bindings::granfs_copy_to_iter(
                        m.inline_data.as_ptr().add(pos as usize).cast(),
                        copy_n,
                        to,
                    )
                };
            }
            Some(copied as isize)
        });
        if let Some(n) = inline_res {
            if n > 0 {
                unsafe {
                    (*iocb).ki_pos += n as i64;
                    bindings::granfs_file_accessed(file);
                }
            }
            return n;
        }
    } else if direct && is_inline {
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        unsafe { bindings::granfs_inode_lock(inode) };
        let q = match gsb.begin_mutation() {
            Ok(q) => q,
            Err(e) => {
                unsafe { bindings::granfs_inode_unlock(inode) };
                return e.to_errno() as isize;
            }
        };
        let r = unsafe { promote_inline_to_extent(inode, gsb, gi) };
        drop(q);
        unsafe { bindings::granfs_inode_unlock(inode) };
        let f_res = gsb.post_mutation_flush();
        if let Err(e) = r {
            return e.to_errno() as isize;
        }
        if let Err(e) = f_res {
            return e.to_errno() as isize;
        }
    }

    if direct {
        unsafe {
            bindings::granfs_inode_lock_shared(inode);
            let ret = bindings::iomap_dio_rw(
                iocb,
                to,
                &GRANFS_IOMAP_OPS,
                ptr::null(),
                0,
                ptr::null_mut(),
                0,
            );
            bindings::granfs_inode_unlock_shared(inode);
            ret
        }
    } else {
        unsafe { bindings::generic_file_read_iter(iocb, to) }
    }
}

unsafe extern "C" fn granfs_file_write_iter(
    iocb: *mut bindings::kiocb,
    from: *mut bindings::iov_iter,
) -> isize {
    let file = unsafe { (*iocb).ki_filp };
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    let direct = unsafe { bindings::granfs_kiocb_is_direct(iocb) };
    let count = unsafe { bindings::granfs_iov_iter_count(from) };
    if count == 0 {
        return 0;
    }

    if direct {
        let pos = unsafe { (*iocb).ki_pos as u64 };
        let blk_start = align_down_u64(pos, BLOCK_SIZE_U64);
        let blk_end = align_up_u64(pos.saturating_add(count as u64), BLOCK_SIZE_U64);
        let aligned = (pos & (BLOCK_SIZE_U64 - 1)) == 0 && (count & (BLOCK_SIZE_USIZE - 1)) == 0;
        let isize_now = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let checksum_on = gsb.checksum_enabled.load(Ordering::Relaxed);
        let maybe_shared = gi.has_shared_extents.load(Ordering::Acquire);
        let is_nowait = unsafe { bindings::granfs_kiocb_is_nowait(iocb) };
        let is_append = unsafe { bindings::granfs_kiocb_is_append(iocb) };

        // Fast Path A: Lock-free parallel O_DIRECT in-place overwrite when `!checksum_on && !maybe_shared`.
        if !checksum_on
            && !maybe_shared
            && aligned
            && !is_append
            && pos + (count as u64) <= isize_now
            && !gi.is_inline_atomic.load(Ordering::Acquire)
        {
            let covered = gi.read(|m| {
                m.extents
                    .find_covering(blk_start)
                    .map(|(_, ext)| blk_end <= ext.logical_offset + ext.logical_len)
                    .unwrap_or(false)
            });
            if covered {
                let locked = if is_nowait {
                    unsafe { bindings::granfs_inode_trylock_shared(inode) }
                } else {
                    unsafe { bindings::granfs_inode_lock_shared(inode) };
                    true
                };
                if !locked {
                    return -(bindings::EAGAIN as isize);
                }
                let ret = unsafe {
                    bindings::iomap_dio_rw(
                        iocb,
                        from,
                        &GRANFS_IOMAP_OPS,
                        ptr::null(),
                        0,
                        ptr::null_mut(),
                        0,
                    )
                };
                unsafe { bindings::granfs_inode_unlock_shared(inode) };
                if ret > 0 {
                    gsb.wal.note_data_write();
                }
                return ret;
            }
        }

        if gi.is_inline_atomic.load(Ordering::Acquire) {
            unsafe { bindings::granfs_inode_lock(inode) };
            let q = match gsb.begin_mutation() {
                Ok(q) => q,
                Err(e) => {
                    unsafe { bindings::granfs_inode_unlock(inode) };
                    return e.to_errno() as isize;
                }
            };
            let pr = unsafe { promote_inline_to_extent(inode, gsb, gi) };
            drop(q);
            unsafe { bindings::granfs_inode_unlock(inode) };
            if let Err(e) = pr {
                let _ = gsb.post_mutation_flush();
                return e.to_errno() as isize;
            }
            if let Err(e) = gsb.post_mutation_flush() {
                return e.to_errno() as isize;
            }
        }

        // Fast Path B: Async parallel CoW O_DIRECT under `checksum=on` / `has_shared_extents`
        // for aligned, in-bounds, non-append overwrites (shared `inode_lock_shared` + `-EIOCBQUEUED`).
        if aligned && !is_append && pos + (count as u64) <= isize_now {
            if let Err(e) = gsb.check_cp_latch() {
                return e.to_errno() as isize;
            }
            let locked = if is_nowait {
                unsafe { bindings::granfs_inode_trylock_shared(inode) }
            } else {
                unsafe { bindings::granfs_inode_lock_shared(inode) };
                true
            };
            if !locked {
                return -(bindings::EAGAIN as isize);
            }
            let rc = unsafe { bindings::generic_write_checks(iocb, from) };
            if rc <= 0 {
                unsafe { bindings::granfs_inode_unlock_shared(inode) };
                return rc;
            }
            let pos_chk = unsafe { (*iocb).ki_pos as u64 };
            let isize_chk = unsafe { bindings::granfs_i_size_read(inode) as u64 };
            if pos_chk + (count as u64) <= isize_chk
                && !gi.is_inline_atomic.load(Ordering::Acquire)
            {
                let req_box = match GranfsDioReq::new(true) {
                    Ok(b) => b,
                    Err(e) => {
                        unsafe { bindings::granfs_inode_unlock_shared(inode) };
                        return e.to_errno() as isize;
                    }
                };
                let req_ptr = KBox::into_raw(req_box);
                let iocb_key = iocb as usize;
                if let Err(e) = gsb.insert_dio_req(iocb_key, req_ptr) {
                    unsafe {
                        drop(KBox::from_raw(req_ptr));
                        bindings::granfs_inode_unlock_shared(inode);
                    }
                    return e.to_errno() as isize;
                }

                // SAFETY: `req_ptr` is owned by `dio_inflight` until `granfs_dio_end_io` or error rollback.
                let dio = unsafe {
                    bindings::__iomap_dio_rw(
                        iocb,
                        from,
                        &GRANFS_IOMAP_OPS,
                        &GRANFS_DIO_OPS.0,
                        0,
                        req_ptr.cast(),
                        0,
                    )
                };
                unsafe { bindings::granfs_inode_unlock_shared(inode) };

                if unsafe { bindings::granfs_is_err(dio.cast()) } {
                    let err = unsafe { bindings::granfs_ptr_err(dio.cast()) } as isize;
                    if err == -(bindings::EIOCBQUEUED as isize) {
                        return err;
                    }
                    if let Some(req) = gsb.take_dio_req(iocb_key) {
                        rollback_dio_req(gsb, &req);
                    }
                    return err;
                }
                if dio.is_null() {
                    if let Some(req) = gsb.take_dio_req(iocb_key) {
                        rollback_dio_req(gsb, &req);
                    }
                    return 0;
                }
                // Synchronous or immediate completion (e.g. `/dev/ram0`): run `end_io` outside `i_rwsem` (H6).
                let ret = unsafe { bindings::iomap_dio_complete(dio) };
                if let Some(req) = gsb.take_dio_req(iocb_key) {
                    rollback_dio_req(gsb, &req);
                }
                return ret;
            }
            unsafe { bindings::granfs_inode_unlock_shared(inode) };
        }

        // Sub-4K-aligned O_DIRECT when CoW/checksum active -> fallback to buffered RMW + flush +
        // pagecache invalidation so sibling sectors in the 4K block are never zeroed/corrupted (H2).
        if !aligned && (checksum_on || maybe_shared) {
            unsafe { bindings::granfs_inode_lock(inode) };
            let q = match gsb.begin_mutation() {
                Ok(q) => q,
                Err(e) => {
                    unsafe { bindings::granfs_inode_unlock(inode) };
                    return e.to_errno() as isize;
                }
            };
            let rc = unsafe { bindings::generic_write_checks(iocb, from) };
            if rc <= 0 {
                drop(q);
                unsafe { bindings::granfs_inode_unlock(inode) };
                return rc;
            }
            let wpos = unsafe { (*iocb).ki_pos };
            let ret = unsafe {
                let _ = bindings::granfs_file_modified(file);
                bindings::iomap_file_buffered_write(
                    iocb,
                    from,
                    &GRANFS_IOMAP_OPS,
                    ptr::null(),
                    ptr::null_mut(),
                )
            };
            if ret > 0 {
                let _ = unsafe {
                    bindings::granfs_file_write_and_wait_range(file, wpos, wpos + (ret as i64) - 1)
                };
                let _ = unsafe { bindings::granfs_invalidate_inode_pages2((*inode).i_mapping) };
            }
            drop(q);
            unsafe { bindings::granfs_inode_unlock(inode) };
            if let Err(e) = gsb.post_mutation_flush() {
                if ret >= 0 {
                    return e.to_errno() as isize;
                }
            }
            return ret;
        }

        // Synchronous extending / hole / append CoW `O_DIRECT` via `GRANFS_DIO_OPS` + `IOMAP_DIO_FORCE_WAIT`.
        if let Err(e) = gsb.check_cp_latch() {
            return e.to_errno() as isize;
        }
        unsafe { bindings::granfs_inode_lock(inode) };
        let rc = unsafe { bindings::generic_write_checks(iocb, from) };
        if rc <= 0 {
            unsafe { bindings::granfs_inode_unlock(inode) };
            return rc;
        }
        let req_box = match GranfsDioReq::new(false) {
            Ok(b) => b,
            Err(e) => {
                unsafe { bindings::granfs_inode_unlock(inode) };
                return e.to_errno() as isize;
            }
        };
        let req_ptr = KBox::into_raw(req_box);
        let iocb_key = iocb as usize;
        if let Err(e) = gsb.insert_dio_req(iocb_key, req_ptr) {
            unsafe {
                drop(KBox::from_raw(req_ptr));
                bindings::granfs_inode_unlock(inode);
            }
            return e.to_errno() as isize;
        }

        let dio = unsafe {
            bindings::__iomap_dio_rw(
                iocb,
                from,
                &GRANFS_IOMAP_OPS,
                &GRANFS_DIO_OPS.0,
                bindings::IOMAP_DIO_FORCE_WAIT,
                req_ptr.cast(),
                0,
            )
        };
        let ret = if unsafe { bindings::granfs_is_err(dio.cast()) } {
            let err = unsafe { bindings::granfs_ptr_err(dio.cast()) } as isize;
            if let Some(req) = gsb.take_dio_req(iocb_key) {
                rollback_dio_req(gsb, &req);
            }
            err
        } else if dio.is_null() {
            if let Some(req) = gsb.take_dio_req(iocb_key) {
                rollback_dio_req(gsb, &req);
            }
            0
        } else {
            let r = unsafe { bindings::iomap_dio_complete(dio) };
            if let Some(req) = gsb.take_dio_req(iocb_key) {
                rollback_dio_req(gsb, &req);
            }
            r
        };
        unsafe { bindings::granfs_inode_unlock(inode) };
        return ret;
    }

    // BUFFERED WRITE PATH (strict `i_rwsem -> checkpoint_quiesce` lock order):
    unsafe { bindings::granfs_inode_lock(inode) };
    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => {
            unsafe { bindings::granfs_inode_unlock(inode) };
            return e.to_errno() as isize;
        }
    };
    let rc = unsafe { bindings::generic_write_checks(iocb, from) };
    if rc <= 0 {
        drop(q);
        unsafe { bindings::granfs_inode_unlock(inode) };
        return rc;
    }
    let pos = unsafe { (*iocb).ki_pos as u64 };
    let end_pos = pos + (count as u64);

    // ULTRA-FAST INLINE SMALL FILE PATH (<= 3,584 B): ZERO folio alloc, ZERO block alloc, ZERO temp copy!
    // Automatically spills to 4 KiB disk extents if inline RAM budget is exceeded (prevents RAM DoS!).
    let within_inline_budget =
        gsb.inline_ram_used.load(Ordering::Relaxed) < gsb.inline_ram_budget.load(Ordering::Relaxed);
    if (end_pos as usize) <= INLINE_MAX_SIZE
        && within_inline_budget
        && gi.is_inline_atomic.load(Ordering::Acquire)
    {
        // Stage user copy OUTSIDE `gi.write` so a page fault reading an mmapped buffer of the
        // same inode cannot invert locks against `granfs_read_folio` (H6).
        let mut stack_buf = [0u8; 512];
        let mut heap_buf: KVec<u8> = KVec::new();
        let copy_slice: &[u8] = if count <= stack_buf.len() {
            let copied = unsafe { bindings::granfs_copy_from_iter(stack_buf.as_mut_ptr().cast(), count, from) };
            if copied == 0 {
                drop(q);
                unsafe { bindings::granfs_inode_unlock(inode) };
                return EFAULT.to_errno() as isize;
            }
            &stack_buf[..copied]
        } else {
            if heap_buf.resize(count, 0, GFP_KERNEL).is_err() {
                drop(q);
                unsafe { bindings::granfs_inode_unlock(inode) };
                return ENOMEM.to_errno() as isize;
            }
            let copied = unsafe { bindings::granfs_copy_from_iter(heap_buf.as_mut_ptr().cast(), count, from) };
            if copied == 0 {
                drop(q);
                unsafe { bindings::granfs_inode_unlock(inode) };
                return EFAULT.to_errno() as isize;
            }
            &heap_buf.as_slice()[..copied]
        };

        let copied = copy_slice.len();
        let actual_end = pos + (copied as u64);
        let now = Timestamp::now();
        let wres = gi.write(|m| -> Result<usize> {
            if !m.is_inline {
                return Ok(usize::MAX);
            }
            let old_len = m.inline_data.len();
            let need = actual_end as usize;
            if m.inline_data.len() < need {
                m.inline_data.resize(need, 0, GFP_KERNEL)?;
                gsb.inline_ram_used
                    .fetch_add((need - old_len) as u64, Ordering::Relaxed);
            }
            m.inline_data.as_mut_slice()[pos as usize..need].copy_from_slice(copy_slice);
            m.size = m.size.max(actual_end);
            m.mtime = now;
            m.ctime = now;
            unsafe {
                bindings::granfs_i_size_write(inode, m.size as i64);
                (*inode).i_blocks = stat_blocks_from_meta(m);
                bindings::granfs_inode_touch_mtime_ctime(inode);
            }
            gsb.wal.append(WalOp::SetInlineData {
                ino: gi.ino,
                data: &m.inline_data.as_slice()[..m.size as usize],
                size: m.size,
                mtime: now,
            })?;
            Ok(copied)
        });
        match wres {
            Ok(usize::MAX) => {
                // Promoted concurrently; fall through to extent path below.
            }
            Ok(copied) => {
                drop(q);
                unsafe {
                    (*iocb).ki_pos += copied as i64;
                    bindings::granfs_inode_unlock(inode);
                }
                if let Err(e) = gsb.post_mutation_flush() {
                    return e.to_errno() as isize;
                }
                return copied as isize;
            }
            Err(e) => {
                drop(q);
                unsafe { bindings::granfs_inode_unlock(inode) };
                return e.to_errno() as isize;
            }
        }
    }

    // Growing past INLINE_MAX_SIZE -> promote to extent and hand straight to Linux `iomap`!
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        if let Err(e) = unsafe { promote_inline_to_extent(inode, gsb, gi) } {
            drop(q);
            unsafe { bindings::granfs_inode_unlock(inode) };
            return e.to_errno() as isize;
        }
    }

    let ret = unsafe {
        let _ = bindings::granfs_file_modified(file);
        bindings::iomap_file_buffered_write(
            iocb,
            from,
            &GRANFS_IOMAP_OPS,
            ptr::null(),
            ptr::null_mut(),
        )
    };
    drop(q);
    unsafe { bindings::granfs_inode_unlock(inode) };
    if let Err(e) = gsb.post_mutation_flush() {
        if ret >= 0 {
            return e.to_errno() as isize;
        }
    }
    ret
}

unsafe extern "C" fn granfs_file_fsync(
    file: *mut bindings::file,
    start: bindings::loff_t,
    end: bindings::loff_t,
    _datasync: c_int,
) -> c_int {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };

    let is_inline = gi.is_inline_atomic.load(Ordering::Acquire);
    // Only flush page cache if extent-backed (inline files live purely in WAL!).
    if !is_inline {
        let rc = unsafe { bindings::granfs_file_write_and_wait_range(file, start, end) };
        if rc < 0 {
            return rc;
        }
    }

    // Group-commit sequential WAL `REQ_FUA` + coalesced `blkdev_issue_flush` for extent files!
    let seq = gsb.wal.current_seq();
    let res = if is_inline {
        gsb.wal.sync_to(seq)
    } else {
        gsb.wal.sync_extent_fsync(seq)
    };
    match res {
        Ok(()) => {
            gsb.reap_deferred(gsb.wal.durable_seq());
            0
        }
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_file_mmap(
    file: *mut bindings::file,
    vma: *mut bindings::vm_area_struct,
) -> c_int {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        let q = match gsb.begin_mutation() {
            Ok(q) => q,
            Err(e) => return e.to_errno(),
        };
        unsafe { bindings::granfs_inode_lock(inode) };
        let r = unsafe { promote_inline_to_extent(inode, gsb, gi) };
        unsafe { bindings::granfs_inode_unlock(inode) };
        let f_res = gsb.finish_mutation(q);
        if let Err(e) = r {
            return e.to_errno();
        }
        if let Err(e) = f_res {
            return e.to_errno();
        }
    }
    unsafe { bindings::generic_file_mmap(file, vma) }
}

unsafe extern "C" fn granfs_file_llseek(
    file: *mut bindings::file,
    offset: bindings::loff_t,
    whence: c_int,
) -> bindings::loff_t {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gi = unsafe { get_gi(inode) };
    if whence == bindings::SEEK_DATA as c_int || whence == bindings::SEEK_HOLE as c_int {
        if gi.read(|m| m.is_inline) {
            let sz = unsafe { bindings::granfs_i_size_read(inode) };
            if offset >= sz {
                return -(ENXIO.to_errno() as i64);
            }
            return if whence == bindings::SEEK_DATA as c_int {
                offset
            } else {
                sz
            };
        }
        let _ = unsafe { bindings::granfs_file_write_and_wait(file) };
        return if whence == bindings::SEEK_DATA as c_int {
            unsafe { bindings::iomap_seek_data(inode, offset, &GRANFS_IOMAP_OPS) }
        } else {
            unsafe { bindings::iomap_seek_hole(inode, offset, &GRANFS_IOMAP_OPS) }
        };
    }
    unsafe { bindings::generic_file_llseek(file, offset, whence) }
}

/// CoW-zero `[z_off_in_blk .. z_off_in_blk + z_len)` within a single mapped 4 KiB block at
/// `blk_start`, returning `(new_phys, new_crc_opt)` without touching existing extents yet (H2).
unsafe fn stage_cow_zero_block(
    gsb: &GranfsSb,
    gi: &GranfsInode,
    blk_start: u64,
    z_off_in_blk: usize,
    z_len: usize,
) -> Result<Option<(u64, Option<u32>)>> {
    let blk_idx = (blk_start / BLOCK_SIZE_U64) as usize;
    let mapped = gi.read(|m| {
        m.extents.find_covering(blk_start).map(|(_, ext)| {
            let rel = (blk_start - ext.logical_offset) / BLOCK_SIZE_U64;
            (ext.phys_block + rel, m.get_block_crc(blk_idx))
        })
    });
    let (old_phys, exp_crc) = match mapped {
        Some(v) => v,
        None => return Ok(None),
    };

    let mut buf = VmallocBuf::new_zeroed(BLOCK_SIZE_USIZE)?;
    let rc = unsafe {
        bindings::granfs_bdev_read(
            gsb.bdev,
            old_phys * BLOCK_SIZE_U64,
            buf.as_mut_ptr().cast(),
            BLOCK_SIZE_USIZE,
        )
    };
    if rc < 0 {
        return Err(Error::from_errno(rc));
    }
    if gsb.checksum_enabled.load(Ordering::Relaxed) {
        if let Some(exp) = exp_crc {
            let actual = nonzero_crc(hw_crc32c(buf.as_slice()));
            if actual != exp {
                return Err(EIO);
            }
        }
    }
    let end = (z_off_in_blk + z_len).min(BLOCK_SIZE_USIZE);
    if z_off_in_blk < end {
        buf.as_mut_slice()[z_off_in_blk..end].fill(0);
    }

    let new_phys =
        gsb.allocator
            .alloc_contiguous_with_reclaim(gi.ino, 1, &gsb.wal, gsb.discard_bdev())?;
    let new_crc = if gsb.checksum_enabled.load(Ordering::Relaxed) {
        Some(nonzero_crc(hw_crc32c(buf.as_slice())))
    } else {
        None
    };
    let wrc = unsafe {
        bindings::granfs_bdev_write(
            gsb.bdev,
            new_phys * BLOCK_SIZE_U64,
            buf.as_ptr().cast(),
            BLOCK_SIZE_USIZE,
            false,
        )
    };
    if wrc < 0 {
        let _ = gsb.allocator.dec_ref(new_phys, 1);
        return Err(Error::from_errno(wrc));
    }
    gsb.wal.note_data_write();
    Ok(Some((new_phys, new_crc)))
}

unsafe extern "C" fn granfs_file_fallocate(
    file: *mut bindings::file,
    mode: c_int,
    offset: bindings::loff_t,
    len: bindings::loff_t,
) -> c_long {
    if offset < 0 || len <= 0 {
        return -(EINVAL.to_errno() as c_long);
    }
    let supported_flags = (bindings::FALLOC_FL_KEEP_SIZE
        | bindings::FALLOC_FL_PUNCH_HOLE
        | bindings::FALLOC_FL_ZERO_RANGE) as c_int;
    if (mode & !supported_flags) != 0 {
        return -(bindings::EOPNOTSUPP as c_long);
    }
    let keep_size = (mode & (bindings::FALLOC_FL_KEEP_SIZE as c_int)) != 0;
    let punch = (mode & (bindings::FALLOC_FL_PUNCH_HOLE as c_int)) != 0;
    let zero = (mode & (bindings::FALLOC_FL_ZERO_RANGE as c_int)) != 0;
    if punch && (zero || !keep_size) {
        return -(bindings::EOPNOTSUPP as c_long);
    }

    let end = match (offset as u64).checked_add(len as u64) {
        Some(v) => v,
        None => return -(EFBIG.to_errno() as c_long),
    };
    let max_bytes = unsafe { bindings::granfs_max_lfs_filesize() as u64 };
    if end > max_bytes {
        return -(EFBIG.to_errno() as c_long);
    }

    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };

    unsafe {
        bindings::granfs_inode_lock(inode);
        bindings::granfs_inode_dio_wait(inode);
    }
    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => {
            unsafe { bindings::granfs_inode_unlock(inode) };
            return e.to_errno() as c_long;
        }
    };
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        if let Err(e) = unsafe { promote_inline_to_extent(inode, gsb, gi) } {
            drop(q);
            unsafe { bindings::granfs_inode_unlock(inode) };
            let _ = gsb.post_mutation_flush();
            return e.to_errno() as c_long;
        }
    }

    let start_off = offset as u64;
    let res: Result = if punch || zero {
        let old_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let eff_end = if punch || keep_size {
            end.min(old_sz)
        } else {
            end
        };
        if start_off >= eff_end {
            Ok(())
        } else {
            let flush_end = (eff_end.saturating_sub(1)) as i64;
            let rc = unsafe {
                bindings::granfs_file_write_and_wait_range(file, offset, flush_end)
            };
            if rc < 0 {
                Err(Error::from_errno(rc))
            } else {
                // CoW-zero unaligned head/tail edge blocks before mutating metadata (M3/H2/H3).
                let head_blk = align_down_u64(start_off, BLOCK_SIZE_U64);
                let tail_blk = align_down_u64(eff_end, BLOCK_SIZE_U64);
                let mut staged: KVec<(u64, u64, Option<u32>)> = KVec::new();

                let stage_res = (|| -> Result {
                    if head_blk == tail_blk && (start_off != head_blk || eff_end != head_blk + BLOCK_SIZE_U64) {
                        let z_off = (start_off - head_blk) as usize;
                        let z_len = (eff_end - start_off) as usize;
                        if let Some((np, nc)) =
                            unsafe { stage_cow_zero_block(gsb, gi, head_blk, z_off, z_len)? }
                        {
                            staged.push((head_blk, np, nc), GFP_KERNEL)?;
                        }
                    } else {
                        if start_off > head_blk {
                            let z_off = (start_off - head_blk) as usize;
                            let z_len = BLOCK_SIZE_USIZE - z_off;
                            if let Some((np, nc)) =
                                unsafe { stage_cow_zero_block(gsb, gi, head_blk, z_off, z_len)? }
                            {
                                staged.push((head_blk, np, nc), GFP_KERNEL)?;
                            }
                        }
                        if eff_end > tail_blk {
                            let z_len = (eff_end - tail_blk) as usize;
                            if let Some((np, nc)) =
                                unsafe { stage_cow_zero_block(gsb, gi, tail_blk, 0, z_len)? }
                            {
                                staged.push((tail_blk, np, nc), GFP_KERNEL)?;
                            }
                        }
                    }
                    Ok(())
                })();

                if let Err(e) = stage_res {
                    for &(_, np, _) in staged.iter() {
                        let _ = gsb.allocator.dec_ref(np, 1);
                    }
                    Err(e)
                } else {
                    let mid_s = align_up_u64(start_off, BLOCK_SIZE_U64);
                    let mid_e = align_down_u64(eff_end, BLOCK_SIZE_U64);
                    let new_sz = if zero && !keep_size && end > old_sz {
                        end
                    } else {
                        old_sz
                    };
                    let now = Timestamp::now();
                    let mut old_freed: KVec<(u64, u64)> = KVec::new();

                    let meta_res = gi.write(|m| -> Result {
                        for &(eblk, _np, ecrc) in staged.iter() {
                            if let Some(c) = ecrc {
                                m.set_block_crc((eblk / BLOCK_SIZE_U64) as usize, c)?;
                            }
                        }
                        if mid_e > mid_s {
                            m.extents.splice_range_collect(
                                mid_s,
                                mid_e,
                                None,
                                Some(&mut old_freed),
                            )?;
                            let s_blk = (mid_s / BLOCK_SIZE_U64) as usize;
                            let n_blk = ((mid_e - mid_s) / BLOCK_SIZE_U64) as usize;
                            m.clear_block_crc_range(s_blk, n_blk);
                        }
                        for &(eblk, np, _ecrc) in staged.iter() {
                            m.extents.splice_range_collect(
                                eblk,
                                eblk + BLOCK_SIZE_U64,
                                Some(Extent {
                                    logical_offset: eblk,
                                    logical_len: BLOCK_SIZE_U64,
                                    phys_block: np,
                                    phys_blocks: 1,
                                }),
                                Some(&mut old_freed),
                            )?;
                        }
                        if new_sz > m.size {
                            m.size = new_sz;
                        }
                        m.mtime = now;
                        m.ctime = now;
                        unsafe {
                            if new_sz != old_sz {
                                bindings::granfs_i_size_write(inode, new_sz as i64);
                            }
                            (*inode).i_blocks = stat_blocks_from_meta(m);
                        }
                        Ok(())
                    });

                    if let Err(e) = meta_res {
                        for &(_, np, _) in staged.iter() {
                            let _ = gsb.allocator.dec_ref(np, 1);
                        }
                        Err(e)
                    } else {
                        unsafe {
                            bindings::granfs_truncate_pagecache_range(
                                inode,
                                start_off as i64,
                                eff_end.saturating_sub(1) as i64,
                            );
                        }
                        let wal_res = (|| -> Result {
                            gsb.wal.append(WalOp::PunchOrZero {
                                ino: gi.ino,
                                start: start_off,
                                end: eff_end,
                                new_size: new_sz,
                                mtime: now,
                            })?;
                            for &(eblk, np, ecrc) in staged.iter() {
                                gsb.wal.append(WalOp::AddExtent {
                                    ino: gi.ino,
                                    logical_offset: eblk,
                                    logical_len: BLOCK_SIZE_U64,
                                    phys_block: np,
                                    phys_blocks: 1,
                                    size: new_sz,
                                    mtime: now,
                                })?;
                                if let Some(c) = ecrc {
                                    let arr = [c];
                                    gsb.wal.append(WalOp::SetBlockCrcs {
                                        ino: gi.ino,
                                        start_blk: eblk / BLOCK_SIZE_U64,
                                        crcs: &arr,
                                    })?;
                                }
                            }
                            let wal_seq = gsb.wal.current_seq();
                            gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)
                        })();
                        wal_res
                    }
                }
            }
        }
    } else {
        // Secure preallocation: allocate missing extents and zero via `blkdev_issue_zeroout`.
        // Keep `size: cur_sz` in WAL until all chunks succeed so ENOSPC leaves `i_size` intact (H3).
        let cur_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let mut cur = align_down_u64(start_off, BLOCK_SIZE_U64);
        let blk_end = align_up_u64(end, BLOCK_SIZE_U64);
        let now = Timestamp::now();
        let mut alloc_err: Result = Ok(());
        while cur < blk_end {
            let hole_len = gi.read(|m| {
                if let Some((_, ext)) = m.extents.find_covering(cur) {
                    (false, (ext.logical_offset + ext.logical_len - cur).min(blk_end - cur))
                } else {
                    let next_off = m
                        .extents
                        .next_extent_after(cur)
                        .map(|e| e.logical_offset)
                        .unwrap_or(blk_end);
                    (true, (next_off.min(blk_end) - cur).min(4 * 1024 * 1024))
                }
            });
            if !hole_len.0 {
                cur += hole_len.1;
                continue;
            }
            let blks = (hole_len.1 / BLOCK_SIZE_U64).max(1);
            match gsb.allocator.alloc_contiguous_with_reclaim(
                gi.ino,
                blks,
                &gsb.wal,
                gsb.discard_bdev(),
            ) {
                Ok(pblk) => {
                    let zrc = unsafe {
                        bindings::granfs_bdev_zeroout(
                            gsb.bdev,
                            pblk * BLOCK_SIZE_U64,
                            blks * BLOCK_SIZE_U64,
                        )
                    };
                    if zrc < 0 {
                        let _ = gsb.allocator.dec_ref(pblk, blks);
                        alloc_err = Err(Error::from_errno(zrc));
                        break;
                    }
                    gsb.wal.note_data_write();
                    let alen = blks * BLOCK_SIZE_U64;
                    let ins = gi.write(|m| -> Result {
                        m.extents.insert_merged(Extent {
                            logical_offset: cur,
                            logical_len: alen,
                            phys_block: pblk,
                            phys_blocks: blks,
                        })?;
                        unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
                        Ok(())
                    });
                    if let Err(e) = ins {
                        let _ = gsb.allocator.dec_ref(pblk, blks);
                        alloc_err = Err(e);
                        break;
                    }
                    if let Err(e) = gsb.wal.append(WalOp::AddExtent {
                        ino: gi.ino,
                        logical_offset: cur,
                        logical_len: alen,
                        phys_block: pblk,
                        phys_blocks: blks,
                        size: cur_sz,
                        mtime: now,
                    }) {
                        alloc_err = Err(e);
                        break;
                    }
                    cur += alen;
                }
                Err(e) => {
                    alloc_err = Err(e);
                    break;
                }
            }
        }
        if alloc_err.is_ok() && !keep_size && end > cur_sz {
            gi.write(|m| {
                m.size = end;
                m.mtime = now;
                m.ctime = now;
            });
            unsafe { bindings::granfs_i_size_write(inode, end as i64) };
            alloc_err = gsb
                .wal
                .append(WalOp::Truncate {
                    ino: gi.ino,
                    new_size: end,
                    mtime: now,
                })
                .map(|_| ());
        }
        alloc_err
    };
    drop(q);
    unsafe { bindings::granfs_inode_unlock(inode) };
    let fin = gsb.post_mutation_flush();
    match res.and(fin) {
        Ok(()) => 0,
        Err(e) => e.to_errno() as c_long,
    }
}

/// Instant **O(1) Kernel CoW Reflink** (`FICLONE` & `copy_file_range`)!
unsafe extern "C" fn granfs_remap_file_range(
    file_in: *mut bindings::file,
    pos_in: bindings::loff_t,
    file_out: *mut bindings::file,
    pos_out: bindings::loff_t,
    len: bindings::loff_t,
    remap_flags: c_uint,
) -> bindings::loff_t {
    if (remap_flags & !(bindings::REMAP_FILE_ADVISORY | bindings::REMAP_FILE_CAN_SHORTEN)) != 0 {
        return -(EINVAL.to_errno() as i64);
    }
    let ino_in = unsafe { bindings::granfs_file_inode(file_in) };
    let ino_out = unsafe { bindings::granfs_file_inode(file_out) };
    if (*unsafe { &*ino_in }).i_sb != (*unsafe { &*ino_out }).i_sb {
        return -(EXDEV.to_errno() as i64);
    }

    let gsb = unsafe { get_gsb((*ino_in).i_sb) };
    let gi_in = unsafe { get_gi(ino_in) };
    let gi_out = unsafe { get_gi(ino_out) };

    // Lock in ascending address order and drain in-flight DIO BEFORE `begin_mutation()` (H6).
    unsafe {
        if ino_in == ino_out {
            bindings::granfs_inode_lock(ino_in);
            bindings::granfs_inode_dio_wait(ino_in);
        } else if (ino_in as usize) < (ino_out as usize) {
            bindings::granfs_inode_lock(ino_in);
            bindings::granfs_inode_lock(ino_out);
            bindings::granfs_inode_dio_wait(ino_in);
            bindings::granfs_inode_dio_wait(ino_out);
        } else {
            bindings::granfs_inode_lock(ino_out);
            bindings::granfs_inode_lock(ino_in);
            bindings::granfs_inode_dio_wait(ino_out);
            bindings::granfs_inode_dio_wait(ino_in);
        }
    }

    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => {
            unsafe {
                if ino_in == ino_out {
                    bindings::granfs_inode_unlock(ino_in);
                } else {
                    bindings::granfs_inode_unlock(ino_in);
                    bindings::granfs_inode_unlock(ino_out);
                }
            }
            return e.to_errno() as i64;
        }
    };

    let mut req_len = len;
    let res: Result<i64> = (|| -> Result<i64> {
        let rc = unsafe {
            bindings::granfs_vfs_remap_file_range_prep(
                file_in,
                pos_in,
                file_out,
                pos_out,
                &mut req_len,
                remap_flags,
            )
        };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }
        if req_len == 0 {
            return Ok(0);
        }

        // Prevent partial-block destination clobbering (`H4`): shorten if allowed, or reject
        // unaligned non-EOF remap ranges that would erase trailing bytes in the dest block.
        let start_out = pos_out as u64;
        let dst_size = unsafe { bindings::granfs_i_size_read(ino_out) as u64 };
        if (req_len as u64) % BLOCK_SIZE_U64 != 0 && start_out + (req_len as u64) < dst_size {
            if (remap_flags & bindings::REMAP_FILE_CAN_SHORTEN) != 0 {
                req_len = align_down_u64(req_len as u64, BLOCK_SIZE_U64) as i64;
                if req_len == 0 {
                    return Ok(0);
                }
            } else {
                return Err(EINVAL);
            }
        }

        // Promote inline source/dest if cloning via extents
        if gi_in.read(|m| m.is_inline) {
            unsafe { promote_inline_to_extent(ino_in, gsb, gi_in)? };
        }
        if gi_out.read(|m| m.is_inline) {
            unsafe { promote_inline_to_extent(ino_out, gsb, gi_out)? };
        }

        // Ensure dirty pages hit disk before sharing extents (`H2`/`M6`).
        let rc = unsafe { bindings::granfs_file_write_and_wait(file_in) };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }
        if ino_out != ino_in {
            let rc_out = unsafe { bindings::granfs_file_write_and_wait(file_out) };
            if rc_out < 0 {
                return Err(Error::from_errno(rc_out));
            }
        }

        let start_in = pos_in as u64;
        let end_in = start_in + (req_len as u64);
        let end_out = align_up_u64(start_out + (req_len as u64), BLOCK_SIZE_U64);

        let mut cloned: KVec<Extent> = KVec::new();
        let mut cloned_crcs: KVec<u32> = KVec::new();
        let snap_res = gi_in.read(|m| -> Result {
            for ext in m.extents.iter() {
                let es = ext.logical_offset;
                let ee = es + ext.logical_len;
                if ee <= start_in || es >= end_in {
                    continue;
                }
                let ov_s = align_down_u64(start_in.max(es), BLOCK_SIZE_U64);
                let ov_e = align_up_u64(end_in.min(ee), BLOCK_SIZE_U64).min(ee);
                if ov_e > ov_s {
                    let skip = (ov_s - es) / BLOCK_SIZE_U64;
                    let blks = (ov_e - ov_s) / BLOCK_SIZE_U64;
                    gsb.allocator.inc_ref(ext.phys_block + skip, blks)?;
                    if cloned
                        .push(
                            Extent {
                                logical_offset: start_out + (ov_s - start_in),
                                logical_len: blks * BLOCK_SIZE_U64,
                                phys_block: ext.phys_block + skip,
                                phys_blocks: blks,
                            },
                            GFP_KERNEL,
                        )
                        .is_err()
                    {
                        let _ = gsb.allocator.dec_ref(ext.phys_block + skip, blks);
                        return Err(ENOMEM);
                    }
                }
            }
            if !m.block_crcs.is_empty() {
                let in_s_blk = (start_in / BLOCK_SIZE_U64) as usize;
                let n_blk =
                    ((align_up_u64(req_len as u64, BLOCK_SIZE_U64)) / BLOCK_SIZE_U64) as usize;
                let avail = m.block_crcs.len().saturating_sub(in_s_blk).min(n_blk);
                if avail > 0 {
                    cloned_crcs
                        .extend_from_slice(&m.block_crcs.as_slice()[in_s_blk..in_s_blk + avail], GFP_KERNEL)?;
                }
            }
            Ok(())
        });
        if let Err(e) = snap_res {
            for &ext in cloned.iter() {
                let _ = gsb.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
            }
            return Err(e);
        }

        let now = Timestamp::now();
        let mut old_freed: KVec<(u64, u64)> = KVec::new();
        let apply_res = gi_out.write(|m| -> Result<u64> {
            let out_s_blk = (start_out / BLOCK_SIZE_U64) as usize;
            if !cloned_crcs.is_empty() {
                m.set_block_crc_range(out_s_blk, cloned_crcs.as_slice())?;
            }
            m.extents
                .splice_range_collect(start_out, end_out, None, Some(&mut old_freed))?;
            for &ext in cloned.iter() {
                m.extents.insert_merged(ext)?;
            }
            if !cloned.is_empty() {
                gi_in.has_shared_extents.store(true, Ordering::Release);
                gi_out.has_shared_extents.store(true, Ordering::Release);
            }
            let new_sz = m.size.max(start_out + (req_len as u64));
            m.size = new_sz;
            m.mtime = now;
            m.ctime = now;
            unsafe {
                bindings::granfs_i_size_write(ino_out, new_sz as i64);
                (*ino_out).i_blocks = stat_blocks_from_meta(m);
                bindings::granfs_inode_touch_mtime_ctime(ino_out);
            }
            Ok(new_sz)
        });
        let new_sz = match apply_res {
            Ok(s) => s,
            Err(e) => {
                for &ext in cloned.iter() {
                    let _ = gsb.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                }
                return Err(e);
            }
        };

        let _ = unsafe { bindings::granfs_invalidate_inode_pages2((*ino_out).i_mapping) };
        gsb.wal.append(WalOp::PunchOrZero {
            ino: gi_out.ino,
            start: start_out,
            end: end_out,
            new_size: new_sz,
            mtime: now,
        })?;
        for &ext in cloned.iter() {
            gsb.wal.append(WalOp::AddExtent {
                ino: gi_out.ino,
                logical_offset: ext.logical_offset,
                logical_len: ext.logical_len,
                phys_block: ext.phys_block,
                phys_blocks: ext.phys_blocks,
                size: new_sz,
                mtime: now,
            })?;
        }
        if !cloned_crcs.is_empty() {
            gsb.wal.append(WalOp::SetBlockCrcs {
                ino: gi_out.ino,
                start_blk: start_out / BLOCK_SIZE_U64,
                crcs: cloned_crcs.as_slice(),
            })?;
        }
        let wal_seq = gsb.wal.current_seq();
        gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)?;
        gsb.reflinks.fetch_add(1, Ordering::Relaxed);
        Ok(req_len)
    })();

    drop(q);
    unsafe {
        if ino_in == ino_out {
            bindings::granfs_inode_unlock(ino_in);
        } else {
            bindings::granfs_inode_unlock(ino_in);
            bindings::granfs_inode_unlock(ino_out);
        }
    }
    let fin = gsb.post_mutation_flush();
    match res {
        Ok(n) => {
            if let Err(e) = fin {
                e.to_errno() as i64
            } else {
                n
            }
        }
        Err(e) => e.to_errno() as i64,
    }
}

unsafe extern "C" fn granfs_copy_file_range(
    file_in: *mut bindings::file,
    pos_in: bindings::loff_t,
    file_out: *mut bindings::file,
    pos_out: bindings::loff_t,
    len: usize,
    _flags: c_uint,
) -> isize {
    let aligned_prefix = align_down_u64(len as u64, BLOCK_SIZE_U64) as usize;
    if aligned_prefix > 0
        && (pos_in as u64) % BLOCK_SIZE_U64 == 0
        && (pos_out as u64) % BLOCK_SIZE_U64 == 0
    {
        let cloned = unsafe {
            granfs_remap_file_range(
                file_in,
                pos_in,
                file_out,
                pos_out,
                aligned_prefix as i64,
                bindings::REMAP_FILE_CAN_SHORTEN,
            )
        };
        if cloned > 0 {
            let done = cloned as usize;
            let rem = len.saturating_sub(done);
            if rem == 0 {
                return done as isize;
            }
            let tail = unsafe {
                bindings::granfs_splice_copy_file_range(
                    file_in,
                    pos_in + cloned,
                    file_out,
                    pos_out + cloned,
                    rem,
                )
            };
            return if tail >= 0 {
                (done + (tail as usize)) as isize
            } else {
                done as isize
            };
        }
    }
    unsafe { bindings::granfs_splice_copy_file_range(file_in, pos_in, file_out, pos_out, len) }
}

unsafe extern "C" fn granfs_splice_read(
    in_file: *mut bindings::file,
    ppos: *mut bindings::loff_t,
    pipe: *mut bindings::pipe_inode_info,
    len: usize,
    flags: c_uint,
) -> isize {
    let inode = unsafe { bindings::granfs_file_inode(in_file) };
    let gi = unsafe { get_gi(inode) };
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        unsafe { bindings::copy_splice_read(in_file, ppos, pipe, len, flags) }
    } else {
        unsafe { bindings::filemap_splice_read(in_file, ppos, pipe, len, flags) }
    }
}

const GRANFS_FMODE_CAN_ODIRECT: u32 = 1 << 22;
const GRANFS_FMODE_NOWAIT: u32 = 1 << 27;
const GRANFS_FOP_BUFFER_RASYNC: u32 = 1 << 0;
const GRANFS_FOP_BUFFER_WASYNC: u32 = 1 << 1;
const GRANFS_FOP_DIO_PARALLEL_WRITE: u32 = 1 << 3;

unsafe extern "C" fn granfs_file_open(
    inode: *mut bindings::inode,
    file: *mut bindings::file,
) -> c_int {
    unsafe {
        (*file).f_mode |= GRANFS_FMODE_CAN_ODIRECT | GRANFS_FMODE_NOWAIT;
        bindings::generic_file_open(inode, file)
    }
}

unsafe extern "C" fn granfs_ioctl(
    file: *mut bindings::file,
    cmd: c_uint,
    arg: c_ulong,
) -> c_long {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let sb = unsafe { (*inode).i_sb };
    let gsb = unsafe { get_gsb(sb) };

    match cmd {
        GRANFS_FITRIM_IOCTL => {
            if !unsafe { bindings::granfs_capable_sys_admin() } {
                return -(EPERM.to_errno() as c_long);
            }
            if unsafe { bindings::granfs_sb_rdonly(sb) } {
                return -(EROFS.to_errno() as c_long);
            }
            let mut range: bindings::fstrim_range = unsafe { core::mem::zeroed() };
            let rem = unsafe {
                bindings::granfs_copy_from_user(
                    (&mut range as *mut bindings::fstrim_range).cast(),
                    arg as *const c_void,
                    core::mem::size_of::<bindings::fstrim_range>(),
                )
            };
            if rem != 0 {
                return -(EFAULT.to_errno() as c_long);
            }
            match gsb
                .allocator
                .trim_free_extents(gsb.bdev, range.start, range.len, range.minlen)
            {
                Ok(trimmed) => {
                    range.len = trimmed;
                    let rem2 = unsafe {
                        bindings::granfs_copy_to_user(
                            arg as *mut c_void,
                            (&range as *const bindings::fstrim_range).cast(),
                            core::mem::size_of::<bindings::fstrim_range>(),
                        )
                    };
                    if rem2 != 0 {
                        -(EFAULT.to_errno() as c_long)
                    } else {
                        0
                    }
                }
                Err(e) => e.to_errno() as c_long,
            }
        }
        GRANFS_FS_IOC_GETVERSION => {
            let gen: c_long = unsafe { (*inode).i_generation as c_long };
            let rem = unsafe {
                bindings::granfs_copy_to_user(
                    arg as *mut c_void,
                    (&gen as *const c_long).cast(),
                    core::mem::size_of::<c_long>(),
                )
            };
            if rem != 0 {
                -(EFAULT.to_errno() as c_long)
            } else {
                0
            }
        }
        _ => -(ENOTTY.to_errno() as c_long),
    }
}

static GRANFS_FILE_FOPS: SyncFops = SyncFops({
    let mut f: bindings::file_operations = unsafe { core::mem::zeroed() };
    f.open = Some(granfs_file_open);
    f.llseek = Some(granfs_file_llseek);
    f.read_iter = Some(granfs_file_read_iter);
    f.write_iter = Some(granfs_file_write_iter);
    f.unlocked_ioctl = Some(granfs_ioctl);
    f.mmap = Some(granfs_file_mmap);
    f.fsync = Some(granfs_file_fsync);
    f.fallocate = Some(granfs_file_fallocate);
    f.remap_file_range = Some(granfs_remap_file_range);
    f.copy_file_range = Some(granfs_copy_file_range);
    f.splice_read = Some(granfs_splice_read);
    f.splice_write = Some(bindings::iter_file_splice_write);
    f.fop_flags =
        GRANFS_FOP_BUFFER_RASYNC | GRANFS_FOP_BUFFER_WASYNC | GRANFS_FOP_DIO_PARALLEL_WRITE;
    f
});

// ---- Virtual `.granfs/ctl`, `.granfs/stats`, and Snapshot File Operations ----

unsafe extern "C" fn granfs_virtual_read_iter(
    iocb: *mut bindings::kiocb,
    to: *mut bindings::iov_iter,
) -> isize {
    let file = unsafe { (*iocb).ki_filp };
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let ino = unsafe { (*inode).i_ino as u64 };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let pos = unsafe { (*iocb).ki_pos as usize };
    let count = unsafe { bindings::granfs_iov_iter_count(to) };

    if ino == VIRTUAL_STATS_INO {
        let msg = b"GRANFS (Granola Filesystem) Kernel Module v1 (iomap + inline + WAL + CoW)\n";
        if pos >= msg.len() {
            return 0;
        }
        let n = (msg.len() - pos).min(count);
        let copied = unsafe { bindings::granfs_copy_to_iter(msg.as_ptr().add(pos).cast(), n, to) };
        unsafe { (*iocb).ki_pos += copied as i64 };
        return copied as isize;
    }

    if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
        unsafe { bindings::granfs_rwsem_down_read(gsb.snap_lock.get()) };
        let res = (|| -> isize {
            for snap in unsafe { (*gsb.snapshots.get()).iter() } {
                if snap.id == snap_id {
                    if let Some(se) = snap.find(orig_ino) {
                        if (pos as u64) >= se.size {
                            return 0;
                        }
                        let want = ((se.size - pos as u64) as usize).min(count);
                        if se.is_inline {
                            let avail = se.inline_data.len().saturating_sub(pos).min(want);
                            let c = unsafe {
                                bindings::granfs_copy_to_iter(
                                    se.inline_data.as_ptr().add(pos).cast(),
                                    avail,
                                    to,
                                )
                            };
                            unsafe { (*iocb).ki_pos += c as i64 };
                            return c as isize;
                        } else if let Some((_, ext)) = se.extents.find_covering(pos as u64) {
                            let rel = (pos as u64 - ext.logical_offset) as usize;
                            let take = ((ext.logical_len as usize) - rel).min(want).min(65536);
                            let blk_off = rel / BLOCK_SIZE_USIZE;
                            let inner = rel % BLOCK_SIZE_USIZE;
                            let nblks = (inner + take + BLOCK_SIZE_USIZE - 1) / BLOCK_SIZE_USIZE;
                            let Ok(mut buf) = VmallocBuf::new_zeroed(nblks * BLOCK_SIZE_USIZE) else {
                                return -(ENOMEM.to_errno() as isize);
                            };
                            let rc = unsafe {
                                bindings::granfs_bdev_read(
                                    gsb.bdev,
                                    (ext.phys_block + blk_off as u64) * BLOCK_SIZE_U64,
                                    buf.as_mut_ptr().cast(),
                                    nblks * BLOCK_SIZE_USIZE,
                                )
                            };
                            if rc < 0 {
                                return rc as isize;
                            }
                            let c = unsafe {
                                bindings::granfs_copy_to_iter(
                                    buf.as_ptr().add(inner).cast(),
                                    take,
                                    to,
                                )
                            };
                            unsafe { (*iocb).ki_pos += c as i64 };
                            return c as isize;
                        }
                        return 0;
                    }
                }
            }
            -(ENOENT.to_errno() as isize)
        })();
        unsafe { bindings::granfs_rwsem_up_read(gsb.snap_lock.get()) };
        return res;
    }

    0
}

unsafe extern "C" fn granfs_virtual_write_iter(
    iocb: *mut bindings::kiocb,
    from: *mut bindings::iov_iter,
) -> isize {
    let file = unsafe { (*iocb).ki_filp };
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let sb = unsafe { (*inode).i_sb };
    if unsafe { (*inode).i_ino as u64 } != VIRTUAL_CTL_INO {
        return -(EROFS.to_errno() as isize);
    }
    // Defense-in-depth: require CAP_SYS_ADMIN and a read-write mount for `.granfs/ctl`!
    if !unsafe { bindings::granfs_capable_sys_admin() } {
        return -(EPERM.to_errno() as isize);
    }
    if unsafe { bindings::granfs_sb_rdonly(sb) } {
        return -(EROFS.to_errno() as isize);
    }
    let gsb = unsafe { get_gsb(sb) };
    let count = unsafe { bindings::granfs_iov_iter_count(from) }.min(512);
    let mut buf = [0u8; 512];
    let copied = unsafe { bindings::granfs_copy_from_iter(buf.as_mut_ptr().cast(), count, from) };
    let Ok(cmd) = core::str::from_utf8(&buf[..copied]) else {
        return -(EINVAL.to_errno() as isize);
    };
    let mut parts = cmd.trim().split_whitespace();
    let res = match (parts.next(), parts.next(), parts.next()) {
        (Some("snapshot"), Some("create"), Some(name)) => gsb.create_snapshot(name.as_bytes()),
        (Some("checkpoint"), None, None) => gsb.write_checkpoint(),
        _ => Err(EINVAL),
    };
    match res {
        Ok(()) => copied as isize,
        Err(e) => e.to_errno() as isize,
    }
}

static GRANFS_VIRTUAL_FOPS: SyncFops = SyncFops({
    let mut f: bindings::file_operations = unsafe { core::mem::zeroed() };
    f.llseek = Some(bindings::generic_file_llseek);
    f.read_iter = Some(granfs_virtual_read_iter);
    f.write_iter = Some(granfs_virtual_write_iter);
    f.splice_read = Some(bindings::copy_splice_read);
    f
});

// =============================================================================
// Directory Operations & Inode Operations
// =============================================================================

#[inline]
unsafe fn dentry_name_slice<'a>(dentry: *mut bindings::dentry) -> &'a [u8] {
    unsafe {
        let mut len: c_uint = 0;
        let ptr = bindings::granfs_dentry_name(dentry, &mut len);
        core::slice::from_raw_parts(ptr, len as usize)
    }
}

unsafe extern "C" fn granfs_lookup(
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
    _flags: c_uint,
) -> *mut bindings::dentry {
    let sb = unsafe { (*dir).i_sb };
    let dir_ino = unsafe { (*dir).i_ino as u64 };
    let name = unsafe { dentry_name_slice(dentry) };

    // Virtual `.granfs` control hierarchy
    if dir_ino == ROOT_INO && name == b".granfs" {
        let v = unsafe { granfs_iget(sb, VIRTUAL_GRANFS_DIR_INO) };
        return unsafe { bindings::d_splice_alias(v, dentry) };
    }
    if dir_ino == VIRTUAL_GRANFS_DIR_INO {
        let target = match name {
            b"stats" => Some(VIRTUAL_STATS_INO),
            b"snapshots" => Some(VIRTUAL_SNAPSHOTS_DIR_INO),
            b"ctl" => Some(VIRTUAL_CTL_INO),
            _ => None,
        };
        if let Some(t) = target {
            let v = unsafe { granfs_iget(sb, t) };
            return unsafe { bindings::d_splice_alias(v, dentry) };
        }
        unsafe { bindings::d_add(dentry, ptr::null_mut()) };
        return ptr::null_mut();
    }
    if dir_ino == VIRTUAL_SNAPSHOTS_DIR_INO {
        let gsb = unsafe { get_gsb(sb) };
        let mut snap_root: Option<u64> = None;
        unsafe {
            bindings::granfs_rwsem_down_read(gsb.snap_lock.get());
            for snap in (*gsb.snapshots.get()).iter() {
                if snap.name.as_slice() == name {
                    snap_root = Some(encode_snap_ino(snap.id, ROOT_INO));
                    break;
                }
            }
            bindings::granfs_rwsem_up_read(gsb.snap_lock.get());
        }
        if let Some(sino) = snap_root {
            let v = unsafe { granfs_iget(sb, sino) };
            return unsafe { bindings::d_splice_alias(v, dentry) };
        }
        unsafe { bindings::d_add(dentry, ptr::null_mut()) };
        return ptr::null_mut();
    }
    if let Some((snap_id, orig_dir)) = decode_snap_ino(dir_ino) {
        let gsb = unsafe { get_gsb(sb) };
        let mut child_sino: Option<u64> = None;
        unsafe {
            bindings::granfs_rwsem_down_read(gsb.snap_lock.get());
            for snap in (*gsb.snapshots.get()).iter() {
                if snap.id == snap_id {
                    if let Some(se) = snap.find(orig_dir) {
                        if let Some(c) = se.dir.lookup(name) {
                            child_sino = Some(encode_snap_ino(snap_id, c));
                        }
                    }
                    break;
                }
            }
            bindings::granfs_rwsem_up_read(gsb.snap_lock.get());
        }
        if let Some(c) = child_sino {
            let v = unsafe { granfs_iget(sb, c) };
            return unsafe { bindings::d_splice_alias(v, dentry) };
        }
        unsafe { bindings::d_add(dentry, ptr::null_mut()) };
        return ptr::null_mut();
    }

    let gi = unsafe { get_gi(dir) };
    let child_ino = gi.read(|m| m.dir.lookup(name));
    if let Some(cino) = child_ino {
        let child = unsafe { granfs_iget(sb, cino) };
        return unsafe { bindings::d_splice_alias(child, dentry) };
    }
    unsafe { bindings::d_add(dentry, ptr::null_mut()) };
    ptr::null_mut()
}

fn granfs_store_inode_xattr(
    gsb: &GranfsSb,
    gi: &GranfsInode,
    full_name: &[u8],
    val_slice: &[u8],
) -> Result {
    if full_name.is_empty()
        || full_name.len() > MAX_XATTR_NAME_LEN
        || val_slice.len() > MAX_XATTR_VALUE_LEN
    {
        return Err(EINVAL);
    }
    gi.write(|m| -> Result {
        let existing = m
            .xattrs
            .iter()
            .position(|xa| xa.name.as_slice() == full_name);
        if existing.is_none() && m.xattrs.len() >= MAX_XATTRS_PER_INODE {
            return Err(ENOSPC);
        }
        let mut val_vec = KVec::with_capacity(val_slice.len(), GFP_KERNEL)?;
        val_vec.extend_from_slice(val_slice, GFP_KERNEL)?;
        if let Some(idx) = existing {
            m.xattrs[idx].value = val_vec;
        } else {
            let mut name_vec = KVec::with_capacity(full_name.len(), GFP_KERNEL)?;
            name_vec.extend_from_slice(full_name, GFP_KERNEL)?;
            m.xattrs.push(
                inode::XattrItem {
                    name: name_vec,
                    value: val_vec,
                },
                GFP_KERNEL,
            )?;
        }
        let _ = gsb.wal.append(WalOp::SetXattr {
            ino: gi.ino,
            name: full_name,
            value: val_slice,
        });
        Ok(())
    })
}

fn granfs_remove_inode_xattr(gsb: &GranfsSb, gi: &GranfsInode, full_name: &[u8]) {
    let removed = gi.write(|m| {
        if let Some(pos) = m.xattrs.iter().position(|xa| xa.name.as_slice() == full_name) {
            let _ = m.xattrs.remove(pos);
            true
        } else {
            false
        }
    });
    if removed {
        let _ = gsb.wal.append(WalOp::RemoveXattr {
            ino: gi.ino,
            name: full_name,
        });
    }
}

unsafe extern "C" fn granfs_initxattrs_cb(
    inode: *mut bindings::inode,
    xattr_array: *const bindings::xattr,
    _fs_data: *mut c_void,
) -> c_int {
    let sb = unsafe { (*inode).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    let gi = unsafe { get_gi(inode) };
    let mut cur = xattr_array;
    while !cur.is_null() && unsafe { !(*cur).name.is_null() } {
        let suffix = unsafe { core::ffi::CStr::from_ptr((*cur).name.cast()).to_bytes() };
        let val = unsafe {
            if (*cur).value.is_null() || (*cur).value_len == 0 {
                &[][..]
            } else {
                core::slice::from_raw_parts((*cur).value.cast::<u8>(), (*cur).value_len)
            }
        };
        let mut full = KVec::with_capacity(9 + suffix.len(), GFP_KERNEL).unwrap_or_default();
        if full.extend_from_slice(b"security.", GFP_KERNEL).is_err()
            || full.extend_from_slice(suffix, GFP_KERNEL).is_err()
        {
            return ENOMEM.to_errno();
        }
        if let Err(e) = granfs_store_inode_xattr(gsb, gi, full.as_slice(), val) {
            return e.to_errno();
        }
        cur = unsafe { cur.add(1) };
    }
    0
}

unsafe fn granfs_store_posix_acl_obj(
    gsb: &GranfsSb,
    gi: &GranfsInode,
    vfs_ino: *mut bindings::inode,
    acl_type: c_int,
    acl: *mut bindings::posix_acl,
) -> Result {
    let name = if acl_type == bindings::ACL_TYPE_ACCESS as c_int {
        XATTR_POSIX_ACL_ACCESS
    } else if acl_type == bindings::ACL_TYPE_DEFAULT as c_int {
        XATTR_POSIX_ACL_DEFAULT
    } else {
        return Err(EINVAL);
    };

    if acl.is_null() {
        granfs_remove_inode_xattr(gsb, gi, name);
        unsafe { bindings::granfs_forget_cached_acl(vfs_ino, acl_type) };
        return Ok(());
    }

    let need = unsafe { bindings::granfs_posix_acl_to_xattr(acl, ptr::null_mut(), 0) };
    if need < 0 {
        return Err(Error::from_errno(need));
    }
    let sz = need as usize;
    let mut buf = KVec::with_capacity(sz, GFP_KERNEL)?;
    buf.resize(sz, 0, GFP_KERNEL)?;
    let wrote = unsafe {
        bindings::granfs_posix_acl_to_xattr(acl, buf.as_mut_ptr().cast(), buf.len())
    };
    if wrote < 0 {
        return Err(Error::from_errno(wrote));
    }
    granfs_store_inode_xattr(gsb, gi, name, &buf.as_slice()[..wrote as usize])?;
    unsafe { bindings::granfs_set_cached_acl(vfs_ino, acl_type, acl) };
    Ok(())
}

unsafe fn granfs_create_common(
    idmap: *mut bindings::mnt_idmap,
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
    mut mode: bindings::umode_t,
    rdev: bindings::dev_t,
    sym_target: Option<&[u8]>,
    tmp_file: Option<*mut bindings::file>,
) -> Result {
    let sb = unsafe { (*dir).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    let dir_gi = unsafe { get_gi(dir) };
    gsb.check_inode_limit()?;
    if gsb.next_ino.load(Ordering::Relaxed) > format::MAX_REAL_INO {
        return Err(ENOSPC);
    }
    let q = gsb.begin_mutation()?;

    if let Some(target) = sym_target {
        if target.len() > MAX_SYMLINK_LEN {
            return Err(Error::from_errno(-(bindings::ENAMETOOLONG as c_int)));
        }
    }
    let name = if tmp_file.is_none() {
        let n = unsafe { dentry_name_slice(dentry) };
        validate_name(n)?;
        n
    } else {
        &[][..]
    };

    let is_dir = ((mode as u32) & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32);
    let is_sym = ((mode as u32) & (bindings::S_IFMT as u32)) == (bindings::S_IFLNK as u32);

    // Inherit POSIX default ACLs & adjust mode umask via Linux VFS helper!
    let mut default_acl: *mut bindings::posix_acl = ptr::null_mut();
    let mut access_acl: *mut bindings::posix_acl = ptr::null_mut();
    if !is_sym {
        let acl_rc = unsafe {
            bindings::granfs_posix_acl_create(dir, &mut mode, &mut default_acl, &mut access_acl)
        };
        if acl_rc < 0 {
            return Err(Error::from_errno(acl_rc));
        }
    }

    let ino = gsb.alloc_ino();
    let uid = unsafe { bindings::granfs_current_uid() };
    let gid = unsafe { bindings::granfs_current_gid() };
    let init_nlink = if is_dir { 2 } else { 1 };
    let child_gi = match GranfsInode::new_with_rdev(ino, mode as u32, uid, gid, init_nlink, rdev) {
        Ok(p) => p,
        Err(e) => {
            unsafe {
                if !default_acl.is_null() {
                    bindings::granfs_posix_acl_release(default_acl);
                }
                if !access_acl.is_null() {
                    bindings::granfs_posix_acl_release(access_acl);
                }
            }
            return Err(e);
        }
    };

    if let Some(target) = sym_target {
        unsafe {
            (*child_gi).write(|m| -> Result {
                m.symlink.extend_from_slice(target, GFP_KERNEL)?;
                m.size = target.len() as u64;
                Ok(())
            })?;
        }
    }

    let vfs_child = unsafe { bindings::new_inode(sb) };
    if vfs_child.is_null() {
        unsafe {
            GranfsInode::dec_ref(child_gi);
            if !default_acl.is_null() {
                bindings::granfs_posix_acl_release(default_acl);
            }
            if !access_acl.is_null() {
                bindings::granfs_posix_acl_release(access_acl);
            }
        }
        return Err(ENOMEM);
    }

    unsafe {
        (*vfs_child).i_ino = ino as c_ulong;
        bindings::granfs_inode_init_owner(idmap, vfs_child, dir, mode);
        bindings::granfs_inode_init_ts(vfs_child);
        populate_vfs_inode(sb, vfs_child, child_gi);
        // Ensure child_gi stores any setgid inheritance set by `inode_init_owner`.
        let effective_mode = (*vfs_child).i_mode as u32;
        let effective_gid = bindings::granfs_inode_gid(vfs_child);
        (*child_gi).write(|m| {
            m.mode = effective_mode;
            m.gid = effective_gid;
        });
        bindings::granfs_insert_inode_hash(vfs_child);
    }

    if let Err(e) = gsb.insert_inode(ino, child_gi) {
        unsafe {
            GranfsInode::dec_ref(child_gi);
            bindings::iput(vfs_child);
            if !default_acl.is_null() {
                bindings::granfs_posix_acl_release(default_acl);
            }
            if !access_acl.is_null() {
                bindings::granfs_posix_acl_release(access_acl);
            }
        }
        return Err(e);
    }

    if let Some(tf) = tmp_file {
        unsafe {
            if !default_acl.is_null() {
                let _ = granfs_store_posix_acl_obj(
                    gsb,
                    &*child_gi,
                    vfs_child,
                    bindings::ACL_TYPE_DEFAULT as c_int,
                    default_acl,
                );
                bindings::granfs_posix_acl_release(default_acl);
            }
            if !access_acl.is_null() {
                let _ = granfs_store_posix_acl_obj(
                    gsb,
                    &*child_gi,
                    vfs_child,
                    bindings::ACL_TYPE_ACCESS as c_int,
                    access_acl,
                );
                bindings::granfs_posix_acl_release(access_acl);
            }
            let _ = bindings::granfs_security_inode_init_security(
                vfs_child,
                dir,
                dentry,
                Some(granfs_initxattrs_cb),
                ptr::null_mut(),
            );
            bindings::granfs_d_tmpfile(tf, vfs_child);
            (*child_gi).write(|m| m.nlink = 0);
            GranfsInode::dec_ref(child_gi);
        }
        let now = Timestamp::now();
        gsb.wal.append(WalOp::CreateSpecial {
            ino,
            mode: unsafe { (*vfs_child).i_mode as u32 },
            uid,
            gid: unsafe { bindings::granfs_inode_gid(vfs_child) },
            nlink: 0,
            rdev,
            mtime: now,
        })?;
        return gsb.finish_mutation(q);
    }

    let dtype = GranfsInode::mode_to_dtype(mode as u32);
    let now = Timestamp::now();
    let dir_res = dir_gi.write(|m| -> Result {
        if m.dir.lookup(name).is_some() {
            return Err(EEXIST);
        }
        m.dir.insert(name, ino, dtype)?;
        if is_dir {
            m.nlink += 1;
            unsafe { bindings::granfs_inc_nlink(dir) };
        }
        m.mtime = now;
        m.ctime = now;
        Ok(())
    });

    if let Err(e) = dir_res {
        gsb.remove_inode(ino);
        unsafe {
            GranfsInode::dec_ref(child_gi);
            bindings::iput(vfs_child);
            if !default_acl.is_null() {
                bindings::granfs_posix_acl_release(default_acl);
            }
            if !access_acl.is_null() {
                bindings::granfs_posix_acl_release(access_acl);
            }
        }
        return Err(e);
    }

    let final_mode = unsafe { (*vfs_child).i_mode as u32 };
    let final_gid = unsafe { bindings::granfs_inode_gid(vfs_child) };
    if rdev != 0 {
        gsb.wal.append_batch(&[
            WalOp::CreateSpecial {
                ino,
                mode: final_mode,
                uid,
                gid: final_gid,
                nlink: init_nlink,
                rdev,
                mtime: now,
            },
            WalOp::DirInsert {
                dir_ino: dir_gi.ino,
                name,
                child_ino: ino,
                mtime: now,
            },
        ])?;
    } else if let Some(target) = sym_target {
        gsb.wal.append_batch(&[
            WalOp::CreateInode {
                ino,
                mode: final_mode,
                uid,
                gid: final_gid,
                nlink: init_nlink,
                size: target.len() as u64,
                mtime: now,
            },
            WalOp::SetSymlink { ino, target },
            WalOp::DirInsert {
                dir_ino: dir_gi.ino,
                name,
                child_ino: ino,
                mtime: now,
            },
        ])?;
    } else {
        gsb.wal.append_batch(&[
            WalOp::CreateInode {
                ino,
                mode: final_mode,
                uid,
                gid: final_gid,
                nlink: init_nlink,
                size: 0,
                mtime: now,
            },
            WalOp::DirInsert {
                dir_ino: dir_gi.ino,
                name,
                child_ino: ino,
                mtime: now,
            },
        ])?;
    }

    unsafe {
        if !default_acl.is_null() {
            let _ = granfs_store_posix_acl_obj(
                gsb,
                &*child_gi,
                vfs_child,
                bindings::ACL_TYPE_DEFAULT as c_int,
                default_acl,
            );
            bindings::granfs_posix_acl_release(default_acl);
        }
        if !access_acl.is_null() {
            let _ = granfs_store_posix_acl_obj(
                gsb,
                &*child_gi,
                vfs_child,
                bindings::ACL_TYPE_ACCESS as c_int,
                access_acl,
            );
            bindings::granfs_posix_acl_release(access_acl);
        }
        let sec_rc = bindings::granfs_security_inode_init_security(
            vfs_child,
            dir,
            dentry,
            Some(granfs_initxattrs_cb),
            ptr::null_mut(),
        );
        if sec_rc < 0 && sec_rc != -(bindings::EOPNOTSUPP as c_int) {
            pr_warn!("granfs: security_inode_init_security returned {}\n", sec_rc);
        }
        // Release our local creation ref (table + vfs_child each hold their own ref!)
        GranfsInode::dec_ref(child_gi);
        bindings::granfs_inode_touch_mtime_ctime(dir);
        bindings::d_instantiate(dentry, vfs_child);
    }

    gsb.finish_mutation(q)
}

unsafe extern "C" fn granfs_create(
    idmap: *mut bindings::mnt_idmap,
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
    mode: bindings::umode_t,
    _excl: bool,
) -> c_int {
    let reg_mode = (mode & 0o7777) | (bindings::S_IFREG as u16);
    match unsafe { granfs_create_common(idmap, dir, dentry, reg_mode, 0, None, None) } {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_mknod(
    idmap: *mut bindings::mnt_idmap,
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
    mode: bindings::umode_t,
    rdev: bindings::dev_t,
) -> c_int {
    match unsafe { granfs_create_common(idmap, dir, dentry, mode, rdev, None, None) } {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_tmpfile(
    idmap: *mut bindings::mnt_idmap,
    dir: *mut bindings::inode,
    file: *mut bindings::file,
    mode: bindings::umode_t,
) -> c_int {
    let reg_mode = (mode & 0o7777) | (bindings::S_IFREG as u16);
    let dentry = unsafe { (*file).__bindgen_anon_1.f_path.dentry };
    let rc = match unsafe { granfs_create_common(idmap, dir, dentry, reg_mode, 0, None, Some(file)) }
    {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    };
    unsafe { bindings::granfs_finish_open_simple(file, rc) }
}

unsafe extern "C" fn granfs_mkdir(
    idmap: *mut bindings::mnt_idmap,
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
    mode: bindings::umode_t,
) -> *mut bindings::dentry {
    let dir_mode = (mode & 0o7777) | (bindings::S_IFDIR as u16);
    match unsafe { granfs_create_common(idmap, dir, dentry, dir_mode, 0, None, None) } {
        Ok(()) => ptr::null_mut(),
        Err(e) => unsafe { bindings::granfs_err_ptr(e.to_errno() as c_long).cast() },
    }
}

unsafe extern "C" fn granfs_symlink(
    idmap: *mut bindings::mnt_idmap,
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
    symname: *const c_char,
) -> c_int {
    let target = unsafe { core::ffi::CStr::from_ptr(symname.cast()).to_bytes() };
    let mode = (bindings::S_IFLNK | 0o777) as u16;
    match unsafe { granfs_create_common(idmap, dir, dentry, mode, 0, Some(target), None) } {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_get_link(
    dentry: *mut bindings::dentry,
    inode: *mut bindings::inode,
    done: *mut bindings::delayed_call,
) -> *const c_char {
    if dentry.is_null() {
        return unsafe { bindings::granfs_err_ptr(-(bindings::ECHILD as c_long)).cast() };
    }
    if unsafe { (*inode).i_private.is_null() } {
        return unsafe { bindings::granfs_err_ptr(-(ENOENT.to_errno() as c_long)).cast() };
    }
    let gi = unsafe { get_gi(inode) };
    gi.read(|m| {
        if m.symlink.is_empty() {
            return cstr_ptr(c"");
        }
        let len = m.symlink.len();
        let buf = unsafe { bindings::granfs_kmalloc(len + 1) } as *mut u8;
        if buf.is_null() {
            return unsafe { bindings::granfs_err_ptr(-(ENOMEM.to_errno() as c_long)).cast() };
        }
        unsafe {
            ptr::copy_nonoverlapping(m.symlink.as_ptr(), buf, len);
            *buf.add(len) = 0;
            (*done).fn_ = Some(granfs_free_link);
            (*done).arg = buf.cast();
        }
        buf.cast()
    })
}

unsafe extern "C" fn granfs_free_link(arg: *mut c_void) {
    unsafe { bindings::kfree(arg) };
}

unsafe extern "C" fn granfs_link(
    old_dentry: *mut bindings::dentry,
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
) -> c_int {
    let sb = unsafe { (*dir).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    let target = unsafe { bindings::granfs_d_inode(old_dentry) };
    let target_gi = unsafe { get_gi(target) };
    let dir_gi = unsafe { get_gi(dir) };
    let name = unsafe { dentry_name_slice(dentry) };
    if validate_name(name).is_err() {
        return EINVAL.to_errno();
    }
    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => return e.to_errno(),
    };
    let dtype = GranfsInode::mode_to_dtype(unsafe { (*target).i_mode as u32 });
    let now = Timestamp::now();

    let res = dir_gi.write(|m| -> Result {
        if m.dir.lookup(name).is_some() {
            return Err(EEXIST);
        }
        m.dir.insert(name, target_gi.ino, dtype)?;
        m.mtime = now;
        Ok(())
    });
    if let Err(e) = res {
        return e.to_errno();
    }

    let (t_mode, t_uid, t_gid, t_nlink, t_size) = target_gi.write(|m| {
        m.nlink += 1;
        m.ctime = now;
        (m.mode, m.uid, m.gid, m.nlink, m.size)
    });
    unsafe {
        bindings::granfs_inc_nlink(target);
        bindings::ihold(target);
        bindings::granfs_inode_touch_mtime_ctime(dir);
        bindings::d_instantiate(dentry, target);
    }
    if let Err(e) = gsb.wal.append(WalOp::UpdateAttr {
        ino: target_gi.ino,
        mode: t_mode,
        uid: t_uid,
        gid: t_gid,
        nlink: t_nlink,
        size: t_size,
        mtime: now,
    }) {
        return e.to_errno();
    }
    if let Err(e) = gsb.wal.append(WalOp::DirInsert {
        dir_ino: dir_gi.ino,
        name,
        child_ino: target_gi.ino,
        mtime: now,
    }) {
        return e.to_errno();
    }
    match gsb.finish_mutation(q) {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_unlink(
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
) -> c_int {
    let sb = unsafe { (*dir).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    let dir_gi = unsafe { get_gi(dir) };
    let child = unsafe { bindings::granfs_d_inode(dentry) };
    let child_gi = unsafe { get_gi(child) };
    let name = unsafe { dentry_name_slice(dentry) };
    let now = Timestamp::now();

    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => return e.to_errno(),
    };

    let removed = dir_gi.write(|m| {
        let r = m.dir.remove(name);
        if r.is_some() {
            m.mtime = now;
            m.ctime = now;
        }
        r
    });
    if removed.is_none() {
        let _ = gsb.finish_mutation(q);
        return ENOENT.to_errno();
    }

    let (mode, uid, gid, nlink, size) = child_gi.write(|m| {
        m.nlink = m.nlink.saturating_sub(1);
        m.ctime = now;
        (m.mode, m.uid, m.gid, m.nlink, m.size)
    });
    unsafe {
        bindings::granfs_drop_nlink(child);
        bindings::granfs_inode_touch_mtime_ctime(dir);
    }

    // H7: Keep `nlink == 0` unlinked inode in `gsb.shards` and mark `nlink = 0` via WAL
    // (`UpdateAttr`) so open fds remain valid until `granfs_evict_inode`, and crashes reap cleanly!
    let mut w_res = gsb.wal.append(WalOp::DirRemove {
        dir_ino: dir_gi.ino,
        name,
        mtime: now,
    });
    if w_res.is_ok() {
        w_res = gsb.wal.append(WalOp::UpdateAttr {
            ino: child_gi.ino,
            mode,
            uid,
            gid,
            nlink,
            size,
            mtime: now,
        });
    }
    let fin = gsb.finish_mutation(q);
    match w_res.and(fin.map(|()| 0)) {
        Ok(_) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_rmdir(
    dir: *mut bindings::inode,
    dentry: *mut bindings::dentry,
) -> c_int {
    let sb = unsafe { (*dir).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    let dir_gi = unsafe { get_gi(dir) };
    let child = unsafe { bindings::granfs_d_inode(dentry) };
    let child_gi = unsafe { get_gi(child) };
    if !child_gi.read(|m| m.dir.is_empty()) {
        return -(bindings::ENOTEMPTY as c_int);
    }

    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => return e.to_errno(),
    };
    let name = unsafe { dentry_name_slice(dentry) };
    let now = Timestamp::now();
    let removed = dir_gi.write(|m| {
        let r = m.dir.remove(name);
        if r.is_some() {
            m.nlink = m.nlink.saturating_sub(1);
            m.mtime = now;
            m.ctime = now;
        }
        (r.is_some(), m.mode, m.uid, m.gid, m.nlink, m.size)
    });
    if !removed.0 {
        let _ = gsb.finish_mutation(q);
        return ENOENT.to_errno();
    }
    let (cmode, cuid, cgid, csize) = child_gi.write(|m| {
        m.nlink = 0;
        m.ctime = now;
        (m.mode, m.uid, m.gid, m.size)
    });
    unsafe {
        bindings::granfs_drop_nlink(dir);
        bindings::granfs_clear_nlink(child);
        bindings::granfs_inode_touch_mtime_ctime(dir);
    }

    let w_res = (|| -> Result {
        gsb.wal.append(WalOp::DirRemove {
            dir_ino: dir_gi.ino,
            name,
            mtime: now,
        })?;
        gsb.wal.append(WalOp::UpdateAttr {
            ino: child_gi.ino,
            mode: cmode,
            uid: cuid,
            gid: cgid,
            nlink: 0,
            size: csize,
            mtime: now,
        })?;
        gsb.wal.append(WalOp::UpdateAttr {
            ino: dir_gi.ino,
            mode: removed.1,
            uid: removed.2,
            gid: removed.3,
            nlink: removed.4,
            size: removed.5,
            mtime: now,
        })?;
        Ok(())
    })();
    let fin = gsb.finish_mutation(q);
    match w_res.and(fin) {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_rename(
    _idmap: *mut bindings::mnt_idmap,
    old_dir: *mut bindings::inode,
    old_dentry: *mut bindings::dentry,
    new_dir: *mut bindings::inode,
    new_dentry: *mut bindings::dentry,
    flags: c_uint,
) -> c_int {
    if (flags & !(bindings::RENAME_NOREPLACE | bindings::RENAME_EXCHANGE)) != 0 {
        return EINVAL.to_errno();
    }
    let sb = unsafe { (*old_dir).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    let old_gi = unsafe { get_gi(old_dir) };
    let new_gi = unsafe { get_gi(new_dir) };
    let src_inode = unsafe { bindings::granfs_d_inode(old_dentry) };
    let dst_inode = unsafe { bindings::granfs_d_inode(new_dentry) };
    let old_name = unsafe { dentry_name_slice(old_dentry) };
    let new_name = unsafe { dentry_name_slice(new_dentry) };
    let now = Timestamp::now();

    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => return e.to_errno(),
    };

    if (flags & bindings::RENAME_EXCHANGE) != 0 {
        if dst_inode.is_null() {
            let _ = gsb.finish_mutation(q);
            return ENOENT.to_errno();
        }
        let src_ino = unsafe { (*src_inode).i_ino as u64 };
        let dst_ino = unsafe { (*dst_inode).i_ino as u64 };
        let src_dt = GranfsInode::mode_to_dtype(unsafe { (*src_inode).i_mode as u32 });
        let dst_dt = GranfsInode::mode_to_dtype(unsafe { (*dst_inode).i_mode as u32 });

        let res = (|| -> Result {
            old_gi.write(|m| m.dir.insert(old_name, dst_ino, dst_dt).map(|_| ()))?;
            new_gi.write(|m| m.dir.insert(new_name, src_ino, src_dt).map(|_| ()))?;
            gsb.wal.append(WalOp::DirInsert {
                dir_ino: old_gi.ino,
                name: old_name,
                child_ino: dst_ino,
                mtime: now,
            })?;
            gsb.wal.append(WalOp::DirInsert {
                dir_ino: new_gi.ino,
                name: new_name,
                child_ino: src_ino,
                mtime: now,
            })?;
            Ok(())
        })();
        let fin = gsb.finish_mutation(q);
        return match res.and(fin) {
            Ok(()) => 0,
            Err(e) => e.to_errno(),
        };
    }

    let mut replaced_zero: Option<(u64, u32, u32, u32, u64)> = None;
    if !dst_inode.is_null() {
        if (flags & bindings::RENAME_NOREPLACE) != 0 {
            let _ = gsb.finish_mutation(q);
            return EEXIST.to_errno();
        }
        let dst_gi = unsafe { get_gi(dst_inode) };
        let dst_is_dir =
            (unsafe { (*dst_inode).i_mode as u32 } & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32);
        if dst_is_dir && !dst_gi.read(|m| m.dir.is_empty()) {
            let _ = gsb.finish_mutation(q);
            return -(bindings::ENOTEMPTY as c_int);
        }
        let attr = dst_gi.write(|m| {
            m.nlink = if dst_is_dir { 0 } else { m.nlink.saturating_sub(1) };
            m.ctime = now;
            (m.mode, m.uid, m.gid, m.nlink, m.size)
        });
        unsafe { bindings::granfs_drop_nlink(dst_inode) };
        if dst_is_dir {
            unsafe {
                bindings::granfs_clear_nlink(dst_inode);
                bindings::granfs_drop_nlink(new_dir);
            }
        }
        if attr.3 == 0 {
            replaced_zero = Some((dst_gi.ino, attr.0, attr.1, attr.2, attr.4));
        }
    }

    let src_ino = unsafe { (*src_inode).i_ino as u64 };
    let src_dt = GranfsInode::mode_to_dtype(unsafe { (*src_inode).i_mode as u32 });
    let src_is_dir =
        (unsafe { (*src_inode).i_mode as u32 } & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32);

    old_gi.write(|m| {
        m.dir.remove(old_name);
        if src_is_dir && old_dir != new_dir {
            m.nlink = m.nlink.saturating_sub(1);
        }
        m.mtime = now;
    });
    let ins_res = new_gi.write(|m| -> Result {
        m.dir.insert(new_name, src_ino, src_dt)?;
        if src_is_dir && old_dir != new_dir {
            m.nlink += 1;
        }
        m.mtime = now;
        Ok(())
    });

    if src_is_dir && old_dir != new_dir {
        unsafe {
            bindings::granfs_drop_nlink(old_dir);
            bindings::granfs_inc_nlink(new_dir);
        }
    }
    unsafe {
        bindings::granfs_inode_touch_mtime_ctime(old_dir);
        bindings::granfs_inode_touch_mtime_ctime(new_dir);
    }

    let wal_res = (|| -> Result {
        ins_res?;
        if let Some((dino, dmode, duid, dgid, dsize)) = replaced_zero {
            gsb.wal.append(WalOp::UpdateAttr {
                ino: dino,
                mode: dmode,
                uid: duid,
                gid: dgid,
                nlink: 0,
                size: dsize,
                mtime: now,
            })?;
        }
        gsb.wal.append(WalOp::DirRemove {
            dir_ino: old_gi.ino,
            name: old_name,
            mtime: now,
        })?;
        gsb.wal.append(WalOp::DirInsert {
            dir_ino: new_gi.ino,
            name: new_name,
            child_ino: src_ino,
            mtime: now,
        })?;
        Ok(())
    })();
    let fin = gsb.finish_mutation(q);
    match wal_res.and(fin) {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_setattr(
    idmap: *mut bindings::mnt_idmap,
    dentry: *mut bindings::dentry,
    attr: *mut bindings::iattr,
) -> c_int {
    let inode = unsafe { bindings::granfs_d_inode(dentry) };
    if unsafe { (*inode).i_private.is_null() } {
        return 0;
    }
    let rc = unsafe { bindings::granfs_setattr_prepare(idmap, dentry, attr) };
    if rc != 0 {
        return rc;
    }

    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    let valid = unsafe { (*attr).ia_valid };
    if (valid & bindings::ATTR_SIZE) != 0 {
        // VFS holds exclusive `i_rwsem`: drain all in-flight async DIO before `begin_mutation()` (H6).
        unsafe { bindings::granfs_inode_dio_wait(inode) };
    }
    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => return e.to_errno(),
    };
    let now = Timestamp::now();

    if (valid & bindings::ATTR_SIZE) != 0 {
        let new_sz = unsafe { (*attr).ia_size as u64 };
        let old_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        if new_sz != old_sz {
            let size_res: Result = (|| -> Result {
                if gi.is_inline_atomic.load(Ordering::Acquire) {
                    if (new_sz as usize) <= INLINE_MAX_SIZE {
                        gi.write(|m| -> Result {
                            let prev = m.inline_data.len();
                            m.inline_data.resize(new_sz as usize, 0, GFP_KERNEL)?;
                            if new_sz as usize >= prev {
                                gsb.inline_ram_used
                                    .fetch_add((new_sz as usize - prev) as u64, Ordering::Relaxed);
                            } else {
                                gsb.inline_ram_used
                                    .fetch_sub((prev - new_sz as usize) as u64, Ordering::Relaxed);
                            }
                            m.size = new_sz;
                            m.mtime = now;
                            unsafe {
                                bindings::granfs_i_size_write(inode, new_sz as i64);
                                (*inode).i_blocks = stat_blocks_from_meta(m);
                            }
                            Ok(())
                        })?;
                    } else {
                        unsafe { promote_inline_to_extent(inode, gsb, gi)? };
                        gi.write(|m| {
                            m.size = new_sz;
                            m.mtime = now;
                        });
                        unsafe { bindings::granfs_i_size_write(inode, new_sz as i64) };
                    }
                    gsb.wal.append(WalOp::Truncate {
                        ino: gi.ino,
                        new_size: new_sz,
                        mtime: now,
                    })?;
                    return Ok(());
                }

                unsafe { bindings::granfs_truncate_pagecache(inode, new_sz as i64) };
                let mut old_freed: KVec<(u64, u64)> = KVec::new();
                let mut tail_cow: Option<(u64, u64, Option<u32>)> = None;
                if new_sz < old_sz {
                    let tail_rem = (new_sz % BLOCK_SIZE_U64) as usize;
                    if tail_rem > 0 {
                        let tail_blk = align_down_u64(new_sz, BLOCK_SIZE_U64);
                        if let Some((np, nc)) = unsafe {
                            stage_cow_zero_block(
                                gsb,
                                gi,
                                tail_blk,
                                tail_rem,
                                BLOCK_SIZE_USIZE - tail_rem,
                            )?
                        } {
                            tail_cow = Some((tail_blk, np, nc));
                        }
                    }
                    let cut = align_up_u64(new_sz, BLOCK_SIZE_U64);
                    let splice_res = gi.write(|m| -> Result {
                        if let Some((tblk, _np, tcrc)) = tail_cow {
                            if let Some(c) = tcrc {
                                m.set_block_crc((tblk / BLOCK_SIZE_U64) as usize, c)?;
                            }
                        }
                        m.extents.splice_range_collect(
                            cut,
                            u64::MAX,
                            None,
                            Some(&mut old_freed),
                        )?;
                        if let Some((tblk, np, _tcrc)) = tail_cow {
                            m.extents.splice_range_collect(
                                tblk,
                                tblk + BLOCK_SIZE_U64,
                                Some(Extent {
                                    logical_offset: tblk,
                                    logical_len: BLOCK_SIZE_U64,
                                    phys_block: np,
                                    phys_blocks: 1,
                                }),
                                Some(&mut old_freed),
                            )?;
                        }
                        m.truncate_block_crcs(new_sz);
                        m.size = new_sz;
                        m.mtime = now;
                        unsafe {
                            bindings::granfs_i_size_write(inode, new_sz as i64);
                            (*inode).i_blocks = stat_blocks_from_meta(m);
                        }
                        Ok(())
                    });
                    if let Err(e) = splice_res {
                        if let Some((_, np, _)) = tail_cow {
                            let _ = gsb.allocator.dec_ref(np, 1);
                        }
                        return Err(e);
                    }
                } else {
                    gi.write(|m| {
                        m.size = new_sz;
                        m.mtime = now;
                    });
                    unsafe { bindings::granfs_i_size_write(inode, new_sz as i64) };
                }

                gsb.wal.append(WalOp::Truncate {
                    ino: gi.ino,
                    new_size: new_sz,
                    mtime: now,
                })?;
                if let Some((tblk, np, tcrc)) = tail_cow {
                    gsb.wal.append(WalOp::AddExtent {
                        ino: gi.ino,
                        logical_offset: tblk,
                        logical_len: BLOCK_SIZE_U64,
                        phys_block: np,
                        phys_blocks: 1,
                        size: new_sz,
                        mtime: now,
                    })?;
                    if let Some(c) = tcrc {
                        let arr = [c];
                        gsb.wal.append(WalOp::SetBlockCrcs {
                            ino: gi.ino,
                            start_blk: tblk / BLOCK_SIZE_U64,
                            crcs: &arr,
                        })?;
                    }
                }
                let wal_seq = gsb.wal.current_seq();
                gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)
            })();
            if let Err(e) = size_res {
                let _ = gsb.finish_mutation(q);
                return e.to_errno();
            }
        }
    }

    unsafe { bindings::granfs_setattr_copy(idmap, inode, attr) };
    if (valid & bindings::ATTR_MODE) != 0 {
        let _ = unsafe {
            bindings::granfs_posix_acl_chmod(idmap, dentry, (*inode).i_mode)
        };
    }
    let (mode, uid, gid, nlink, size) = gi.write(|m| {
        m.mode = unsafe { (*inode).i_mode as u32 };
        m.uid = unsafe { bindings::granfs_inode_uid(inode) };
        m.gid = unsafe { bindings::granfs_inode_gid(inode) };
        m.ctime = now;
        (m.mode, m.uid, m.gid, m.nlink, m.size)
    });
    let w_res = gsb.wal.append(WalOp::UpdateAttr {
        ino: gi.ino,
        mode,
        uid,
        gid,
        nlink,
        size,
        mtime: now,
    });
    let fin = gsb.finish_mutation(q);
    match w_res.and(fin) {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_getattr(
    idmap: *mut bindings::mnt_idmap,
    path: *const bindings::path,
    stat: *mut bindings::kstat,
    request_mask: u32,
    _query_flags: c_uint,
) -> c_int {
    let inode = unsafe { bindings::granfs_d_inode((*path).dentry) };
    unsafe { bindings::granfs_generic_fillattr(idmap, request_mask, inode, stat) };
    0
}

unsafe extern "C" fn granfs_dir_iterate(
    file: *mut bindings::file,
    ctx: *mut bindings::dir_context,
) -> c_int {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let ino = unsafe { (*inode).i_ino as u64 };
    if unsafe { !bindings::granfs_dir_emit_dots(file, ctx) } {
        return 0;
    }

    if ino == VIRTUAL_GRANFS_DIR_INO {
        let items: &[(&[u8], u64, u32)] = &[
            (b"stats", VIRTUAL_STATS_INO, bindings::DT_REG),
            (b"snapshots", VIRTUAL_SNAPSHOTS_DIR_INO, bindings::DT_DIR),
            (b"ctl", VIRTUAL_CTL_INO, bindings::DT_REG),
        ];
        let mut idx = (unsafe { (*ctx).pos } as usize).saturating_sub(2);
        while idx < items.len() {
            let (name, cino, dt) = items[idx];
            if unsafe {
                !bindings::granfs_dir_emit(ctx, name.as_ptr().cast(), name.len() as c_int, cino, dt)
            } {
                return 0;
            }
            idx += 1;
            unsafe { (*ctx).pos = (idx + 2) as i64 };
        }
        return 0;
    }

    if ino == VIRTUAL_SNAPSHOTS_DIR_INO {
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        unsafe { bindings::granfs_rwsem_down_read(gsb.snap_lock.get()) };
        let snaps = unsafe { &*gsb.snapshots.get() };
        let mut idx = (unsafe { (*ctx).pos } as usize).saturating_sub(2);
        while idx < snaps.len() {
            let s = &snaps[idx];
            if unsafe {
                !bindings::granfs_dir_emit(
                    ctx,
                    s.name.as_ptr().cast(),
                    s.name.len() as c_int,
                    encode_snap_ino(s.id, ROOT_INO),
                    bindings::DT_DIR,
                )
            } {
                break;
            }
            idx += 1;
            unsafe { (*ctx).pos = (idx + 2) as i64 };
        }
        unsafe { bindings::granfs_rwsem_up_read(gsb.snap_lock.get()) };
        return 0;
    }

    if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        unsafe { bindings::granfs_rwsem_down_read(gsb.snap_lock.get()) };
        for snap in unsafe { (*gsb.snapshots.get()).iter() } {
            if snap.id == snap_id {
                if let Some(se) = snap.find(orig_ino) {
                    let mut idx = (unsafe { (*ctx).pos } as usize).saturating_sub(2);
                    while idx < se.dir.slots.len() {
                        if let Some(ent) = &se.dir.slots[idx] {
                            if unsafe {
                                !bindings::granfs_dir_emit(
                                    ctx,
                                    ent.name.as_ptr().cast(),
                                    ent.name.len() as c_int,
                                    encode_snap_ino(snap_id, ent.ino),
                                    ent.d_type as u32,
                                )
                            } {
                                break;
                            }
                        }
                        idx += 1;
                        unsafe { (*ctx).pos = (idx + 2) as i64 };
                    }
                }
                break;
            }
        }
        unsafe { bindings::granfs_rwsem_up_read(gsb.snap_lock.get()) };
        return 0;
    }

    let gi = unsafe { get_gi(inode) };
    gi.read(|m| {
        let mut idx = (unsafe { (*ctx).pos } as usize).saturating_sub(2);
        while idx < m.dir.slots.len() {
            if let Some(ent) = &m.dir.slots[idx] {
                if unsafe {
                    !bindings::granfs_dir_emit(
                        ctx,
                        ent.name.as_ptr().cast(),
                        ent.name.len() as c_int,
                        ent.ino,
                        ent.d_type as u32,
                    )
                } {
                    return;
                }
            }
            idx += 1;
            unsafe { (*ctx).pos = (idx + 2) as i64 };
        }
    });
    0
}

// ---- Extended Attributes (xattr) ----

unsafe extern "C" fn granfs_listxattr(
    dentry: *mut bindings::dentry,
    buffer: *mut c_char,
    size: usize,
) -> isize {
    let inode = unsafe { bindings::granfs_d_inode(dentry) };
    if unsafe { (*inode).i_private.is_null() } {
        return 0;
    }
    let gi = unsafe { get_gi(inode) };
    gi.read(|m| {
        let mut total = 0usize;
        for xa in m.xattrs.iter() {
            total += xa.name.len() + 1;
        }
        if size == 0 {
            return total as isize;
        }
        if total > size {
            return -(ERANGE.to_errno() as isize);
        }
        let mut pos = 0usize;
        for xa in m.xattrs.iter() {
            unsafe {
                ptr::copy_nonoverlapping(xa.name.as_ptr(), (buffer as *mut u8).add(pos), xa.name.len());
                *(buffer as *mut u8).add(pos + xa.name.len()) = 0;
            }
            pos += xa.name.len() + 1;
        }
        total as isize
    })
}

unsafe extern "C" fn granfs_xattr_get(
    handler: *const bindings::xattr_handler,
    _dentry: *mut bindings::dentry,
    inode: *mut bindings::inode,
    name: *const c_char,
    buffer: *mut c_void,
    size: usize,
) -> c_int {
    if unsafe { (*inode).i_private.is_null() } {
        return -(bindings::ENODATA as c_int);
    }
    let prefix = unsafe { core::ffi::CStr::from_ptr((*handler).prefix.cast()).to_bytes() };
    let suffix = unsafe { core::ffi::CStr::from_ptr(name.cast()).to_bytes() };
    let mut full = KVec::with_capacity(prefix.len() + suffix.len(), GFP_KERNEL).unwrap_or_default();
    let _ = full.extend_from_slice(prefix, GFP_KERNEL);
    let _ = full.extend_from_slice(suffix, GFP_KERNEL);

    let gi = unsafe { get_gi(inode) };
    gi.read(|m| {
        for xa in m.xattrs.iter() {
            if xa.name.as_slice() == full.as_slice() {
                if size == 0 {
                    return xa.value.len() as c_int;
                }
                if xa.value.len() > size {
                    return -(ERANGE.to_errno());
                }
                unsafe {
                    ptr::copy_nonoverlapping(xa.value.as_ptr(), buffer.cast(), xa.value.len());
                }
                return xa.value.len() as c_int;
            }
        }
        -(bindings::ENODATA as c_int)
    })
}

unsafe extern "C" fn granfs_xattr_set(
    handler: *const bindings::xattr_handler,
    _idmap: *mut bindings::mnt_idmap,
    _dentry: *mut bindings::dentry,
    inode: *mut bindings::inode,
    name: *const c_char,
    value: *const c_void,
    size: usize,
    flags: c_int,
) -> c_int {
    if unsafe { (*inode).i_private.is_null() } {
        return EROFS.to_errno();
    }
    let prefix = unsafe { core::ffi::CStr::from_ptr((*handler).prefix.cast()).to_bytes() };
    let suffix = unsafe { core::ffi::CStr::from_ptr(name.cast()).to_bytes() };
    if prefix.len() + suffix.len() > MAX_XATTR_NAME_LEN || size > MAX_XATTR_VALUE_LEN {
        return EINVAL.to_errno();
    }
    let Ok(mut full) = KVec::with_capacity(prefix.len() + suffix.len(), GFP_KERNEL) else {
        return ENOMEM.to_errno();
    };
    if full.extend_from_slice(prefix, GFP_KERNEL).is_err()
        || full.extend_from_slice(suffix, GFP_KERNEL).is_err()
    {
        return ENOMEM.to_errno();
    }

    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    let existing = gi.read(|m| {
        m.xattrs
            .iter()
            .any(|xa| xa.name.as_slice() == full.as_slice())
    });

    if value.is_null() {
        if !existing {
            return -(bindings::ENODATA as c_int);
        }
        let q = match gsb.begin_mutation() {
            Ok(q) => q,
            Err(e) => return e.to_errno(),
        };
        granfs_remove_inode_xattr(gsb, gi, full.as_slice());
        return match gsb.finish_mutation(q) {
            Ok(()) => 0,
            Err(e) => e.to_errno(),
        };
    }

    if (flags & (bindings::XATTR_CREATE as c_int)) != 0 && existing {
        return EEXIST.to_errno();
    }
    if (flags & (bindings::XATTR_REPLACE as c_int)) != 0 && !existing {
        return -(bindings::ENODATA as c_int);
    }

    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => return e.to_errno(),
    };
    let val_slice = unsafe { core::slice::from_raw_parts(value.cast::<u8>(), size) };
    let res = granfs_store_inode_xattr(gsb, gi, full.as_slice(), val_slice);
    let fin = gsb.finish_mutation(q);
    match res.and(fin) {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_get_inode_acl(
    inode: *mut bindings::inode,
    acl_type: c_int,
    rcu: bool,
) -> *mut bindings::posix_acl {
    if rcu {
        return unsafe { bindings::granfs_err_ptr(-(bindings::ECHILD as c_long)).cast() };
    }
    if unsafe { (*inode).i_private.is_null() } {
        return ptr::null_mut();
    }
    let name = if acl_type == bindings::ACL_TYPE_ACCESS as c_int {
        XATTR_POSIX_ACL_ACCESS
    } else if acl_type == bindings::ACL_TYPE_DEFAULT as c_int {
        XATTR_POSIX_ACL_DEFAULT
    } else {
        return unsafe { bindings::granfs_err_ptr(EINVAL.to_errno() as c_long).cast() };
    };
    let gi = unsafe { get_gi(inode) };
    gi.read(|m| {
        for xa in m.xattrs.iter() {
            if xa.name.as_slice() == name {
                return unsafe {
                    bindings::granfs_posix_acl_from_xattr(
                        xa.value.as_ptr().cast(),
                        xa.value.len(),
                    )
                };
            }
        }
        ptr::null_mut()
    })
}

unsafe extern "C" fn granfs_set_acl(
    idmap: *mut bindings::mnt_idmap,
    dentry: *mut bindings::dentry,
    mut acl: *mut bindings::posix_acl,
    acl_type: c_int,
) -> c_int {
    let inode = unsafe { bindings::granfs_d_inode(dentry) };
    if unsafe { (*inode).i_private.is_null() } {
        return EROFS.to_errno();
    }
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    let now = Timestamp::now();

    if acl_type == bindings::ACL_TYPE_DEFAULT as c_int
        && ((unsafe { (*inode).i_mode as u32 } & (bindings::S_IFMT as u32))
            != (bindings::S_IFDIR as u32))
    {
        return if acl.is_null() { 0 } else { EACCES.to_errno() };
    }

    if acl_type == bindings::ACL_TYPE_ACCESS as c_int && !acl.is_null() {
        let mut mode = unsafe { (*inode).i_mode };
        let rc = unsafe {
            bindings::granfs_posix_acl_update_mode(idmap, inode, &mut mode, &mut acl)
        };
        if rc < 0 {
            return rc;
        }
        unsafe { (*inode).i_mode = mode };
    }

    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => return e.to_errno(),
    };
    if let Err(e) = unsafe { granfs_store_posix_acl_obj(gsb, gi, inode, acl_type, acl) } {
        let _ = gsb.finish_mutation(q);
        return e.to_errno();
    }
    let (mode, uid, gid, nlink, size) = gi.write(|m| {
        m.mode = unsafe { (*inode).i_mode as u32 };
        m.ctime = now;
        unsafe { bindings::granfs_inode_touch_mtime_ctime(inode) };
        (m.mode, m.uid, m.gid, m.nlink, m.size)
    });
    let w_res = gsb.wal.append(WalOp::UpdateAttr {
        ino: gi.ino,
        mode,
        uid,
        gid,
        nlink,
        size,
        mtime: now,
    });
    let fin = gsb.finish_mutation(q);
    match w_res.and(fin.map(|()| 0)) {
        Ok(_) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_fileattr_get(
    dentry: *mut bindings::dentry,
    fa: *mut bindings::file_kattr,
) -> c_int {
    let inode = unsafe { bindings::granfs_d_inode(dentry) };
    if unsafe { (*inode).i_private.is_null() } {
        return ENOTTY.to_errno();
    }
    let gi = unsafe { get_gi(inode) };
    let fl = gi.read(|m| m.fs_flags & GRANFS_SUPPORTED_FS_FLAGS);
    unsafe { bindings::granfs_fileattr_fill_flags(fa, fl) };
    0
}

unsafe extern "C" fn granfs_fileattr_set(
    _idmap: *mut bindings::mnt_idmap,
    dentry: *mut bindings::dentry,
    fa: *mut bindings::file_kattr,
) -> c_int {
    let inode = unsafe { bindings::granfs_d_inode(dentry) };
    if unsafe { (*inode).i_private.is_null() } {
        return EROFS.to_errno();
    }
    if unsafe { bindings::granfs_fileattr_has_fsx(fa) } {
        return -(bindings::EOPNOTSUPP as c_int);
    }
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    let new_fl = unsafe { (*fa).flags };
    if (new_fl & !GRANFS_SUPPORTED_FS_FLAGS) != 0 {
        return -(bindings::EOPNOTSUPP as c_int);
    }
    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => return e.to_errno(),
    };
    let now = Timestamp::now();
    gi.write(|m| {
        m.fs_flags = new_fl;
        m.ctime = now;
    });
    unsafe { apply_fs_flags_to_vfs(inode, new_fl) };
    let w_res = gsb.wal.append(WalOp::SetFlags {
        ino: gi.ino,
        fs_flags: new_fl,
        mtime: now,
    });
    let fin = gsb.finish_mutation(q);
    match w_res.and(fin.map(|()| 0)) {
        Ok(_) => 0,
        Err(e) => e.to_errno(),
    }
}

static GRANFS_XATTR_USER: SyncXattr = SyncXattr(bindings::xattr_handler {
    name: ptr::null(),
    prefix: cstr_ptr(c"user."),
    flags: 0,
    list: None,
    get: Some(granfs_xattr_get),
    set: Some(granfs_xattr_set),
});

static GRANFS_XATTR_TRUSTED: SyncXattr = SyncXattr(bindings::xattr_handler {
    name: ptr::null(),
    prefix: cstr_ptr(c"trusted."),
    flags: 0,
    list: None,
    get: Some(granfs_xattr_get),
    set: Some(granfs_xattr_set),
});

static GRANFS_XATTR_SECURITY: SyncXattr = SyncXattr(bindings::xattr_handler {
    name: ptr::null(),
    prefix: cstr_ptr(c"security."),
    flags: 0,
    list: None,
    get: Some(granfs_xattr_get),
    set: Some(granfs_xattr_set),
});

struct SyncXattrHandlers([*const bindings::xattr_handler; 4]);
unsafe impl Sync for SyncXattrHandlers {}

static GRANFS_XATTR_HANDLERS: SyncXattrHandlers = SyncXattrHandlers([
    &GRANFS_XATTR_USER.0,
    &GRANFS_XATTR_TRUSTED.0,
    &GRANFS_XATTR_SECURITY.0,
    ptr::null(),
]);

unsafe extern "C" fn granfs_dir_fsync(
    file: *mut bindings::file,
    _start: bindings::loff_t,
    _end: bindings::loff_t,
    _datasync: c_int,
) -> c_int {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    if unsafe { (*inode).i_private.is_null() } {
        return 0;
    }
    let sb = unsafe { (*inode).i_sb };
    if unsafe { bindings::granfs_sb_rdonly(sb) } {
        return 0;
    }
    let gsb = unsafe { get_gsb(sb) };
    let seq = gsb.wal.current_seq();
    match gsb.wal.sync_to(seq) {
        Ok(()) => {
            gsb.reap_deferred(gsb.wal.durable_seq());
            0
        }
        Err(e) => e.to_errno(),
    }
}

static GRANFS_DIR_FOPS: SyncFops = SyncFops({
    let mut f: bindings::file_operations = unsafe { core::mem::zeroed() };
    f.llseek = Some(bindings::generic_file_llseek);
    f.read = Some(bindings::generic_read_dir);
    f.iterate_shared = Some(granfs_dir_iterate);
    f.unlocked_ioctl = Some(granfs_ioctl);
    f.fsync = Some(granfs_dir_fsync);
    f
});

static GRANFS_DIR_IOPS: bindings::inode_operations = {
    let mut i: bindings::inode_operations = unsafe { core::mem::zeroed() };
    i.lookup = Some(granfs_lookup);
    i.create = Some(granfs_create);
    i.link = Some(granfs_link);
    i.unlink = Some(granfs_unlink);
    i.symlink = Some(granfs_symlink);
    i.mkdir = Some(granfs_mkdir);
    i.rmdir = Some(granfs_rmdir);
    i.mknod = Some(granfs_mknod);
    i.tmpfile = Some(granfs_tmpfile);
    i.rename = Some(granfs_rename);
    i.setattr = Some(granfs_setattr);
    i.getattr = Some(granfs_getattr);
    i.listxattr = Some(granfs_listxattr);
    i.get_inode_acl = Some(granfs_get_inode_acl);
    i.set_acl = Some(granfs_set_acl);
    i.fileattr_get = Some(granfs_fileattr_get);
    i.fileattr_set = Some(granfs_fileattr_set);
    i
};

static GRANFS_FILE_IOPS: bindings::inode_operations = {
    let mut i: bindings::inode_operations = unsafe { core::mem::zeroed() };
    i.setattr = Some(granfs_setattr);
    i.getattr = Some(granfs_getattr);
    i.listxattr = Some(granfs_listxattr);
    i.get_inode_acl = Some(granfs_get_inode_acl);
    i.set_acl = Some(granfs_set_acl);
    i.fileattr_get = Some(granfs_fileattr_get);
    i.fileattr_set = Some(granfs_fileattr_set);
    i
};

static GRANFS_SYMLINK_IOPS: bindings::inode_operations = {
    let mut i: bindings::inode_operations = unsafe { core::mem::zeroed() };
    i.get_link = Some(granfs_get_link);
    i.getattr = Some(granfs_getattr);
    i
};

// =============================================================================
// Superblock Operations & Mount / Unmount / Crash Recovery
// =============================================================================

unsafe extern "C" fn granfs_evict_inode(inode: *mut bindings::inode) {
    unsafe {
        bindings::granfs_inode_dio_wait(inode);
        bindings::granfs_truncate_inode_pages_final((*inode).i_mapping);
        bindings::clear_inode(inode);
    }
    let ptr = unsafe { (*inode).i_private as *mut GranfsInode };
    if !ptr.is_null() {
        let sb = unsafe { (*inode).i_sb };
        let gsb = unsafe { get_gsb(sb) };
        let gi = unsafe { &*ptr };
        if unsafe { (*inode).__bindgen_anon_1.i_nlink } == 0 {
            let ro = unsafe { bindings::granfs_sb_rdonly(sb) };
            let mut del_seq = gsb.wal.current_seq();
            if !ro {
                if gsb.wal.append(WalOp::DeleteInode { ino: gi.ino }).is_ok() {
                    del_seq = gsb.wal.current_seq();
                }
            }
            // Free physical extents & inline RAM when last link AND last open fd close!
            gi.write(|m| {
                if m.is_inline && !m.inline_data.is_empty() {
                    gsb.inline_ram_used
                        .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                    m.inline_data.clear();
                }
                for ext in m.extents.iter() {
                    if ro {
                        let _ = gsb.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                    } else {
                        let _ = gsb
                            .allocator
                            .dec_ref_deferred(ext.phys_block, ext.phys_blocks, del_seq);
                    }
                }
                m.extents.clear();
                m.block_crcs.clear();
            });
            gsb.remove_inode(gi.ino);
        }
        unsafe {
            (*inode).i_private = ptr::null_mut();
            GranfsInode::dec_ref(ptr);
        }
    }
}

unsafe extern "C" fn granfs_statfs(
    dentry: *mut bindings::dentry,
    buf: *mut bindings::kstatfs,
) -> c_int {
    let gsb = unsafe { get_gsb((*dentry).d_sb) };
    let total = gsb.allocator.total_data_blocks();
    let free = gsb.allocator.free_blocks();
    unsafe {
        (*buf).f_type = GRANFS_SUPER_MAGIC as c_long;
        (*buf).f_bsize = BLOCK_SIZE as c_long;
        (*buf).f_frsize = BLOCK_SIZE as c_long;
        (*buf).f_blocks = total;
        (*buf).f_bfree = free;
        (*buf).f_bavail = free;
        (*buf).f_files = gsb.approx_inodes.load(Ordering::Relaxed);
        (*buf).f_ffree = gsb
            .max_inodes
            .load(Ordering::Relaxed)
            .saturating_sub(gsb.approx_inodes.load(Ordering::Relaxed));
        (*buf).f_namelen = 255;
    }
    0
}

unsafe extern "C" fn granfs_sync_fs(sb: *mut bindings::super_block, wait: c_int) -> c_int {
    if unsafe { bindings::granfs_sb_rdonly(sb) } {
        return 0;
    }
    let gsb = unsafe { get_gsb(sb) };
    if let Err(e) = gsb.wal.flush_all(wait != 0) {
        return e.to_errno();
    }
    gsb.reap_deferred(gsb.wal.durable_seq());
    if wait != 0 && gsb.wal.should_checkpoint() {
        if let Err(e) = gsb.write_checkpoint() {
            return e.to_errno();
        }
    }
    0
}

unsafe extern "C" fn granfs_put_super(sb: *mut bindings::super_block) {
    let ptr = unsafe { (*sb).s_fs_info as *mut GranfsSb };
    if !ptr.is_null() {
        unsafe {
            let gsb = &*ptr;
            gsb.unmounting.store(true, Ordering::Release);
            let _ = bindings::granfs_cancel_delayed_work_sync(gsb.ckpt_work.get());
            if !gsb.ioend_wq.is_null() {
                bindings::granfs_flush_wq(gsb.ioend_wq);
            }
            if !bindings::granfs_sb_rdonly(sb) {
                if let Err(e) = gsb.reap_orphans() {
                    pr_err!("granfs: unmount orphan reap failed: {}\n", e.to_errno());
                }
                if let Err(e) = gsb.wal.flush_all(true) {
                    pr_err!("granfs: unmount WAL flush failed: {}\n", e.to_errno());
                }
                if let Err(e) = gsb.write_checkpoint() {
                    pr_err!("granfs: unmount checkpoint failed: {}\n", e.to_errno());
                }
            }
            (*sb).s_fs_info = ptr::null_mut();
            drop(KBox::from_raw(ptr));
        }
    }
}

static GRANFS_SOPS: bindings::super_operations = {
    let mut s: bindings::super_operations = unsafe { core::mem::zeroed() };
    s.evict_inode = Some(granfs_evict_inode);
    s.statfs = Some(granfs_statfs);
    s.sync_fs = Some(granfs_sync_fs);
    s.put_super = Some(granfs_put_super);
    s
};

unsafe fn load_or_init_checkpoint(
    bdev: *mut bindings::block_device,
    sb: &Superblock,
    shards: &KVec<InodeShard>,
    next_ino: &mut u64,
    snapshots: &mut KVec<Snapshot>,
    next_snap_id: &mut u64,
) -> Result {
    let (cp_blk, cp_bytes) = sb.active_checkpoint_location();
    if cp_bytes < KERNEL_CKPT_HDR_LEN as u64 {
        return Ok(());
    }
    let max_cp_bytes = sb.checkpoint_max_blocks.saturating_mul(BLOCK_SIZE_U64);
    if cp_bytes > max_cp_bytes {
        return Err(EINVAL);
    }
    let aligned = align_up(cp_bytes as usize, BLOCK_SIZE_USIZE);
    let mut buf = VmallocBuf::new_zeroed(aligned)?;
    let rc = unsafe {
        bindings::granfs_bdev_read(bdev, cp_blk * BLOCK_SIZE_U64, buf.as_mut_ptr().cast(), aligned)
    };
    if rc < 0 {
        return Err(Error::from_errno(rc));
    }
    let b = buf.as_slice();
    // Fresh `mkfs-granfs` images carry placeholder "GCKP" at generation == 1.
    // All v2 kernel checkpoints must use `GKC2` with matching generation and bounded LZ4 expansion.
    let is_v2 = if &b[0..4] == KERNEL_CKPT_MAGIC_V2 {
        true
    } else if &b[0..4] == b"GCKP" && sb.generation == 1 {
        return Ok(());
    } else {
        return Err(EINVAL);
    };
    let expected_csum = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    let cp_gen = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let raw_len_u64 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let comp_len_u64 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
    if cp_gen != sb.generation
        || raw_len_u64 == 0
        || comp_len_u64 == 0
        || raw_len_u64 > MAX_CHECKPOINT_RAW_BYTES as u64
        || comp_len_u64 > (b.len() - KERNEL_CKPT_HDR_LEN) as u64
        || raw_len_u64 > comp_len_u64.saturating_mul(255).saturating_add(64)
    {
        return Err(EINVAL);
    }
    let raw_len = raw_len_u64 as usize;
    let comp_len = comp_len_u64 as usize;
    let comp = &b[KERNEL_CKPT_HDR_LEN..KERNEL_CKPT_HDR_LEN + comp_len];
    if hw_crc32c(comp) != expected_csum {
        return Err(EIO);
    }
    let mut raw = VmallocBuf::new_zeroed(raw_len)?;
    let dec = unsafe {
        bindings::LZ4_decompress_safe(
            comp.as_ptr().cast(),
            raw.as_mut_ptr().cast(),
            comp_len as c_int,
            raw_len as c_int,
        )
    };
    if dec != raw_len as c_int {
        return Err(EIO);
    }
    let mut r = BinReader::new(raw.as_slice());
    *next_ino = r.read_u64()?.max(ROOT_INO + 1);
    let count = r.read_u32()? as usize;
    if count.saturating_mul(16) > r.remaining() {
        return Err(EINVAL);
    }
    for _ in 0..count {
        let p = GranfsInode::decode_validated(&mut r, sb.data_start_block, sb.total_blocks, is_v2)?;
        let ino = unsafe { (*p).ino };
        if let Some(dup) = shards[GranfsSb::shard_idx(ino)].get(ino) {
            unsafe {
                GranfsInode::dec_ref(dup);
                GranfsInode::dec_ref(p);
            }
            return Err(EINVAL);
        }
        *next_ino = (*next_ino).max(ino + 1);
        shards[GranfsSb::shard_idx(ino)].insert(ino, p)?;
        unsafe { GranfsInode::dec_ref(p) };
    }
    if r.remaining() >= 4 {
        let snap_count = r.read_u32()? as usize;
        if snap_count > MAX_SNAPSHOTS {
            return Err(EINVAL);
        }
        for _ in 0..snap_count {
            let s = Snapshot::decode_validated(&mut r, sb.data_start_block, sb.total_blocks, is_v2)?;
            if snapshots
                .iter()
                .any(|prev| prev.id == s.id || prev.name.as_slice() == s.name.as_slice())
            {
                return Err(EINVAL);
            }
            *next_snap_id = (*next_snap_id).max(s.id + 1);
            snapshots.push(s, GFP_KERNEL)?;
        }
    }
    Ok(())
}

unsafe extern "C" fn granfs_fill_super(
    sb: *mut bindings::super_block,
    fc: *mut bindings::fs_context,
) -> c_int {
    let bdev = unsafe { (*sb).s_bdev };
    if bdev.is_null() {
        return EINVAL.to_errno();
    }
    if unsafe { bindings::granfs_sb_set_blocksize(sb, BLOCK_SIZE as c_int) } == 0 {
        return EINVAL.to_errno();
    }
    let bdev_bytes = unsafe { bindings::granfs_bdev_nr_bytes(bdev) };
    let bdev_blocks = bdev_bytes / BLOCK_SIZE_U64;

    let res: Result = (|| -> Result {
        // 1. Read Superblock Primary (block 0) + Mirror (block 1)
        let mut sb_raw = VmallocBuf::new_zeroed(BLOCK_SIZE_USIZE * 2)?;
        let rc = unsafe {
            bindings::granfs_bdev_read(bdev, 0, sb_raw.as_mut_ptr().cast(), BLOCK_SIZE_USIZE * 2)
        };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }
        let s0 = Superblock::decode(&sb_raw.as_slice()[..BLOCK_SIZE_USIZE])
            .ok()
            .filter(|s| s.validate(bdev_blocks).is_ok());
        let s1 = Superblock::decode(&sb_raw.as_slice()[BLOCK_SIZE_USIZE..])
            .ok()
            .filter(|s| s.validate(bdev_blocks).is_ok());
        let sb_disk = match (s0, s1) {
            (Some(a), Some(b)) => if a.generation >= b.generation { a } else { b },
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => {
                pr_err!("granfs: invalid or out-of-bounds GRANFS01 superblock on device\n");
                return Err(EINVAL);
            }
        };

        let mut shards = KVec::with_capacity(INODE_SHARDS, GFP_KERNEL)?;
        for _ in 0..INODE_SHARDS {
            shards.push(InodeShard::new(), GFP_KERNEL)?;
        }
        // Initialize rw_semaphores in-place now that `shards` heap buffer will never move.
        for shard in shards.iter() {
            unsafe { shard.init_lock() };
        }

        let mut next_ino = sb_disk.next_ino.max(ROOT_INO + 1);
        let mut snapshots = KVec::new();
        let mut next_snap_id = 1u64;
        unsafe {
            load_or_init_checkpoint(
                bdev,
                &sb_disk,
                &shards,
                &mut next_ino,
                &mut snapshots,
                &mut next_snap_id,
            )?
        };

        // 2. Replay WAL frames newer than `sb_disk.wal_head_seq` with strict chained v2 validation
        let recovery = KernelWal::replay(
            bdev,
            &sb_disk.uuid,
            sb_disk.wal_start_block,
            sb_disk.wal_block_count,
            sb_disk.wal_head_seq,
            sb_disk.wal_epoch,
            |tag, r| -> Result {
                match tag {
                    1 => {
                        let ino = r.read_u64()?;
                        if ino == 0 || ino > format::MAX_REAL_INO {
                            return Err(EINVAL);
                        }
                        let mode = r.read_u32()?;
                        let uid = r.read_u32()?;
                        let gid = r.read_u32()?;
                        let nlink = r.read_u32()?;
                        let size = r.read_u64()?;
                        let mtime = Timestamp::decode(r)?;
                        next_ino = next_ino.max(ino + 1);
                        let p = GranfsInode::new(ino, mode, uid, gid, nlink)?;
                        unsafe {
                            (*p).write(|m| {
                                m.size = size;
                                m.mtime = mtime;
                            });
                        }
                        shards[GranfsSb::shard_idx(ino)].insert(ino, p)?;
                        unsafe { GranfsInode::dec_ref(p) };
                    }
                    2 => {
                        let ino = r.read_u64()?;
                        if let Some(old) = shards[GranfsSb::shard_idx(ino)].remove(ino) {
                            unsafe { GranfsInode::dec_ref(old) };
                        }
                    }
                    3 => {
                        let ino = r.read_u64()?;
                        let mode = r.read_u32()?;
                        let uid = r.read_u32()?;
                        let gid = r.read_u32()?;
                        let nlink = r.read_u32()?;
                        let size = r.read_u64()?;
                        let mtime = Timestamp::decode(r)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                (*p).write(|m| {
                                    m.mode = mode;
                                    m.uid = uid;
                                    m.gid = gid;
                                    m.nlink = nlink;
                                    m.size = size;
                                    m.mtime = mtime;
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    4 => {
                        let dir_ino = r.read_u64()?;
                        let name = r.read_len_prefixed_capped(format::MAX_NAME_LEN)?;
                        validate_name(name)?;
                        let child_ino = r.read_u64()?;
                        if child_ino == 0 || child_ino > format::MAX_REAL_INO {
                            return Err(EINVAL);
                        }
                        let mtime = Timestamp::decode(r)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(dir_ino)].get(dir_ino) {
                            unsafe {
                                let _ = (*p).write(|m| -> Result {
                                    m.dir.insert(name, child_ino, bindings::DT_UNKNOWN as u8)?;
                                    m.mtime = mtime;
                                    Ok(())
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    5 => {
                        let dir_ino = r.read_u64()?;
                        let name = r.read_len_prefixed_capped(format::MAX_NAME_LEN)?;
                        let mtime = Timestamp::decode(r)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(dir_ino)].get(dir_ino) {
                            unsafe {
                                (*p).write(|m| {
                                    m.dir.remove(name);
                                    m.mtime = mtime;
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    6 => {
                        let ino = r.read_u64()?;
                        let data = r.read_len_prefixed_capped(INLINE_MAX_SIZE)?;
                        let size = r.read_u64()?;
                        let mtime = Timestamp::decode(r)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                let _ = (*p).write(|m| -> Result {
                                    m.is_inline = true;
                                    (*p).is_inline_atomic.store(true, Ordering::Release);
                                    m.inline_data.clear();
                                    m.inline_data.extend_from_slice(data, GFP_KERNEL)?;
                                    m.size = size;
                                    m.mtime = mtime;
                                    Ok(())
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    7 => {
                        let ino = r.read_u64()?;
                        let loff = r.read_u64()?;
                        let llen = r.read_u64()?;
                        let pblk = r.read_u64()?;
                        let pblks = r.read_u64()?;
                        let size = r.read_u64()?;
                        let mtime = Timestamp::decode(r)?;
                        let ext = Extent {
                            logical_offset: loff,
                            logical_len: llen,
                            phys_block: pblk,
                            phys_blocks: pblks,
                        };
                        validate_extent(&ext, sb_disk.data_start_block, sb_disk.total_blocks)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                let _ = (*p).write(|m| -> Result {
                                    m.is_inline = false;
                                    (*p).is_inline_atomic.store(false, Ordering::Release);
                                    m.extents.splice_range(loff, loff + llen, Some(ext))?;
                                    m.size = m.size.max(size);
                                    m.mtime = mtime;
                                    Ok(())
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    8 => {
                        let ino = r.read_u64()?;
                        let new_size = r.read_u64()?;
                        let mtime = Timestamp::decode(r)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                (*p).write(|m| {
                                    if m.is_inline && (new_size as usize) <= m.inline_data.len() {
                                        m.inline_data.truncate(new_size as usize);
                                    } else {
                                        let cut = align_up_u64(new_size, BLOCK_SIZE_U64);
                                        let _ = m.extents.splice_range(cut, u64::MAX, None);
                                        m.truncate_block_crcs(new_size);
                                    }
                                    m.size = new_size;
                                    m.mtime = mtime;
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    9 => {
                        let ino = r.read_u64()?;
                        let target = r.read_len_prefixed_capped(MAX_SYMLINK_LEN)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                let _ = (*p).write(|m| -> Result {
                                    m.symlink.clear();
                                    m.symlink.extend_from_slice(target, GFP_KERNEL)?;
                                    m.size = target.len() as u64;
                                    Ok(())
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    10 => {
                        let ino = r.read_u64()?;
                        let name = r.read_len_prefixed_capped(MAX_XATTR_NAME_LEN)?;
                        let val = r.read_len_prefixed_capped(MAX_XATTR_VALUE_LEN)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                let _ = (*p).write(|m| -> Result {
                                    let existing =
                                        m.xattrs.iter().position(|x| x.name.as_slice() == name);
                                    let mut vv = KVec::with_capacity(val.len(), GFP_KERNEL)?;
                                    vv.extend_from_slice(val, GFP_KERNEL)?;
                                    if let Some(idx) = existing {
                                        m.xattrs[idx].value = vv;
                                    } else if m.xattrs.len() < MAX_XATTRS_PER_INODE {
                                        let mut nv = KVec::with_capacity(name.len(), GFP_KERNEL)?;
                                        nv.extend_from_slice(name, GFP_KERNEL)?;
                                        m.xattrs.push(
                                            inode::XattrItem { name: nv, value: vv },
                                            GFP_KERNEL,
                                        )?;
                                    }
                                    Ok(())
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    11 => {
                        let ino = r.read_u64()?;
                        let name = r.read_len_prefixed_capped(MAX_XATTR_NAME_LEN)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                (*p).write(|m| {
                                    if let Some(pos) =
                                        m.xattrs.iter().position(|x| x.name.as_slice() == name)
                                    {
                                        let _ = m.xattrs.remove(pos);
                                    }
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    12 => {
                        let ino = r.read_u64()?;
                        if ino == 0 || ino > format::MAX_REAL_INO {
                            return Err(EINVAL);
                        }
                        let mode = r.read_u32()?;
                        let uid = r.read_u32()?;
                        let gid = r.read_u32()?;
                        let nlink = r.read_u32()?;
                        let rdev = r.read_u32()?;
                        let mtime = Timestamp::decode(r)?;
                        next_ino = next_ino.max(ino + 1);
                        let p = GranfsInode::new_with_rdev(ino, mode, uid, gid, nlink, rdev)?;
                        unsafe {
                            (*p).write(|m| m.mtime = mtime);
                        }
                        shards[GranfsSb::shard_idx(ino)].insert(ino, p)?;
                        unsafe { GranfsInode::dec_ref(p) };
                    }
                    13 => {
                        let ino = r.read_u64()?;
                        let fs_flags = r.read_u32()? & GRANFS_SUPPORTED_FS_FLAGS;
                        let mtime = Timestamp::decode(r)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                (*p).write(|m| {
                                    m.fs_flags = fs_flags;
                                    m.mtime = mtime;
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    14 => {
                        let ino = r.read_u64()?;
                        let start_blk = r.read_u64()? as usize;
                        let cnt = r.read_u32()? as usize;
                        if cnt.saturating_mul(4) > r.remaining() {
                            return Err(EINVAL);
                        }
                        let mut crcs = KVec::with_capacity(cnt, GFP_KERNEL)?;
                        for _ in 0..cnt {
                            crcs.push(r.read_u32()?, GFP_KERNEL)?;
                        }
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                let _ = (*p).write(|m| -> Result {
                                    let need = start_blk.saturating_add(cnt);
                                    if m.block_crcs.len() < need {
                                        m.block_crcs.resize(need, 0, GFP_KERNEL)?;
                                    }
                                    m.block_crcs.as_mut_slice()[start_blk..need]
                                        .copy_from_slice(crcs.as_slice());
                                    Ok(())
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    15 => {
                        let ino = r.read_u64()?;
                        let start = r.read_u64()?;
                        let end = r.read_u64()?;
                        let new_size = r.read_u64()?;
                        let mtime = Timestamp::decode(r)?;
                        if let Some(p) = shards[GranfsSb::shard_idx(ino)].get(ino) {
                            unsafe {
                                (*p).write(|m| {
                                    if m.is_inline {
                                        let s = (start as usize).min(m.inline_data.len());
                                        let e = (end as usize).min(m.inline_data.len());
                                        if s < e {
                                            m.inline_data.as_mut_slice()[s..e].fill(0);
                                        }
                                    } else {
                                        let mid_s = align_up_u64(start, BLOCK_SIZE_U64);
                                        let mid_e = align_down_u64(end, BLOCK_SIZE_U64);
                                        if mid_e > mid_s {
                                            let _ = m.extents.splice_range(mid_s, mid_e, None);
                                            let s_blk = (mid_s / BLOCK_SIZE_U64) as usize;
                                            let n_blk = ((mid_e - mid_s) / BLOCK_SIZE_U64) as usize;
                                            m.clear_block_crc_range(s_blk, n_blk);
                                        }
                                    }
                                    m.size = new_size;
                                    m.mtime = mtime;
                                });
                                GranfsInode::dec_ref(p);
                            }
                        }
                    }
                    16 => {
                        let snap_id = r.read_u64()?;
                        let name_b = r.read_len_prefixed_capped(format::MAX_NAME_LEN)?;
                        validate_name(name_b)?;
                        if snap_id == 0 || snap_id > format::MAX_SNAPSHOT_ID {
                            return Err(EINVAL);
                        }
                        if snapshots.len() < MAX_SNAPSHOTS
                            && !snapshots.iter().any(|s| s.name.as_slice() == name_b || s.id == snap_id)
                        {
                            let mut entries: KVVec<SnapEntry> = KVVec::new();
                            for shard in shards.iter() {
                                unsafe {
                                    bindings::granfs_rwsem_down_read(shard.lock.get());
                                    let vec = &*shard.entries.get();
                                    for &(_, p) in vec.iter() {
                                        let se = (*p).read(|m| -> Result<SnapEntry> {
                                            let mut inline_data = KVec::with_capacity(m.inline_data.len(), GFP_KERNEL)?;
                                            inline_data.extend_from_slice(m.inline_data.as_slice(), GFP_KERNEL)?;
                                            let extents = m.extents.clone_list()?;
                                            let dir = m.dir.clone_dir()?;
                                            let mut symlink = KVec::with_capacity(m.symlink.len(), GFP_KERNEL)?;
                                            symlink.extend_from_slice(m.symlink.as_slice(), GFP_KERNEL)?;
                                            Ok(SnapEntry {
                                                ino: (*p).ino,
                                                mode: m.mode,
                                                uid: m.uid,
                                                gid: m.gid,
                                                rdev: m.rdev,
                                                size: m.size,
                                                is_inline: m.is_inline,
                                                inline_data,
                                                extents,
                                                dir,
                                                symlink,
                                            })
                                        });
                                        match se {
                                            Ok(v) => entries.push(v, GFP_KERNEL)?,
                                            Err(e) => {
                                                bindings::granfs_rwsem_up_read(shard.lock.get());
                                                return Err(e);
                                            }
                                        }
                                    }
                                    bindings::granfs_rwsem_up_read(shard.lock.get());
                                }
                            }
                            entries.sort_unstable_by_key(|e| e.ino);
                            let mut sname = KVec::with_capacity(name_b.len(), GFP_KERNEL)?;
                            sname.extend_from_slice(name_b, GFP_KERNEL)?;
                            snapshots.push(
                                Snapshot {
                                    id: snap_id,
                                    name: sname,
                                    entries,
                                },
                                GFP_KERNEL,
                            )?;
                            next_snap_id = next_snap_id.max(snap_id + 1);
                        }
                    }
                    _ => {}
                }
                Ok(())
            },
        )?;

        let replayed = recovery.replayed;
        let mount_epoch = sb_disk.wal_epoch.max(recovery.max_epoch).saturating_add(1);

        // Ensure root inode exists
        if shards[GranfsSb::shard_idx(ROOT_INO)].get(ROOT_INO).is_none() {
            let root = GranfsInode::new(ROOT_INO, (bindings::S_IFDIR | 0o755) as u32, 0, 0, 2)?;
            shards[GranfsSb::shard_idx(ROOT_INO)].insert(ROOT_INO, root)?;
            unsafe { GranfsInode::dec_ref(root) };
        }

        // 3. Rebuild allocator, CoW refcounts & inline RAM usage across all live inodes
        let allocator = ExtentAllocator::new(
            sb_disk.data_start_block,
            sb_disk.total_blocks,
            sb_disk.num_alloc_groups,
        )?;
        let mut live_inodes = 0u64;
        let mut inline_ram_total = 0u64;
        for shard in shards.iter() {
            unsafe {
                bindings::granfs_rwsem_down_read(shard.lock.get());
                let vec = &*shard.entries.get();
                live_inodes += vec.len() as u64;
                for &(_, p) in vec.iter() {
                    let r = (*p).read(|m| -> Result {
                        if m.is_inline {
                            inline_ram_total += m.inline_data.len() as u64;
                        }
                        for ext in m.extents.iter() {
                            allocator.register_existing(ext.phys_block, ext.phys_blocks)?;
                        }
                        Ok(())
                    });
                    if let Err(e) = r {
                        bindings::granfs_rwsem_up_read(shard.lock.get());
                        return Err(e);
                    }
                }
                bindings::granfs_rwsem_up_read(shard.lock.get());
            }
        }
        for s in snapshots.iter() {
            for e in s.entries.iter() {
                for ext in e.extents.iter() {
                    allocator.register_existing(ext.phys_block, ext.phys_blocks)?;
                }
            }
        }
        for shard in shards.iter() {
            unsafe {
                bindings::granfs_rwsem_down_read(shard.lock.get());
                let vec = &*shard.entries.get();
                for &(_, p) in vec.iter() {
                    let shared = (*p).read(|m| {
                        m.extents
                            .iter()
                            .any(|ext| !allocator.is_exclusive(ext.phys_block, ext.phys_blocks))
                    });
                    if shared {
                        (*p).has_shared_extents.store(true, Ordering::Release);
                    }
                }
                bindings::granfs_rwsem_up_read(shard.lock.get());
            }
        }

        let wal = KernelWal::new(
            bdev,
            sb_disk.uuid,
            mount_epoch,
            sb_disk.wal_start_block,
            sb_disk.wal_block_count,
            recovery.max_seq,
            recovery.next_cursor,
            recovery.frames,
        )?;

        let opts = if !fc.is_null() && !unsafe { (*fc).fs_private.is_null() } {
            Some(unsafe { &*((*fc).fs_private as *const GranfsMountOpts) })
        } else {
            None
        };
        let discard_on = opts.and_then(|o| o.discard).unwrap_or(false);
        let checksum_on = opts.and_then(|o| o.checksum).unwrap_or(true);
        let max_ino_limit = opts
            .and_then(|o| o.max_inodes)
            .unwrap_or_else(default_max_inodes);

        let sb_meta_lock = UnsafeCell::new(unsafe { core::mem::zeroed() });
        let checkpoint_quiesce = UnsafeCell::new(unsafe { core::mem::zeroed() });
        let snap_lock = UnsafeCell::new(unsafe { core::mem::zeroed() });
        let ioend_wq = unsafe { bindings::granfs_alloc_ioend_wq() };
        if ioend_wq.is_null() {
            return Err(ENOMEM);
        }

        let mut dio_inflight = KVec::with_capacity(DIO_INFLIGHT_SHARDS, GFP_KERNEL)?;
        for _ in 0..DIO_INFLIGHT_SHARDS {
            dio_inflight.push(DioInflightShard::new()?, GFP_KERNEL)?;
        }

        let gsb = match KBox::new(
            GranfsSb {
                ckpt_work: UnsafeCell::new(unsafe { core::mem::zeroed() }),
                sb_ptr: sb,
                bdev,
                sb_meta_lock,
                checkpoint_quiesce,
                ioend_wq,
                sb_disk: UnsafeCell::new(sb_disk),
                shards,
                dio_inflight,
                allocator,
                wal,
                snap_lock,
                snapshots: UnsafeCell::new(snapshots),
                next_ino: AtomicU64::new(next_ino),
                next_snap_id: AtomicU64::new(next_snap_id),
                reflinks: AtomicU64::new(0),
                checkpoints: AtomicU64::new(0),
                cp_latch: AtomicI32::new(0),
                cp_last_attempt_jiffies: AtomicU64::new(0),
                last_ckpt_jiffies: AtomicU64::new(unsafe { bindings::granfs_jiffies() } as u64),
                discard_enabled: AtomicBool::new(discard_on),
                checksum_enabled: AtomicBool::new(checksum_on),
                unmounting: AtomicBool::new(false),
                max_inodes: AtomicU64::new(max_ino_limit),
                approx_inodes: AtomicU64::new(live_inodes),
                inline_ram_used: AtomicU64::new(inline_ram_total),
                inline_ram_budget: AtomicU64::new(MAX_INLINE_RAM_BUDGET),
            },
            GFP_KERNEL,
        ) {
            Ok(b) => b,
            Err(e) => {
                unsafe { bindings::granfs_destroy_wq(ioend_wq) };
                return Err(e.into());
            }
        };
        // Initialize all self-referential kernel locks & workqueues IN-PLACE at `gsb`'s final heap address!
        unsafe {
            bindings::granfs_mutex_init(gsb.sb_meta_lock.get());
            bindings::granfs_rwsem_init(gsb.checkpoint_quiesce.get());
            bindings::granfs_rwsem_init(gsb.snap_lock.get());
            gsb.allocator.init_locks();
            gsb.wal.init_locks();
            for ds in gsb.dio_inflight.iter() {
                ds.init_lock();
            }
            bindings::granfs_delayed_work_init(gsb.ckpt_work.get(), Some(granfs_ckpt_work_fn));
        }

        const GRANFS_SB_POSIXACL: c_ulong = 1 << 16;
        let gsb_raw = KBox::into_raw(gsb);
        unsafe {
            (*sb).s_fs_info = gsb_raw.cast();
            (*sb).s_magic = GRANFS_SUPER_MAGIC as c_ulong;
            (*sb).s_maxbytes = bindings::granfs_max_lfs_filesize();
            (*sb).s_flags |= GRANFS_SB_POSIXACL;
            (*sb).s_op = &GRANFS_SOPS;
            (*sb).s_xattr = GRANFS_XATTR_HANDLERS.0.as_ptr();
            (*sb).s_time_gran = 1;

            let root_vfs = granfs_iget(sb, ROOT_INO);
            if bindings::granfs_is_err(root_vfs.cast()) {
                let err = bindings::granfs_ptr_err(root_vfs.cast()) as i32;
                granfs_put_super(sb);
                return Err(Error::from_errno(err));
            }
            (*sb).s_root = bindings::d_make_root(root_vfs);
            if (*sb).s_root.is_null() {
                granfs_put_super(sb);
                return Err(ENOMEM);
            }
            if !bindings::granfs_sb_rdonly(sb) {
                let _ = (*gsb_raw).reap_orphans();
                bindings::granfs_schedule_delayed_work((*gsb_raw).ckpt_work.get(), BG_CKPT_INTERVAL_MS);
            }
        }

        pr_info!(
            "granfs: mounted GRANFS (Granola Filesystem) in-kernel! live_inodes={}, wal_replayed={}, checksum={}, discard={}, max_inodes={}\n",
            live_inodes,
            replayed,
            checksum_on,
            discard_on,
            max_ino_limit
        );
        Ok(())
    })();

    match res {
        Ok(()) => 0,
        Err(e) => e.to_errno(),
    }
}

unsafe extern "C" fn granfs_parse_param(
    fc: *mut bindings::fs_context,
    param: *mut bindings::fs_parameter,
) -> c_int {
    let opts = unsafe { &mut *((*fc).fs_private as *mut GranfsMountOpts) };
    let key = unsafe { core::ffi::CStr::from_ptr((*param).key.cast()).to_bytes() };
    let val_str = unsafe {
        if (*param).type_() == bindings::fs_value_type_fs_value_is_string
            && !(*param).__bindgen_anon_1.string.is_null()
        {
            Some(core::ffi::CStr::from_ptr((*param).__bindgen_anon_1.string.cast()).to_bytes())
        } else {
            None
        }
    };

    match key {
        b"discard" => {
            opts.discard = Some(true);
            0
        }
        b"nodiscard" => {
            opts.discard = Some(false);
            0
        }
        b"checksum" => {
            match val_str {
                None | Some(b"on") | Some(b"1") | Some(b"true") | Some(b"crc32c") => {
                    opts.checksum = Some(true);
                    0
                }
                Some(b"off") | Some(b"0") | Some(b"false") => {
                    opts.checksum = Some(false);
                    0
                }
                _ => EINVAL.to_errno(),
            }
        }
        b"nochecksum" => {
            opts.checksum = Some(false);
            0
        }
        b"max_inodes" => {
            let Some(vs) = val_str else {
                return EINVAL.to_errno();
            };
            let Ok(s) = core::str::from_utf8(vs) else {
                return EINVAL.to_errno();
            };
            match s.parse::<u64>() {
                Ok(v) => {
                    opts.max_inodes = Some(v);
                    0
                }
                Err(_) => EINVAL.to_errno(),
            }
        }
        // Let VFS standard parser handle `ro`, `rw`, `noatime`, `relatime`, etc. (and reject unknown keys!)
        _ => -(bindings::ENOPARAM as c_int),
    }
}

unsafe extern "C" fn granfs_reconfigure(fc: *mut bindings::fs_context) -> c_int {
    let root_dentry = unsafe { (*fc).root };
    if root_dentry.is_null() {
        return EINVAL.to_errno();
    }
    let sb = unsafe { (*root_dentry).d_sb };
    let gsb = unsafe { get_gsb(sb) };
    let opts = unsafe { &*((*fc).fs_private as *const GranfsMountOpts) };
    const GRANFS_SB_RDONLY: u32 = 1;
    let was_ro = unsafe { bindings::granfs_sb_rdonly(sb) };
    let want_ro = (unsafe { (*fc).sb_flags } & GRANFS_SB_RDONLY) != 0;

    if let Some(d) = opts.discard {
        gsb.discard_enabled.store(d, Ordering::Relaxed);
    }
    if let Some(c) = opts.checksum {
        gsb.checksum_enabled.store(c, Ordering::Relaxed);
    }
    if let Some(m) = opts.max_inodes {
        gsb.max_inodes.store(m, Ordering::Relaxed);
    }

    if !was_ro && want_ro {
        // Clean rw -> ro remount (e.g. root shutdown): flush page cache, WAL, and checkpoint!
        let rc = unsafe { bindings::granfs_sync_filesystem(sb) };
        if rc < 0 {
            return rc;
        }
        if let Err(e) = gsb.wal.flush_all(true) {
            return e.to_errno();
        }
        if let Err(e) = gsb.write_checkpoint() {
            return e.to_errno();
        }
    } else if was_ro && !want_ro {
        // ro -> rw remount (standard Linux boot!): reap crash orphans and arm checkpointer!
        if let Err(e) = gsb.reap_orphans() {
            return e.to_errno();
        }
        unsafe {
            bindings::granfs_schedule_delayed_work(gsb.ckpt_work.get(), BG_CKPT_INTERVAL_MS);
        }
    }
    0
}

unsafe extern "C" fn granfs_free_fc(fc: *mut bindings::fs_context) {
    let ptr = unsafe { (*fc).fs_private as *mut GranfsMountOpts };
    if !ptr.is_null() {
        unsafe {
            (*fc).fs_private = ptr::null_mut();
            drop(KBox::from_raw(ptr));
        }
    }
}

unsafe extern "C" fn granfs_get_tree(fc: *mut bindings::fs_context) -> c_int {
    unsafe { bindings::get_tree_bdev(fc, Some(granfs_fill_super)) }
}

static GRANFS_CONTEXT_OPS: bindings::fs_context_operations = {
    let mut ops: bindings::fs_context_operations = unsafe { core::mem::zeroed() };
    ops.parse_param = Some(granfs_parse_param);
    ops.get_tree = Some(granfs_get_tree);
    ops.reconfigure = Some(granfs_reconfigure);
    ops.free = Some(granfs_free_fc);
    ops
};

unsafe extern "C" fn granfs_init_fs_context(fc: *mut bindings::fs_context) -> c_int {
    let Ok(opts) = KBox::new(GranfsMountOpts::new(), GFP_KERNEL) else {
        return ENOMEM.to_errno();
    };
    unsafe {
        (*fc).fs_private = KBox::into_raw(opts).cast();
        (*fc).ops = &GRANFS_CONTEXT_OPS;
    }
    0
}

struct SyncFsType(UnsafeCell<bindings::file_system_type>);
unsafe impl Sync for SyncFsType {}

static GRANFS_FS_TYPE: SyncFsType = SyncFsType(UnsafeCell::new({
    let mut t: bindings::file_system_type = unsafe { core::mem::zeroed() };
    t.name = cstr_ptr(c"granfs");
    t.fs_flags = bindings::FS_REQUIRES_DEV as c_int;
    t.init_fs_context = Some(granfs_init_fs_context);
    t.kill_sb = Some(bindings::kill_block_super);
    t
}));

struct GranfsModule;

impl kernel::Module for GranfsModule {
    fn init(module: &'static ThisModule) -> Result<Self> {
        unsafe {
            (*GRANFS_FS_TYPE.0.get()).owner = module.as_ptr();
            let rc = bindings::register_filesystem(GRANFS_FS_TYPE.0.get());
            if rc < 0 {
                return Err(Error::from_errno(rc));
            }
        }
        pr_info!("granfs: GRANFS (Granola Filesystem) pure-Rust kernel module loaded!\n");
        Ok(GranfsModule)
    }
}

impl Drop for GranfsModule {
    fn drop(&mut self) {
        unsafe {
            let _ = bindings::unregister_filesystem(GRANFS_FS_TYPE.0.get());
        }
        pr_info!("granfs: unloaded\n");
    }
}
