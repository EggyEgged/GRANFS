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
mod blake3;
mod btree;
mod dedup;
mod format;
mod hot_pack;
mod inode;
mod metacache;
mod ondisk_btree;
mod tx;
mod v3_meta;
mod wal;

use allocator::ExtentAllocator;
use dedup::{
    is_valid_dedup_mb, DedupCandidate, DedupTable, DedupWork, DEDUP_DEFAULT_MB,
    DEDUP_DEFER_DELAY_MS, DEDUP_MAX_COALESCE_BLOCKS, DEDUP_MAX_DEFER_RETRIES,
    DEDUP_WORKER_BATCH_LIMIT,
};
use hot_pack::{
    finalize_hot_pack_in_ram, granfs_ioctl_pack_hot, prepare_hot_pack_in_checkpoint,
    rollback_hot_pack_in_checkpoint, HotPackCache, HotPackCommitPlan, HotPackGuard,
    GRANFS_IOC_PACK_HOT,
};
use tx::{
    estale_err, path_depth, validate_tx_rel_path, TxCommitPlan, TxDcacheInval, TxDirAttrSync,
    TxDirInsertPlan, TxDirRemovePlan, TxInodeNlinkSync, TxState, TxTable, TX_STATE_ABORTED,
    TX_STATE_COMMITTED, TX_STATE_COMMITTING, TX_STATE_OPEN, TX_UNLINK_MISSING_OK, TX_UNLINK_RMDIR,
};
use blake3::{
    blake3_keyed_le4k, zero_data_leaf_hash, MerkleGeometry, VERITY_BLOCK_SIZE,
    VERITY_BLOCK_SIZE_U64, VERITY_FANOUT, VERITY_HASH_ALG_BLAKE3, VERITY_HASH_SIZE,
    VERITY_KEY_LEAF, VERITY_KEY_NODE, VERITY_VERSION,
};
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use format::{
    align_down_u64, align_up_u64, hw_crc32c, kvec_insert, nonzero_crc, validate_name, BinReader,
    NofsGuard, Superblock, Timestamp, VmallocBuf, BLOCK_SIZE, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE,
    DEFAULT_MAX_EPHEMERAL_INODES, EPHEMERAL_INO_BASE, GRANFS_SUPER_MAGIC, INLINE_MAX_SIZE,
    MAX_EPHEMERAL_INO, MAX_INLINE_RAM_BUDGET, MAX_SNAPSHOTS, MAX_SYMLINK_LEN,
    MAX_XATTRS_PER_INODE, MAX_XATTR_NAME_LEN, MAX_XATTR_VALUE_LEN, NODE_TYPE_SNAP, ROOT_INO,
    VIRTUAL_CTL_INO, VIRTUAL_GRANFS_DIR_INO, VIRTUAL_SNAPSHOTS_DIR_INO, VIRTUAL_STATS_INO,
};
use inode::{
    stat_blocks_from_meta, validate_extent, DirDelta, Extent, ExtentList, GranfsInode,
    PendingDioExtent, SnapDescriptor, DIRTY_ATTR, DIRTY_CRCS, DIRTY_DIR, DIRTY_EXTENTS,
    DIRTY_INLINE, DIRTY_NEW, DIRTY_ORPHAN, DIRTY_SYMLINK, DIRTY_VERITY, DIRTY_XATTR, EPHEM_CHILD,
    DIRTY_HOT_PACK, EPHEM_DURABLE, EPHEM_ROOT, INODE_F_EPHEMERAL, INODE_F_VERITY,
};
use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
use kernel::prelude::*;
use metacache::{BTreeKey, MetaCache, VerifyCtx};
use ondisk_btree::{
    apply_ops_cow, decode_block_crc_chunk, diff_meta_trees_pruned, encode_snap_drop,
    encode_snap_live, lookup_item, prepare_alloc_tree_commit, read_snapshot_meta_items,
    read_tree_root_gen, reclaim_dropped_snapshot_tree, rollback_cow_alloc_log, scan_range,
    write_nodes_plugged, CowOp, CowSnapCtx, MetaVerityRootItem, ALLOC_ITEM_AG_DESC,
    ALLOC_ITEM_FREE_RUN, ALLOC_ITEM_SHARED_REF, META_ITEM_BLOCK_CRC, SNAP_ITEM_DROP,
    SNAP_ITEM_LIVE,
};
use v3_meta::{
    append_captured_inode_ops, capture_dirty_inode, capture_staged_inode_for_commit,
    clear_dirty_inode_after_commit, collect_orphan_inos_from_tree, dir_has_any_entry_v3,
    ensure_crcs_loaded, ensure_dir_loaded, ensure_xattrs_loaded, fault_inode_from_meta_tree,
    lookup_dir_entry_v3, snap_get_inode_attr, snap_lookup_dir, snap_read_inline_or_extents,
    snap_read_symlink, snap_stream_dir, CapturedDirtyInode, MetaTreeRef,
};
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
const BG_CKPT_INTERVAL_MS: c_ulong = 30_000;
const DIRTY_INODE_CKPT_WATERMARK: u64 = 16_384;
const SNAP_INO_BIT: u64 = 1u64 << 61;
const SNAP_ID_SHIFT: u32 = 40;
const SNAP_INO_MASK: u64 = (1u64 << 40) - 1;

// Linux ioctl numbers (FITRIM = _IOWR('X', 121, struct fstrim_range),
// FS_IOC_SHUTDOWN = _IOR('X', 125, __u32), FS_IOC_GETVERSION = _IOR('v', 1, long),
// GRANFS_IOC_RESIZE_FS = _IOW('G', 0x01, GranfsResizeArgs))
const GRANFS_FITRIM_IOCTL: c_uint = 0xC018_5879;
const GRANFS_FS_IOC_SHUTDOWN: c_uint = 0x8004_587d;
const GRANFS_FS_IOC_GETVERSION: c_uint = 0x8008_7601;
const GRANFS_IOC_RESIZE_FS: c_uint = 0x4010_4701;
const GRANFS_IOC_SNAP_INFO: c_uint = 0xC138_4702;
const GRANFS_IOC_SNAP_DIFF: c_uint = 0xC040_4703;
const GRANFS_IOC_SNAP_READ_DATA: c_uint = 0xC040_4704;
const GRANFS_IOC_ENABLE_VERITY: c_uint = 0xC040_4705;
const GRANFS_IOC_MEASURE_VERITY: c_uint = 0x8040_4706;
const GRANFS_IOC_TX_BEGIN: c_uint = 0xC020_4707;
const GRANFS_IOC_TX_COMMIT: c_uint = 0xC020_4708;
const GRANFS_IOC_TX_ABORT: c_uint = 0x0000_4709;
const GRANFS_IOC_TX_UNLINK: c_uint = 0x4018_470A;

/// Sentinel `birth_gen` on staged TX extents reflinked from live files (`tx.reflink_pins` owns them).
const TX_REFLINK_BIRTH_GEN: u64 = u64::MAX;

const DEFAULT_AUTO_SNAP_INTERVAL_MS: u64 = 300_000;
const AUTO_SNAP_KEEP_5M: usize = 12;
const AUTO_SNAP_KEEP_1H: usize = 24;
const AUTO_SNAP_KEEP_1D: usize = 7;
const AUTO_SNAP_HEADROOM: usize = 16;

#[repr(C)]
struct GranfsResizeArgs {
    new_total_blocks: u64,
    flags: u64,
}

#[repr(C)]
struct GranfsSnapInfoArgs {
    snap_name: [u8; 256],
    name_len: u32,
    _pad0: u32,
    snap_id: u64,
    created_sec: i64,
    created_nsec: u32,
    _pad1: u32,
    snap_gen: u64,
    vol_uuid: [u8; 16],
}

#[repr(C)]
struct GranfsSnapDiffArgs {
    base_snap_id: u64,
    tgt_snap_id: u64,
    resume_ino: u64,
    out_ptr: u64,
    out_cap: u32,
    out_len: u32,
    has_more: u8,
    _pad: [u8; 7],
    nodes_visited: u64,
    nodes_pruned: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GranfsSnapDiffEntIo {
    ino: u64,
    kind: u8,
    _pad: [u8; 7],
}

#[repr(C)]
struct GranfsSnapReadDataArgs {
    snap_id: u64,
    ino: u64,
    offset_or_key: u64,
    out_ptr: u64,
    out_cap: u32,
    out_len: u32,
    mode: u32,
    item_type: u8,
    has_more: u8,
    _pad: [u8; 2],
    _reserved: [u64; 2],
}

const _: () = assert!(core::mem::size_of::<GranfsSnapInfoArgs>() == 312);
const _: () = assert!(core::mem::size_of::<GranfsSnapDiffArgs>() == 64);
const _: () = assert!(core::mem::size_of::<GranfsSnapDiffEntIo>() == 16);
const _: () = assert!(core::mem::size_of::<GranfsSnapReadDataArgs>() == 64);

#[repr(C)]
struct GranfsVerityEnableArgs {
    version: u32,
    hash_alg: u32,
    block_size: u32,
    flags: u32,
    data_size: u64,
    hash_blocks: u64,
    root_hash: [u8; 32],
}

#[repr(C)]
struct GranfsVerityMeasureArgs {
    version: u32,
    hash_alg: u32,
    block_size: u32,
    levels: u32,
    data_size: u64,
    hash_blocks: u64,
    root_hash: [u8; 32],
}

const _: () = assert!(core::mem::size_of::<GranfsVerityEnableArgs>() == 64);
const _: () = assert!(core::mem::size_of::<GranfsVerityMeasureArgs>() == 64);

#[repr(C)]
struct GranfsTxBeginArgs {
    flags: u32,
    tx_fd: i32,
    tx_id: u64,
    reserved: [u64; 2],
}

#[repr(C)]
struct GranfsTxCommitArgs {
    flags: u32,
    _pad: u32,
    generation: u64,
    committed_inodes: u64,
    reserved: u64,
}

#[repr(C)]
struct GranfsTxUnlinkArgs {
    path_ptr: u64,
    path_len: u32,
    flags: u32,
    reserved: u64,
}

const _: () = assert!(core::mem::size_of::<GranfsTxBeginArgs>() == 32);
const _: () = assert!(core::mem::size_of::<GranfsTxCommitArgs>() == 32);
const _: () = assert!(core::mem::size_of::<GranfsTxUnlinkArgs>() == 24);

const GRANFS_SHUTDOWN_DEFAULT: u32 = 0;
const GRANFS_SHUTDOWN_LOGFLUSH: u32 = 1;
const GRANFS_SHUTDOWN_NOLOGFLUSH: u32 = 2;
const GRANFS_VM_FAULT_SIGBUS: bindings::vm_fault_t = 0x000002;

// Supported Linux FS_*_FL file attribute flags
const GRANFS_SUPPORTED_FS_FLAGS: u32 = (bindings::FS_IMMUTABLE_FL
    | bindings::FS_APPEND_FL
    | bindings::FS_NOATIME_FL
    | bindings::FS_SYNC_FL
    | bindings::FS_NODUMP_FL) as u32;
const GRANFS_REPORTED_FS_FLAGS: u32 = GRANFS_SUPPORTED_FS_FLAGS | INODE_F_VERITY;
const GRANFS_INTERNAL_FS_FLAGS: u32 = INODE_F_EPHEMERAL;

const XATTR_POSIX_ACL_ACCESS: &[u8] = b"system.posix_acl_access";
const XATTR_POSIX_ACL_DEFAULT: &[u8] = b"system.posix_acl_default";
const XATTR_GRANFS_EPHEMERAL: &[u8] = b"user.granfs.ephemeral";

/// Parsed mount options carried on `fs_context->fs_private`.
struct GranfsMountOpts {
    discard: Option<bool>,
    checksum: Option<bool>,
    dedup: Option<bool>,
    dedup_mb: Option<u32>,
    max_inodes: Option<u64>,
    max_ephemeral_inodes: Option<u64>,
    norecovery: bool,
}

impl GranfsMountOpts {
    fn new() -> Self {
        Self {
            discard: None,
            checksum: None,
            dedup: None,
            dedup_mb: None,
            max_inodes: None,
            max_ephemeral_inodes: None,
            norecovery: false,
        }
    }
}

fn default_max_inodes() -> u64 {
    // v3 scales cleanly with on-disk CoW B+trees; `0` derives f_files dynamically from free blocks.
    0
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
    dirty_inos: UnsafeCell<KVVec<u64>>,
    deleted_inos: UnsafeCell<KVVec<u64>>,
}

unsafe impl Send for InodeShard {}
unsafe impl Sync for InodeShard {}

#[inline]
fn atomic_saturating_sub_u64(a: &AtomicU64, delta: u64) {
    if delta == 0 {
        return;
    }
    let _ = a.try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        Some(cur.saturating_sub(delta))
    });
}

fn push_deleted_sorted(vec: &mut KVVec<u64>, ino: u64) -> Result<bool> {
    match vec.binary_search(&ino) {
        Ok(_) => Ok(false),
        Err(pos) => {
            vec.push(ino, GFP_KERNEL)?;
            let mut i = vec.len() - 1;
            while i > pos {
                vec.as_mut_slice().swap(i, i - 1);
                i -= 1;
            }
            Ok(true)
        }
    }
}

impl InodeShard {
    fn new() -> Self {
        let lock = UnsafeCell::new(unsafe { core::mem::zeroed() });
        Self {
            lock,
            entries: UnsafeCell::new(KVec::new()),
            dirty_inos: UnsafeCell::new(KVVec::new()),
            deleted_inos: UnsafeCell::new(KVVec::new()),
        }
    }

    fn push_dirty(&self, ino: u64) -> Result {
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            let r = (&mut *self.dirty_inos.get()).push(ino, GFP_KERNEL).map_err(Into::into);
            bindings::granfs_rwsem_up_write(self.lock.get());
            r
        }
    }

    fn push_deleted(&self, ino: u64) -> Result<bool> {
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            let r = push_deleted_sorted(&mut *self.deleted_inos.get(), ino);
            bindings::granfs_rwsem_up_write(self.lock.get());
            r
        }
    }

    fn is_deleted(&self, ino: u64) -> bool {
        unsafe {
            bindings::granfs_rwsem_down_read(self.lock.get());
            let deleted = (&*self.deleted_inos.get()).binary_search(&ino).is_ok();
            bindings::granfs_rwsem_up_read(self.lock.get());
            deleted
        }
    }

    fn remove_and_mark_deleted(
        &self,
        ino: u64,
        mark_deleted: bool,
    ) -> (Option<*mut GranfsInode>, bool) {
        // SAFETY: `self.lock` guards both `entries` and `deleted_inos` for atomic transition.
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            let vec = &mut *self.entries.get();
            let removed = vec
                .binary_search_by_key(&ino, |&(k, _)| k)
                .ok()
                .and_then(|i| vec.remove(i).ok())
                .map(|(_, p)| p);
            let newly_marked = if mark_deleted {
                push_deleted_sorted(&mut *self.deleted_inos.get(), ino).unwrap_or(false)
            } else {
                false
            };
            bindings::granfs_rwsem_up_write(self.lock.get());
            (removed, newly_marked)
        }
    }

    fn snapshot_dirty_and_deleted(&self) -> Result<(KVVec<u64>, KVVec<u64>)> {
        let _nofs = NofsGuard::new();
        unsafe {
            bindings::granfs_rwsem_down_read(self.lock.get());
            let d_src = &*self.dirty_inos.get();
            let del_src = &*self.deleted_inos.get();
            let mut d = KVVec::with_capacity(d_src.len(), GFP_KERNEL);
            let mut del = KVVec::with_capacity(del_src.len(), GFP_KERNEL);
            let res = (|| -> Result {
                let d_vec = d.as_mut().map_err(|_| ENOMEM)?;
                for &v in d_src.iter() {
                    d_vec.push(v, GFP_KERNEL)?;
                }
                let del_vec = del.as_mut().map_err(|_| ENOMEM)?;
                for &v in del_src.iter() {
                    del_vec.push(v, GFP_KERNEL)?;
                }
                Ok(())
            })();
            bindings::granfs_rwsem_up_read(self.lock.get());
            match res {
                Ok(()) => Ok((d?, del?)),
                Err(e) => Err(e),
            }
        }
    }

    fn clear_dirty_and_deleted_after_commit(&self) {
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            (&mut *self.dirty_inos.get()).clear();
            (&mut *self.deleted_inos.get()).clear();
            bindings::granfs_rwsem_up_write(self.lock.get());
        }
    }

    unsafe fn init_lock(&self) {
        unsafe {
            bindings::granfs_rwsem_init_class(self.lock.get(), 0);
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

    fn remove_if_clean(
        &self,
        ino: u64,
        checkpoint_persisting: &AtomicBool,
        open_tx_count: u32,
        min_open_tx_seq: u64,
    ) -> Option<*mut GranfsInode> {
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            let vec = &mut *self.entries.get();
            let mut removed = None;
            if !checkpoint_persisting.load(Ordering::Acquire) {
                if let Ok(i) = vec.binary_search_by_key(&ino, |&(k, _)| k) {
                    let p = vec[i].1;
                    let tx_keep = open_tx_count > 0
                        && (*p).tx_gen.load(Ordering::Acquire) > min_open_tx_seq;
                    let can_evict = !(*p).is_ephemeral_child()
                        && !(*p).is_tx_staged()
                        && !tx_keep
                        && (!(*p).is_ephemeral_root() || (*p).read(|m| m.dir.is_empty()));
                    if can_evict
                        && (*p).refcount.load(Ordering::Acquire) == 2
                        && (*p).dirty_flags.load(Ordering::Acquire) == 0
                        && !(*p).dirty_listed.load(Ordering::Acquire)
                        && !(*p).times_dirty.load(Ordering::Acquire)
                    {
                        removed = vec.remove(i).ok().map(|(_, ptr_v)| ptr_v);
                    }
                }
            }
            bindings::granfs_rwsem_up_write(self.lock.get());
            removed
        }
    }

    fn evict_orphaned_clean(&self, open_tx_count: u32, min_open_tx_seq: u64) -> (u64, u64) {
        let mut evicted: KVec<*mut GranfsInode> = KVec::new();
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            let vec = &mut *self.entries.get();
            let mut write_idx = 0usize;
            for read_idx in 0..vec.len() {
                let (ino, p) = vec[read_idx];
                let tx_keep = open_tx_count > 0
                    && (*p).tx_gen.load(Ordering::Acquire) > min_open_tx_seq;
                let can_evict = !(*p).is_ephemeral_child()
                    && !(*p).is_tx_staged()
                    && !tx_keep
                    && (!(*p).is_ephemeral_root() || (*p).read(|m| m.dir.is_empty()));
                let evict = ino > ROOT_INO
                    && can_evict
                    && (*p).refcount.load(Ordering::Acquire) == 1
                    && (*p).dirty_flags.load(Ordering::Acquire) == 0
                    && !(*p).dirty_listed.load(Ordering::Acquire)
                    && !(*p).times_dirty.load(Ordering::Acquire);
                if evict && evicted.push(p, GFP_KERNEL).is_ok() {
                    continue;
                }
                vec[write_idx] = (ino, p);
                write_idx += 1;
            }
            vec.truncate(write_idx);
            bindings::granfs_rwsem_up_write(self.lock.get());
        }
        let mut cnt = 0u64;
        let mut inline_freed = 0u64;
        for &p in evicted.iter() {
            cnt += 1;
            inline_freed += unsafe { (*p).read(|m| if m.is_inline { m.inline_data.len() as u64 } else { 0 }) };
            unsafe { GranfsInode::dec_ref(p) };
        }
        (cnt, inline_freed)
    }

    fn insert_if_absent(&self, ino: u64, ptr: *mut GranfsInode) -> Result<*mut GranfsInode> {
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            if (&*self.deleted_inos.get()).binary_search(&ino).is_ok() {
                bindings::granfs_rwsem_up_write(self.lock.get());
                return Err(ENOENT);
            }
            let vec = &mut *self.entries.get();
            let res = match vec.binary_search_by_key(&ino, |&(k, _)| k) {
                Ok(i) => {
                    let existing = vec[i].1;
                    (*existing).inc_ref();
                    Ok(existing)
                }
                Err(pos) => {
                    (*ptr).inc_ref();
                    match kvec_insert(vec, pos, (ino, ptr), GFP_KERNEL) {
                        Ok(()) => {
                            (*ptr).inc_ref();
                            Ok(ptr)
                        }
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
}

/// Per-`kiocb` CoW DIO descriptor (zero secondary heap alloc for <= 64 KiB aligned DIO).
struct GranfsDioReq {
    is_shared_lock: bool,
    is_ephemeral: bool,
    is_tx: bool,
    crc_failed: bool,
    ext_inline: [PendingDioExtent; 2],
    ext_inline_len: usize,
    ext_overflow: KVec<PendingDioExtent>,
    crc_inline: [(u64, u32); 16],
    crc_inline_len: usize,
    crc_overflow: KVec<(u64, u32)>,
}

impl GranfsDioReq {
    fn new(is_shared_lock: bool, is_ephemeral: bool, is_tx: bool) -> Result<KBox<Self>> {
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
                is_ephemeral,
                is_tx,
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
struct AutoSnapWork {
    dwork: UnsafeCell<bindings::delayed_work>,
    gsb: AtomicUsize,
}

#[repr(C)]
struct GranfsSb {
    ckpt_work: UnsafeCell<bindings::delayed_work>,
    auto_snap_work: AutoSnapWork,
    auto_snap_enabled: AtomicBool,
    auto_snap_in_flight: AtomicBool,
    auto_snap_interval_ms: AtomicU64,
    auto_snap_last_seq: AtomicU64,
    sb_ptr: *mut bindings::super_block,
    bdev: *mut bindings::block_device,
    sb_meta_lock: UnsafeCell<bindings::mutex>,
    checkpoint_quiesce: UnsafeCell<bindings::rw_semaphore>,
    ioend_wq: *mut bindings::workqueue_struct,
    sb_disk: UnsafeCell<Superblock>,
    shards: KVec<InodeShard>,
    dio_inflight: KVec<DioInflightShard>,
    allocator: KBox<ExtentAllocator>,
    wal: KBox<KernelWal>,
    metacache: KBox<MetaCache>,
    tree_root_lock: UnsafeCell<bindings::rw_semaphore>,
    snap_lock: UnsafeCell<bindings::rw_semaphore>,
    snapshots: UnsafeCell<KVec<SnapDescriptor>>,
    total_blocks_atomic: AtomicU64,
    active_snap_count: AtomicU32,
    last_snap_gen: AtomicU64,
    cur_birth_gen: AtomicU64,
    live_inode_count: AtomicU64,
    orphan_count: AtomicU64,
    dirty_inode_count: AtomicU64,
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
    norecovery: AtomicBool,
    forced_shutdown: AtomicBool,
    unmounting: AtomicBool,
    checkpoint_persisting: AtomicBool,
    pub max_inodes: AtomicU64,
    approx_inodes: AtomicU64,
    dirty_ckpt_watermark: u64,
    inline_ram_used: AtomicU64,
    inline_ram_budget: AtomicU64,
    pending_alloc_blks: AtomicU64,
    next_ephem_ino: AtomicU64,
    ephemeral_inode_count: AtomicU64,
    max_ephemeral_inodes: AtomicU64,
    dedup: KBox<DedupTable>,
    dedup_wanted_mb: AtomicU32,
    hot_pack_cache: KBox<HotPackCache>,
    next_pack_seq: AtomicU64,
    tx_table: TxTable,
    global_dir_seq: AtomicU64,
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

struct QuiesceWriteGuard<'a>(&'a UnsafeCell<bindings::rw_semaphore>);

impl Drop for QuiesceWriteGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        unsafe { bindings::granfs_rwsem_up_write(self.0.get()) };
    }
}

struct FilemapInvalidateGuard(*mut bindings::address_space);

impl FilemapInvalidateGuard {
    #[inline]
    unsafe fn lock(mapping: *mut bindings::address_space) -> Self {
        // SAFETY: caller holds `i_rwsem` and does not hold `checkpoint_quiesce`.
        unsafe { bindings::granfs_filemap_invalidate_lock(mapping) };
        Self(mapping)
    }
}

impl Drop for FilemapInvalidateGuard {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: balances `granfs_filemap_invalidate_lock(self.0)`.
        unsafe { bindings::granfs_filemap_invalidate_unlock(self.0) };
    }
}

unsafe extern "C" fn granfs_ckpt_work_fn(work: *mut bindings::work_struct) {
    let gsb = unsafe { &*(work as *const GranfsSb) };
    if gsb.unmounting.load(Ordering::Acquire) || gsb.is_shutdown() {
        return;
    }
    if !unsafe { bindings::granfs_sb_rdonly(gsb.sb_ptr) }
        && (gsb.wal.has_dirty_wal() || gsb.dirty_watermark_due())
    {
        let now_j = unsafe { bindings::granfs_jiffies() } as u64;
        let last_j = gsb.last_ckpt_jiffies.load(Ordering::Acquire);
        let interval = unsafe { bindings::granfs_msecs_to_jiffies(BG_CKPT_INTERVAL_MS) } as u64;
        let time_due = unsafe {
            bindings::granfs_time_after_eq(now_j as c_ulong, last_j.wrapping_add(interval) as c_ulong)
        };
        let _ = gsb.write_checkpoint_if_needed(time_due);
    }
    if !gsb.unmounting.load(Ordering::Acquire) && !gsb.is_shutdown() {
        unsafe {
            bindings::granfs_schedule_delayed_work(gsb.ckpt_work.get(), BG_CKPT_INTERVAL_MS);
        }
    }
}

struct IputGuard(*mut bindings::inode);

impl Drop for IputGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: balances successful `granfs_iget`.
            unsafe { bindings::iput(self.0) };
        }
    }
}

struct TwoNondirLockGuard(*mut bindings::inode, *mut bindings::inode);

impl Drop for TwoNondirLockGuard {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: balances `granfs_lock_two_nondirectories(self.0, self.1)`.
        unsafe { bindings::granfs_unlock_two_nondirectories(self.0, self.1) };
    }
}

fn find_exact_contiguous_extent(
    m: &inode::InodeMeta,
    loff: u64,
    len_bytes: u64,
    expect_phys: u64,
    out_crcs: Option<&mut [u32; 32]>,
) -> Option<u64> {
    if m.is_inline || m.nlink == 0 {
        return None;
    }
    let end = loff.checked_add(len_bytes)?;
    let (_, ext) = m.extents.find_covering(loff)?;
    let ext_end = ext.logical_offset.checked_add(ext.logical_len)?;
    if ext_end < end {
        return None;
    }
    let skip_blks = (loff.checked_sub(ext.logical_offset)?) / BLOCK_SIZE_U64;
    if ext.phys_block.checked_add(skip_blks)? != expect_phys {
        return None;
    }
    if let Some(crcs) = out_crcs {
        let start_blk = loff / BLOCK_SIZE_U64;
        let nblks = (len_bytes / BLOCK_SIZE_U64) as usize;
        if nblks <= crcs.len() {
            crcs[..nblks].fill(0);
            if !m.block_crcs.is_empty() {
                let _ = m.block_crcs.copy_window(start_blk, &mut crcs[..nblks]);
            }
        }
    }
    Some(ext.birth_gen)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DedupOutcome {
    Skipped,
    Swapped,
    Deferred,
}

#[inline(never)]
fn dedup_verify_and_swap_one(gsb: &GranfsSb, cand: DedupCandidate) -> DedupOutcome {
    let sb = gsb.sb_ptr;
    if gsb.unmounting.load(Ordering::Acquire)
        || gsb.is_shutdown()
        || gsb.dedup.is_stopping()
        || unsafe { bindings::granfs_sb_rdonly(sb) }
        || !unsafe { bindings::granfs_sb_active(sb) }
    {
        return DedupOutcome::Skipped;
    }
    if cand.len_blocks == 0
        || cand.len_blocks > DEDUP_MAX_COALESCE_BLOCKS
        || cand.cand_ino == 0
        || cand.cand_ino > format::MAX_REAL_INO
        || cand.target_ino == 0
        || cand.target_ino > format::MAX_REAL_INO
        || cand.cand_phys == cand.target_phys
        || (cand.cand_loff & (BLOCK_SIZE_U64 - 1)) != 0
        || (cand.target_loff & (BLOCK_SIZE_U64 - 1)) != 0
    {
        return DedupOutcome::Skipped;
    }
    let nblks_u64 = cand.len_blocks as u64;
    let Some(len_bytes) = nblks_u64.checked_mul(BLOCK_SIZE_U64) else {
        return DedupOutcome::Skipped;
    };
    let Some(cand_phys_end) = cand.cand_phys.checked_add(nblks_u64) else {
        return DedupOutcome::Skipped;
    };
    let Some(tgt_phys_end) = cand.target_phys.checked_add(nblks_u64) else {
        return DedupOutcome::Skipped;
    };
    // Reject overlapping physical spans.
    if cand.cand_phys < tgt_phys_end && cand.target_phys < cand_phys_end {
        return DedupOutcome::Skipped;
    }
    // Reject overlapping logical spans within the same inode.
    if cand.cand_ino == cand.target_ino {
        let (Some(cl_end), Some(tl_end)) = (
            cand.cand_loff.checked_add(len_bytes),
            cand.target_loff.checked_add(len_bytes),
        ) else {
            return DedupOutcome::Skipped;
        };
        if cand.cand_loff < tl_end && cand.target_loff < cl_end {
            return DedupOutcome::Skipped;
        }
    }
    if gsb.allocator.check_range(cand.cand_phys, nblks_u64).is_err()
        || gsb.allocator.check_range(cand.target_phys, nblks_u64).is_err()
    {
        return DedupOutcome::Skipped;
    }

    // SAFETY: `sb` is active and `dedup_wq` is drained before `kill_block_super` evicts inodes.
    let vfs_cand = unsafe { granfs_iget(sb, cand.cand_ino) };
    if unsafe { bindings::granfs_is_err(vfs_cand.cast()) } {
        return DedupOutcome::Skipped;
    }
    let _cand_put = IputGuard(vfs_cand);
    let vfs_tgt = unsafe { granfs_iget(sb, cand.target_ino) };
    if unsafe { bindings::granfs_is_err(vfs_tgt.cast()) } {
        return DedupOutcome::Skipped;
    }
    let _tgt_put = IputGuard(vfs_tgt);

    // SAFETY: valid GRANFS regular inodes have non-null `i_private` pointing to `GranfsInode`.
    let (cand_ok_pre, tgt_ok_pre) = unsafe {
        let c_reg = ((*vfs_cand).i_mode as u32 & (bindings::S_IFMT as u32)) == (bindings::S_IFREG as u32);
        let t_reg = ((*vfs_tgt).i_mode as u32 & (bindings::S_IFMT as u32)) == (bindings::S_IFREG as u32);
        (
            c_reg && !(*vfs_cand).i_private.is_null() && (*vfs_cand).__bindgen_anon_1.i_nlink > 0,
            t_reg && !(*vfs_tgt).i_private.is_null() && (*vfs_tgt).__bindgen_anon_1.i_nlink > 0,
        )
    };
    if !cand_ok_pre || !tgt_ok_pre {
        return DedupOutcome::Skipped;
    }
    let gi_cand = unsafe { get_gi(vfs_cand) };
    let gi_tgt = unsafe { get_gi(vfs_tgt) };
    if gi_cand.is_ephemeral()
        || gi_tgt.is_ephemeral()
        || gi_cand.is_tx_staged()
        || gi_tgt.is_tx_staged()
        || gi_cand.is_inline_atomic.load(Ordering::Acquire)
        || gi_tgt.is_inline_atomic.load(Ordering::Acquire)
        || gi_tgt.is_verity.load(Ordering::Acquire)
    {
        return DedupOutcome::Skipped;
    }

    // Never force synchronous writeback or contend on actively streaming foreground writers.
    // SAFETY: both inodes are pinned by `IputGuard` until function return.
    if unsafe {
        bindings::granfs_inode_has_dirty_pages(vfs_cand)
            || bindings::granfs_inode_has_dirty_pages(vfs_tgt)
    } {
        return DedupOutcome::Deferred;
    }

    // Non-blocking canonical-order lock so opportunistic dedup never stalls foreground writes.
    // SAFETY: both inodes are confirmed non-directory regular files on `sb`.
    if !unsafe { bindings::granfs_trylock_two_nondirectories(vfs_cand, vfs_tgt) } {
        return DedupOutcome::Deferred;
    }
    let _pair_lock = TwoNondirLockGuard(vfs_cand, vfs_tgt);

    let (Some(cand_l_last), Some(tgt_l_last)) = (
        cand.cand_loff
            .checked_add(len_bytes)
            .and_then(|v| v.checked_sub(1)),
        cand.target_loff
            .checked_add(len_bytes)
            .and_then(|v| v.checked_sub(1)),
    ) else {
        return DedupOutcome::Skipped;
    };
    // Flush dirty ranges and drain in-flight DIO in canonical pointer order BEFORE `checkpoint_quiesce` (H6).
    let flush_rc = unsafe {
        if vfs_cand == vfs_tgt {
            let r1 = bindings::granfs_filemap_write_and_wait_range(
                (*vfs_cand).i_mapping,
                cand.cand_loff as i64,
                cand_l_last as i64,
            );
            let r2 = bindings::granfs_filemap_write_and_wait_range(
                (*vfs_tgt).i_mapping,
                cand.target_loff as i64,
                tgt_l_last as i64,
            );
            bindings::granfs_inode_dio_wait(vfs_cand);
            if r1 < 0 { r1 } else { r2 }
        } else if (vfs_cand as usize) < (vfs_tgt as usize) {
            let r1 = bindings::granfs_filemap_write_and_wait_range(
                (*vfs_cand).i_mapping,
                cand.cand_loff as i64,
                cand_l_last as i64,
            );
            let r2 = bindings::granfs_filemap_write_and_wait_range(
                (*vfs_tgt).i_mapping,
                cand.target_loff as i64,
                tgt_l_last as i64,
            );
            bindings::granfs_inode_dio_wait(vfs_cand);
            bindings::granfs_inode_dio_wait(vfs_tgt);
            if r1 < 0 { r1 } else { r2 }
        } else {
            let r1 = bindings::granfs_filemap_write_and_wait_range(
                (*vfs_tgt).i_mapping,
                cand.target_loff as i64,
                tgt_l_last as i64,
            );
            let r2 = bindings::granfs_filemap_write_and_wait_range(
                (*vfs_cand).i_mapping,
                cand.cand_loff as i64,
                cand_l_last as i64,
            );
            bindings::granfs_inode_dio_wait(vfs_tgt);
            bindings::granfs_inode_dio_wait(vfs_cand);
            if r1 < 0 { r1 } else { r2 }
        }
    };
    if flush_rc < 0 {
        return DedupOutcome::Skipped;
    }

    let checksum_on = gsb.checksum_enabled.load(Ordering::Relaxed);
    if checksum_on {
        let _ = gsb.ensure_gi_crcs_loaded(gi_cand);
        if vfs_cand != vfs_tgt {
            let _ = gsb.ensure_gi_crcs_loaded(gi_tgt);
        }
    }

    let nblks = cand.len_blocks as usize;
    let mut cand_crcs = [0u32; 32];
    let mut tgt_crcs = [0u32; 32];

    // Snapshot candidate and target separately (never nest two `granfs_inode_rwsem` locks).
    let Some(cand_birth_gen) = gi_cand.read(|m| {
        find_exact_contiguous_extent(
            m,
            cand.cand_loff,
            len_bytes,
            cand.cand_phys,
            if checksum_on { Some(&mut cand_crcs) } else { None },
        )
    }) else {
        gsb.dedup.invalidate_slot(cand.hash64, cand.cand_phys);
        return DedupOutcome::Skipped;
    };
    let Some(tgt_birth_gen) = gi_tgt.read(|m| {
        find_exact_contiguous_extent(
            m,
            cand.target_loff,
            len_bytes,
            cand.target_phys,
            if checksum_on { Some(&mut tgt_crcs) } else { None },
        )
    }) else {
        return DedupOutcome::Skipped;
    };

    if checksum_on {
        for i in 0..nblks {
            if cand_crcs[i] != 0 && tgt_crcs[i] != 0 && cand_crcs[i] != tgt_crcs[i] {
                gsb.dedup.collisions.fetch_add(1, Ordering::Relaxed);
                gsb.dedup.invalidate_slot(cand.hash64, cand.cand_phys);
                return DedupOutcome::Skipped;
            }
        }
    }

    // 100% byte-for-byte disk verification outside `gi` locks and `checkpoint_quiesce`.
    let len_usize = len_bytes as usize;
    let cand_byte_off = match cand.cand_phys.checked_mul(BLOCK_SIZE_U64) {
        Some(v) => v,
        None => return DedupOutcome::Skipped,
    };
    let tgt_byte_off = match cand.target_phys.checked_mul(BLOCK_SIZE_U64) {
        Some(v) => v,
        None => return DedupOutcome::Skipped,
    };
    // SAFETY: called strictly on single-threaded `dedup_wq` worker while `!stopping`.
    let verify_opt = unsafe {
        gsb.dedup.with_scratch(|sc, st| -> Option<bool> {
            let rc1 = bindings::granfs_bdev_read(
                gsb.bdev,
                cand_byte_off,
                sc.as_mut_ptr().cast(),
                len_usize,
            );
            if rc1 < 0 {
                return None;
            }
            let rc2 = bindings::granfs_bdev_read(
                gsb.bdev,
                tgt_byte_off,
                st.as_mut_ptr().cast(),
                len_usize,
            );
            if rc2 < 0 {
                return None;
            }
            if sc[..len_usize] != st[..len_usize] {
                return Some(false);
            }
            if checksum_on {
                for i in 0..nblks {
                    let s = i * BLOCK_SIZE_USIZE;
                    let e = s + BLOCK_SIZE_USIZE;
                    let actual = nonzero_crc(hw_crc32c(&sc[s..e]));
                    if (cand_crcs[i] != 0 && actual != cand_crcs[i])
                        || (tgt_crcs[i] != 0 && actual != tgt_crcs[i])
                    {
                        return Some(false);
                    }
                }
            }
            Some(true)
        })
    };
    match verify_opt {
        Some(Some(true)) => {}
        Some(Some(false)) => {
            gsb.dedup.collisions.fetch_add(1, Ordering::Relaxed);
            gsb.dedup.invalidate_slot(cand.hash64, cand.cand_phys);
            return DedupOutcome::Skipped;
        }
        _ => return DedupOutcome::Skipped,
    }

    if gsb.unmounting.load(Ordering::Acquire)
        || gsb.is_shutdown()
        || gsb.dedup.is_stopping()
        || unsafe { bindings::granfs_sb_rdonly(sb) }
    {
        return DedupOutcome::Skipped;
    }

    let Ok(q) = gsb.begin_mutation() else {
        return DedupOutcome::Skipped;
    };

    // Re-verify candidate and atomically pin it live+durable while setting `has_shared_extents`
    // BEFORE releasing `gi_cand.read()` so `-o checksum=off` O_DIRECT writers never overwrite in place.
    let cand_pinned = gi_cand.read(|m| -> bool {
        if gi_cand.is_ephemeral() || gi_cand.is_tx_staged() {
            return false;
        }
        let Some(cur_gen) = find_exact_contiguous_extent(m, cand.cand_loff, len_bytes, cand.cand_phys, None) else {
            return false;
        };
        if cur_gen != cand_birth_gen {
            return false;
        }
        match gsb.allocator.try_inc_ref_live_durable(cand.cand_phys, nblks_u64) {
            Ok(true) => {
                gi_cand.has_shared_extents.store(true, Ordering::Release);
                true
            }
            _ => false,
        }
    });
    if !cand_pinned {
        drop(q);
        return DedupOutcome::Skipped;
    }

    let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
    let cur_birth_gen = gsb.current_birth_gen();
    let swap_res: Result<u64> = gi_tgt.write(|m| -> Result<u64> {
        if gi_tgt.is_ephemeral() || gi_tgt.is_tx_staged() || gi_tgt.is_verity.load(Ordering::Acquire) {
            return Err(EAGAIN);
        }
        let Some(cur_gen) = find_exact_contiguous_extent(m, cand.target_loff, len_bytes, cand.target_phys, None) else {
            return Err(EAGAIN);
        };
        if cur_gen != tgt_birth_gen {
            return Err(EAGAIN);
        }
        let cur_sz = m.size;
        let cur_mtime = m.mtime;
        let tgt_end = cand.target_loff.checked_add(len_bytes).ok_or(EINVAL)?;
        m.extents.splice_range_collect(
            cand.target_loff,
            tgt_end,
            Some(Extent {
                logical_offset: cand.target_loff,
                logical_len: len_bytes,
                phys_block: cand.cand_phys,
                phys_blocks: nblks_u64,
                birth_gen: cur_birth_gen,
            }),
            Some(&mut old_freed),
        )?;
        match gsb.wal.append(WalOp::CloneExtent {
            ino: gi_tgt.ino,
            logical_offset: cand.target_loff,
            logical_len: len_bytes,
            phys_block: cand.cand_phys,
            phys_blocks: nblks_u64,
            size: cur_sz,
            mtime: cur_mtime,
        }) {
            Ok(seq) => {
                gi_tgt.has_shared_extents.store(true, Ordering::Release);
                Ok(seq)
            }
            Err(e) => {
                let _ = m.extents.splice_range(
                    cand.target_loff,
                    tgt_end,
                    Some(Extent {
                        logical_offset: cand.target_loff,
                        logical_len: len_bytes,
                        phys_block: cand.target_phys,
                        phys_blocks: nblks_u64,
                        birth_gen: tgt_birth_gen,
                    }),
                );
                Err(e)
            }
        }
    });

    match swap_res {
        Ok(wal_seq) => {
            gsb.mark_dirty(gi_tgt, DIRTY_EXTENTS, wal_seq);
            let _ = gsb.free_physical_ranges(old_freed.as_slice(), wal_seq);
            drop(q);
            drop(_pair_lock);
            drop(_tgt_put);
            drop(_cand_put);
            gsb.dedup.hits.fetch_add(1, Ordering::Relaxed);
            gsb.dedup.blocks_saved.fetch_add(nblks_u64, Ordering::Relaxed);
            DedupOutcome::Swapped
        }
        Err(_) => {
            let _ = gsb.allocator.dec_ref(cand.cand_phys, nblks_u64);
            drop(q);
            DedupOutcome::Skipped
        }
    }
}

unsafe extern "C" fn granfs_dedup_work_fn(work: *mut bindings::work_struct) {
    // SAFETY: `dwork` (with `work_struct` at offset 0) is at byte offset 0 of `DedupWork`,
    // initialized with `gsb` pointer before arming.
    let dw = unsafe { &*(work as *const DedupWork) };
    let gsb_raw = dw.gsb.load(Ordering::Acquire) as *const GranfsSb;
    if gsb_raw.is_null() {
        return;
    }
    let gsb = unsafe { &*gsb_raw };
    let initial_len = gsb.dedup.queue_len();
    if initial_len == 0 {
        return;
    }
    let batch_cap = initial_len.min(DEDUP_WORKER_BATCH_LIMIT);
    let mut processed = 0usize;
    let mut swapped_any = false;
    let mut saw_deferred = false;
    while processed < batch_cap {
        if gsb.unmounting.load(Ordering::Acquire)
            || gsb.is_shutdown()
            || gsb.dedup.is_stopping()
            || !gsb.dedup.is_enabled()
            || unsafe { bindings::granfs_sb_rdonly(gsb.sb_ptr) }
            || !unsafe { bindings::granfs_sb_active(gsb.sb_ptr) }
        {
            break;
        }
        let Some((mut cand, _more)) = gsb.dedup.pop_one() else {
            break;
        };
        match dedup_verify_and_swap_one(gsb, cand) {
            DedupOutcome::Swapped => swapped_any = true,
            DedupOutcome::Deferred => {
                if cand.retries < DEDUP_MAX_DEFER_RETRIES {
                    cand.retries += 1;
                    gsb.dedup.requeue_deferred(cand);
                    saw_deferred = true;
                }
            }
            DedupOutcome::Skipped => {}
        }
        processed += 1;
    }
    // Batch WAL/checkpoint flush once per worker batch instead of per 128 KiB swap.
    if swapped_any && !gsb.unmounting.load(Ordering::Acquire) && !gsb.is_shutdown() {
        let _ = gsb.post_mutation_flush();
    }
    if gsb.dedup.queue_len() > 0 {
        let delay_ms = if initial_len > DEDUP_WORKER_BATCH_LIMIT {
            0
        } else if saw_deferred {
            DEDUP_DEFER_DELAY_MS
        } else {
            0
        };
        gsb.dedup.requeue_if_active(delay_ms);
    }
}

unsafe extern "C" fn granfs_auto_snap_work_fn(work: *mut bindings::work_struct) {
    // SAFETY: `dwork` is at byte offset 0 of `AutoSnapWork`, initialized with `gsb` before arming.
    let aw = unsafe { &*(work as *const AutoSnapWork) };
    let gsb_raw = aw.gsb.load(Ordering::Acquire) as *const GranfsSb;
    if gsb_raw.is_null() {
        return;
    }
    let gsb = unsafe { &*gsb_raw };
    if !gsb.auto_snap_enabled.load(Ordering::Acquire)
        || gsb.unmounting.load(Ordering::Acquire)
        || gsb.is_shutdown()
        || unsafe { bindings::granfs_sb_rdonly(gsb.sb_ptr) }
    {
        return;
    }
    let _ = gsb.run_auto_snap_once(false);
    if gsb.auto_snap_enabled.load(Ordering::Acquire)
        && !gsb.unmounting.load(Ordering::Acquire)
        && !gsb.is_shutdown()
        && !unsafe { bindings::granfs_sb_rdonly(gsb.sb_ptr) }
    {
        let delay = gsb.auto_snap_interval_ms.load(Ordering::Acquire) as c_ulong;
        unsafe {
            bindings::granfs_schedule_delayed_work(gsb.auto_snap_work.dwork.get(), delay);
        }
    }
}

fn format_utc_components(sec: i64) -> (i64, u32, u32, u32, u32, u32) {
    let z = sec.div_euclid(86400) + 719_468;
    let rem = sec.rem_euclid(86400) as u32;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let yr = y + if m <= 2 { 1 } else { 0 };
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    (yr, m, d, hh, mm, ss)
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

    #[inline]
    fn verify_ctx(&self) -> VerifyCtx {
        let sb = unsafe { &*self.sb_disk.get() };
        VerifyCtx {
            uuid: sb.uuid,
            data_start_block: sb.data_start_block,
            total_blocks: self.total_blocks_atomic.load(Ordering::Acquire),
        }
    }

    #[inline]
    fn meta_tree_ref(&self) -> MetaTreeRef {
        unsafe { bindings::granfs_rwsem_down_read(self.tree_root_lock.get()) };
        let sb = unsafe { &*self.sb_disk.get() };
        let r = MetaTreeRef {
            root_block: sb.meta_root_block,
            tree_height: sb.meta_tree_height,
            max_gen: sb.generation,
        };
        unsafe { bindings::granfs_rwsem_up_read(self.tree_root_lock.get()) };
        r
    }

    #[inline]
    fn snap_ctx(&self) -> CowSnapCtx {
        CowSnapCtx {
            active_snap_count: self.active_snap_count.load(Ordering::Acquire),
            last_snap_gen: self.last_snap_gen.load(Ordering::Acquire),
        }
    }

    #[inline]
    fn current_birth_gen(&self) -> u64 {
        self.cur_birth_gen.load(Ordering::Acquire)
    }

    #[inline]
    fn is_extent_protected_by_snap(&self, birth_gen: u64) -> bool {
        let cnt = self.active_snap_count.load(Ordering::Acquire);
        if cnt == 0 {
            return false;
        }
        birth_gen <= self.last_snap_gen.load(Ordering::Acquire)
    }

    fn mark_dirty(&self, gi: &GranfsInode, flags: u32, wal_seq: u64) {
        if gi.is_tx_staged() {
            return;
        }
        if flags != 0 {
            gi.dirty_flags.fetch_or(flags, Ordering::AcqRel);
        }
        if wal_seq > 0 {
            let _ = gi.dirty_seq.fetch_max(wal_seq, Ordering::AcqRel);
        }
        if !gi.dirty_listed.swap(true, Ordering::AcqRel) {
            if self.shards[Self::shard_idx(gi.ino)].push_dirty(gi.ino).is_ok() {
                self.dirty_inode_count.fetch_add(1, Ordering::Relaxed);
            } else {
                gi.dirty_listed.store(false, Ordering::Release);
            }
        }
    }

    fn mark_deleted_ino(&self, ino: u64, was_uncheckpointed: bool) {
        if was_uncheckpointed {
            return;
        }
        if self.shards[Self::shard_idx(ino)].push_deleted(ino) == Ok(true) {
            self.dirty_inode_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn get_or_fault_inode(&self, ino: u64) -> Result<*mut GranfsInode> {
        if let Some(p) = self.get_inode(ino) {
            return Ok(p);
        }
        if ino >= EPHEMERAL_INO_BASE || self.shards[Self::shard_idx(ino)].is_deleted(ino) {
            return Err(ENOENT);
        }
        let tree = self.meta_tree_ref();
        let ctx = self.verify_ctx();
        let Some(fresh) = fault_inode_from_meta_tree(
            &self.metacache,
            self.bdev,
            &ctx,
            tree,
            &self.allocator,
            ino,
        )?
        else {
            return Err(ENOENT);
        };
        let installed = self.shards[Self::shard_idx(ino)].insert_if_absent(ino, fresh);
        unsafe { GranfsInode::dec_ref(fresh) };
        let ptr = installed?;
        if ptr == fresh {
            self.approx_inodes.fetch_add(1, Ordering::Relaxed);
        }
        Ok(ptr)
    }

    fn remove_inode(&self, ino: u64) {
        if let Some(old) = self.shards[Self::shard_idx(ino)].remove(ino) {
            self.approx_inodes.fetch_sub(1, Ordering::Relaxed);
            unsafe { GranfsInode::dec_ref(old) };
        }
    }

    #[inline]
    fn dirty_watermark_due(&self) -> bool {
        let dirty = self.dirty_inode_count.load(Ordering::Relaxed);
        if dirty >= self.dirty_ckpt_watermark {
            return true;
        }
        if dirty >= 128 || self.wal.live_span_blocks() >= 64 {
            let free = self.allocator.free_blocks();
            let reserve = self.ckpt_reserve_blocks();
            if free <= reserve.saturating_mul(2) {
                return true;
            }
        }
        false
    }

    fn evict_orphaned_clean_inodes(&self) {
        let open_tx = self.tx_table.open_tx_count.load(Ordering::Acquire);
        let min_seq = self.tx_table.min_open_tx_seq.load(Ordering::Acquire);
        let mut evicted_total = 0u64;
        let mut inline_total = 0u64;
        for shard in self.shards.iter() {
            let (c, il) = shard.evict_orphaned_clean(open_tx, min_seq);
            evicted_total += c;
            inline_total += il;
        }
        if evicted_total > 0 {
            self.approx_inodes.fetch_sub(evicted_total, Ordering::Relaxed);
        }
        if inline_total > 0 {
            self.inline_ram_used.fetch_sub(inline_total, Ordering::Relaxed);
        }
    }

    #[inline]
    fn ensure_gi_dir_loaded(&self, gi: &GranfsInode) -> Result {
        if gi.dir_loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let tree = self.meta_tree_ref();
        let ctx = self.verify_ctx();
        ensure_dir_loaded(&self.metacache, self.bdev, &ctx, tree, gi)
    }

    #[inline]
    fn ensure_gi_xattrs_loaded(&self, gi: &GranfsInode) -> Result {
        if gi.xattrs_loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let tree = self.meta_tree_ref();
        let ctx = self.verify_ctx();
        ensure_xattrs_loaded(&self.metacache, self.bdev, &ctx, tree, gi)
    }

    #[inline]
    fn ensure_gi_crcs_loaded(&self, gi: &GranfsInode) -> Result {
        if gi.crcs_loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        let tree = self.meta_tree_ref();
        let ctx = self.verify_ctx();
        ensure_crcs_loaded(&self.metacache, self.bdev, &ctx, tree, gi)
    }
}

#[inline]
fn mark_crc_dirty_blk(m: &mut inode::InodeMeta, blk_idx: u64) {
    if m.crc_dirty_all {
        return;
    }
    let dcid = blk_idx / 256;
    if !m.dirty_crc_chunks.iter().any(|&c| c == dcid) {
        if m.dirty_crc_chunks.len() >= 1024 || m.dirty_crc_chunks.push(dcid, GFP_KERNEL).is_err() {
            m.crc_dirty_all = true;
            m.dirty_crc_chunks.clear();
        }
    }
}

fn mark_crc_dirty_range(m: &mut inode::InodeMeta, start_blk: u64, count: usize) {
    if count == 0 || m.crc_dirty_all {
        return;
    }
    let first_cid = start_blk / 256;
    let last_cid = start_blk.saturating_add((count - 1) as u64) / 256;
    if last_cid.saturating_sub(first_cid) >= 64 {
        m.crc_dirty_all = true;
        m.dirty_crc_chunks.clear();
        return;
    }
    for cid in first_cid..=last_cid {
        if !m.dirty_crc_chunks.iter().any(|&c| c == cid) {
            if m.dirty_crc_chunks.len() >= 1024
                || m.dirty_crc_chunks.push(cid, GFP_KERNEL).is_err()
            {
                m.crc_dirty_all = true;
                m.dirty_crc_chunks.clear();
                break;
            }
        }
    }
}

impl GranfsSb {
    #[inline]
    fn sub_pending_alloc(&self, gi: &GranfsInode, delta: u64) {
        if delta == 0 {
            return;
        }
        let mut taken = 0u64;
        let _ = gi.pending_alloc_blks.try_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |cur| {
                taken = cur.min(delta);
                Some(cur - taken)
            },
        );
        if taken > 0 {
            let _ = self.pending_alloc_blks.try_update(
                Ordering::AcqRel,
                Ordering::Acquire,
                |cur| Some(cur.saturating_sub(taken)),
            );
        }
    }

    #[inline]
    fn sub_pending_new(&self, gi: &GranfsInode, delta: u64) {
        if delta == 0 {
            return;
        }
        let _ = gi.pending_new_blks.try_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |cur| Some(cur.saturating_sub(delta)),
        );
    }

    #[inline]
    fn base_ckpt_reserve_blocks(&self) -> u64 {
        let total = self.allocator.total_data_blocks();
        (total / 32).clamp(64, 4096).min(total / 8)
    }

    #[inline]
    fn ckpt_reserve_blocks(&self) -> u64 {
        let total = self.allocator.total_data_blocks();
        let base = self.base_ckpt_reserve_blocks();
        let dirty = self.dirty_inode_count.load(Ordering::Relaxed);
        let wal_blks = self.wal.live_span_blocks();
        // Reserve worst-case CoW working set for currently uncheckpointed dirty inodes
        // and WAL metadata payloads; drops back to `base` immediately after checkpoint.
        let dirty_cow = dirty.saturating_add(wal_blks.saturating_mul(2));
        base.saturating_add(dirty_cow).min(total / 4)
    }

    fn try_reserve_pending(&self, gi: &GranfsInode, fblks: u64, is_new_hole: bool) -> bool {
        if fblks == 0 {
            return true;
        }
        let reserve = self.ckpt_reserve_blocks();
        if self.allocator.free_blocks()
            < self
                .pending_alloc_blks
                .load(Ordering::Acquire)
                .saturating_add(fblks)
                .saturating_add(reserve)
            && self.allocator.deferred_blocks() > 0
        {
            let _ = self.wal.sync_to_with(self.wal.current_seq(), false);
            self.reap_deferred(self.wal.durable_seq());
        }
        let mut reserved = false;
        let _ = self.pending_alloc_blks.try_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |cur| {
                let free = self.allocator.free_blocks();
                if free >= cur.saturating_add(fblks).saturating_add(reserve) {
                    reserved = true;
                    Some(cur + fblks)
                } else {
                    None
                }
            },
        );
        if reserved {
            gi.pending_alloc_blks.fetch_add(fblks, Ordering::Relaxed);
            if is_new_hole {
                gi.pending_new_blks.fetch_add(fblks, Ordering::Relaxed);
            }
        }
        reserved
    }

    #[inline]
    fn available_data_blocks(&self) -> u64 {
        let reserve = self.ckpt_reserve_blocks();
        let mut free = self.allocator.free_blocks();
        let pending = self.pending_alloc_blks.load(Ordering::Acquire);
        if free <= pending.saturating_add(reserve)
            || (self.allocator.deferred_blocks() > 0
                && free < pending.saturating_add(reserve).saturating_add(4096))
        {
            if self.allocator.deferred_blocks() > 0 {
                let _ = self.wal.sync_to_with(self.wal.current_seq(), false);
                self.reap_deferred(self.wal.durable_seq());
            }
            free = self.allocator.free_blocks();
        }
        free.saturating_sub(
            self.pending_alloc_blks
                .load(Ordering::Acquire)
                .saturating_add(reserve),
        )
    }

    /// Reclaim temporarily reserved dirty-metadata CoW headroom via a checkpoint when
    /// `available_data_blocks() < need_blks`. Callers MUST NOT hold `checkpoint_quiesce`.
    fn ensure_space_for_meta_or_data(&self, need_blks: u64) -> bool {
        if self.available_data_blocks() >= need_blks {
            return true;
        }
        if self.dirty_inode_count.load(Ordering::Relaxed) > 0 || self.wal.has_dirty_wal() {
            let _ = self.write_checkpoint_if_needed(true);
        }
        self.available_data_blocks() >= need_blks
    }

    #[inline]
    fn check_inode_limit(&self) -> Result {
        let max = self.max_inodes.load(Ordering::Relaxed);
        if max > 0 && self.live_inode_count.load(Ordering::Relaxed) >= max {
            return Err(ENOSPC);
        }
        Ok(())
    }

    #[inline]
    fn check_ephemeral_inode_limit(&self) -> Result {
        let max = self.max_ephemeral_inodes.load(Ordering::Relaxed);
        if max > 0 && self.ephemeral_inode_count.load(Ordering::Relaxed) >= max {
            return Err(ENOSPC);
        }
        Ok(())
    }

    fn alloc_ephem_ino(&self) -> Result<u64> {
        let ino = self.next_ephem_ino.fetch_add(1, Ordering::Relaxed);
        if ino < EPHEMERAL_INO_BASE || ino > MAX_EPHEMERAL_INO {
            return Err(ENOSPC);
        }
        Ok(ino)
    }

    #[inline]
    fn bump_dir_tx_gen(&self, dir_gi: &GranfsInode) {
        if !dir_gi.is_ephemeral_child() && !dir_gi.is_tx_staged() {
            let seq = self
                .global_dir_seq
                .fetch_add(1, Ordering::AcqRel)
                .saturating_add(1);
            dir_gi.tx_gen.store(seq, Ordering::Release);
        }
    }

    fn alloc_volatile_with_reclaim(
        &self,
        gi: &GranfsInode,
        hint: u64,
        count: u64,
    ) -> Result<u64> {
        let tx_id = gi.tx_id.load(Ordering::Acquire);
        if tx_id != 0 {
            let Some(tx_ptr) = self.tx_table.get(tx_id) else {
                return Err(estale_err());
            };
            let bytes = match count.checked_mul(BLOCK_SIZE_U64) {
                Some(b) => b,
                None => {
                    // SAFETY: `tx_ptr` refcount was acquired from `tx_table.get`.
                    unsafe { TxTable::put(tx_ptr) };
                    return Err(ENOSPC);
                }
            };
            // SAFETY: `tx_ptr` refcount is held across this check and released below.
            let res = unsafe {
                let tx = &*tx_ptr;
                if !tx.is_open_or_committing() {
                    Err(estale_err())
                } else {
                    match tx.try_reserve_bytes(bytes) {
                        Ok(()) => match self.allocator.alloc_tx_with_reclaim(
                            hint,
                            count,
                            &self.wal,
                            self.discard_bdev(),
                        ) {
                            Ok(phys) => Ok(phys),
                            Err(e) => {
                                tx.release_bytes(bytes);
                                Err(e)
                            }
                        },
                        Err(e) => Err(e),
                    }
                }
            };
            // SAFETY: balances `tx_table.get`.
            unsafe { TxTable::put(tx_ptr) };
            return res;
        }
        self.allocator
            .alloc_ephemeral_with_reclaim(hint, count, &self.wal, self.discard_bdev())
    }

    fn free_volatile(&self, gi: &GranfsInode, phys: u64, count: u64) -> Result {
        let tx_id = gi.tx_id.load(Ordering::Acquire);
        if tx_id != 0 {
            self.allocator.free_tx_range(phys, count)?;
            if let Some(tx_ptr) = self.tx_table.get(tx_id) {
                // SAFETY: `tx_ptr` refcount is held across `release_bytes`.
                unsafe {
                    (*tx_ptr).release_bytes(count.saturating_mul(BLOCK_SIZE_U64));
                    TxTable::put(tx_ptr);
                }
            }
            return Ok(());
        }
        self.allocator.free_ephemeral(phys, count)
    }

    fn free_volatile_ranges(&self, gi: &GranfsInode, ranges: &[(u64, u64, u64)]) -> Result {
        let is_tx = gi.is_tx_staged();
        for &(phys, len, birth_gen) in ranges {
            if is_tx && birth_gen == TX_REFLINK_BIRTH_GEN {
                self.allocator.release_tx_pinned_range(phys, len)?;
                continue;
            }
            self.free_volatile(gi, phys, len)?;
        }
        Ok(())
    }

    fn free_ephemeral_ranges(&self, ranges: &[(u64, u64, u64)]) -> Result {
        for &(phys, len, _) in ranges {
            self.allocator.free_ephemeral(phys, len)?;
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

    fn free_physical_ranges(&self, ranges: &[(u64, u64, u64)], wal_seq: u64) -> Result {
        for &(phys, len, birth_gen) in ranges {
            if self.is_extent_protected_by_snap(birth_gen) {
                continue;
            }
            self.allocator.dec_ref_deferred(phys, len, wal_seq)?;
        }
        Ok(())
    }

    /// Reap unlinked `nlink == 0` crash orphans (`O(orphans)`; `O(1)` skip when `orphan_count == 0`).
    /// Callers MUST ensure the filesystem is writable (never invoke on active `ro` mounts).
    fn reap_orphans(&self) -> Result {
        if self.orphan_count.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let tree = self.meta_tree_ref();
        let ctx = self.verify_ctx();
        let mut candidate_inos =
            collect_orphan_inos_from_tree(&self.metacache, self.bdev, &ctx, tree)?;
        // Also collect any unlinked inodes currently pinned in RAM shards (e.g. from WAL replay).
        for shard in self.shards.iter() {
            unsafe {
                bindings::granfs_rwsem_down_read(shard.lock.get());
                let vec = &*shard.entries.get();
                for &(ino, p) in vec.iter() {
                    if ino > ROOT_INO
                        && !(*p).is_tx_staged()
                        && (*p).refcount.load(Ordering::Acquire) == 1
                        && (*p).read(|m| m.nlink == 0)
                        && !candidate_inos.iter().any(|&o| o == ino)
                    {
                        let _ = candidate_inos.push(ino, GFP_KERNEL);
                    }
                }
                bindings::granfs_rwsem_up_read(shard.lock.get());
            }
        }

        for &ino in candidate_inos.iter() {
            if ino <= ROOT_INO {
                continue;
            }
            let Ok(p) = self.get_or_fault_inode(ino) else {
                continue;
            };
            let should_reap = unsafe {
                !(*p).is_tx_staged()
                    && (*p).refcount.load(Ordering::Acquire) <= 2
                    && (*p).read(|m| m.nlink == 0)
            };
            if !should_reap {
                unsafe { GranfsInode::dec_ref(p) };
                continue;
            }
            let mut res: Result = Ok(());
            if let Err(e) = self.wal.append(WalOp::DeleteInode { ino }) {
                res = Err(e);
            } else {
                let del_seq = self.wal.current_seq();
                let was_new = unsafe { ((*p).dirty_flags.load(Ordering::Acquire) & DIRTY_NEW) != 0 };
                unsafe {
                    (*p).write(|m| {
                        if m.is_inline && !m.inline_data.is_empty() {
                            self.inline_ram_used
                                .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                            m.inline_data.clear();
                        }
                        for ext in m.extents.iter() {
                            if self.is_extent_protected_by_snap(ext.birth_gen) {
                                continue;
                            }
                            if let Err(e) = self.allocator.dec_ref_deferred(
                                ext.phys_block,
                                ext.phys_blocks,
                                del_seq,
                            ) {
                                res = Err(e);
                            }
                        }
                        for ext in m.verity_extents.iter() {
                            for b in 0..ext.phys_blocks {
                                self.metacache.invalidate_block(ext.phys_block + b);
                            }
                            if self.is_extent_protected_by_snap(ext.birth_gen) {
                                continue;
                            }
                            if let Err(e) = self.allocator.dec_ref_deferred(
                                ext.phys_block,
                                ext.phys_blocks,
                                del_seq,
                            ) {
                                res = Err(e);
                            }
                        }
                        m.extents.clear();
                        m.verity_extents.clear();
                        m.verity_root = None;
                        m.block_crcs.clear();
                    });
                }
                let (old, newly_marked) =
                    self.shards[Self::shard_idx(ino)].remove_and_mark_deleted(ino, !was_new);
                if let Some(old_p) = old {
                    self.approx_inodes.fetch_sub(1, Ordering::Relaxed);
                    unsafe { GranfsInode::dec_ref(old_p) };
                }
                atomic_saturating_sub_u64(&self.live_inode_count, 1);
                atomic_saturating_sub_u64(&self.orphan_count, 1);
                if newly_marked {
                    self.dirty_inode_count.fetch_add(1, Ordering::Relaxed);
                }
            }
            unsafe { GranfsInode::dec_ref(p) };
            res?;
        }
        Ok(())
    }

    #[inline]
    fn is_shutdown(&self) -> bool {
        self.forced_shutdown.load(Ordering::Acquire)
    }

    fn check_cp_latch(&self) -> Result {
        if self.is_shutdown() {
            return Err(EIO);
        }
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
        if errno.abs() == (-ENOSPC.to_errno()) && self.allocator.deferred_blocks() > 0 {
            let _ = self.wal.flush_all(true);
            self.reap_deferred(self.wal.durable_seq());
        }
        self.write_checkpoint()
    }

    #[inline]
    fn begin_freeing_mutation(&self) -> Result<QuiesceReadGuard<'_>> {
        if self.is_shutdown() {
            return Err(EIO);
        }
        let errno = self.cp_latch.load(Ordering::Acquire);
        if errno != 0 && errno.abs() != (-ENOSPC.to_errno()) {
            self.check_cp_latch()?;
        }
        unsafe { bindings::granfs_rwsem_down_read(self.checkpoint_quiesce.get()) };
        Ok(QuiesceReadGuard(&self.checkpoint_quiesce))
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
        if self.is_shutdown() {
            return Err(EIO);
        }
        let mut flushed = self.wal.auto_flush();
        for _ in 0..8 {
            if flushed != Err(ENOSPC) || self.write_checkpoint_if_needed(true).is_err() {
                break;
            }
            flushed = self.wal.auto_flush();
        }
        if self.wal.needs_urgent_checkpoint() || self.dirty_watermark_due() {
            let _ = self.write_checkpoint_if_needed(false);
        } else if self.wal.should_checkpoint()
            && !self.unmounting.load(Ordering::Relaxed)
            && !self.is_shutdown()
        {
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
        if self.is_shutdown() {
            return;
        }
        let mut flushed = self.wal.auto_flush();
        for _ in 0..8 {
            if flushed != Err(ENOSPC) || self.write_checkpoint_if_needed(true).is_err() {
                break;
            }
            flushed = self.wal.auto_flush();
        }
        if self.wal.needs_urgent_checkpoint() || self.dirty_watermark_due() {
            let _ = self.write_checkpoint_if_needed(false);
        } else if self.wal.should_checkpoint()
            && !self.unmounting.load(Ordering::Relaxed)
            && !self.is_shutdown()
        {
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
        if self.is_shutdown() {
            return Err(EIO);
        }
        unsafe { bindings::granfs_mutex_lock(self.sb_meta_lock.get()) };
        let res = if !force
            && !self.wal.should_checkpoint()
            && !self.dirty_watermark_due()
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
        match self.write_checkpoint_locked_full(None, KVVec::new(), None) {
            Err(e) if e == ENOSPC && self.allocator.deferred_blocks() > 0 => {
                let _ = self.wal.flush_all(true);
                self.reap_deferred(self.wal.durable_seq());
                self.write_checkpoint_locked_full(None, KVVec::new(), None)
            }
            r => r,
        }
    }

    fn write_checkpoint_locked_with_resize(
        &self,
        grow: Option<(&crate::allocator::GrowPlan, u64, u32)>,
    ) -> Result {
        self.write_checkpoint_locked_full(grow, KVVec::new(), None)
    }

    fn invalidate_inode_hot_pack(&self, gi: &GranfsInode) {
        if gi.has_hot_pack.load(Ordering::Acquire) {
            if let Some(pid) = gi.read(|m| m.hot_pack.map(|h| h.pack_id)) {
                self.hot_pack_cache.invalidate(pid);
            }
        }
    }

    fn write_checkpoint_locked_full(
        &self,
        grow: Option<(&crate::allocator::GrowPlan, u64, u32)>,
        extra_snap_ops: KVVec<CowOp>,
        snap_create: Option<(&[u8], u64, Timestamp)>,
    ) -> Result {
        let _ = self.write_checkpoint_locked_full_inner(
            grow,
            extra_snap_ops,
            snap_create,
            None,
            None,
        )?;
        Ok(())
    }

    fn write_checkpoint_locked_with_tx(
        &self,
        tx_ptr: *mut TxState,
    ) -> Result<(u64, TxCommitPlan)> {
        let (gen, plan_opt) = self.write_checkpoint_locked_full_inner(
            None,
            KVVec::new(),
            None,
            Some(tx_ptr),
            None,
        )?;
        Ok((gen, plan_opt.ok_or(EIO)?))
    }

    fn write_checkpoint_locked_with_hot_pack(
        &self,
        plan: &mut HotPackCommitPlan,
    ) -> Result<u64> {
        let (gen, _) = self.write_checkpoint_locked_full_inner(
            None,
            KVVec::new(),
            None,
            None,
            Some(plan),
        )?;
        Ok(gen)
    }

    #[inline(never)]
    fn write_checkpoint_locked_full_inner(
        &self,
        grow: Option<(&crate::allocator::GrowPlan, u64, u32)>,
        mut extra_snap_ops: KVVec<CowOp>,
        snap_create: Option<(&[u8], u64, Timestamp)>,
        tx_commit: Option<*mut TxState>,
        mut hot_pack_commit: Option<&mut HotPackCommitPlan>,
    ) -> Result<(u64, Option<TxCommitPlan>)> {
        let _nofs = NofsGuard::new();
        let need_sync_reap = self.allocator.deferred_blocks() > 0
            && self.allocator.free_blocks() < self.ckpt_reserve_blocks().saturating_mul(2);
        if need_sync_reap || self.wal.has_pending_to_flush() {
            let _ = self.wal.flush_all(need_sync_reap);
            if need_sync_reap {
                self.reap_deferred(self.wal.durable_seq());
            }
        }
        unsafe { bindings::granfs_rwsem_down_read(self.tree_root_lock.get()) };
        let (prev_gen, prev_meta_root, prev_meta_h, prev_alloc_root, prev_alloc_h, prev_snap_root, prev_snap_h) = {
            let sb = unsafe { &*self.sb_disk.get() };
            (
                sb.generation,
                sb.meta_root_block,
                sb.meta_tree_height,
                sb.alloc_root_block,
                sb.alloc_tree_height,
                sb.snap_root_block,
                sb.snap_tree_height,
            )
        };
        unsafe { bindings::granfs_rwsem_up_read(self.tree_root_lock.get()) };
        let new_gen = prev_gen + 1;
        let prev_active_snap_cnt = self.active_snap_count.load(Ordering::Acquire);
        let prev_last_snap_gen = self.last_snap_gen.load(Ordering::Acquire);
        let prev_birth_gen = self.cur_birth_gen.load(Ordering::Acquire);

        struct PersistingGuard<'a>(&'a AtomicBool);
        impl Drop for PersistingGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        self.checkpoint_persisting.store(true, Ordering::SeqCst);
        let persisting_guard = PersistingGuard(&self.checkpoint_persisting);

        self.wal.set_checkpoint_phase(CKPT_PENDING);
        unsafe { bindings::granfs_rwsem_down_write(self.checkpoint_quiesce.get()) };
        let quiesce_w = QuiesceWriteGuard(&self.checkpoint_quiesce);

        if let Err(e) = self.wal.seal_checkpoint_frame() {
            self.wal.set_checkpoint_phase(CKPT_NONE);
            return Err(e);
        }
        self.wal.set_checkpoint_phase(CKPT_PERSISTING);

        let wal_seq = self.wal.current_seq();
        let next_ino = self.next_ino.load(Ordering::Relaxed);
        let mut next_snap_id = self.next_snap_id.load(Ordering::Relaxed);
        let live_inodes = self.live_inode_count.load(Ordering::Relaxed);
        let orphans = self.orphan_count.load(Ordering::Relaxed);

        let mut all_deleted: KVVec<u64> = KVVec::new();
        let mut captured_inos: KVVec<u64> = KVVec::new();
        let mut captured: KVVec<CapturedDirtyInode> = KVVec::new();
        let mut meta_alloc_blks: KVVec<u64> = KVVec::new();
        let mut snap_alloc_blks: KVVec<u64> = KVVec::new();
        let mut snap_created_inc_blk: Option<u64> = None;
        let mut meta_res_opt: Option<crate::ondisk_btree::CowMutateResult> = None;
        let mut snap_res_opt: Option<crate::ondisk_btree::CowMutateResult> = None;
        let mut alloc_res_opt: Option<crate::ondisk_btree::AllocCommitResult> = None;
        let mut tx_plan_opt: Option<TxCommitPlan> = None;
        let mut tx_promoted_ranges: KVVec<(u64, u64)> = KVVec::new();
        let mut tx_pin_promoted: KVec<(u64, u64)> = KVec::new();
        let mut tx_pin_inc_refd: KVec<(u64, u64)> = KVec::new();
        let mut tx_new_live_inodes = live_inodes;
        let mut tx_new_orphans = orphans;
        let commit_now = Timestamp::now();

        let mut snap_bumped = false;
        let persist_res = (|| -> Result<Option<SnapDescriptor>> {
            for shard in self.shards.iter() {
                let (d_inos, del_inos) = shard.snapshot_dirty_and_deleted()?;
                for ino in del_inos.into_iter() {
                    all_deleted.push(ino, GFP_KERNEL)?;
                }
                for ino in d_inos.into_iter() {
                    if let Some(p) = self.get_inode(ino) {
                        let cap_opt = unsafe { capture_dirty_inode(&*p) };
                        unsafe { GranfsInode::dec_ref(p) };
                        if let Some(cap) = cap_opt? {
                            captured_inos.push(ino, GFP_KERNEL)?;
                            captured.push(cap, GFP_KERNEL)?;
                        }
                    }
                }
            }

            if let Some(tx_ptr) = tx_commit {
                // SAFETY: `tx_ptr` is held with refcount >= 2 by caller in `COMMITTING` state.
                let tx_ref = unsafe { &*tx_ptr };
                let plan = plan_tx_commit(
                    self,
                    tx_ref,
                    new_gen + 1,
                    commit_now,
                    &mut captured_inos,
                    &mut captured,
                    &mut all_deleted,
                )?;
                tx_new_live_inodes = live_inodes
                    .saturating_add(plan.promoted_staged_inos.len() as u64)
                    .saturating_sub(plan.dead_inos.len() as u64);
                tx_new_orphans = orphans.saturating_add(plan.orphan_inos.len() as u64);
                tx_plan_opt = Some(plan);
            }

            // Reclaim any already-durable WAL deferred frees before committing `AllocTree`.
            self.reap_deferred(self.wal.durable_seq());

            if let Some(hp_plan) = hot_pack_commit.as_deref_mut() {
                prepare_hot_pack_in_checkpoint(
                    self,
                    hp_plan,
                    new_gen,
                    all_deleted.as_slice(),
                    &mut captured_inos,
                    &mut captured,
                )?;
            }

            if tx_commit.is_some() {
                if let Some(ref plan) = tx_plan_opt {
                    for &(pb, pc) in plan.tx_extents_to_promote.iter() {
                        self.allocator.promote_tx_range(pb, pc)?;
                        tx_promoted_ranges.push((pb, pc), GFP_KERNEL)?;
                    }
                    for &(pb, pc) in plan.tx_reflink_extents_to_promote.iter() {
                        self.allocator.promote_tx_pinned_range(
                            pb,
                            pc,
                            &mut tx_pin_promoted,
                            &mut tx_pin_inc_refd,
                        )?;
                    }
                }
            }

            self.cur_birth_gen.store(new_gen + 1, Ordering::Release);
            if snap_create.is_some() {
                self.active_snap_count.fetch_add(1, Ordering::AcqRel);
                self.last_snap_gen.store(new_gen, Ordering::Release);
                snap_bumped = true;
            }

            self.wal.ensure_data_barrier()?;
            let ctx = self.verify_ctx();
            let meta_tree = MetaTreeRef {
                root_block: prev_meta_root,
                tree_height: prev_meta_h,
                max_gen: prev_gen,
            };
            let sctx = CowSnapCtx {
                active_snap_count: prev_active_snap_cnt,
                last_snap_gen: prev_last_snap_gen,
            };

            let mut meta_ops: KVVec<CowOp> = KVVec::new();
            for &del_ino in all_deleted.iter() {
                meta_ops.push(
                    CowOp::DeleteRange(
                        BTreeKey::new(del_ino, ondisk_btree::META_ITEM_INODE, 0),
                        BTreeKey::new(del_ino, ondisk_btree::META_ITEM_MAX_PER_INODE, u64::MAX),
                    ),
                    GFP_KERNEL,
                )?;
                meta_ops.push(
                    CowOp::Delete(BTreeKey::new(
                        ondisk_btree::ORPHAN_OBJ_ID,
                        ondisk_btree::META_ITEM_ORPHAN,
                        del_ino,
                    )),
                    GFP_KERNEL,
                )?;
            }
            for cap in captured.iter() {
                append_captured_inode_ops(
                    &self.metacache,
                    self.bdev,
                    &ctx,
                    meta_tree,
                    &sctx,
                    &self.allocator,
                    cap,
                    &mut meta_ops,
                )?;
            }
            if let Some(ref plan) = tx_plan_opt {
                for &oino in plan.orphan_inos.iter() {
                    meta_ops.push(
                        CowOp::Upsert(
                            BTreeKey::new(
                                ondisk_btree::ORPHAN_OBJ_ID,
                                ondisk_btree::META_ITEM_ORPHAN,
                                oino,
                            ),
                            KVec::new(),
                        ),
                        GFP_KERNEL,
                    )?;
                }
            }

            let meta_res = apply_ops_cow(
                &self.metacache,
                self.bdev,
                &ctx,
                prev_meta_root,
                prev_meta_h,
                format::NODE_TYPE_META,
                prev_gen,
                new_gen,
                meta_ops,
                Some(&sctx),
                &self.allocator,
                u64::MAX,
                &mut || {
                    let blk = self.allocator.alloc_contiguous(next_ino, 1)?;
                    if meta_alloc_blks.push(blk, GFP_KERNEL).is_err() {
                        let _ = self.allocator.dec_ref(blk, 1);
                        return Err(ENOMEM);
                    }
                    Ok(blk)
                },
            )?;
            let new_meta_root_blk = meta_res.new_root_block;
            let new_meta_h = meta_res.new_height;
            meta_res_opt = Some(meta_res);

            let mut created_snap: Option<SnapDescriptor> = None;
            if let Some((sname, snap_id, ts)) = snap_create {
                self.allocator.inc_ref(new_meta_root_blk, 1)?;
                snap_created_inc_blk = Some(new_meta_root_blk);
                extra_snap_ops.push(
                    CowOp::Upsert(
                        BTreeKey::new(snap_id, SNAP_ITEM_LIVE, 0),
                        encode_snap_live(ts, new_meta_root_blk, new_meta_h, sname)?,
                    ),
                    GFP_KERNEL,
                )?;
                let mut nv = KVec::with_capacity(sname.len(), GFP_KERNEL)?;
                nv.extend_from_slice(sname, GFP_KERNEL)?;
                created_snap = Some(SnapDescriptor {
                    id: snap_id,
                    created_ts: ts,
                    meta_root_block: new_meta_root_blk,
                    meta_tree_height: new_meta_h,
                    name: nv,
                });
                next_snap_id = snap_id + 1;
            }

            let snap_res = apply_ops_cow(
                &self.metacache,
                self.bdev,
                &ctx,
                prev_snap_root,
                prev_snap_h,
                NODE_TYPE_SNAP,
                prev_gen,
                new_gen,
                extra_snap_ops,
                None,
                &self.allocator,
                u64::MAX,
                &mut || {
                    let blk = self.allocator.alloc_contiguous(next_ino, 1)?;
                    if snap_alloc_blks.push(blk, GFP_KERNEL).is_err() {
                        let _ = self.allocator.dec_ref(blk, 1);
                        return Err(ENOMEM);
                    }
                    Ok(blk)
                },
            )?;
            let new_snap_root_blk = snap_res.new_root_block;
            let new_snap_h = snap_res.new_height;
            snap_res_opt = Some(snap_res);

            let mut new_ags_buf: KVec<(u64, u64, u64)> = KVec::new();
            let mut extend_last_ag = None;
            if let Some((plan, _, _)) = grow {
                new_ags_buf = plan.collect_new_ag_bounds()?;
                if let Some((ext_s, ext_l)) = plan.extend_last_range {
                    extend_last_ag = Some(((plan.old_groups - 1) as u64, ext_s, ext_l));
                }
            }

            let alloc_res = prepare_alloc_tree_commit(
                &self.metacache,
                self.bdev,
                &ctx,
                prev_alloc_root,
                prev_alloc_h,
                prev_gen,
                new_gen,
                &self.allocator,
                wal_seq,
                new_ags_buf.as_slice(),
                extend_last_ag,
            )?;
            let new_alloc_root_blk = alloc_res.new_alloc_root;
            let new_alloc_h = alloc_res.new_alloc_height;
            alloc_res_opt = Some(alloc_res);

            let meta_nodes_len = meta_res_opt.as_ref().map_or(0, |r| r.nodes.len());
            let snap_nodes_len = snap_res_opt.as_ref().map_or(0, |r| r.nodes.len());
            let alloc_nodes_len = alloc_res_opt.as_ref().map_or(0, |r| r.nodes.len());
            let total_nodes = meta_nodes_len + snap_nodes_len + alloc_nodes_len;
            let mut all_nodes = KVVec::with_capacity(total_nodes, GFP_KERNEL)?;
            if let Some(mr) = meta_res_opt.as_mut() {
                let nodes_mv = core::mem::take(&mut mr.nodes);
                for n in nodes_mv.into_iter() {
                    all_nodes.push(n, GFP_KERNEL)?;
                }
            }
            if let Some(sr) = snap_res_opt.as_mut() {
                let nodes_mv = core::mem::take(&mut sr.nodes);
                for n in nodes_mv.into_iter() {
                    all_nodes.push(n, GFP_KERNEL)?;
                }
            }
            if let Some(ar) = alloc_res_opt.as_mut() {
                let nodes_mv = core::mem::take(&mut ar.nodes);
                for n in nodes_mv.into_iter() {
                    all_nodes.push(n, GFP_KERNEL)?;
                }
            }
            write_nodes_plugged(self.bdev, &self.metacache, new_gen, all_nodes.as_slice())?;

            let sb = unsafe { &mut *self.sb_disk.get() };
            let mut new_sb = KBox::new(sb.clone(), GFP_KERNEL)?;
            if let Some((_, new_total_blocks, new_num_groups)) = grow {
                new_sb.total_blocks = new_total_blocks;
                new_sb.num_alloc_groups = new_num_groups;
            }
            new_sb.generation = new_gen;
            new_sb.wal_head_seq = wal_seq;
            new_sb.wal_epoch = self.wal.epoch();
            new_sb.next_ino = next_ino;
            new_sb.next_snap_id = next_snap_id;
            new_sb.live_inode_count = tx_new_live_inodes;
            new_sb.orphan_count = tx_new_orphans;
            new_sb.active_snap_count = self.active_snap_count.load(Ordering::Acquire);
            new_sb.last_snap_gen = self.last_snap_gen.load(Ordering::Acquire);
            new_sb.free_blocks_hint = self
                .allocator
                .free_blocks()
                .saturating_add(self.allocator.ephemeral_blocks())
                .saturating_add(self.allocator.tx_blocks());
            new_sb.meta_root_block = new_meta_root_blk;
            new_sb.meta_tree_height = new_meta_h;
            new_sb.alloc_root_block = new_alloc_root_blk;
            new_sb.alloc_tree_height = new_alloc_h;
            new_sb.snap_root_block = new_snap_root_blk;
            new_sb.snap_tree_height = new_snap_h;

            let mut sb_buf = VmallocBuf::new_zeroed(BLOCK_SIZE_USIZE * 2)?;
            {
                let (blk0, blk1) = sb_buf.as_mut_slice().split_at_mut(BLOCK_SIZE_USIZE);
                let arr: &mut [u8; BLOCK_SIZE_USIZE] = blk0.try_into().map_err(|_| EINVAL)?;
                new_sb.encode(arr)?;
                blk1.copy_from_slice(blk0);
            }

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

            unsafe { bindings::granfs_rwsem_down_write(self.tree_root_lock.get()) };
            core::mem::swap(sb, &mut *new_sb);
            self.total_blocks_atomic
                .store(sb.total_blocks, Ordering::Release);
            unsafe { bindings::granfs_rwsem_up_write(self.tree_root_lock.get()) };
            Ok(created_snap)
        })();

        let created_snap = match persist_res {
            Ok(s) => {
                if let Some(ar) = alloc_res_opt.take() {
                    for &(ag, c_start, unused, patched) in ar.unused_chunks.iter() {
                        let _ = self.allocator.release_pool_tail(ag, c_start, unused);
                        if !patched {
                            self.allocator.mark_ags_dirty(&[ag as u64]);
                        }
                    }
                    for &old_blk in ar.superseded_blocks.iter() {
                        let _ = self.allocator.dec_ref_deferred(old_blk, 1, u64::MAX);
                    }
                }
                for &ino in captured_inos.iter() {
                    if let Some(p) = self.get_inode(ino) {
                        unsafe {
                            clear_dirty_inode_after_commit(&*p);
                            GranfsInode::dec_ref(p);
                        }
                    }
                }
                for shard in self.shards.iter() {
                    shard.clear_dirty_and_deleted_after_commit();
                }
                self.dirty_inode_count.store(0, Ordering::Release);
                if let (Some(tx_ptr), Some(ref plan)) = (tx_commit, tx_plan_opt.as_ref()) {
                    // Infallible in-RAM finalize strictly after primary+mirror SB FUA succeeded.
                    finalize_tx_commit_in_ram(
                        self,
                        tx_ptr,
                        plan,
                        new_gen + 1,
                        wal_seq,
                        commit_now,
                        tx_new_live_inodes,
                        tx_new_orphans,
                    );
                }
                if let Some(hp_plan) = hot_pack_commit.as_deref_mut() {
                    finalize_hot_pack_in_ram(self, hp_plan);
                }
                s
            }
            Err(e) => {
                if let Some(hp_plan) = hot_pack_commit.as_deref_mut() {
                    rollback_hot_pack_in_checkpoint(self, hp_plan);
                }
                if !tx_pin_promoted.is_empty() || !tx_pin_inc_refd.is_empty() {
                    self.allocator.rollback_tx_pinned_promote(
                        tx_pin_promoted.as_slice(),
                        tx_pin_inc_refd.as_slice(),
                    );
                }
                for &(pb, pc) in tx_promoted_ranges.iter().rev() {
                    let _ = self.allocator.rollback_tx_promote(pb, pc);
                }
                if let Some(tx_ptr) = tx_commit {
                    // SAFETY: `tx_ptr` is still held by caller; restore `OPEN` so caller can retry/abort.
                    unsafe { (*tx_ptr).state.store(TX_STATE_OPEN, Ordering::Release) };
                    self.tx_table.refresh_stats();
                }
                if let Some(ar) = alloc_res_opt.take() {
                    for &(ag, c_start, c_len, _) in ar.pool_chunks.iter() {
                        let _ = self.allocator.release_pool_tail(ag, c_start, c_len);
                    }
                }
                self.allocator.mark_all_ags_dirty();
                if let Some(sr) = snap_res_opt.take() {
                    rollback_cow_alloc_log(&self.allocator, sr.alloc_log.as_slice());
                }
                if let Some(inc_blk) = snap_created_inc_blk {
                    let _ = self.allocator.dec_ref(inc_blk, 1);
                }
                if let Some(mr) = meta_res_opt.take() {
                    rollback_cow_alloc_log(&self.allocator, mr.alloc_log.as_slice());
                }
                for &blk in snap_alloc_blks.iter().rev() {
                    let _ = self.allocator.dec_ref(blk, 1);
                }
                for &blk in meta_alloc_blks.iter().rev() {
                    let _ = self.allocator.dec_ref(blk, 1);
                }
                self.cur_birth_gen.store(prev_birth_gen, Ordering::Release);
                if snap_bumped {
                    self.active_snap_count
                        .store(prev_active_snap_cnt, Ordering::Release);
                    self.last_snap_gen.store(prev_last_snap_gen, Ordering::Release);
                }
                drop(persisting_guard);
                drop(quiesce_w);
                self.wal.set_checkpoint_phase(CKPT_NONE);
                return Err(e);
            }
        };

        drop(persisting_guard);
        drop(quiesce_w);
        self.wal.set_checkpoint_phase(CKPT_NONE);

        if let Some(desc) = created_snap {
            self.next_snap_id.store(desc.id + 1, Ordering::Release);
            unsafe { bindings::granfs_rwsem_down_write(self.snap_lock.get()) };
            let _ = unsafe { &mut *self.snapshots.get() }.push(desc, GFP_KERNEL);
            unsafe { bindings::granfs_rwsem_up_write(self.snap_lock.get()) };
        }

        self.wal.mark_checkpointed(wal_seq);
        self.allocator
            .release_checkpoint_deferred(wal_seq, self.discard_bdev());
        self.last_ckpt_jiffies.store(
            unsafe { bindings::granfs_jiffies() } as u64,
            Ordering::Release,
        );
        self.checkpoints.fetch_add(1, Ordering::Relaxed);
        self.evict_orphaned_clean_inodes();
        Ok((new_gen, tx_plan_opt))
    }

    /// Online filesystem grow (`GRANFS_IOC_RESIZE_FS`): pre-allocates new AGs under `GFP_NOFS`,
    /// commits updated `AllocTree` + primary/mirror superblock FUA BEFORE exposing new blocks
    /// to live allocators, then atomically commits allocator growth in RAM.
    fn resize_online(&self, requested_blocks: u64) -> Result {
        if self.is_shutdown() {
            return Err(EIO);
        }
        unsafe { bindings::granfs_mutex_lock(self.sb_meta_lock.get()) };
        let res = (|| -> Result {
            let bdev_bytes = unsafe { bindings::granfs_bdev_nr_bytes(self.bdev) };
            let bdev_blocks = bdev_bytes / BLOCK_SIZE_U64;
            let sb = unsafe { &*self.sb_disk.get() };
            let cur_total = sb.total_blocks;
            let data_start = sb.data_start_block;
            let target = if requested_blocks == 0 {
                bdev_blocks
            } else {
                requested_blocks
            };
            if target == cur_total {
                return Ok(());
            }
            if target < cur_total {
                return Err(Error::from_errno(-(bindings::EOPNOTSUPP as c_int)));
            }
            if target > bdev_blocks || target <= data_start {
                return Err(EINVAL);
            }
            let new_data_blocks = target.checked_sub(data_start).ok_or(EINVAL)?;
            let plan = self.allocator.prepare_grow(new_data_blocks)?;
            let new_num_groups = u32::try_from(plan.new_groups).map_err(|_| EINVAL)?;
            self.write_checkpoint_locked_with_resize(Some((&plan, target, new_num_groups)))?;
            self.cp_latch.store(0, Ordering::Release);
            self.allocator.commit_grow(plan);
            Ok(())
        })();
        unsafe { bindings::granfs_mutex_unlock(self.sb_meta_lock.get()) };
        res
    }

    /// O(1) CoW snapshot creation: flushes dirty state via incremental checkpoint, bumps
    /// `meta_root_block` refcount, and records `SNAP_ITEM_LIVE` in `SnapTree`.
    fn create_snapshot(&self, name: &[u8]) -> Result {
        validate_name(name)?;
        self.check_cp_latch()?;
        unsafe { bindings::granfs_mutex_lock(self.sb_meta_lock.get()) };
        let res = (|| -> Result {
            unsafe { bindings::granfs_rwsem_down_read(self.snap_lock.get()) };
            let snaps = unsafe { &*self.snapshots.get() };
            if snaps.len() >= MAX_SNAPSHOTS {
                unsafe { bindings::granfs_rwsem_up_read(self.snap_lock.get()) };
                return Err(ENOSPC);
            }
            for s in snaps.iter() {
                if s.name.as_slice() == name {
                    unsafe { bindings::granfs_rwsem_up_read(self.snap_lock.get()) };
                    return Err(EEXIST);
                }
            }
            unsafe { bindings::granfs_rwsem_up_read(self.snap_lock.get()) };

            let id = self.next_snap_id.load(Ordering::Relaxed);
            if id > format::MAX_SNAPSHOT_ID {
                return Err(ENOSPC);
            }
            let ts = Timestamp::now();
            self.write_checkpoint_locked_full(None, KVVec::new(), Some((name, id, ts)))?;
            self.cp_latch.store(0, Ordering::Release);
            Ok(())
        })();
        unsafe { bindings::granfs_mutex_unlock(self.sb_meta_lock.get()) };
        res
    }

    /// Crash-safe CoW snapshot deletion: marks `SNAP_ITEM_DROP` durably in `SnapTree`,
    /// reclaims unshared subtrees/extents, and commits reclaimed `AllocTree`.
    fn delete_snapshot(&self, name: &[u8]) -> Result {
        validate_name(name)?;
        self.check_cp_latch()?;
        unsafe { bindings::granfs_mutex_lock(self.sb_meta_lock.get()) };
        let res = (|| -> Result {
            // Reconcile dirty inodes while existing active_snap_count is still live.
            self.write_checkpoint_locked()?;

            unsafe { bindings::granfs_rwsem_down_write(self.snap_lock.get()) };
            let snaps = unsafe { &mut *self.snapshots.get() };
            let Some(pos) = snaps.iter().position(|s| s.name.as_slice() == name) else {
                unsafe { bindings::granfs_rwsem_up_write(self.snap_lock.get()) };
                return Err(ENOENT);
            };
            let dropped = snaps.remove(pos).map_err(|_| ENOENT)?;
            let rem_count = snaps.len() as u32;
            unsafe { bindings::granfs_rwsem_up_write(self.snap_lock.get()) };

            let mut step_a_ops: KVVec<CowOp> = KVVec::new();
            step_a_ops.push(
                CowOp::Delete(BTreeKey::new(dropped.id, SNAP_ITEM_LIVE, 0)),
                GFP_KERNEL,
            )?;
            step_a_ops.push(
                CowOp::Upsert(
                    BTreeKey::new(dropped.id, SNAP_ITEM_DROP, 0),
                    encode_snap_drop(dropped.meta_root_block, dropped.meta_tree_height)?,
                ),
                GFP_KERNEL,
            )?;
            self.write_checkpoint_locked_full(None, step_a_ops, None)?;

            let cur_gen = {
                unsafe { bindings::granfs_rwsem_down_read(self.tree_root_lock.get()) };
                let g = unsafe { (*self.sb_disk.get()).generation };
                unsafe { bindings::granfs_rwsem_up_read(self.tree_root_lock.get()) };
                g
            };
            let ctx = self.verify_ctx();
            reclaim_dropped_snapshot_tree(
                &self.metacache,
                self.bdev,
                &ctx,
                dropped.meta_root_block,
                dropped.meta_tree_height,
                cur_gen,
                &self.allocator,
                u64::MAX,
            )?;

            let mut step_b_ops: KVVec<CowOp> = KVVec::new();
            step_b_ops.push(
                CowOp::Delete(BTreeKey::new(dropped.id, SNAP_ITEM_DROP, 0)),
                GFP_KERNEL,
            )?;
            self.write_checkpoint_locked_full(None, step_b_ops, None)?;
            self.active_snap_count.store(rem_count, Ordering::Release);
            if rem_count == 0 {
                self.last_snap_gen.store(0, Ordering::Release);
            }
            self.cp_latch.store(0, Ordering::Release);
            Ok(())
        })();
        unsafe { bindings::granfs_mutex_unlock(self.sb_meta_lock.get()) };
        res
    }

    /// Resume any interrupted `SNAP_ITEM_DROP` deletions after crash recovery on rw mount.
    fn resume_dropped_snapshots(&self) -> Result {
        if self.is_shutdown() {
            return Err(EIO);
        }
        let ctx = self.verify_ctx();
        let (snap_root, snap_h, max_gen) = {
            unsafe { bindings::granfs_rwsem_down_read(self.tree_root_lock.get()) };
            let sb = unsafe { &*self.sb_disk.get() };
            let t = (sb.snap_root_block, sb.snap_tree_height, sb.generation);
            unsafe { bindings::granfs_rwsem_up_read(self.tree_root_lock.get()) };
            t
        };
        if snap_root == 0 || snap_h == 0 {
            return Ok(());
        }
        let mut drops: KVec<(u64, u64, u8)> = KVec::new();
        let mut scan_err: Option<Error> = None;
        scan_range(
            &self.metacache,
            self.bdev,
            &ctx,
            snap_root,
            snap_h,
            NODE_TYPE_SNAP,
            max_gen,
            BTreeKey::new(0, SNAP_ITEM_DROP, 0),
            BTreeKey::new(u64::MAX, SNAP_ITEM_DROP, u64::MAX),
            |k, val| {
                if k.item_type == SNAP_ITEM_DROP {
                    match ondisk_btree::decode_snap_drop(val) {
                        Ok((root, h)) => {
                            if let Err(e) = drops.push((k.obj_id, root, h), GFP_KERNEL) {
                                scan_err = Some(e.into());
                                return Ok(false);
                            }
                        }
                        Err(e) => {
                            scan_err = Some(e);
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            },
        )?;
        if let Some(e) = scan_err {
            return Err(e);
        }
        if drops.is_empty() {
            return Ok(());
        }

        unsafe { bindings::granfs_mutex_lock(self.sb_meta_lock.get()) };
        let res = (|| -> Result {
            let mut ops: KVVec<CowOp> = KVVec::with_capacity(drops.len(), GFP_KERNEL)?;
            for &(snap_id, root, h) in drops.iter() {
                reclaim_dropped_snapshot_tree(
                    &self.metacache,
                    self.bdev,
                    &ctx,
                    root,
                    h,
                    max_gen,
                    &self.allocator,
                    u64::MAX,
                )?;
                ops.push(CowOp::Delete(BTreeKey::new(snap_id, SNAP_ITEM_DROP, 0)), GFP_KERNEL)?;
            }
            self.write_checkpoint_locked_full(None, ops, None)?;
            self.cp_latch.store(0, Ordering::Release);
            Ok(())
        })();
        unsafe { bindings::granfs_mutex_unlock(self.sb_meta_lock.get()) };
        res
    }

    fn run_auto_snap_once(&self, force: bool) -> Result {
        if self.unmounting.load(Ordering::Acquire)
            || self.is_shutdown()
            || unsafe { bindings::granfs_sb_rdonly(self.sb_ptr) }
        {
            return Err(EROFS);
        }
        if self
            .auto_snap_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(());
        }
        struct InFlightGuard<'a>(&'a AtomicBool);
        impl Drop for InFlightGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = InFlightGuard(&self.auto_snap_in_flight);

        let cur_seq = self.wal.current_seq();
        if !force
            && self.dirty_inode_count.load(Ordering::Relaxed) == 0
            && cur_seq == self.auto_snap_last_seq.load(Ordering::Acquire)
        {
            return Ok(());
        }

        let now = Timestamp::now();
        let now_sec = now.sec.max(0) as u64;
        let today_bucket = now_sec / 86400;
        let hour_bucket = now_sec / 3600;

        let mut have_1d_today = false;
        let mut have_1h_hour = false;
        let mut headroom_victims: KVec<KVec<u8>> = KVec::new();
        let mut auto_all: KVec<(i64, u32, u64, KVec<u8>)> = KVec::new();

        unsafe { bindings::granfs_rwsem_down_read(self.snap_lock.get()) };
        let snaps = unsafe { &*self.snapshots.get() };
        let snap_count = snaps.len();
        let next_id = self.next_snap_id.load(Ordering::Relaxed);
        for s in snaps.iter() {
            let nb = s.name.as_slice();
            let sbuck = s.created_ts.sec.max(0) as u64;
            if nb.starts_with(b"auto-1d-") && sbuck / 86400 == today_bucket {
                have_1d_today = true;
            }
            if nb.starts_with(b"auto-1h-") && sbuck / 3600 == hour_bucket {
                have_1h_hour = true;
            }
            if nb.starts_with(b"auto-5m-")
                || nb.starts_with(b"auto-1h-")
                || nb.starts_with(b"auto-1d-")
            {
                let mut nv = KVec::new();
                if nv.extend_from_slice(nb, GFP_KERNEL).is_ok() {
                    let _ = auto_all.push(
                        (s.created_ts.sec, s.created_ts.nsec, s.id, nv),
                        GFP_KERNEL,
                    );
                }
            }
        }
        unsafe { bindings::granfs_rwsem_up_read(self.snap_lock.get()) };

        let headroom_cap = MAX_SNAPSHOTS.saturating_sub(AUTO_SNAP_HEADROOM);
        if snap_count >= headroom_cap {
            auto_all.as_mut_slice().sort_unstable_by(|a, b| {
                a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
            });
            let need_drop = snap_count.saturating_sub(headroom_cap) + 1;
            for (_, _, _, v) in auto_all.iter().take(need_drop) {
                let mut cp = KVec::new();
                if cp.extend_from_slice(v.as_slice(), GFP_KERNEL).is_ok() {
                    let _ = headroom_victims.push(cp, GFP_KERNEL);
                }
            }
            if headroom_victims.len() < need_drop {
                return Err(ENOSPC);
            }
        }
        for v in headroom_victims.iter() {
            let _ = self.delete_snapshot(v.as_slice());
        }

        let tier = if !have_1d_today {
            "1d"
        } else if !have_1h_hour {
            "1h"
        } else {
            "5m"
        };
        let (yr, mo, dy, hh, mm, ss) = format_utc_components(now.sec);
        let mut name_buf = [0u8; 64];
        struct NameWriter<'a>(&'a mut [u8], usize);
        impl core::fmt::Write for NameWriter<'_> {
            fn write_str(&mut self, s: &str) -> core::fmt::Result {
                let b = s.as_bytes();
                let take = b.len().min(self.0.len().saturating_sub(self.1));
                self.0[self.1..self.1 + take].copy_from_slice(&b[..take]);
                self.1 += take;
                Ok(())
            }
        }
        let nlen = {
            let mut nw = NameWriter(&mut name_buf, 0);
            let _ = core::fmt::Write::write_fmt(
                &mut nw,
                format_args!(
                    "auto-{}-{:04}{:02}{:02}_{:02}{:02}{:02}_{}",
                    tier, yr, mo, dy, hh, mm, ss, next_id
                ),
            );
            nw.1
        };
        self.create_snapshot(&name_buf[..nlen])?;
        self.auto_snap_last_seq
            .store(self.wal.current_seq(), Ordering::Release);

        // Enforce logarithmic bucket retention caps: 12 x 5m, 24 x 1h, 7 x 1d.
        let mut b5m: KVec<(i64, u32, u64, KVec<u8>)> = KVec::new();
        let mut b1h: KVec<(i64, u32, u64, KVec<u8>)> = KVec::new();
        let mut b1d: KVec<(i64, u32, u64, KVec<u8>)> = KVec::new();
        unsafe { bindings::granfs_rwsem_down_read(self.snap_lock.get()) };
        for s in unsafe { (*self.snapshots.get()).iter() } {
            let nb = s.name.as_slice();
            let dst = if nb.starts_with(b"auto-5m-") {
                Some(&mut b5m)
            } else if nb.starts_with(b"auto-1h-") {
                Some(&mut b1h)
            } else if nb.starts_with(b"auto-1d-") {
                Some(&mut b1d)
            } else {
                None
            };
            if let Some(vec) = dst {
                let mut nv = KVec::new();
                if nv.extend_from_slice(nb, GFP_KERNEL).is_ok() {
                    let _ = vec.push((s.created_ts.sec, s.created_ts.nsec, s.id, nv), GFP_KERNEL);
                }
            }
        }
        unsafe { bindings::granfs_rwsem_up_read(self.snap_lock.get()) };

        let mut victims: KVec<KVec<u8>> = KVec::new();
        for (bucket, cap) in [
            (b5m.as_mut_slice(), AUTO_SNAP_KEEP_5M),
            (b1h.as_mut_slice(), AUTO_SNAP_KEEP_1H),
            (b1d.as_mut_slice(), AUTO_SNAP_KEEP_1D),
        ] {
            if bucket.len() > cap {
                bucket.sort_unstable_by(|a, b| {
                    a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
                });
                for (_, _, _, v) in bucket.iter().take(bucket.len() - cap) {
                    let mut cp = KVec::new();
                    if cp.extend_from_slice(v.as_slice(), GFP_KERNEL).is_ok() {
                        let _ = victims.push(cp, GFP_KERNEL);
                    }
                }
            }
        }
        for v in victims.iter() {
            let _ = self.delete_snapshot(v.as_slice());
        }
        Ok(())
    }

    fn read_snap_file_verified(
        &self,
        stree: MetaTreeRef,
        ino: u64,
        offset: u64,
        max_len: usize,
    ) -> Result<VmallocBuf> {
        let ctx = self.verify_ctx();
        let Some(mi) = snap_get_inode_attr(&self.metacache, self.bdev, &ctx, stree, ino)? else {
            return Err(ENOENT);
        };
        if offset >= mi.size || max_len == 0 {
            return VmallocBuf::new_zeroed(0);
        }
        let want = ((mi.size - offset) as usize).min(max_len);
        let is_inline = (mi.inline_flags & ondisk_btree::INODE_FLAG_INLINE) != 0;
        let has_crcs = (mi.inline_flags & ondisk_btree::INODE_FLAG_HAS_CRCS) != 0
            && self.checksum_enabled.load(Ordering::Relaxed);
        let (inline_opt, extents) =
            snap_read_inline_or_extents(&self.metacache, self.bdev, &ctx, stree, ino, is_inline)?;
        let mut out = VmallocBuf::new_zeroed(want)?;
        if let Some(idata) = inline_opt {
            let avail = idata.len().saturating_sub(offset as usize).min(want);
            if avail > 0 {
                out.as_mut_slice()[..avail]
                    .copy_from_slice(&idata.as_slice()[offset as usize..offset as usize + avail]);
            }
            return Ok(out);
        }

        let end_off = offset + want as u64;
        let mut cached_crc_chunk: Option<(u64, [u32; 256])> = None;
        for ext in extents.iter() {
            let ext_end = ext.logical_offset.saturating_add(ext.logical_len);
            if ext_end <= offset || ext.logical_offset >= end_off {
                continue;
            }
            let ov_start = offset.max(ext.logical_offset);
            let ov_end = end_off.min(ext_end);
            let first_blk = (ov_start - ext.logical_offset) / BLOCK_SIZE_U64;
            let last_blk = (ov_end - 1 - ext.logical_offset) / BLOCK_SIZE_U64;
            let nblks = (last_blk - first_blk + 1) as usize;
            let mut blk_buf = VmallocBuf::new_zeroed(nblks * BLOCK_SIZE_USIZE)?;
            let rc = unsafe {
                bindings::granfs_bdev_read(
                    self.bdev,
                    (ext.phys_block + first_blk) * BLOCK_SIZE_U64,
                    blk_buf.as_mut_ptr().cast(),
                    nblks * BLOCK_SIZE_USIZE,
                )
            };
            if rc < 0 {
                return Err(Error::from_errno(rc));
            }
            if has_crcs {
                for bi in 0..nblks {
                    let lblk = ext.logical_offset / BLOCK_SIZE_U64 + first_blk + bi as u64;
                    let chunk_id = lblk / 256;
                    let slot = (lblk % 256) as usize;
                    let need_load = cached_crc_chunk.as_ref().map_or(true, |(cid, _)| *cid != chunk_id);
                    if need_load {
                        let mut arr = [0u32; 256];
                        if let Some(raw_chunk) = lookup_item(
                            &self.metacache,
                            self.bdev,
                            &ctx,
                            stree.root_block,
                            stree.tree_height,
                            format::NODE_TYPE_META,
                            stree.max_gen,
                            BTreeKey::new(ino, META_ITEM_BLOCK_CRC, chunk_id),
                        )? {
                            let (soff, cnt, bytes) = decode_block_crc_chunk(raw_chunk.as_slice())?;
                            for ci in 0..cnt as usize {
                                let off = ci * 4;
                                arr[soff as usize + ci] = u32::from_le_bytes([
                                    bytes[off],
                                    bytes[off + 1],
                                    bytes[off + 2],
                                    bytes[off + 3],
                                ]);
                            }
                        }
                        cached_crc_chunk = Some((chunk_id, arr));
                    }
                    let exp = cached_crc_chunk.as_ref().map_or(0, |(_, a)| a[slot]);
                    if exp != 0 {
                        let blk_slice = &blk_buf.as_slice()[bi * BLOCK_SIZE_USIZE..(bi + 1) * BLOCK_SIZE_USIZE];
                        if nonzero_crc(hw_crc32c(blk_slice)) != exp {
                            return Err(EIO);
                        }
                    }
                }
            }
            let base_phys_off = (ext.logical_offset + first_blk * BLOCK_SIZE_U64) as usize;
            let dst_off = (ov_start - offset) as usize;
            let src_off = (ov_start as usize) - base_phys_off;
            let copy_len = (ov_end - ov_start) as usize;
            out.as_mut_slice()[dst_off..dst_off + copy_len]
                .copy_from_slice(&blk_buf.as_slice()[src_off..src_off + copy_len]);
        }
        Ok(out)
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

#[inline]
unsafe fn read_vfs_times(vfs_ino: *mut bindings::inode) -> (Timestamp, Timestamp, Timestamp) {
    let (mut asec, mut ansec) = (0i64, 0u32);
    let (mut msec, mut mnsec) = (0i64, 0u32);
    let (mut csec, mut cnsec) = (0i64, 0u32);
    unsafe {
        bindings::granfs_inode_get_atime(vfs_ino, &mut asec, &mut ansec);
        bindings::granfs_inode_get_mtime(vfs_ino, &mut msec, &mut mnsec);
        bindings::granfs_inode_get_ctime(vfs_ino, &mut csec, &mut cnsec);
    }
    (
        Timestamp { sec: asec, nsec: ansec },
        Timestamp { sec: msec, nsec: mnsec },
        Timestamp { sec: csec, nsec: cnsec },
    )
}

#[inline]
unsafe fn set_vfs_mtime_ctime_exact(vfs_ino: *mut bindings::inode, ts: Timestamp) {
    let (atime, _, _) = unsafe { read_vfs_times(vfs_ino) };
    unsafe {
        bindings::granfs_inode_set_times(
            vfs_ino, atime.sec, atime.nsec, ts.sec, ts.nsec, ts.sec, ts.nsec,
        );
    }
}

#[inline]
unsafe fn sync_vfs_times_to_gi(vfs_ino: *mut bindings::inode, gi: &GranfsInode) -> Timestamp {
    let (atime, mtime, ctime) = unsafe { read_vfs_times(vfs_ino) };
    let changed = gi.write(|m| {
        let ch = m.atime != atime || m.mtime != mtime || m.ctime != ctime;
        m.atime = atime;
        m.mtime = mtime;
        m.ctime = ctime;
        ch
    });
    if changed {
        gi.times_dirty.store(true, Ordering::Release);
    }
    mtime
}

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
    if (fs_flags & INODE_F_VERITY) != 0 {
        i_fl |= bindings::S_VERITY as c_uint;
    }
    let mask = (bindings::S_IMMUTABLE
        | bindings::S_APPEND
        | bindings::S_NOATIME
        | bindings::S_SYNC
        | bindings::S_VERITY) as c_uint;
    // SAFETY: `vfs_ino` is a valid inode owned or locked by the caller.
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
            return bindings::granfs_err_ptr(ENOMEM.to_errno() as c_long).cast();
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
            let mut snap_tree: Option<MetaTreeRef> = None;
            bindings::granfs_rwsem_down_read(gsb.snap_lock.get());
            for snap in (*gsb.snapshots.get()).iter() {
                if snap.id == snap_id {
                    snap_tree = Some(MetaTreeRef {
                        root_block: snap.meta_root_block,
                        tree_height: snap.meta_tree_height,
                        max_gen: gsb.cur_birth_gen.load(Ordering::Acquire),
                    });
                    break;
                }
            }
            bindings::granfs_rwsem_up_read(gsb.snap_lock.get());

            if let Some(stree) = snap_tree {
                let ctx = gsb.verify_ctx();
                if let Ok(Some(mi)) =
                    snap_get_inode_attr(&gsb.metacache, gsb.bdev, &ctx, stree, orig_ino)
                {
                    (*vfs_ino).i_mode = (mi.mode & !0o222) as u16;
                    bindings::granfs_inode_set_uid_gid(vfs_ino, mi.uid, mi.gid);
                    bindings::granfs_set_nlink(vfs_ino, 1);
                    bindings::granfs_i_size_write(vfs_ino, mi.size as i64);
                    bindings::granfs_inode_set_times(
                        vfs_ino,
                        mi.atime.sec,
                        mi.atime.nsec,
                        mi.mtime.sec,
                        mi.mtime.nsec,
                        mi.ctime.sec,
                        mi.ctime.nsec,
                    );
                    if (mi.mode & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32) {
                        (*vfs_ino).i_op = &GRANFS_DIR_IOPS;
                        (*vfs_ino).__bindgen_anon_3.i_fop = &GRANFS_DIR_FOPS.0;
                    } else if (mi.mode & (bindings::S_IFMT as u32)) == (bindings::S_IFLNK as u32) {
                        (*vfs_ino).i_op = &GRANFS_SYMLINK_IOPS;
                    } else {
                        (*vfs_ino).i_op = &GRANFS_FILE_IOPS;
                        (*vfs_ino).__bindgen_anon_3.i_fop = &GRANFS_VIRTUAL_FOPS.0;
                    }
                    bindings::unlock_new_inode(vfs_ino);
                    return vfs_ino;
                }
            }
            bindings::iget_failed(vfs_ino);
            return bindings::granfs_err_ptr(ENOENT.to_errno() as c_long).cast();
        }

        match gsb.get_or_fault_inode(ino) {
            Ok(gi) => {
                populate_vfs_inode(sb, vfs_ino, gi);
                GranfsInode::dec_ref(gi);
                bindings::unlock_new_inode(vfs_ino);
                vfs_ino
            }
            Err(e) => {
                bindings::iget_failed(vfs_ino);
                bindings::granfs_err_ptr(e.to_errno() as c_long).cast()
            }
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
            let is_ephem = gi.is_ephemeral_child();
            let is_tx = gi.is_tx_staged();
            let is_non_wal = is_ephem || is_tx;
            let phys_block = if is_non_wal {
                gsb.alloc_volatile_with_reclaim(gi, gi.ino, 1)?
            } else {
                if gsb.available_data_blocks() == 0 {
                    return Err(ENOSPC);
                }
                gsb.allocator.alloc_contiguous_with_reclaim(
                    gi.ino,
                    1,
                    &gsb.wal,
                    gsb.discard_bdev(),
                )?
            };
            let blk_crc = if !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed) {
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
                if is_non_wal {
                    let _ = gsb.free_volatile(gi, phys_block, 1);
                } else {
                    let _ = gsb.allocator.dec_ref(phys_block, 1);
                }
                return Err(Error::from_errno(rc));
            }
            if !is_non_wal {
                gsb.wal.note_data_write();
            }
            let now = Timestamp::now();
            let cur_size = unsafe { bindings::granfs_i_size_read(inode) as u64 };
            let res: Result<Option<(u64, u32)>> = gi.write(|m| -> Result<Option<(u64, u32)>> {
                if !m.is_inline {
                    if is_non_wal {
                        let _ = gsb.free_volatile(gi, phys_block, 1);
                    } else {
                        let _ = gsb.allocator.dec_ref(phys_block, 1);
                    }
                    return Ok(None);
                }
                m.extents.splice_range(
                    0,
                    BLOCK_SIZE_U64,
                    Some(Extent {
                        logical_offset: 0,
                        logical_len: BLOCK_SIZE_U64,
                        phys_block,
                        phys_blocks: 1,
                        birth_gen: if is_non_wal { 0 } else { gsb.current_birth_gen() },
                    }),
                )?;
                if let Some(c) = blk_crc {
                    if let Err(e) = m.set_block_crc(0, c) {
                        let _ = m.extents.splice_range(0, BLOCK_SIZE_U64, None);
                        return Err(e);
                    }
                    mark_crc_dirty_blk(m, 0);
                }
                if !is_non_wal {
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
                }
                m.is_inline = false;
                gi.is_inline_atomic.store(false, Ordering::Release);
                m.inline_data.clear();
                gsb.inline_ram_used.fetch_sub(inline_len as u64, Ordering::Relaxed);
                m.mtime = now;
                unsafe {
                    (*inode).i_blocks = stat_blocks_from_meta(m);
                }
                if is_non_wal {
                    Ok(Some((0, 0)))
                } else {
                    let seq = gsb.wal.current_seq();
                    let dflags = DIRTY_INLINE
                        | DIRTY_EXTENTS
                        | DIRTY_ATTR
                        | if blk_crc.is_some() { DIRTY_CRCS } else { 0 };
                    Ok(Some((seq, dflags)))
                }
            });
            match res {
                Ok(Some((seq, dflags))) => {
                    if !is_non_wal {
                        gsb.mark_dirty(gi, dflags, seq);
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    if is_non_wal {
                        let _ = gsb.free_volatile(gi, phys_block, 1);
                    } else {
                        let _ = gsb.allocator.dec_ref(phys_block, 1);
                    }
                    return Err(e);
                }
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
    if gsb.is_shutdown() {
        return EIO.to_errno();
    }
    let gi = unsafe { get_gi(inode) };
    let pos_u = pos as u64;
    let len_u = length.max(1) as u64;
    let is_write = (flags & bindings::IOMAP_WRITE) != 0;
    let is_direct = (flags & bindings::IOMAP_DIRECT) != 0;

    let im = unsafe { &mut *iomap };
    im.bdev = gsb.bdev;
    im.flags = 0;

    if !is_write || (flags & bindings::IOMAP_ZERO) != 0 {
        let report_shared = (flags & bindings::IOMAP_REPORT) != 0;
        let maybe_shared = gi.has_shared_extents.load(Ordering::Acquire);
        gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(pos_u) {
                if report_shared && maybe_shared {
                    let ext_blk_pos = align_down_u64(pos_u, BLOCK_SIZE_U64);
                    let rel_blk = (ext_blk_pos.saturating_sub(ext.logical_offset)) / BLOCK_SIZE_U64;
                    let rem_blks = ext.phys_blocks.saturating_sub(rel_blk).max(1);
                    let (is_shared, run_blks) =
                        gsb.allocator.shared_run_len(ext.phys_block + rel_blk, rem_blks);
                    im.type_ = bindings::IOMAP_MAPPED as u16;
                    im.offset = (ext.logical_offset + rel_blk * BLOCK_SIZE_U64) as i64;
                    im.length = run_blks * BLOCK_SIZE_U64;
                    im.addr = (ext.phys_block + rel_blk) * BLOCK_SIZE_U64;
                    if is_shared {
                        im.flags |= bindings::IOMAP_F_SHARED as u16;
                    }
                } else {
                    im.type_ = bindings::IOMAP_MAPPED as u16;
                    im.offset = ext.logical_offset as i64;
                    im.length = ext.logical_len;
                    im.addr = ext.phys_block * BLOCK_SIZE_U64;
                }
            } else {
                im.type_ = bindings::IOMAP_HOLE as u16;
                im.offset = pos;
                im.addr = u64::MAX;
                im.length = if let Some(next) = m.extents.next_extent_after(pos_u) {
                    next.logical_offset.saturating_sub(pos_u).max(1)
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
        // Check available blocks for CoW/DELALLOC synchronously so disk-full returns `-ENOSPC`
        // (and `SIGBUS` on `page_mkwrite`).
        enum BufMap {
            Mapped(u64, u64, u64, bool),
            Delalloc(u64),
        }
        let is_ephem = gi.is_ephemeral_child();
        let is_tx = gi.is_tx_staged();
        let checksum_on = !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed);
        let maybe_shared = !is_ephem && gi.has_shared_extents.load(Ordering::Acquire);
        let avail_now = gsb.available_data_blocks();
        let mapped = gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(blk_start) {
                let rel_blk = (blk_start - ext.logical_offset) / BLOCK_SIZE_U64;
                let rem_blks = ext.phys_blocks.saturating_sub(rel_blk).max(1);
                let (is_shared, run_blks) = if maybe_shared {
                    gsb.allocator.shared_run_len(ext.phys_block + rel_blk, rem_blks)
                } else {
                    (false, rem_blks)
                };
                // Allow in-place checksummed writes into exclusive extents when disk is full (e.g. generic/546)
                // instead of failing buffered writes with ENOSPC while space for CoW is 0.
                let dedup_on = !is_ephem && gsb.dedup.is_enabled();
                let is_packed = !is_ephem && gi.has_hot_pack.load(Ordering::Acquire);
                let need_cow =
                    is_tx || is_shared || is_packed || ((checksum_on || dedup_on) && avail_now > 0);
                BufMap::Mapped(
                    blk_start,
                    run_blks * BLOCK_SIZE_U64,
                    ext.phys_block + rel_blk,
                    need_cow,
                )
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
            BufMap::Mapped(off, len, phys, need_cow) => {
                if need_cow {
                    let avail = avail_now;
                    if avail == 0 {
                        return ENOSPC.to_errno();
                    }
                    let rem_len = len.min(avail.saturating_mul(BLOCK_SIZE_U64));
                    im.type_ = bindings::IOMAP_MAPPED as u16;
                    im.offset = off as i64;
                    im.length = rem_len;
                    im.addr = phys * BLOCK_SIZE_U64;
                    im.flags = bindings::IOMAP_F_SHARED as u16;
                } else {
                    im.type_ = bindings::IOMAP_MAPPED as u16;
                    im.offset = off as i64;
                    im.length = len;
                    im.addr = phys * BLOCK_SIZE_U64;
                }
            }
            BufMap::Delalloc(len) => {
                let avail = gsb.available_data_blocks();
                if avail == 0 {
                    return ENOSPC.to_errno();
                }
                im.type_ = bindings::IOMAP_DELALLOC as u16;
                im.offset = blk_start as i64;
                im.length = len.min(avail.saturating_mul(BLOCK_SIZE_U64));
                im.addr = u64::MAX;
                im.flags = bindings::IOMAP_F_NEW as u16;
            }
        }
        return 0;
    }

    // `O_DIRECT` write path:
    // SAFETY: `iomap` is embedded in `struct iomap_iter` during `iomap_dio_rw`.
    let req_raw = unsafe { bindings::granfs_iomap_iter_private(iomap) as *mut GranfsDioReq };
    let is_ephem = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let checksum_on = !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed);
    let dedup_on = !is_ephem && !is_tx && gsb.dedup.is_enabled();
    let is_packed = !is_ephem && gi.has_hot_pack.load(Ordering::Acquire);
    let maybe_shared = !is_ephem && gi.has_shared_extents.load(Ordering::Acquire);
    if !checksum_on && !dedup_on && !is_packed && !is_tx && req_raw.is_null() {
        let fast_hit = gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(blk_start) {
                let ext_end = ext.logical_offset + ext.logical_len;
                let cov_end = blk_end.min(ext_end);
                let rel_blk = (blk_start - ext.logical_offset) / BLOCK_SIZE_U64;
                let cov_blks = ((cov_end - blk_start) / BLOCK_SIZE_U64).max(1);
                if (is_ephem || !gsb.is_extent_protected_by_snap(ext.birth_gen))
                    && (!maybe_shared
                        || gsb.allocator.is_exclusive(ext.phys_block + rel_blk, cov_blks))
                {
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
    if !req.is_ephemeral && !req.is_tx {
        let avail = gsb.available_data_blocks();
        if avail == 0 {
            return ENOSPC.to_errno();
        }
        req_blks = req_blks.min(avail);
    }
    let ag_hint = gi.ino ^ (blk_start >> 20);

    let alloc_fn = |blks: u64| -> Result<u64> {
        if req.is_ephemeral || req.is_tx {
            gsb.alloc_volatile_with_reclaim(gi, ag_hint, blks)
        } else {
            gsb.allocator
                .alloc_tx_with_reclaim(ag_hint, blks, &gsb.wal, gsb.discard_bdev())
        }
    };
    let phys_block = match alloc_fn(req_blks) {
        Ok(b) => b,
        Err(_) => {
            req_blks = 1;
            match alloc_fn(1) {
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
        if req.is_ephemeral || req.is_tx {
            let _ = gsb.free_volatile(gi, phys_block, req_blks);
        } else {
            let _ = gsb.allocator.free_tx_range(phys_block, req_blks);
        }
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
        let new_end = (pos as u64).saturating_add(written as u64);
        let cur_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let gi = unsafe { get_gi(inode) };
        let is_ephem = gi.is_ephemeral_child() || gi.is_tx_staged();
        if new_end > cur_sz {
            unsafe { bindings::granfs_i_size_write(inode, new_end as i64) };
        }
        let (atime, mtime, ctime) = unsafe { read_vfs_times(inode) };
        // M6 data=ordered: defer on-disk `m.size` and `DIRTY_ATTR` for durable files until
        // writeback ioend completion so checkpoints never expose `di_size > 0` with 0 extents.
        gi.write(|m| {
            if is_ephem && new_end > m.size {
                m.size = new_end;
            }
            m.atime = atime;
            m.mtime = mtime;
            m.ctime = ctime;
        });
        if !is_ephem {
            gi.times_dirty.store(true, Ordering::Release);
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
    cur_inplace: bool,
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
    is_inplace: bool,
    persist_crcs: bool,
    crcs: KVec<u32>,
}

fn append_block_crcs(
    wal: &wal::KernelWal,
    ino: u64,
    mut start_blk: u64,
    crcs: &[u32],
) -> Result<u64> {
    const CHUNK: usize = 8192;
    let mut seq = wal.current_seq();
    let mut off = 0usize;
    while off < crcs.len() {
        let take = (crcs.len() - off).min(CHUNK);
        seq = wal.append(WalOp::SetBlockCrcs {
            ino,
            start_blk,
            crcs: &crcs[off..off + take],
        })?;
        start_blk += take as u64;
        off += take;
    }
    Ok(seq)
}

fn alloc_contiguous_adaptive_mode(
    gsb: &GranfsSb,
    gi: Option<&GranfsInode>,
    hint: u64,
    mut try_blks: u64,
    is_volatile: bool,
) -> Result<(u64, u64)> {
    try_blks = try_blks.max(1);
    loop {
        let res = if is_volatile {
            if let Some(g) = gi {
                gsb.alloc_volatile_with_reclaim(g, hint, try_blks)
            } else {
                gsb.allocator.alloc_ephemeral_with_reclaim(
                    hint,
                    try_blks,
                    &gsb.wal,
                    gsb.discard_bdev(),
                )
            }
        } else {
            gsb.allocator.alloc_contiguous_with_reclaim(
                hint,
                try_blks,
                &gsb.wal,
                gsb.discard_bdev(),
            )
        };
        match res {
            Ok(p) => return Ok((p, try_blks)),
            Err(e) if e == ENOSPC && try_blks > 1 => {
                try_blks = (try_blks / 2).max(1);
            }
            Err(e) => return Err(e),
        }
    }
}

#[inline]
fn alloc_contiguous_adaptive(gsb: &GranfsSb, hint: u64, try_blks: u64) -> Result<(u64, u64)> {
    alloc_contiguous_adaptive_mode(gsb, None, hint, try_blks, false)
}

unsafe extern "C" fn granfs_ioend_work_fn(work: *mut bindings::work_struct) {
    let _nofs = NofsGuard::new();
    let wb = unsafe { KBox::from_raw(work as *mut GranfsIoendWork) };
    let ioend = wb.ioend;
    let bio_err = unsafe { (*ioend).io_error };
    let inode = unsafe { (*ioend).io_inode };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    let is_ephem = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let is_non_wal = is_ephem || is_tx;

    if bio_err != 0 {
        if !wb.is_inplace {
            if is_non_wal {
                let _ = gsb.free_volatile(gi, wb.phys_block, wb.blks);
            } else {
                let _ = gsb.allocator.free_tx_range(wb.phys_block, wb.blks);
            }
        }
        unsafe { bindings::granfs_iomap_finish_ioends(ioend, bio_err) };
        return;
    }

    if !is_non_wal {
        gsb.wal.note_data_write();
    }
    let logical_start = align_down_u64(unsafe { (*ioend).io_offset as u64 }, BLOCK_SIZE_U64);
    let logical_len = wb.blks * BLOCK_SIZE_U64;
    let logical_end = logical_start + logical_len;
    let start_blk_idx = (logical_start / BLOCK_SIZE_U64) as usize;
    let io_end_pos =
        (unsafe { (*ioend).io_offset as u64 }).saturating_add(unsafe { (*ioend).io_size as u64 });

    let q = if is_non_wal {
        None
    } else {
        unsafe { bindings::granfs_rwsem_down_read(gsb.checkpoint_quiesce.get()) };
        Some(QuiesceReadGuard(&gsb.checkpoint_quiesce))
    };

    let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
    let mut extent_wal_logged = false;
    let mut promoted = false;
    let birth_gen = if is_non_wal { 0 } else { gsb.current_birth_gen() };
    // SAFETY: `inode` is pinned by the in-flight ioend.
    let isize_now = unsafe { bindings::granfs_i_size_read(inode) as u64 };
    let commit_sz = io_end_pos.min(isize_now);
    let commit_res: Result = if gsb.is_shutdown() {
        gsb.sub_pending_new(gi, wb.blks);
        Err(EIO)
    } else if wb.is_inplace {
        (|| -> Result {
            if is_non_wal {
                return Ok(());
            }
            let (wal_seq, dflags) = gi.write(|m| -> Result<(u64, u32)> {
                let mut dflags = 0u32;
                let mut wal_seq = 0u64;
                if !is_ephem && wb.persist_crcs && !wb.crcs.is_empty() {
                    m.set_block_crc_range(start_blk_idx as u64, wb.crcs.as_slice())?;
                    mark_crc_dirty_range(m, start_blk_idx as u64, wb.crcs.len());
                    wal_seq = append_block_crcs(
                        &gsb.wal,
                        gi.ino,
                        start_blk_idx as u64,
                        wb.crcs.as_slice(),
                    )?;
                    dflags |= DIRTY_CRCS;
                }
                if commit_sz > m.size {
                    wal_seq = gsb.wal.append(WalOp::UpdateAttr {
                        ino: gi.ino,
                        mode: m.mode,
                        uid: m.uid,
                        gid: m.gid,
                        nlink: m.nlink,
                        size: commit_sz,
                        mtime: m.mtime,
                    })?;
                    m.size = commit_sz;
                    dflags |= DIRTY_ATTR;
                }
                Ok((wal_seq, dflags))
            })?;
            if dflags != 0 {
                gsb.mark_dirty(gi, dflags, wal_seq);
            }
            Ok(())
        })()
    } else {
        (|| -> Result {
            if !is_non_wal {
                gsb.allocator.promote_tx_range(wb.phys_block, wb.blks)?;
                promoted = true;
            }
            let mut newly_mapped_blks = 0u64;
            let (wal_seq, dflags) = gi.write(|m| -> Result<(u64, u32)> {
                // Count already-mapped blocks in `[logical_start, logical_end)` so `pending_new_blks`
                // is only decremented for genuine newly-allocated hole blocks (`stat->blocks`).
                let mut covered_blks = 0u64;
                let mut probe = logical_start;
                while probe < logical_end {
                    if let Some((_, ext)) = m.extents.find_covering(probe) {
                        let seg_end = (ext.logical_offset + ext.logical_len).min(logical_end);
                        covered_blks += (seg_end - probe) / BLOCK_SIZE_U64;
                        probe = seg_end;
                    } else if let Some(next) = m.extents.next_extent_after(probe) {
                        probe = next.logical_offset.min(logical_end);
                    } else {
                        break;
                    }
                }
                newly_mapped_blks = wb.blks.saturating_sub(covered_blks);
                // Update CRC sizing first so ENOMEM cannot strand an extent splice.
                if !is_ephem && wb.persist_crcs && !wb.crcs.is_empty() {
                    m.set_block_crc_range(start_blk_idx as u64, wb.crcs.as_slice())?;
                    mark_crc_dirty_range(m, start_blk_idx as u64, wb.crcs.len());
                }
                m.extents.splice_range_collect(
                    logical_start,
                    logical_end,
                    Some(Extent {
                        logical_offset: logical_start,
                        logical_len,
                        phys_block: wb.phys_block,
                        phys_blocks: wb.blks,
                        birth_gen,
                    }),
                    Some(&mut old_freed),
                )?;
                unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
                let cur_size = m.size.max(commit_sz);
                if is_non_wal {
                    m.size = cur_size;
                    return Ok((0, 0));
                }
                let cur_mtime = m.mtime;

                // Stage WAL inside `gi.write()` so `(m.extents, m.block_crcs)` and WAL replay order
                // are strictly linearized (M1/H2). `mark_dirty` runs after dropping `gi` lock (H6).
                let mut wal_seq = gsb.wal.append(WalOp::AddExtent {
                    ino: gi.ino,
                    logical_offset: logical_start,
                    logical_len,
                    phys_block: wb.phys_block,
                    phys_blocks: wb.blks,
                    size: cur_size,
                    mtime: cur_mtime,
                })?;
                extent_wal_logged = true;
                m.size = cur_size;
                let mut dflags = DIRTY_EXTENTS | DIRTY_INLINE | DIRTY_ATTR;
                if wb.persist_crcs && !wb.crcs.is_empty() {
                    wal_seq = append_block_crcs(
                        &gsb.wal,
                        gi.ino,
                        start_blk_idx as u64,
                        wb.crcs.as_slice(),
                    )?;
                    dflags |= DIRTY_CRCS;
                }
                Ok((wal_seq, dflags))
            })?;
            if is_non_wal {
                gsb.sub_pending_new(gi, newly_mapped_blks);
                gsb.free_volatile_ranges(gi, old_freed.as_slice())?;
            } else {
                gsb.mark_dirty(gi, dflags, wal_seq);
                gsb.sub_pending_new(gi, newly_mapped_blks);
                gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)?;
            }
            Ok(())
        })()
    };

    let finish_err = match commit_res {
        Ok(()) => 0,
        Err(e) => {
            if !wb.is_inplace && !extent_wal_logged {
                if is_non_wal {
                    let _ = gsb.free_volatile(gi, wb.phys_block, wb.blks);
                } else if promoted {
                    let _ = gsb.allocator.dec_ref(wb.phys_block, wb.blks);
                } else {
                    let _ = gsb.allocator.free_tx_range(wb.phys_block, wb.blks);
                }
            }
            e.to_errno()
        }
    };

    drop(q);

    if finish_err == 0 && !is_non_wal && !wb.is_inplace {
        gsb.invalidate_inode_hot_pack(gi);
        if !wb.crcs.is_empty() {
            gsb.dedup
                .probe_and_enqueue(gi.ino, logical_start, wb.phys_block, wb.crcs.as_slice());
        }
    }
    if finish_err == 0
        && !is_non_wal
        && gsb.wal.should_checkpoint()
        && !gsb.unmounting.load(Ordering::Relaxed)
    {
        unsafe { bindings::granfs_schedule_delayed_work(gsb.ckpt_work.get(), 0) };
    }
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
    let is_inplace = gwpc.cur_inplace;
    gwpc.cur_need_commit = false;
    gwpc.cur_inplace = false;
    gwpc.cur_blks = 0;

    let mut phys_block = 0u64;
    let mut blks = 0u64;
    let mut _log_off = 0u64;
    unsafe {
        bindings::granfs_ioend_phys_info(ioend, &mut phys_block, &mut blks, &mut _log_off);
    }

    let inode = gwpc.wpc.inode;
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    let is_ephem = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let is_non_wal = is_ephem || is_tx;

    if error != 0 || gsb.is_shutdown() {
        let final_err = if error != 0 { error } else { EIO.to_errno() };
        if blks > 0 && !is_inplace {
            if is_non_wal {
                let _ = gsb.free_volatile(gi, phys_block, blks);
            } else {
                let _ = gsb.allocator.free_tx_range(phys_block, blks);
            }
        }
        unsafe { bindings::granfs_iomap_finish_ioends(ioend, final_err) };
        return final_err;
    }

    let persist_crcs = !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed);
    let want_dedup = !is_non_wal && !is_inplace && gsb.dedup.is_enabled();
    let mut crcs: KVec<u32> = KVec::new();
    if (persist_crcs || want_dedup) && blks > 0 {
        let nblks = blks as usize;
        if crcs.resize(nblks, 0, GFP_KERNEL).is_err() {
            if !is_inplace {
                if is_tx {
                    let _ = gsb.free_volatile(gi, phys_block, blks);
                } else {
                    let _ = gsb.allocator.free_tx_range(phys_block, blks);
                }
            }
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
            is_inplace,
            persist_crcs,
            crcs,
        },
        GFP_KERNEL,
    ) {
        Ok(b) => b,
        Err(_) => {
            if !is_inplace {
                if is_non_wal {
                    let _ = gsb.free_volatile(gi, phys_block, blks);
                } else {
                    let _ = gsb.allocator.free_tx_range(phys_block, blks);
                }
            }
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

fn rollback_dio_req(gsb: &GranfsSb, gi: &GranfsInode, req: &GranfsDioReq) {
    for i in 0..req.ext_len() {
        if let Some(p) = req.ext_at(i) {
            if req.is_ephemeral || req.is_tx {
                let _ = gsb.free_volatile(gi, p.phys_block, p.phys_blocks);
            } else {
                let _ = gsb.allocator.free_tx_range(p.phys_block, p.phys_blocks);
            }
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
    let req_raw = unsafe { (*iter).private as *mut GranfsDioReq };
    let req_ephem = !req_raw.is_null() && unsafe { (*req_raw).is_ephemeral };
    let req_tx = !req_raw.is_null() && unsafe { (*req_raw).is_tx };
    let want_crc = !req_ephem
        && (gsb.checksum_enabled.load(Ordering::Relaxed)
            || (!req_tx && gsb.dedup.is_enabled()));
    if want_crc {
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
                let max_blks = bio_blks.max(1);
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
        rollback_dio_req(gsb, gi, &req);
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
    let is_ephem = req.is_ephemeral;
    let is_tx = req.is_tx;
    let persist_crcs = !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed);
    if !is_ephem && !is_tx {
        gsb.wal.note_data_write();
    }

    if persist_crcs && req.crc_len() > 0 && !gi.crcs_loaded.load(Ordering::Acquire) {
        let _ = gsb.ensure_gi_crcs_loaded(gi);
    }

    // SAFETY: `i_rwsem` is NOT held during async/deferred `iomap_dio_complete` (H6 order preserved).
    let q = if is_ephem || is_tx {
        None
    } else {
        unsafe { bindings::granfs_rwsem_down_read(gsb.checkpoint_quiesce.get()) };
        Some(QuiesceReadGuard(&gsb.checkpoint_quiesce))
    };
    if gsb.is_shutdown() {
        drop(q);
        rollback_dio_req(gsb, gi, &req);
        return EIO.to_errno();
    }

    let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
    let mut kept_exts: [PendingDioExtent; 2] = [PendingDioExtent {
        logical_offset: 0,
        logical_len: 0,
        phys_block: 0,
        phys_blocks: 0,
    }; 2];
    let mut kept_len = 0usize;
    let mut kept_overflow: KVec<PendingDioExtent> = KVec::new();
    let mut unused_tail: [(u64, u64); 4] = [(0, 0); 4];
    let mut unused_tail_len = 0usize;
    let mut unused_overflow: KVec<(u64, u64)> = KVec::new();
    let mut split_done_cnt = 0usize;
    let mut promoted_kept_cnt = 0usize;
    let mut applied_kept_cnt = 0usize;
    let birth_gen = if is_ephem || is_tx {
        0
    } else {
        gsb.current_birth_gen()
    };

    let commit_res: Result<u64> = (|| -> Result<u64> {
        for i in 0..req.ext_len() {
            let Some(p) = req.ext_at(i) else {
                split_done_cnt = i + 1;
                continue;
            };
            let p_end = p.logical_offset.saturating_add(p.logical_len);
            let keep_end = p_end.min(aligned_commit_end);
            if keep_end <= p.logical_offset {
                if unused_tail_len < unused_tail.len() {
                    unused_tail[unused_tail_len] = (p.phys_block, p.phys_blocks);
                    unused_tail_len += 1;
                } else {
                    let _ = unused_overflow.push((p.phys_block, p.phys_blocks), GFP_KERNEL);
                }
                split_done_cnt = i + 1;
                continue;
            }
            let keep_blks = (keep_end - p.logical_offset) / BLOCK_SIZE_U64;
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
            if keep_blks < p.phys_blocks {
                let rem = (p.phys_block + keep_blks, p.phys_blocks - keep_blks);
                if unused_tail_len < unused_tail.len() {
                    unused_tail[unused_tail_len] = rem;
                    unused_tail_len += 1;
                } else {
                    let _ = unused_overflow.push(rem, GFP_KERNEL);
                }
            }
            split_done_cnt = i + 1;
        }

        if !is_ephem && !is_tx {
            for p in Iterator::chain(kept_exts[..kept_len].iter(), kept_overflow.iter()) {
                gsb.allocator.promote_tx_range(p.phys_block, p.phys_blocks)?;
                promoted_kept_cnt += 1;
            }
        }

        let (seq, dflags) = gi.write(|m| -> Result<(u64, u32)> {
            for p in Iterator::chain(kept_exts[..kept_len].iter(), kept_overflow.iter()) {
                m.extents.splice_range_collect(
                    p.logical_offset,
                    p.logical_offset + p.logical_len,
                    Some(Extent {
                        logical_offset: p.logical_offset,
                        logical_len: p.logical_len,
                        phys_block: p.phys_block,
                        phys_blocks: p.phys_blocks,
                        birth_gen,
                    }),
                    Some(&mut old_freed),
                )?;
                applied_kept_cnt += 1;
            }

            let mut crc_vals = [0u32; 16];
            let mut crc_cnt = 0usize;
            let mut crc_first_blk = 0u64;
            let mut crc_contiguous = true;
            let mut has_crc_writes = false;
            if persist_crcs {
                for i in 0..req.crc_len() {
                    if let Some((off, c)) = req.crc_at(i) {
                        if off < aligned_commit_end {
                            let blk_idx = off / BLOCK_SIZE_U64;
                            m.set_block_crc(blk_idx, c)?;
                            mark_crc_dirty_blk(m, blk_idx);
                            has_crc_writes = true;
                            if crc_contiguous && crc_cnt < crc_vals.len() {
                                if crc_cnt == 0 {
                                    crc_first_blk = blk_idx;
                                    crc_vals[0] = c;
                                    crc_cnt = 1;
                                } else if blk_idx == crc_first_blk + (crc_cnt as u64) {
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
            }

            let new_sz = m.size.max(commit_end);
            m.size = new_sz;
            m.mtime = now;
            m.ctime = now;
            unsafe {
                bindings::granfs_i_size_write(inode, new_sz as i64);
                (*inode).i_blocks = stat_blocks_from_meta(m);
            }

            if is_ephem || is_tx {
                return Ok((0, 0));
            }

            // Stage WAL inside `gi.write()` (pure in-memory staging, zero blocking I/O) so
            // `(m.extents, m.block_crcs)` and WAL replay order are strictly linearized (M1/H2).
            let seq = if kept_len == 1 && kept_overflow.is_empty() && crc_contiguous && crc_cnt > 0
            {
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
                ])?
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
                    wal_seq = append_block_crcs(&gsb.wal, gi.ino, crc_first_blk, &crc_vals[..crc_cnt])?;
                } else if persist_crcs {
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
                wal_seq
            };
            let dflags =
                DIRTY_EXTENTS | DIRTY_ATTR | if has_crc_writes { DIRTY_CRCS } else { 0 };
            Ok((seq, dflags))
        })?;
        if !is_ephem && !is_tx {
            gsb.mark_dirty(gi, dflags, seq);
        }
        Ok(seq)
    })();

    for &(phys, blks) in Iterator::chain(
        unused_tail[..unused_tail_len].iter(),
        unused_overflow.iter(),
    ) {
        if is_ephem || is_tx {
            let _ = gsb.free_volatile(gi, phys, blks);
        } else {
            let _ = gsb.allocator.free_tx_range(phys, blks);
        }
    }

    let final_res = match commit_res {
        Ok(wal_seq) => {
            if is_ephem || is_tx {
                gsb.free_volatile_ranges(gi, old_freed.as_slice())
            } else {
                gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)
            }
        }
        Err(e) => {
            for (idx, p) in Iterator::chain(kept_exts[..kept_len].iter(), kept_overflow.iter())
                .enumerate()
            {
                if idx < applied_kept_cnt {
                    continue;
                }
                if is_ephem || is_tx {
                    let _ = gsb.free_volatile(gi, p.phys_block, p.phys_blocks);
                } else if idx < promoted_kept_cnt {
                    let _ = gsb.allocator.dec_ref(p.phys_block, p.phys_blocks);
                } else {
                    let _ = gsb.allocator.free_tx_range(p.phys_block, p.phys_blocks);
                }
            }
            for i in split_done_cnt..req.ext_len() {
                if let Some(p) = req.ext_at(i) {
                    if is_ephem || is_tx {
                        let _ = gsb.free_volatile(gi, p.phys_block, p.phys_blocks);
                    } else {
                        let _ = gsb.allocator.free_tx_range(p.phys_block, p.phys_blocks);
                    }
                }
            }
            Err(e)
        }
    };

    drop(q);

    match final_res {
        Ok(()) => {
            if !is_ephem && !is_tx {
                gsb.invalidate_inode_hot_pack(gi);
                if gsb.dedup.is_enabled() && req.crc_len() > 0 {
                    for p in Iterator::chain(kept_exts[..kept_len].iter(), kept_overflow.iter()) {
                        let mut win = [0u32; 32];
                        let mut blk_i = 0u64;
                        while blk_i < p.phys_blocks {
                            let cur_lblk = (p.logical_offset / BLOCK_SIZE_U64) + blk_i;
                            let mis = (cur_lblk as usize) & 3;
                            let max_win = if mis == 0 { 32 } else { 32 - mis };
                            let take = (p.phys_blocks - blk_i).min(max_win as u64) as usize;
                            let mut all_present = true;
                            for k in 0..take {
                                let want_off = p.logical_offset + (blk_i + k as u64) * BLOCK_SIZE_U64;
                                let mut found = None;
                                for ci in 0..req.crc_len() {
                                    if let Some((off, c)) = req.crc_at(ci) {
                                        if off == want_off {
                                            found = Some(c);
                                            break;
                                        }
                                    }
                                }
                                if let Some(c) = found {
                                    win[k] = c;
                                } else {
                                    all_present = false;
                                    break;
                                }
                            }
                            if all_present {
                                gsb.dedup.probe_and_enqueue(
                                    gi.ino,
                                    p.logical_offset + blk_i * BLOCK_SIZE_U64,
                                    p.phys_block + blk_i,
                                    &win[..take],
                                );
                            }
                            blk_i += take as u64;
                        }
                    }
                }
                gsb.maybe_checkpoint_backpressure();
            }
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

#[inline(never)]
fn alloc_zeroed_4k() -> Result<KBox<[u8; BLOCK_SIZE_USIZE]>> {
    let _nofs = NofsGuard::new();
    let mut b = KBox::<[u8; BLOCK_SIZE_USIZE]>::new_uninit(GFP_KERNEL)?;
    // SAFETY: `b` points to newly allocated `BLOCK_SIZE_USIZE` bytes; zero-init in place.
    unsafe {
        ptr::write_bytes(b.as_mut_ptr(), 0, 1);
        Ok(b.assume_init())
    }
}

/// Read a single 4 KiB logical hash block from `verity_extents` (used during tree construction).
#[inline(never)]
fn verity_read_logical_hash_block(
    gsb: &GranfsSb,
    verity_extents: &ExtentList,
    log_blk: u64,
    out: &mut [u8; BLOCK_SIZE_USIZE],
) -> Result {
    let log_off = log_blk.checked_mul(VERITY_BLOCK_SIZE_U64).ok_or(EIO)?;
    let (_, ext) = verity_extents.find_covering(log_off).ok_or(EIO)?;
    let rel = (log_off - ext.logical_offset) / VERITY_BLOCK_SIZE_U64;
    let phys_blk = ext.phys_block.checked_add(rel).ok_or(EIO)?;
    let byte_off = phys_blk.checked_mul(VERITY_BLOCK_SIZE_U64).ok_or(EIO)?;
    // SAFETY: `gsb.bdev` is valid for this mount and `out` is a writable 4 KiB heap buffer.
    let rc = unsafe {
        bindings::granfs_bdev_read(gsb.bdev, byte_off, out.as_mut_ptr().cast(), BLOCK_SIZE_USIZE)
    };
    if rc < 0 {
        return Err(Error::from_errno(rc));
    }
    Ok(())
}

/// Write a contiguous slice of 4 KiB Merkle hash blocks starting at logical block `start_log_blk`.
#[inline(never)]
fn verity_write_hash_batch(
    gsb: &GranfsSb,
    verity_extents: &ExtentList,
    start_log_blk: u64,
    buf: &[u8],
) -> Result {
    let total_blks = (buf.len() / BLOCK_SIZE_USIZE) as u64;
    let mut done_blks = 0u64;
    while done_blks < total_blks {
        let cur_log = start_log_blk.checked_add(done_blks).ok_or(EIO)?;
        let log_off = cur_log.checked_mul(VERITY_BLOCK_SIZE_U64).ok_or(EIO)?;
        let (_, ext) = verity_extents.find_covering(log_off).ok_or(EIO)?;
        let rel = (log_off - ext.logical_offset) / VERITY_BLOCK_SIZE_U64;
        let avail = ext.phys_blocks.saturating_sub(rel);
        let take = (total_blks - done_blks).min(avail);
        if take == 0 {
            return Err(EIO);
        }
        let phys_blk = ext.phys_block.checked_add(rel).ok_or(EIO)?;
        let byte_off = phys_blk.checked_mul(VERITY_BLOCK_SIZE_U64).ok_or(EIO)?;
        let src_start = (done_blks as usize) * BLOCK_SIZE_USIZE;
        let src_len = (take as usize) * BLOCK_SIZE_USIZE;
        // SAFETY: `gsb.bdev` is valid and `buf[src_start..src_start+src_len]` is readable.
        let rc = unsafe {
            bindings::granfs_bdev_write(
                gsb.bdev,
                byte_off,
                buf.as_ptr().add(src_start).cast(),
                src_len,
                false,
            )
        };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }
        done_blks += take;
    }
    Ok(())
}

/// Allocate `total_blks` isolated blocks in `tx_runs` for an in-progress Merkle tree build.
#[inline(never)]
fn verity_alloc_hash_extents(gsb: &GranfsSb, hint: u64, total_blks: u64) -> Result<ExtentList> {
    let mut list = ExtentList::new();
    let mut rem = total_blks;
    let mut cur_log_off = 0u64;
    while rem > 0 {
        let mut try_blks = rem.min(1024);
        let mut got: Option<(u64, u64)> = None;
        while try_blks > 0 {
            match gsb
                .allocator
                .alloc_tx_with_reclaim(hint, try_blks, &gsb.wal, gsb.discard_bdev())
            {
                Ok(phys) => {
                    got = Some((phys, try_blks));
                    break;
                }
                Err(e) if e == ENOSPC && try_blks > 1 => {
                    try_blks /= 2;
                }
                Err(e) => {
                    for ext in list.iter() {
                        let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
                    }
                    return Err(e);
                }
            }
        }
        let Some((phys_block, phys_blocks)) = got else {
            for ext in list.iter() {
                let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
            }
            return Err(ENOSPC);
        };
        let logical_len = match phys_blocks.checked_mul(VERITY_BLOCK_SIZE_U64) {
            Some(v) => v,
            None => {
                let _ = gsb.allocator.free_tx_range(phys_block, phys_blocks);
                for ext in list.iter() {
                    let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
                }
                return Err(EIO);
            }
        };
        if let Err(e) = list.insert_merged(Extent {
            logical_offset: cur_log_off,
            logical_len,
            phys_block,
            phys_blocks,
            birth_gen: 0,
        }) {
            let _ = gsb.allocator.free_tx_range(phys_block, phys_blocks);
            for ext in list.iter() {
                let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
            }
            return Err(e);
        }
        cur_log_off = match cur_log_off.checked_add(logical_len) {
            Some(v) => v,
            None => {
                for ext in list.iter() {
                    let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
                }
                return Err(EIO);
            }
        };
        rem -= phys_blocks;
    }
    Ok(list)
}

/// Build the BLAKE3-256 4 KiB Merkle tree for `gi` (hash blocks staged in `tx_runs`).
/// Caller holds `inode_lock` and `deny_write_access`, after `filemap_write_and_wait` + `inode_dio_wait`.
#[inline(never)]
fn build_verity_merkle_tree(
    gsb: &GranfsSb,
    gi: &GranfsInode,
    data_size: u64,
) -> Result<(MetaVerityRootItem, ExtentList)> {
    let _nofs = NofsGuard::new();
    let geom = MerkleGeometry::compute(data_size).ok_or(EFBIG)?;
    if data_size == 0 {
        return Ok((
            MetaVerityRootItem::new(0, 0, 0, [0u8; 32]),
            ExtentList::new(),
        ));
    }
    if geom.levels == 0 {
        let mut blk4k = alloc_zeroed_4k()?;
        let ext_phys = gi.read(|m| -> Option<u64> {
            if m.is_inline {
                let n = m.inline_data.len().min(BLOCK_SIZE_USIZE);
                blk4k[..n].copy_from_slice(&m.inline_data.as_slice()[..n]);
                None
            } else {
                m.extents.find_covering(0).map(|(_, e)| e.phys_block)
            }
        });
        if let Some(pblk) = ext_phys {
            let byte_off = pblk.checked_mul(VERITY_BLOCK_SIZE_U64).ok_or(EIO)?;
            // SAFETY: `gsb.bdev` is valid and `blk4k` is a writable 4 KiB heap buffer.
            let rc = unsafe {
                bindings::granfs_bdev_read(
                    gsb.bdev,
                    byte_off,
                    blk4k.as_mut_ptr().cast(),
                    BLOCK_SIZE_USIZE,
                )
            };
            if rc < 0 {
                return Err(Error::from_errno(rc));
            }
        }
        let merkle_root_hash = blake3_keyed_le4k(&VERITY_KEY_LEAF, blk4k.as_slice());
        return Ok((
            MetaVerityRootItem::new(data_size, 0, 0, merkle_root_hash),
            ExtentList::new(),
        ));
    }

    let verity_extents = verity_alloc_hash_extents(gsb, gi.ino, geom.total_hash_blocks)?;
    let build_res = (|| -> Result<MetaVerityRootItem> {
        const IO_BATCH_BLKS: usize = 64;
        let mut data_buf = VmallocBuf::new_zeroed(IO_BATCH_BLKS * BLOCK_SIZE_USIZE)?;
        let mut out_buf = VmallocBuf::new_zeroed(IO_BATCH_BLKS * BLOCK_SIZE_USIZE)?;
        let mut cur_node = alloc_zeroed_4k()?;
        let mut last_top_blk = alloc_zeroed_4k()?;
        let zero_leaf = zero_data_leaf_hash();

        let num_data_blocks = data_size.div_ceil(VERITY_BLOCK_SIZE_U64);
        let mut out_log_blk = geom.level_offsets[0];
        let mut out_buffered = 0usize;
        let mut slot = 0usize;

        let mut bi = 0u64;
        while bi < num_data_blocks {
            let pos = bi.checked_mul(VERITY_BLOCK_SIZE_U64).ok_or(EIO)?;
            let run_info = gi.read(|m| -> Option<(u64, u64)> {
                if let Some((_, ext)) = m.extents.find_covering(pos) {
                    let rel = (pos - ext.logical_offset) / VERITY_BLOCK_SIZE_U64;
                    let avail = ext.phys_blocks.saturating_sub(rel);
                    let take = avail
                        .min(IO_BATCH_BLKS as u64)
                        .min(num_data_blocks - bi);
                    Some((ext.phys_block + rel, take.max(1)))
                } else {
                    None
                }
            });
            let (is_hole, step_blks) = match run_info {
                Some((phys_start, take)) => {
                    let byte_off = phys_start.checked_mul(VERITY_BLOCK_SIZE_U64).ok_or(EIO)?;
                    let bytes = (take as usize) * BLOCK_SIZE_USIZE;
                    // SAFETY: `gsb.bdev` is valid and `data_buf` holds `IO_BATCH_BLKS * 4096` bytes.
                    let rc = unsafe {
                        bindings::granfs_bdev_read(
                            gsb.bdev,
                            byte_off,
                            data_buf.as_mut_ptr().cast(),
                            bytes,
                        )
                    };
                    if rc < 0 {
                        return Err(Error::from_errno(rc));
                    }
                    (false, take)
                }
                None => (true, 1u64),
            };
            for j in 0..step_blks as usize {
                let h = if is_hole {
                    zero_leaf
                } else {
                    let s = j * BLOCK_SIZE_USIZE;
                    blake3_keyed_le4k(
                        &VERITY_KEY_LEAF,
                        &data_buf.as_slice()[s..s + BLOCK_SIZE_USIZE],
                    )
                };
                let d_off = slot * VERITY_HASH_SIZE;
                cur_node[d_off..d_off + VERITY_HASH_SIZE].copy_from_slice(&h);
                slot += 1;
                if slot == VERITY_FANOUT as usize {
                    let dst_off = out_buffered * BLOCK_SIZE_USIZE;
                    out_buf.as_mut_slice()[dst_off..dst_off + BLOCK_SIZE_USIZE]
                        .copy_from_slice(cur_node.as_slice());
                    if geom.levels == 1 {
                        last_top_blk.copy_from_slice(cur_node.as_slice());
                    }
                    cur_node.fill(0);
                    slot = 0;
                    out_buffered += 1;
                    if out_buffered == IO_BATCH_BLKS {
                        verity_write_hash_batch(
                            gsb,
                            &verity_extents,
                            out_log_blk,
                            &out_buf.as_slice()[..out_buffered * BLOCK_SIZE_USIZE],
                        )?;
                        out_log_blk += out_buffered as u64;
                        out_buffered = 0;
                    }
                }
            }
            bi += step_blks;
        }
        if slot > 0 {
            let dst_off = out_buffered * BLOCK_SIZE_USIZE;
            out_buf.as_mut_slice()[dst_off..dst_off + BLOCK_SIZE_USIZE]
                .copy_from_slice(cur_node.as_slice());
            if geom.levels == 1 {
                last_top_blk.copy_from_slice(cur_node.as_slice());
            }
            cur_node.fill(0);
            out_buffered += 1;
        }
        if out_buffered > 0 {
            verity_write_hash_batch(
                gsb,
                &verity_extents,
                out_log_blk,
                &out_buf.as_slice()[..out_buffered * BLOCK_SIZE_USIZE],
            )?;
        }

        let mut prev_blk = alloc_zeroed_4k()?;
        for lvl in 1..geom.levels as usize {
            let prev_off = geom.level_offsets[lvl - 1];
            let prev_cnt = geom.level_counts[lvl - 1];
            out_log_blk = geom.level_offsets[lvl];
            out_buffered = 0;
            slot = 0;
            for pi in 0..prev_cnt {
                verity_read_logical_hash_block(gsb, &verity_extents, prev_off + pi, &mut prev_blk)?;
                let h = blake3_keyed_le4k(&VERITY_KEY_NODE, prev_blk.as_slice());
                let d_off = slot * VERITY_HASH_SIZE;
                cur_node[d_off..d_off + VERITY_HASH_SIZE].copy_from_slice(&h);
                slot += 1;
                if slot == VERITY_FANOUT as usize {
                    let dst_off = out_buffered * BLOCK_SIZE_USIZE;
                    out_buf.as_mut_slice()[dst_off..dst_off + BLOCK_SIZE_USIZE]
                        .copy_from_slice(cur_node.as_slice());
                    if lvl + 1 == geom.levels as usize {
                        last_top_blk.copy_from_slice(cur_node.as_slice());
                    }
                    cur_node.fill(0);
                    slot = 0;
                    out_buffered += 1;
                    if out_buffered == IO_BATCH_BLKS {
                        verity_write_hash_batch(
                            gsb,
                            &verity_extents,
                            out_log_blk,
                            &out_buf.as_slice()[..out_buffered * BLOCK_SIZE_USIZE],
                        )?;
                        out_log_blk += out_buffered as u64;
                        out_buffered = 0;
                    }
                }
            }
            if slot > 0 {
                let dst_off = out_buffered * BLOCK_SIZE_USIZE;
                out_buf.as_mut_slice()[dst_off..dst_off + BLOCK_SIZE_USIZE]
                    .copy_from_slice(cur_node.as_slice());
                if lvl + 1 == geom.levels as usize {
                    last_top_blk.copy_from_slice(cur_node.as_slice());
                }
                cur_node.fill(0);
                out_buffered += 1;
            }
            if out_buffered > 0 {
                verity_write_hash_batch(
                    gsb,
                    &verity_extents,
                    out_log_blk,
                    &out_buf.as_slice()[..out_buffered * BLOCK_SIZE_USIZE],
                )?;
            }
        }

        // M6 barrier: flush all Merkle hash blocks to disk before any metadata references them.
        gsb.wal.note_data_write();
        // SAFETY: `gsb.bdev` is valid for this mount.
        let frc = unsafe { bindings::granfs_bdev_flush(gsb.bdev) };
        if frc < 0 {
            return Err(Error::from_errno(frc));
        }

        let merkle_root_hash = blake3_keyed_le4k(&VERITY_KEY_NODE, last_top_blk.as_slice());
        Ok(MetaVerityRootItem::new(
            data_size,
            geom.levels,
            geom.total_hash_blocks,
            merkle_root_hash,
        ))
    })();

    match build_res {
        Ok(vr) => Ok((vr, verity_extents)),
        Err(e) => {
            for ext in verity_extents.iter() {
                let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
            }
            Err(e)
        }
    }
}

/// Verify an inline (`levels == 0`, `<= 4096 B`) verity file without acquiring `gi.read()`.
#[inline(never)]
fn verify_verity_inline_block(
    ino: u64,
    vr_opt: Option<MetaVerityRootItem>,
    blk4k: &[u8; BLOCK_SIZE_USIZE],
) -> Result {
    let vr = vr_opt.ok_or(EIO)?;
    if vr.data_size == 0 {
        return if vr.merkle_root_hash == [0u8; 32] {
            Ok(())
        } else {
            pr_err!("granfs: VERITY TAMPER detected (empty) ino={}\n", ino);
            Err(EIO)
        };
    }
    if vr.levels != 0 {
        return Err(EIO);
    }
    let leaf_hash = blake3_keyed_le4k(&VERITY_KEY_LEAF, blk4k);
    if leaf_hash != vr.merkle_root_hash {
        pr_err!("granfs: VERITY TAMPER detected (inline) ino={}\n", ino);
        return Err(EIO);
    }
    Ok(())
}

/// Verify a single 4 KiB data block (`None` = sparse hole) against `gi`'s BLAKE3 Merkle tree.
#[inline(never)]
fn verify_verity_data_block(
    gsb: &GranfsSb,
    gi: &GranfsInode,
    blk_idx: u64,
    data_4k: Option<&[u8; BLOCK_SIZE_USIZE]>,
) -> Result {
    let vr = gi.read(|m| m.verity_root).ok_or(EIO)?;
    if vr.data_size == 0 || blk_idx >= vr.data_size.div_ceil(VERITY_BLOCK_SIZE_U64) {
        return Ok(());
    }
    let leaf_hash = match data_4k {
        Some(b) => blake3_keyed_le4k(&VERITY_KEY_LEAF, b),
        None => zero_data_leaf_hash(),
    };
    if vr.levels == 0 {
        return if blk_idx == 0 && leaf_hash == vr.merkle_root_hash {
            Ok(())
        } else {
            pr_err!(
                "granfs: VERITY TAMPER detected (inline) ino={} blk={}\n",
                gi.ino,
                blk_idx
            );
            Err(EIO)
        };
    }

    let geom = MerkleGeometry::compute(vr.data_size).ok_or(EIO)?;
    let vctx = gsb.verify_ctx();
    let mut expected = vr.merkle_root_hash;
    let mut lvl = vr.levels;
    while lvl > 0 {
        lvl -= 1;
        let (log_blk, slot) = geom.block_and_slot_for_level(blk_idx, lvl).ok_or(EIO)?;
        let log_off = log_blk.checked_mul(VERITY_BLOCK_SIZE_U64).ok_or(EIO)?;
        let phys_blk = gi
            .read(|m| {
                m.verity_extents.find_covering(log_off).map(|(_, ext)| {
                    ext.phys_block + ((log_off - ext.logical_offset) / VERITY_BLOCK_SIZE_U64)
                })
            })
            .ok_or(EIO)?;
        let guard =
            gsb.metacache
                .read_verified_verity_block(gsb.bdev, &vctx, phys_blk, lvl, &expected)?;
        let s_off = slot * VERITY_HASH_SIZE;
        expected.copy_from_slice(&guard.as_bytes()[s_off..s_off + VERITY_HASH_SIZE]);
    }

    if leaf_hash != expected {
        pr_err!(
            "granfs: VERITY TAMPER detected ino={} blk={}\n",
            gi.ino,
            blk_idx
        );
        return Err(EIO);
    }
    Ok(())
}

/// Process-context verified readahead for `INODE_F_VERITY` files.
/// Amortizes Level-0 Merkle hash block lookup across consecutive folios in each 128-block window.
#[inline(never)]
unsafe fn readahead_verity(
    gsb: &GranfsSb,
    gi: &GranfsInode,
    rac: *mut bindings::readahead_control,
) {
    let vr_opt = gi.read(|m| m.verity_root);
    let Some(vr) = vr_opt else {
        loop {
            // SAFETY: `rac` is valid for the duration of `readahead`.
            let f = unsafe { bindings::granfs_readahead_folio(rac) };
            if f.is_null() {
                return;
            }
            // SAFETY: `f` was returned locked by `readahead_folio`.
            unsafe { bindings::granfs_folio_end_read(f, false) };
        }
    };
    let geom_opt = MerkleGeometry::compute(vr.data_size);
    let vctx = gsb.verify_ctx();
    let Ok(mut scratch) = alloc_zeroed_4k() else {
        loop {
            // SAFETY: `rac` is valid for the duration of `readahead`.
            let f = unsafe { bindings::granfs_readahead_folio(rac) };
            if f.is_null() {
                return;
            }
            // SAFETY: `f` was returned locked by `readahead_folio`.
            unsafe { bindings::granfs_folio_end_read(f, false) };
        }
    };

    const RA_BATCH: usize = 64;
    let mut batch_f = [ptr::null_mut::<bindings::folio>(); RA_BATCH];
    let mut batch_pos = [0u64; RA_BATCH];
    let mut batch_len = 0usize;
    let mut run_phys = 0u64;
    let mut next_phys = 0u64;

    let mut cached_l0_blk = u64::MAX;
    let mut cached_l0_guard: Option<metacache::MetaBlockGuard> = None;
    let hp_opt = gi.read(|m| m.hot_pack);
    let mut hp_guard: Option<HotPackGuard> = None;

    let verify_one = |pos: u64,
                      f: *mut bindings::folio,
                      is_hole: bool,
                      l0_blk_c: &mut u64,
                      l0_guard_c: &mut Option<metacache::MetaBlockGuard>,
                      scratch_buf: &mut [u8; BLOCK_SIZE_USIZE]|
     -> bool {
        let fsz = unsafe { bindings::granfs_folio_size(f) };
        if fsz > BLOCK_SIZE_USIZE {
            return false;
        }
        let blk_idx = pos / BLOCK_SIZE_U64;
        if vr.data_size == 0 || blk_idx >= vr.data_size.div_ceil(VERITY_BLOCK_SIZE_U64) {
            return true;
        }
        if !is_hole {
            // SAFETY: `f` is locked and filled; `scratch_buf` is 4 KiB writable.
            unsafe {
                bindings::granfs_folio_copy_out(f, scratch_buf.as_mut_ptr().cast(), BLOCK_SIZE_USIZE);
            }
        }
        if vr.levels == 0 {
            return verify_verity_data_block(
                gsb,
                gi,
                blk_idx,
                if is_hole { None } else { Some(scratch_buf) },
            )
            .is_ok();
        }
        let Some(geom) = geom_opt else {
            return false;
        };
        let Some((l0_log_blk, l0_slot)) = geom.block_and_slot_for_level(blk_idx, 0) else {
            return false;
        };
        if *l0_blk_c != l0_log_blk {
            let mut expected = vr.merkle_root_hash;
            let mut lvl = vr.levels;
            let mut fetched: Option<metacache::MetaBlockGuard> = None;
            while lvl > 0 {
                lvl -= 1;
                let Some((lblk, sl)) = geom.block_and_slot_for_level(blk_idx, lvl) else {
                    return false;
                };
                let Some(loff) = lblk.checked_mul(VERITY_BLOCK_SIZE_U64) else {
                    return false;
                };
                let Some(pblk) = gi.read(|m| {
                    m.verity_extents.find_covering(loff).map(|(_, ext)| {
                        ext.phys_block + ((loff - ext.logical_offset) / VERITY_BLOCK_SIZE_U64)
                    })
                }) else {
                    return false;
                };
                let Ok(g) = gsb
                    .metacache
                    .read_verified_verity_block(gsb.bdev, &vctx, pblk, lvl, &expected)
                else {
                    return false;
                };
                if lvl == 0 {
                    fetched = Some(g);
                } else {
                    let s_off = sl * VERITY_HASH_SIZE;
                    expected.copy_from_slice(&g.as_bytes()[s_off..s_off + VERITY_HASH_SIZE]);
                }
            }
            *l0_blk_c = l0_log_blk;
            *l0_guard_c = fetched;
        }
        let Some(ref l0_guard) = *l0_guard_c else {
            return false;
        };
        let s_off = l0_slot * VERITY_HASH_SIZE;
        let expected_leaf = &l0_guard.as_bytes()[s_off..s_off + VERITY_HASH_SIZE];
        let actual_leaf = if is_hole {
            zero_data_leaf_hash()
        } else {
            blake3_keyed_le4k(&VERITY_KEY_LEAF, scratch_buf)
        };
        if actual_leaf.as_slice() != expected_leaf {
            pr_err!(
                "granfs: VERITY TAMPER detected in readahead ino={} blk={}\n",
                gi.ino,
                blk_idx
            );
            return false;
        }
        true
    };

    let flush_batch = |bf: &mut [*mut bindings::folio; RA_BATCH],
                       bp: &[u64; RA_BATCH],
                       blen: &mut usize,
                       rphys: u64,
                       l0_blk_c: &mut u64,
                       l0_guard_c: &mut Option<metacache::MetaBlockGuard>,
                       scratch_buf: &mut [u8; BLOCK_SIZE_USIZE]| {
        if *blen == 0 {
            return;
        }
        let n = *blen;
        // SAFETY: `gsb.bdev` is valid and `bf[..n]` holds locked folios owned by readahead.
        let rc = unsafe {
            bindings::granfs_bdev_read_folios(
                gsb.bdev,
                rphys * BLOCK_SIZE_U64,
                bf.as_mut_ptr(),
                n as c_uint,
            )
        };
        for i in 0..n {
            let f = bf[i];
            let ok = rc == 0 && verify_one(bp[i], f, false, l0_blk_c, l0_guard_c, scratch_buf);
            if !ok {
                // SAFETY: `f` is locked; clear uptodate before ending read with error.
                unsafe { bindings::granfs_folio_clear_uptodate(f) };
            }
            // SAFETY: `f` is owned by this readahead batch and must be unlocked/put via `folio_end_read`.
            unsafe { bindings::granfs_folio_end_read(f, ok) };
        }
        *blen = 0;
    };

    loop {
        // SAFETY: `rac` is valid for the duration of `readahead`.
        let f = unsafe { bindings::granfs_readahead_folio(rac) };
        if f.is_null() {
            break;
        }
        // SAFETY: `f` is valid and locked.
        let pos = unsafe { bindings::granfs_folio_pos(f) as u64 };
        let mapped = gi.read(|m| {
            m.extents.find_covering(pos).map(|(_, ext)| {
                ext.phys_block + ((pos - ext.logical_offset) / BLOCK_SIZE_U64)
            })
        });
        let Some(pblk) = mapped else {
            flush_batch(
                &mut batch_f,
                &batch_pos,
                &mut batch_len,
                run_phys,
                &mut cached_l0_blk,
                &mut cached_l0_guard,
                &mut scratch,
            );
            // SAFETY: `f` is locked and represents a sparse hole.
            unsafe { bindings::granfs_folio_zero(f) };
            let ok = verify_one(
                pos,
                f,
                true,
                &mut cached_l0_blk,
                &mut cached_l0_guard,
                &mut scratch,
            );
            if !ok {
                // SAFETY: `f` is locked.
                unsafe { bindings::granfs_folio_clear_uptodate(f) };
            }
            // SAFETY: `f` is owned by readahead.
            unsafe { bindings::granfs_folio_end_read(f, ok) };
            continue;
        };
        if let Some(hp) = hp_opt {
            let hp_end = hp.pack_phys_start.saturating_add(hp.pack_blocks as u64);
            // SAFETY: `f` is locked by readahead.
            let fsz = unsafe { bindings::granfs_folio_size(f) };
            if fsz == BLOCK_SIZE_USIZE && pblk >= hp.pack_phys_start && pblk < hp_end {
                if hp_guard.is_none() {
                    hp_guard = gsb.hot_pack_cache.get_or_prefetch(gsb.bdev, &hp);
                }
                if let Some(ref g) = hp_guard {
                    if let Some(blk) = g.block_slice(pblk - hp.pack_phys_start) {
                        flush_batch(
                            &mut batch_f,
                            &batch_pos,
                            &mut batch_len,
                            run_phys,
                            &mut cached_l0_blk,
                            &mut cached_l0_guard,
                            &mut scratch,
                        );
                        // SAFETY: `f` is locked 4 KiB folio; `blk` is immutable 4 KiB pack slice.
                        unsafe {
                            bindings::granfs_folio_copy_inline(
                                f,
                                blk.as_ptr(),
                                BLOCK_SIZE_USIZE,
                            );
                        }
                        let ok = verify_one(
                            pos,
                            f,
                            false,
                            &mut cached_l0_blk,
                            &mut cached_l0_guard,
                            &mut scratch,
                        );
                        if !ok {
                            unsafe { bindings::granfs_folio_clear_uptodate(f) };
                        }
                        unsafe { bindings::granfs_folio_end_read(f, ok) };
                        continue;
                    }
                }
            }
        }
        if batch_len > 0 && (pblk != next_phys || batch_len == RA_BATCH) {
            flush_batch(
                &mut batch_f,
                &batch_pos,
                &mut batch_len,
                run_phys,
                &mut cached_l0_blk,
                &mut cached_l0_guard,
                &mut scratch,
            );
        }
        if batch_len == 0 {
            run_phys = pblk;
        }
        batch_f[batch_len] = f;
        batch_pos[batch_len] = pos;
        batch_len += 1;
        next_phys = pblk + 1;
    }

    flush_batch(
        &mut batch_f,
        &batch_pos,
        &mut batch_len,
        run_phys,
        &mut cached_l0_blk,
        &mut cached_l0_guard,
        &mut scratch,
    );
}

/// Bounce-buffered verified `O_DIRECT` read for `INODE_F_VERITY` extent files.
/// Never copies tampered bytes to userspace before every 4 KiB block passes Merkle verification.
#[inline(never)]
unsafe fn read_direct_verity(
    gsb: &GranfsSb,
    gi: &GranfsInode,
    file: *mut bindings::file,
    iocb: *mut bindings::kiocb,
    to: *mut bindings::iov_iter,
    count: usize,
) -> isize {
    let pos = unsafe { (*iocb).ki_pos as u64 };
    let file_size = gi.read(|m| m.size);
    if pos >= file_size || count == 0 {
        return 0;
    }
    let total_want = (file_size - pos).min(count as u64);
    const CHUNK_MAX: u64 = 256 * 1024;
    let Ok(mut bounce) = VmallocBuf::new_zeroed(CHUNK_MAX as usize) else {
        return ENOMEM.to_errno() as isize;
    };

    let mut total_copied: u64 = 0;
    while total_copied < total_want {
        let cur = pos + total_copied;
        let rem = total_want - total_copied;
        let blk_start = align_down_u64(cur, BLOCK_SIZE_U64);
        let take = rem.min(CHUNK_MAX - (cur - blk_start));
        let blk_end = align_up_u64(cur + take, BLOCK_SIZE_U64);
        let span_bytes = (blk_end - blk_start) as usize;
        let n_blks = span_bytes / BLOCK_SIZE_USIZE;

        let mut is_hole_mask = [false; 64];
        let mut bi = 0usize;
        while bi < n_blks {
            let lpos = blk_start + (bi as u64) * BLOCK_SIZE_U64;
            let mapped = gi.read(|m| -> Option<(u64, usize)> {
                if let Some((_, ext)) = m.extents.find_covering(lpos) {
                    let rel = (lpos - ext.logical_offset) / BLOCK_SIZE_U64;
                    let avail = ext.phys_blocks.saturating_sub(rel) as usize;
                    Some((ext.phys_block + rel, avail.min(n_blks - bi).max(1)))
                } else {
                    None
                }
            });
            match mapped {
                Some((phys_blk, run_blks)) => {
                    let byte_off = match phys_blk.checked_mul(BLOCK_SIZE_U64) {
                        Some(v) => v,
                        None => return EIO.to_errno() as isize,
                    };
                    let dst_off = bi * BLOCK_SIZE_USIZE;
                    let run_bytes = run_blks * BLOCK_SIZE_USIZE;
                    // SAFETY: `gsb.bdev` is valid and `bounce` fits `span_bytes`.
                    let rc = unsafe {
                        bindings::granfs_bdev_read(
                            gsb.bdev,
                            byte_off,
                            bounce.as_mut_ptr().add(dst_off).cast(),
                            run_bytes,
                        )
                    };
                    if rc < 0 {
                        return if total_copied > 0 {
                            total_copied as isize
                        } else {
                            rc as isize
                        };
                    }
                    bi += run_blks;
                }
                None => {
                    let dst_off = bi * BLOCK_SIZE_USIZE;
                    bounce.as_mut_slice()[dst_off..dst_off + BLOCK_SIZE_USIZE].fill(0);
                    if bi < is_hole_mask.len() {
                        is_hole_mask[bi] = true;
                    }
                    bi += 1;
                }
            }
        }

        for j in 0..n_blks {
            let blk_idx = (blk_start / BLOCK_SIZE_U64) + (j as u64);
            let s_off = j * BLOCK_SIZE_USIZE;
            let res = if j < is_hole_mask.len() && is_hole_mask[j] {
                verify_verity_data_block(gsb, gi, blk_idx, None)
            } else {
                let Ok(arr): core::result::Result<&[u8; BLOCK_SIZE_USIZE], _> =
                    bounce.as_slice()[s_off..s_off + BLOCK_SIZE_USIZE].try_into()
                else {
                    return EIO.to_errno() as isize;
                };
                verify_verity_data_block(gsb, gi, blk_idx, Some(arr))
            };
            if let Err(e) = res {
                return if total_copied > 0 {
                    total_copied as isize
                } else {
                    e.to_errno() as isize
                };
            }
        }

        let copy_off = (cur - blk_start) as usize;
        // SAFETY: all blocks covering `[copy_off .. copy_off + take]` passed BLAKE3 verification.
        let copied = unsafe {
            bindings::granfs_copy_to_iter(
                bounce.as_ptr().add(copy_off).cast(),
                take as usize,
                to,
            )
        };
        if copied == 0 {
            return if total_copied > 0 {
                total_copied as isize
            } else {
                EFAULT.to_errno() as isize
            };
        }
        total_copied += copied as u64;
        // SAFETY: `iocb` is exclusively owned by this read call.
        unsafe { (*iocb).ki_pos += copied as i64 };
        if (copied as u64) < take {
            break;
        }
    }
    if total_copied > 0 {
        // SAFETY: `file` is valid for this read call.
        unsafe { bindings::granfs_file_accessed(file) };
    }
    total_copied as isize
}

struct DenyWriteGuard(*mut bindings::file);

impl Drop for DenyWriteGuard {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: paired with successful `granfs_deny_write_access(self.0)`.
        unsafe { bindings::granfs_allow_write_access(self.0) };
    }
}

unsafe fn granfs_ioctl_enable_verity(
    file: *mut bindings::file,
    inode: *mut bindings::inode,
    gsb: &GranfsSb,
    arg: c_ulong,
) -> c_long {
    if gsb.is_shutdown() {
        return EIO.to_errno() as c_long;
    }
    // SAFETY: `inode` is valid for an open file on this mount.
    let sb = unsafe { (*inode).i_sb };
    if unsafe { bindings::granfs_sb_rdonly(sb) } || gsb.norecovery.load(Ordering::Acquire) {
        return EROFS.to_errno() as c_long;
    }
    if unsafe { (*inode).i_private.is_null() } {
        return EROFS.to_errno() as c_long;
    }
    let mode_fmt = unsafe { (*inode).i_mode as u32 } & (bindings::S_IFMT as u32);
    if mode_fmt == (bindings::S_IFDIR as u32) {
        return (-(bindings::EISDIR as c_int)) as c_long;
    }
    if mode_fmt != (bindings::S_IFREG as u32) {
        return EINVAL.to_errno() as c_long;
    }
    let gi = unsafe { get_gi(inode) };
    if gi.is_ephemeral() {
        return EINVAL.to_errno() as c_long;
    }
    if !unsafe { bindings::granfs_inode_owner_or_capable(file) } {
        return EACCES.to_errno() as c_long;
    }

    let mut req: GranfsVerityEnableArgs = unsafe { core::mem::zeroed() };
    // SAFETY: copies fixed 64-byte `GranfsVerityEnableArgs` from user pointer `arg`.
    let rem = unsafe {
        bindings::granfs_copy_from_user(
            (&mut req as *mut GranfsVerityEnableArgs).cast(),
            arg as *const c_void,
            core::mem::size_of::<GranfsVerityEnableArgs>(),
        )
    };
    if rem != 0 {
        return EFAULT.to_errno() as c_long;
    }
    if req.version != (VERITY_VERSION as u32)
        || req.hash_alg != (VERITY_HASH_ALG_BLAKE3 as u32)
        || req.block_size != (VERITY_BLOCK_SIZE as u32)
        || req.flags != 0
    {
        return EINVAL.to_errno() as c_long;
    }

    // SAFETY: standard VFS lock order (`i_rwsem` before `checkpoint_quiesce`).
    unsafe { bindings::granfs_inode_lock(inode) };
    let deny_rc = unsafe { bindings::granfs_deny_write_access(file) };
    if deny_rc < 0 {
        unsafe { bindings::granfs_inode_unlock(inode) };
        return deny_rc as c_long;
    }
    let _deny_guard = DenyWriteGuard(file);

    if gi.is_verity.load(Ordering::Acquire) {
        unsafe { bindings::granfs_inode_unlock(inode) };
        return EEXIST.to_errno() as c_long;
    }

    let tx_id = gi.tx_id.load(Ordering::Acquire);
    let tx_ptr_opt = if tx_id != 0 {
        let Some(tp) = gsb.tx_table.get(tx_id) else {
            unsafe { bindings::granfs_inode_unlock(inode) };
            return estale_err().to_errno() as c_long;
        };
        // SAFETY: `tp` is refcounted by `tx_table.get`.
        let open_ok = unsafe { (*tp).read_inner(|_| (*tp).is_open()) };
        if !open_ok {
            unsafe {
                TxTable::put(tp);
                bindings::granfs_inode_unlock(inode);
            }
            return estale_err().to_errno() as c_long;
        }
        Some(tp)
    } else {
        None
    };

    // Flush dirty page cache and wait for DIO before reading blocks from disk.
    let flush_rc = unsafe { bindings::granfs_filemap_write_and_wait((*inode).i_mapping) };
    if flush_rc < 0 {
        unsafe {
            if let Some(tp) = tx_ptr_opt {
                TxTable::put(tp);
            }
            bindings::granfs_inode_unlock(inode);
        }
        return flush_rc as c_long;
    }
    unsafe { bindings::granfs_inode_dio_wait(inode) };

    let data_size = unsafe { bindings::granfs_i_size_read(inode) as u64 };
    let (vr, mut verity_extents) = match build_verity_merkle_tree(gsb, gi, data_size) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                if let Some(tp) = tx_ptr_opt {
                    TxTable::put(tp);
                }
                bindings::granfs_inode_unlock(inode);
            }
            return e.to_errno() as c_long;
        }
    };

    if let Some(tp) = tx_ptr_opt {
        let hash_bytes = vr.hash_block_count.saturating_mul(VERITY_BLOCK_SIZE_U64);
        // SAFETY: `tp` refcount is held; re-check TX is open and reserve hash bytes.
        let attach_res = unsafe {
            (*tp).read_inner(|_| -> Result {
                if !(*tp).is_open() {
                    return Err(estale_err());
                }
                (*tp).try_reserve_bytes(hash_bytes)
            })
        };
        if let Err(e) = attach_res {
            for ext in verity_extents.iter() {
                let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
            }
            unsafe {
                TxTable::put(tp);
                bindings::granfs_inode_unlock(inode);
            }
            return e.to_errno() as c_long;
        }
        let now = Timestamp::now();
        gi.write(|m| {
            m.verity_root = Some(vr);
            m.verity_extents = verity_extents;
            m.fs_flags |= INODE_F_VERITY;
            m.ctime = now;
            unsafe { apply_fs_flags_to_vfs(inode, m.fs_flags) };
        });
        gi.is_verity.store(true, Ordering::Release);
        unsafe {
            TxTable::put(tp);
            bindings::granfs_inode_unlock(inode);
        }
        req.data_size = vr.data_size;
        req.hash_blocks = vr.hash_block_count;
        req.root_hash = vr.root_hash;
        // SAFETY: copies 64-byte result back to user pointer `arg`.
        let rem2 = unsafe {
            bindings::granfs_copy_to_user(
                arg as *mut c_void,
                (&req as *const GranfsVerityEnableArgs).cast(),
                core::mem::size_of::<GranfsVerityEnableArgs>(),
            )
        };
        return if rem2 != 0 {
            EFAULT.to_errno() as c_long
        } else {
            0
        };
    }

    let q = match gsb.begin_mutation() {
        Ok(q) => q,
        Err(e) => {
            for ext in verity_extents.iter() {
                let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
            }
            unsafe { bindings::granfs_inode_unlock(inode) };
            return e.to_errno() as c_long;
        }
    };

    let birth_gen = gsb.current_birth_gen();
    let mut promoted: KVVec<(u64, u64)> = KVVec::new();
    let mut wal_exts: KVVec<Extent> = KVVec::new();
    let mut promo_err: Option<Error> = None;
    for ext in verity_extents.iter() {
        if let Err(e) = gsb.allocator.promote_tx_range(ext.phys_block, ext.phys_blocks) {
            promo_err = Some(e);
            break;
        }
        if promoted
            .push((ext.phys_block, ext.phys_blocks), GFP_KERNEL)
            .is_err()
        {
            let _ = gsb
                .allocator
                .rollback_tx_promote(ext.phys_block, ext.phys_blocks);
            promo_err = Some(ENOMEM);
            break;
        }
        let mut e2 = ext;
        e2.birth_gen = birth_gen;
        if wal_exts.push(e2, GFP_KERNEL).is_err() {
            promo_err = Some(ENOMEM);
            break;
        }
    }
    if let Some(e) = promo_err {
        for &(pb, pc) in promoted.iter().rev() {
            let _ = gsb.allocator.rollback_tx_promote(pb, pc);
        }
        for ext in verity_extents.iter() {
            let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
        }
        drop(q);
        unsafe { bindings::granfs_inode_unlock(inode) };
        return e.to_errno() as c_long;
    }

    let mut tagged_exts = ExtentList::new();
    let mut tag_err: Option<Error> = None;
    for &e2 in wal_exts.iter() {
        if let Err(e) = tagged_exts.push_ordered(e2) {
            tag_err = Some(e);
            break;
        }
    }
    if let Some(e) = tag_err {
        for &(pb, pc) in promoted.iter().rev() {
            let _ = gsb.allocator.rollback_tx_promote(pb, pc);
        }
        for ext in verity_extents.iter() {
            let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
        }
        drop(q);
        unsafe { bindings::granfs_inode_unlock(inode) };
        return e.to_errno() as c_long;
    }
    verity_extents = tagged_exts;

    let now = Timestamp::now();
    let mut need_ckpt = false;
    let wal_seq = if wal_exts.len() <= 8192 {
        match gsb.wal.append(WalOp::SetVerity {
            ino: gi.ino,
            root: vr.encode_fixed(),
            extents: wal_exts.as_slice(),
            mtime: now,
        }) {
            Ok(seq) => seq,
            Err(e) => {
                for &(pb, pc) in promoted.iter().rev() {
                    let _ = gsb.allocator.rollback_tx_promote(pb, pc);
                }
                for ext in verity_extents.iter() {
                    let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
                }
                drop(q);
                unsafe { bindings::granfs_inode_unlock(inode) };
                return e.to_errno() as c_long;
            }
        }
    } else {
        need_ckpt = true;
        gsb.wal.current_seq()
    };

    gi.write(|m| {
        m.verity_root = Some(vr);
        m.verity_extents = verity_extents;
        m.fs_flags |= INODE_F_VERITY;
        m.ctime = now;
        unsafe { apply_fs_flags_to_vfs(inode, m.fs_flags) };
    });
    gi.is_verity.store(true, Ordering::Release);
    gsb.mark_dirty(gi, DIRTY_VERITY | DIRTY_ATTR, wal_seq);
    drop(q);
    unsafe { bindings::granfs_inode_unlock(inode) };

    let sync_res = if need_ckpt {
        gsb.write_checkpoint()
    } else {
        gsb.wal.sync_to(wal_seq)
    };
    if let Err(e) = sync_res {
        return e.to_errno() as c_long;
    }

    req.data_size = vr.data_size;
    req.hash_blocks = vr.hash_block_count;
    req.root_hash = vr.root_hash;
    // SAFETY: copies 64-byte result back to user pointer `arg`.
    let rem2 = unsafe {
        bindings::granfs_copy_to_user(
            arg as *mut c_void,
            (&req as *const GranfsVerityEnableArgs).cast(),
            core::mem::size_of::<GranfsVerityEnableArgs>(),
        )
    };
    if rem2 != 0 {
        EFAULT.to_errno() as c_long
    } else {
        0
    }
}

unsafe fn granfs_ioctl_measure_verity(
    inode: *mut bindings::inode,
    gsb: &GranfsSb,
    arg: c_ulong,
) -> c_long {
    if gsb.is_shutdown() {
        return EIO.to_errno() as c_long;
    }
    if unsafe { (*inode).i_private.is_null() } {
        return (-(bindings::ENODATA as c_int)) as c_long;
    }
    let gi = unsafe { get_gi(inode) };
    if !gi.is_verity.load(Ordering::Acquire) {
        return (-(bindings::ENODATA as c_int)) as c_long;
    }
    let Some(vr) = gi.read(|m| m.verity_root) else {
        return (-(bindings::ENODATA as c_int)) as c_long;
    };
    let req = GranfsVerityMeasureArgs {
        version: vr.version as u32,
        hash_alg: vr.hash_alg as u32,
        block_size: VERITY_BLOCK_SIZE as u32,
        levels: vr.levels as u32,
        data_size: vr.data_size,
        hash_blocks: vr.hash_block_count,
        root_hash: vr.root_hash,
    };
    // SAFETY: copies 64-byte measure descriptor to user pointer `arg`.
    let rem = unsafe {
        bindings::granfs_copy_to_user(
            arg as *mut c_void,
            (&req as *const GranfsVerityMeasureArgs).cast(),
            core::mem::size_of::<GranfsVerityMeasureArgs>(),
        )
    };
    if rem != 0 {
        EFAULT.to_errno() as c_long
    } else {
        0
    }
}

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
    if gsb.is_shutdown() {
        unsafe {
            bindings::granfs_folio_clear_uptodate(folio);
            bindings::granfs_folio_unlock(folio);
        }
        return EIO.to_errno();
    }
    let gi = unsafe { get_gi(inode) };
    let is_verity = gi.is_verity.load(Ordering::Acquire);
    let pos = unsafe { bindings::granfs_folio_pos(folio) as u64 };
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        if is_verity {
            let Ok(mut blk4k) = alloc_zeroed_4k() else {
                // SAFETY: `folio` is locked; clear uptodate and unlock on ENOMEM.
                unsafe {
                    bindings::granfs_folio_clear_uptodate(folio);
                    bindings::granfs_folio_unlock(folio);
                }
                return ENOMEM.to_errno();
            };
            let snap = gi.read(|m| {
                if !m.is_inline {
                    return None;
                }
                let n = m.inline_data.len().min(BLOCK_SIZE_USIZE);
                blk4k[..n].copy_from_slice(&m.inline_data.as_slice()[..n]);
                Some((m.verity_root, n))
            });
            if let Some((vr, inline_len)) = snap {
                if let Err(e) = verify_verity_inline_block(gi.ino, vr, &blk4k) {
                    // SAFETY: `folio` is locked; reject tampered inline data.
                    unsafe {
                        bindings::granfs_folio_clear_uptodate(folio);
                        bindings::granfs_folio_unlock(folio);
                    }
                    return e.to_errno();
                }
                let off = (pos as usize).min(inline_len);
                let slice = &blk4k[off..inline_len];
                // SAFETY: `folio` is locked and `slice` lives in `blk4k`.
                unsafe {
                    bindings::granfs_folio_copy_inline(folio, slice.as_ptr(), slice.len());
                    bindings::granfs_folio_mark_uptodate(folio);
                    bindings::granfs_folio_unlock(folio);
                }
                return 0;
            }
        } else {
            let handled = gi.read(|m| {
                if !m.is_inline {
                    return false;
                }
                let off = pos as usize;
                let slice = if off < m.inline_data.len() {
                    &m.inline_data.as_slice()[off..]
                } else {
                    &[]
                };
                unsafe {
                    bindings::granfs_folio_copy_inline(folio, slice.as_ptr(), slice.len());
                    bindings::granfs_folio_mark_uptodate(folio);
                    bindings::granfs_folio_unlock(folio);
                }
                true
            });
            if handled {
                return 0;
            }
        }
    }
    let is_packed = !gi.is_ephemeral_child() && gi.has_hot_pack.load(Ordering::Acquire);
    let checksum_on = !gi.is_ephemeral_child() && gsb.checksum_enabled.load(Ordering::Relaxed);
    if !is_verity && !is_packed && !checksum_on {
        return unsafe { bindings::iomap_read_folio(folio, &GRANFS_IOMAP_OPS) };
    }
    if !is_verity && checksum_on {
        let _ = gsb.ensure_gi_crcs_loaded(gi);
    }

    let fsz = unsafe { bindings::granfs_folio_size(folio) };
    let blk_idx = pos / BLOCK_SIZE_U64;
    let (map_info, hp_opt) = gi.read(|m| {
        (
            m.extents.find_covering(pos).map(|(_, ext)| {
                let rel = (pos - ext.logical_offset) / BLOCK_SIZE_U64;
                (ext.phys_block + rel, m.get_block_crc(blk_idx))
            }),
            if is_packed { m.hot_pack } else { None },
        )
    });

    match map_info {
        None => {
            if is_verity {
                if let Err(e) = verify_verity_data_block(gsb, gi, blk_idx, None) {
                    // SAFETY: `folio` is locked; reject tampered hole verification.
                    unsafe {
                        bindings::granfs_folio_clear_uptodate(folio);
                        bindings::granfs_folio_unlock(folio);
                    }
                    return e.to_errno();
                }
            }
            unsafe {
                bindings::granfs_folio_zero(folio);
                bindings::granfs_folio_mark_uptodate(folio);
                bindings::granfs_folio_unlock(folio);
            }
            0
        }
        Some((phys_blk, expected_crc)) => {
            if is_packed && fsz == BLOCK_SIZE_USIZE {
                if let Some(hp) = hp_opt {
                    let hp_end = hp.pack_phys_start.saturating_add(hp.pack_blocks as u64);
                    if phys_blk >= hp.pack_phys_start && phys_blk < hp_end {
                        if let Some(guard) = gsb.hot_pack_cache.get_or_prefetch(gsb.bdev, &hp) {
                            if let Some(blk) = guard.block_slice(phys_blk - hp.pack_phys_start) {
                                if is_verity {
                                    if let Err(e) =
                                        verify_verity_data_block(gsb, gi, blk_idx, Some(blk))
                                    {
                                        unsafe {
                                            bindings::granfs_folio_clear_uptodate(folio);
                                            bindings::granfs_folio_unlock(folio);
                                        }
                                        return e.to_errno();
                                    }
                                } else if checksum_on {
                                    if let Some(exp) = expected_crc {
                                        let actual = nonzero_crc(hw_crc32c(blk));
                                        if actual != exp {
                                            pr_err!(
                                                "granfs: DATA CORRUPTION detected (hot-pack) ino={} blk={} expected={:#x} actual={:#x}\n",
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
                                }
                                // SAFETY: `folio` is a locked 4 KiB folio; `blk` is verified 4 KiB data.
                                unsafe {
                                    bindings::granfs_folio_copy_inline(
                                        folio,
                                        blk.as_ptr(),
                                        BLOCK_SIZE_USIZE,
                                    );
                                    bindings::granfs_folio_mark_uptodate(folio);
                                    bindings::granfs_folio_unlock(folio);
                                }
                                return 0;
                            }
                        }
                    }
                }
            }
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
            if is_verity {
                if fsz > BLOCK_SIZE_USIZE {
                    unsafe {
                        bindings::granfs_folio_clear_uptodate(folio);
                        bindings::granfs_folio_unlock(folio);
                    }
                    return EIO.to_errno();
                }
                let Ok(mut blk4k) = alloc_zeroed_4k() else {
                    unsafe {
                        bindings::granfs_folio_clear_uptodate(folio);
                        bindings::granfs_folio_unlock(folio);
                    }
                    return ENOMEM.to_errno();
                };
                // SAFETY: `folio` is locked and filled; copy out for BLAKE3 verification.
                unsafe {
                    bindings::granfs_folio_copy_out(
                        folio,
                        blk4k.as_mut_ptr().cast(),
                        BLOCK_SIZE_USIZE,
                    );
                }
                if let Err(e) = verify_verity_data_block(gsb, gi, blk_idx, Some(&blk4k)) {
                    unsafe {
                        bindings::granfs_folio_clear_uptodate(folio);
                        bindings::granfs_folio_unlock(folio);
                    }
                    return e.to_errno();
                }
            } else if let Some(exp) = expected_crc {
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
    if gsb.is_shutdown() {
        loop {
            let f = unsafe { bindings::granfs_readahead_folio(rac) };
            if f.is_null() {
                return;
            }
            unsafe { bindings::granfs_folio_end_read(f, false) };
        }
    }
    let gi = unsafe { get_gi(inode) };
    let is_verity = gi.is_verity.load(Ordering::Acquire);
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        let mut verity_ok = true;
        if is_verity {
            verity_ok = match alloc_zeroed_4k() {
                Ok(mut blk4k) => {
                    let snap = gi.read(|m| {
                        if !m.is_inline {
                            return None;
                        }
                        let n = m.inline_data.len().min(BLOCK_SIZE_USIZE);
                        blk4k[..n].copy_from_slice(&m.inline_data.as_slice()[..n]);
                        Some(m.verity_root)
                    });
                    match snap {
                        Some(vr) => verify_verity_inline_block(gi.ino, vr, &blk4k).is_ok(),
                        None => true,
                    }
                }
                Err(_) => false,
            };
        }
        loop {
            let f = unsafe { bindings::granfs_readahead_folio(rac) };
            if f.is_null() {
                return;
            }
            if !verity_ok {
                // SAFETY: `f` is locked; end read with error without marking uptodate.
                unsafe {
                    bindings::granfs_folio_clear_uptodate(f);
                    bindings::granfs_folio_end_read(f, false);
                }
                continue;
            }
            let pos = unsafe { bindings::granfs_folio_pos(f) as usize };
            gi.read(|m| {
                let slice = if m.is_inline && pos < m.inline_data.len() {
                    &m.inline_data.as_slice()[pos..]
                } else {
                    &[]
                };
                unsafe {
                    bindings::granfs_folio_copy_inline(f, slice.as_ptr(), slice.len());
                    bindings::granfs_folio_end_read(f, true);
                }
            });
        }
    }
    if is_verity {
        // SAFETY: `rac` is valid and runs in process context, allowing `MetaCache` sleeps.
        unsafe { readahead_verity(gsb, gi, rac) };
        return;
    }
    let is_packed = !gi.is_ephemeral_child() && gi.has_hot_pack.load(Ordering::Acquire);
    let checksum_on = !gi.is_ephemeral_child() && gsb.checksum_enabled.load(Ordering::Relaxed);
    if !is_packed && !checksum_on {
        unsafe { bindings::iomap_readahead(rac, &GRANFS_IOMAP_OPS) };
        return;
    }
    let hp_opt = if is_packed { gi.read(|m| m.hot_pack) } else { None };
    let mut hp_guard: Option<HotPackGuard> = None;

    // Cache extent mapping + up to 256 CRCs per rwsem acquisition (1 lock per MiB, 0 locks during submit_bio!)
    const RA_BATCH: usize = 64;
    let mut cached_off = 0u64;
    let mut cached_end = 0u64;
    let mut cached_phys = 0u64;
    let mut cached_has_crcs = false;
    let mut crc_win_start_blk = 0u64;
    let mut crc_win_len = 0u64;
    let mut crc_win = [0u32; RA_BATCH];

    let mut batch_f = [ptr::null_mut::<bindings::folio>(); RA_BATCH];
    let mut batch_crc = [0u32; RA_BATCH];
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
        let blk_idx = pos / BLOCK_SIZE_U64;

        if pos < cached_off
            || pos >= cached_end
            || (cached_has_crcs
                && (blk_idx < crc_win_start_blk || blk_idx >= crc_win_start_blk + crc_win_len))
        {
            if checksum_on {
                let _ = gsb.ensure_gi_crcs_loaded(gi);
            }
            gi.read(|m| {
                cached_has_crcs = checksum_on && !m.block_crcs.is_empty();
                if let Some((_, ext)) = m.extents.find_covering(pos) {
                    cached_off = ext.logical_offset;
                    cached_end = ext.logical_offset + ext.logical_len;
                    cached_phys = ext.phys_block;
                    if cached_has_crcs {
                        let n = m.block_crcs.copy_window(blk_idx, &mut crc_win);
                        crc_win_start_blk = blk_idx;
                        crc_win_len = n as u64;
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
            crc_win[(blk_idx - crc_win_start_blk) as usize]
        } else {
            0
        };

        if let Some(hp) = hp_opt {
            let hp_end = hp.pack_phys_start.saturating_add(hp.pack_blocks as u64);
            // SAFETY: `f` is locked by readahead.
            let fsz = unsafe { bindings::granfs_folio_size(f) };
            if fsz == BLOCK_SIZE_USIZE && pblk >= hp.pack_phys_start && pblk < hp_end {
                if hp_guard.is_none() {
                    hp_guard = gsb.hot_pack_cache.get_or_prefetch(gsb.bdev, &hp);
                }
                if let Some(ref g) = hp_guard {
                    if let Some(blk) = g.block_slice(pblk - hp.pack_phys_start) {
                        if batch_len > 0 {
                            let crc_ptr = if any_nonzero_crc {
                                batch_crc.as_ptr()
                            } else {
                                ptr::null()
                            };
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
                        let mut ok = true;
                        if checksum_on && exp_crc != 0 {
                            let actual = nonzero_crc(hw_crc32c(blk));
                            if actual != exp_crc {
                                pr_err!(
                                    "granfs: DATA CORRUPTION detected (hot-pack RA) ino={} blk={} expected={:#x} actual={:#x}\n",
                                    gi.ino,
                                    blk_idx,
                                    exp_crc,
                                    actual
                                );
                                ok = false;
                            }
                        }
                        if ok {
                            // SAFETY: `f` is locked 4 KiB folio; `blk` passed CRC verification.
                            unsafe {
                                bindings::granfs_folio_copy_inline(
                                    f,
                                    blk.as_ptr(),
                                    BLOCK_SIZE_USIZE,
                                );
                                bindings::granfs_folio_end_read(f, true);
                            }
                        } else {
                            unsafe {
                                bindings::granfs_folio_clear_uptodate(f);
                                bindings::granfs_folio_end_read(f, false);
                            }
                        }
                        continue;
                    }
                }
            }
        }

        if batch_len > 0 && (pblk != next_phys || batch_len == RA_BATCH) {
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
    if gsb.is_shutdown() {
        return EIO.to_errno() as isize;
    }
    let gi = unsafe { get_gi(inode) };

    let blk_start = align_down_u64(pos, BLOCK_SIZE_U64);
    let blk_end = align_up_u64(pos + (len as u64), BLOCK_SIZE_U64);
    let folio_blks = ((blk_end - blk_start) / BLOCK_SIZE_U64).max(1);
    let is_ephem = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let is_non_wal = is_ephem || is_tx;

    let checksum_on = !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed);
    let dedup_on = !is_ephem && !is_tx && gsb.dedup.is_enabled();
    let is_packed = !is_ephem && gi.has_hot_pack.load(Ordering::Acquire);
    let maybe_shared = !is_ephem && gi.has_shared_extents.load(Ordering::Acquire);
    let mut inplace_map: Option<(u64, u64, u64, u64)> = None;
    let lookup_exclusive = || -> Option<(u64, u64, u64, u64)> {
        gi.read(|m| {
            if let Some((_, ext)) = m.extents.find_covering(blk_start) {
                if blk_end <= ext.logical_offset + ext.logical_len {
                    let rel_blk = (blk_start - ext.logical_offset) / BLOCK_SIZE_U64;
                    if (is_ephem || !gsb.is_extent_protected_by_snap(ext.birth_gen))
                        && (!maybe_shared
                            || gsb.allocator.is_exclusive(ext.phys_block + rel_blk, folio_blks))
                    {
                        return Some((ext.logical_offset, ext.logical_len, ext.phys_block, m.size));
                    }
                }
            }
            None
        })
    };
    if !checksum_on && !dedup_on && !is_packed && !is_tx {
        inplace_map = lookup_exclusive();
    }

    if let Some((e_off, e_len, e_phys, disk_size)) = inplace_map {
        let range_end = pos.saturating_add(len as u64).min(end_pos);
        let extends_disk_size = !is_non_wal && range_end > disk_size;
        if extends_disk_size {
            if !gwpc.wpc.wb_ctx.is_null() && (!gwpc.cur_need_commit || !gwpc.cur_inplace) {
                let rc = unsafe { granfs_writeback_submit(wpc, 0) };
                gwpc.wpc.wb_ctx = ptr::null_mut();
                if rc < 0 {
                    return rc as isize;
                }
            }
            gwpc.wpc.iomap.type_ = bindings::IOMAP_MAPPED as u16;
            gwpc.wpc.iomap.offset = e_off as i64;
            gwpc.wpc.iomap.length = e_len;
            gwpc.wpc.iomap.addr = e_phys * BLOCK_SIZE_U64;
            gwpc.wpc.iomap.bdev = gsb.bdev;
            gwpc.wpc.iomap.flags = 0;
            gwpc.cur_need_commit = true;
            gwpc.cur_inplace = true;
            let added =
                unsafe { bindings::iomap_add_to_ioend(wpc, folio, pos as i64, end_pos as i64, len) };
            if added >= 0 {
                gsb.sub_pending_alloc(gi, folio_blks);
            }
            gwpc.cur_need_commit = true;
            gwpc.cur_inplace = true;
            return added;
        }
        if !gwpc.wpc.wb_ctx.is_null() && gwpc.cur_need_commit {
            let rc = unsafe { granfs_writeback_submit(wpc, 0) };
            gwpc.wpc.wb_ctx = ptr::null_mut();
            if rc < 0 {
                return rc as isize;
            }
        }
        gwpc.wpc.iomap.type_ = bindings::IOMAP_MAPPED as u16;
        gwpc.wpc.iomap.offset = e_off as i64;
        gwpc.wpc.iomap.length = e_len;
        gwpc.wpc.iomap.addr = e_phys * BLOCK_SIZE_U64;
        gwpc.wpc.iomap.bdev = gsb.bdev;
        gwpc.wpc.iomap.flags = 0;
        gwpc.cur_need_commit = false;
        gwpc.cur_inplace = false;
        let added =
            unsafe { bindings::iomap_add_to_ioend(wpc, folio, pos as i64, end_pos as i64, len) };
        if added >= 0 {
            gsb.sub_pending_alloc(gi, folio_blks);
        }
        return added;
    }

    // CoW / hole allocation: allocate fresh physical blocks per folio so unwritten blocks
    // are never leaked if writeback stops early, while consecutive blocks still merge in ioend.
    let alloc_res = if is_non_wal {
        gsb.alloc_volatile_with_reclaim(gi, gi.ino, folio_blks)
    } else {
        gsb.allocator.alloc_tx_with_reclaim(
            gi.ino,
            folio_blks,
            &gsb.wal,
            gsb.discard_bdev(),
        )
    };
    match alloc_res {
        Ok(new_phys) => {
            if !gwpc.wpc.wb_ctx.is_null() && (!gwpc.cur_need_commit || gwpc.cur_inplace) {
                let rc = unsafe { granfs_writeback_submit(wpc, 0) };
                gwpc.wpc.wb_ctx = ptr::null_mut();
                if rc < 0 {
                    if is_non_wal {
                        let _ = gsb.free_volatile(gi, new_phys, folio_blks);
                    } else {
                        let _ = gsb.allocator.free_tx_range(new_phys, folio_blks);
                    }
                    return rc as isize;
                }
            }
            gwpc.wpc.iomap.type_ = bindings::IOMAP_MAPPED as u16;
            gwpc.wpc.iomap.offset = blk_start as i64;
            gwpc.wpc.iomap.length = folio_blks * BLOCK_SIZE_U64;
            gwpc.wpc.iomap.addr = new_phys * BLOCK_SIZE_U64;
            gwpc.wpc.iomap.bdev = gsb.bdev;
            gwpc.wpc.iomap.flags = bindings::IOMAP_F_NEW as u16;
            gwpc.cur_need_commit = true;
            gwpc.cur_inplace = false;
            let added =
                unsafe { bindings::iomap_add_to_ioend(wpc, folio, pos as i64, end_pos as i64, len) };
            if added < 0 {
                if is_non_wal {
                    let _ = gsb.free_volatile(gi, new_phys, folio_blks);
                } else {
                    let _ = gsb.allocator.free_tx_range(new_phys, folio_blks);
                }
                return added;
            }
            gsb.sub_pending_alloc(gi, folio_blks);
            gwpc.cur_need_commit = true;
            gwpc.cur_inplace = false;
            added
        }
        Err(e) if e == ENOSPC => {
            // Disk-full fallback for checksummed writes into already-allocated exclusive extents:
            // write in place and record new block CRCs in WAL (e.g. generic/546).
            if !is_tx {
                if let Some((e_off, e_len, e_phys, _disk_sz)) = lookup_exclusive() {
                    if !gwpc.wpc.wb_ctx.is_null() && (!gwpc.cur_need_commit || !gwpc.cur_inplace) {
                        let rc = unsafe { granfs_writeback_submit(wpc, 0) };
                        gwpc.wpc.wb_ctx = ptr::null_mut();
                        if rc < 0 {
                            return rc as isize;
                        }
                    }
                    gwpc.wpc.iomap.type_ = bindings::IOMAP_MAPPED as u16;
                    gwpc.wpc.iomap.offset = e_off as i64;
                    gwpc.wpc.iomap.length = e_len;
                    gwpc.wpc.iomap.addr = e_phys * BLOCK_SIZE_U64;
                    gwpc.wpc.iomap.bdev = gsb.bdev;
                    gwpc.wpc.iomap.flags = 0;
                    gwpc.cur_need_commit = true;
                    gwpc.cur_inplace = true;
                    let added = unsafe {
                        bindings::iomap_add_to_ioend(wpc, folio, pos as i64, end_pos as i64, len)
                    };
                    if added >= 0 {
                        gsb.sub_pending_alloc(gi, folio_blks);
                    }
                    gwpc.cur_need_commit = true;
                    gwpc.cur_inplace = true;
                    return added;
                }
            }
            ENOSPC.to_errno() as isize
        }
        Err(e) => e.to_errno() as isize,
    }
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
        let wgi = unsafe { get_gi(gwpc.wpc.inode) };
        if !wgi.is_ephemeral_child() && !wgi.is_tx_staged() {
            gsb.wal.note_data_write();
        }
    }
    rc
}

unsafe extern "C" fn granfs_dirty_folio(
    mapping: *mut bindings::address_space,
    folio: *mut bindings::folio,
) -> bool {
    let dirtied = unsafe { bindings::granfs_iomap_dirty_folio(mapping, folio) };
    if dirtied {
        let inode = unsafe { (*mapping).host };
        if !inode.is_null() && !unsafe { (*inode).i_private.is_null() } {
            let gsb = unsafe { get_gsb((*inode).i_sb) };
            let gi = unsafe { get_gi(inode) };
            let pos = unsafe { bindings::granfs_folio_pos(folio) as u64 };
            let fblks = (unsafe { bindings::granfs_folio_size(folio) } as u64 / BLOCK_SIZE_U64).max(1);
            let is_hole = gi.read(|m| m.extents.find_covering(pos).is_none());
            let need_alloc = is_hole
                || gi.is_tx_staged()
                || (!gi.is_ephemeral_child()
                    && (gsb.checksum_enabled.load(Ordering::Relaxed)
                        || gi.has_shared_extents.load(Ordering::Acquire)));
            if need_alloc {
                gi.pending_alloc_blks.fetch_add(fblks, Ordering::Relaxed);
                gsb.pending_alloc_blks.fetch_add(fblks, Ordering::Relaxed);
                if is_hole {
                    gi.pending_new_blks.fetch_add(fblks, Ordering::Relaxed);
                }
            }
        }
    }
    dirtied
}

unsafe extern "C" fn granfs_invalidate_folio(
    folio: *mut bindings::folio,
    offset: usize,
    len: usize,
) {
    let fsz = unsafe { bindings::granfs_folio_size(folio) };
    if offset == 0 && len >= fsz && unsafe { bindings::granfs_folio_test_dirty(folio) } {
        let mapping = unsafe { (*folio).__bindgen_anon_1.__bindgen_anon_1.mapping };
        if !mapping.is_null() {
            let inode = unsafe { (*mapping).host };
            if !inode.is_null() && !unsafe { (*inode).i_private.is_null() } {
                let gsb = unsafe { get_gsb((*inode).i_sb) };
                let gi = unsafe { get_gi(inode) };
                let fblks = (fsz as u64 / BLOCK_SIZE_U64).max(1);
                gsb.sub_pending_alloc(gi, fblks);
                let pos = unsafe { bindings::granfs_folio_pos(folio) as u64 };
                if gi.read(|m| m.extents.find_covering(pos).is_none()) {
                    gsb.sub_pending_new(gi, fblks);
                }
            }
        }
    }
    unsafe { bindings::granfs_iomap_invalidate_folio(folio, offset, len) };
}

unsafe extern "C" fn granfs_write_get_folio(
    iter: *mut bindings::iomap_iter,
    pos: bindings::loff_t,
    len: c_uint,
) -> *mut bindings::folio {
    let folio = unsafe { bindings::iomap_get_folio(iter, pos, len as usize) };
    if unsafe { bindings::granfs_is_err(folio.cast()) } || folio.is_null() {
        return folio;
    }
    let inode = unsafe { (*iter).inode };
    if !inode.is_null()
        && !unsafe { (*inode).i_private.is_null() }
        && !unsafe { bindings::granfs_folio_test_dirty(folio) }
    {
        let im_type = unsafe { (*iter).iomap.type_ };
        let im_flags = unsafe { (*iter).iomap.flags };
        let is_new_hole = im_type == (bindings::IOMAP_DELALLOC as u16);
        let need_cow = is_new_hole || (im_flags & (bindings::IOMAP_F_SHARED as u16)) != 0;
        if need_cow {
            let gsb = unsafe { get_gsb((*inode).i_sb) };
            let gi = unsafe { get_gi(inode) };
            let fblks =
                (unsafe { bindings::granfs_folio_size(folio) } as u64 / BLOCK_SIZE_U64).max(1);
            if !gsb.try_reserve_pending(gi, fblks, is_new_hole) {
                unsafe {
                    bindings::granfs_folio_unlock(folio);
                    bindings::granfs_folio_put(folio);
                }
                return unsafe { bindings::granfs_err_ptr(ENOSPC.to_errno() as c_long).cast() };
            }
        }
    }
    folio
}

unsafe extern "C" fn granfs_write_put_folio(
    inode: *mut bindings::inode,
    _pos: bindings::loff_t,
    copied: c_uint,
    folio: *mut bindings::folio,
) {
    if copied == 0
        && !inode.is_null()
        && !unsafe { (*inode).i_private.is_null() }
        && !unsafe { bindings::granfs_folio_test_dirty(folio) }
    {
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        let gi = unsafe { get_gi(inode) };
        let fblks = (unsafe { bindings::granfs_folio_size(folio) } as u64 / BLOCK_SIZE_U64).max(1);
        let fpos = unsafe { bindings::granfs_folio_pos(folio) as u64 };
        let is_hole = gi.read(|m| m.extents.find_covering(fpos).is_none());
        let need_alloc = is_hole
            || (!gi.is_ephemeral_child()
                && (gsb.checksum_enabled.load(Ordering::Relaxed)
                    || gi.has_shared_extents.load(Ordering::Acquire)));
        if need_alloc {
            gsb.sub_pending_alloc(gi, fblks);
            if is_hole {
                gsb.sub_pending_new(gi, fblks);
            }
        }
    }
    unsafe {
        bindings::granfs_folio_unlock(folio);
        bindings::granfs_folio_put(folio);
    }
}

static GRANFS_WRITE_OPS: bindings::iomap_write_ops = {
    let mut ops: bindings::iomap_write_ops = unsafe { core::mem::zeroed() };
    ops.get_folio = Some(granfs_write_get_folio);
    ops.put_folio = Some(granfs_write_put_folio);
    ops
};

static GRANFS_AOPS: bindings::address_space_operations = {
    let mut aops: bindings::address_space_operations = unsafe { core::mem::zeroed() };
    aops.read_folio = Some(granfs_read_folio);
    aops.readahead = Some(granfs_readahead);
    aops.writepages = Some(granfs_writepages);
    aops.dirty_folio = Some(granfs_dirty_folio);
    aops.release_folio = Some(bindings::iomap_release_folio);
    aops.invalidate_folio = Some(granfs_invalidate_folio);
    aops.migrate_folio = Some(bindings::granfs_migrate_folio);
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
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno() as isize;
    }
    let gi = unsafe { get_gi(inode) };
    let direct = unsafe { bindings::granfs_kiocb_is_direct(iocb) };
    let count = unsafe { bindings::granfs_iov_iter_count(to) };
    if count == 0 {
        return 0;
    }

    // ULTRA-FAST INLINE PATH: zero page cache allocation, zero bio, zero iomap!
    // Check lock-free `is_inline_atomic` first so extent files take ZERO extra rwsem!
    let is_inline = gi.is_inline_atomic.load(Ordering::Acquire);
    let is_verity = gi.is_verity.load(Ordering::Acquire);
    if is_inline && (!direct || is_verity) {
        let pos = unsafe { (*iocb).ki_pos as u64 };
        let mut stack_buf = [0u8; 512];
        let mut heap_buf: KVec<u8> = KVec::new();
        enum InlineReadStage {
            NotInline,
            Eof,
            Stack(usize),
            Heap,
            Err(Error),
        }
        // Copy inline bytes out of `gi.read()` BEFORE `granfs_copy_to_iter()` so a userspace
        // page fault (`mm->mmap_lock`) never nests inside `granfs_inode_rwsem` (H6).
        let verity_blk = if is_verity {
            match alloc_zeroed_4k() {
                Ok(b) => Some(b),
                Err(e) => return e.to_errno() as isize,
            }
        } else {
            None
        };
        let mut verity_snap: Option<(MetaVerityRootItem, u64, usize)> = None;
        let mut verity_missing = false;
        let mut verity_buf = verity_blk;
        let stage = gi.read(|m| {
            if !m.is_inline {
                return InlineReadStage::NotInline;
            }
            if is_verity {
                let n = m.inline_data.len().min(BLOCK_SIZE_USIZE);
                if let Some(ref mut b4k) = verity_buf {
                    b4k[..n].copy_from_slice(&m.inline_data.as_slice()[..n]);
                }
                if let Some(vr) = m.verity_root {
                    verity_snap = Some((vr, m.size, n));
                } else {
                    verity_missing = true;
                }
                return InlineReadStage::NotInline;
            }
            if pos >= m.size {
                return InlineReadStage::Eof;
            }
            let avail = ((m.size - pos) as usize).min(count).min(65536);
            if avail == 0 {
                return InlineReadStage::Eof;
            }
            let pos_u = pos as usize;
            let data = m.inline_data.as_slice();
            let copy_n = if pos_u < data.len() {
                (data.len() - pos_u).min(avail)
            } else {
                0
            };
            if avail <= stack_buf.len() {
                if copy_n > 0 {
                    stack_buf[..copy_n].copy_from_slice(&data[pos_u..pos_u + copy_n]);
                }
                if copy_n < avail {
                    stack_buf[copy_n..avail].fill(0);
                }
                InlineReadStage::Stack(avail)
            } else if heap_buf.resize(avail, 0, GFP_KERNEL).is_err() {
                InlineReadStage::Err(ENOMEM)
            } else {
                if copy_n > 0 {
                    heap_buf.as_mut_slice()[..copy_n].copy_from_slice(&data[pos_u..pos_u + copy_n]);
                }
                InlineReadStage::Heap
            }
        });
        if is_verity && (verity_missing || verity_snap.is_some()) {
            let Some(b4k) = verity_buf else {
                return ENOMEM.to_errno() as isize;
            };
            let vr_opt = verity_snap.map(|(vr, _, _)| vr);
            if let Err(e) = verify_verity_inline_block(gi.ino, vr_opt, &b4k) {
                return e.to_errno() as isize;
            }
            let Some((_, sz, data_len)) = verity_snap else {
                return EIO.to_errno() as isize;
            };
            if pos >= sz {
                return 0;
            }
            let avail = ((sz - pos) as usize).min(count).min(BLOCK_SIZE_USIZE);
            if avail == 0 {
                return 0;
            }
            let pos_u = pos as usize;
            let copy_n = if pos_u < data_len {
                (data_len - pos_u).min(avail)
            } else {
                0
            };
            // Reuse zero-padded `b4k[pos_u..pos_u+avail]` safely without holding `gi.read()`.
            let out_slice = if pos_u.saturating_add(avail) <= BLOCK_SIZE_USIZE {
                &b4k[pos_u..pos_u + avail]
            } else {
                &b4k[pos_u..pos_u + copy_n]
            };
            // SAFETY: `b4k` passed BLAKE3 verification and `to` is a valid userspace iterator.
            let copied = unsafe {
                bindings::granfs_copy_to_iter(out_slice.as_ptr().cast(), out_slice.len(), to)
            };
            if copied > 0 {
                unsafe {
                    (*iocb).ki_pos += copied as i64;
                    bindings::granfs_file_accessed(file);
                }
            }
            return if copied == 0 {
                EFAULT.to_errno() as isize
            } else {
                copied as isize
            };
        }
        match stage {
            InlineReadStage::NotInline => {}
            InlineReadStage::Eof => return 0,
            InlineReadStage::Err(e) => return e.to_errno() as isize,
            InlineReadStage::Stack(n) => {
                let copied = unsafe { bindings::granfs_copy_to_iter(stack_buf.as_ptr().cast(), n, to) };
                if copied > 0 {
                    unsafe {
                        (*iocb).ki_pos += copied as i64;
                        bindings::granfs_file_accessed(file);
                    }
                }
                return if copied == 0 {
                    EFAULT.to_errno() as isize
                } else {
                    copied as isize
                };
            }
            InlineReadStage::Heap => {
                let src = heap_buf.as_slice();
                let copied = unsafe { bindings::granfs_copy_to_iter(src.as_ptr().cast(), src.len(), to) };
                if copied > 0 {
                    unsafe {
                        (*iocb).ki_pos += copied as i64;
                        bindings::granfs_file_accessed(file);
                    }
                }
                return if copied == 0 {
                    EFAULT.to_errno() as isize
                } else {
                    copied as isize
                };
            }
        }
    } else if direct && is_inline && !is_verity {
        let is_ephem = gi.is_ephemeral_child() || gi.is_tx_staged();
        unsafe { bindings::granfs_inode_lock(inode) };
        let q = if is_ephem {
            None
        } else {
            match gsb.begin_mutation() {
                Ok(q) => Some(q),
                Err(e) => {
                    unsafe { bindings::granfs_inode_unlock(inode) };
                    return e.to_errno() as isize;
                }
            }
        };
        let r = unsafe { promote_inline_to_extent(inode, gsb, gi) };
        drop(q);
        unsafe { bindings::granfs_inode_unlock(inode) };
        let f_res = if is_ephem { Ok(()) } else { gsb.post_mutation_flush() };
        if let Err(e) = r {
            return e.to_errno() as isize;
        }
        if let Err(e) = f_res {
            return e.to_errno() as isize;
        }
    }

    if direct {
        if is_verity {
            // SAFETY: `iocb`, `to`, `file`, and `inode` are valid; never promotes or skips Merkle verification.
            return unsafe {
                bindings::granfs_inode_lock_shared(inode);
                let r = read_direct_verity(gsb, gi, file, iocb, to, count);
                bindings::granfs_inode_unlock_shared(inode);
                r
            };
        }
        let ret = unsafe {
            bindings::granfs_inode_lock_shared(inode);
            let r = bindings::iomap_dio_rw(
                iocb,
                to,
                &GRANFS_IOMAP_OPS,
                ptr::null(),
                0,
                ptr::null_mut(),
                0,
            );
            bindings::granfs_inode_unlock_shared(inode);
            r
        };
        if ret == -(bindings::ENOTBLK as isize) {
            return unsafe { bindings::generic_file_read_iter(iocb, to) };
        }
        ret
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
    if gsb.is_shutdown() {
        return EIO.to_errno() as isize;
    }
    let gi = unsafe { get_gi(inode) };
    if gi.is_verity.load(Ordering::Acquire) {
        return EACCES.to_errno() as isize;
    }
    let is_ephem = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let is_non_wal = is_ephem || is_tx;
    if is_tx {
        let tx_id = gi.tx_id.load(Ordering::Acquire);
        let Some(tp) = gsb.tx_table.get(tx_id) else {
            return estale_err().to_errno() as isize;
        };
        // SAFETY: `tp` refcount is held by `tx_table.get`.
        let ok = unsafe { (*tp).is_open() };
        unsafe { TxTable::put(tp) };
        if !ok {
            return estale_err().to_errno() as isize;
        }
    }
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
        let checksum_on = !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed);
        let dedup_on = !is_ephem && !is_tx && gsb.dedup.is_enabled();
        let is_packed = !is_ephem && gi.has_hot_pack.load(Ordering::Acquire);
        let maybe_shared = !is_ephem && gi.has_shared_extents.load(Ordering::Acquire);
        let is_nowait = unsafe { bindings::granfs_kiocb_is_nowait(iocb) };
        let is_append = unsafe { bindings::granfs_kiocb_is_append(iocb) };
        let has_suid_sgid =
            (unsafe { (*inode).i_mode } & ((bindings::S_ISUID | bindings::S_ISGID) as u16)) != 0;
        let mut fallback_to_buffered = checksum_on;
        if checksum_on && is_nowait {
            return -(bindings::EAGAIN as isize);
        }

        // Fast Path A: Lock-free parallel O_DIRECT in-place overwrite when `!checksum_on && !dedup_on && !is_packed && !maybe_shared && !is_tx`.
        if !checksum_on
            && !dedup_on
            && !is_packed
            && !maybe_shared
            && !is_tx
            && !has_suid_sgid
            && aligned
            && !is_append
            && pos + (count as u64) <= isize_now
            && !gi.is_inline_atomic.load(Ordering::Acquire)
        {
            let covered = gi.read(|m| {
                m.extents
                    .find_covering(blk_start)
                    .map(|(_, ext)| {
                        blk_end <= ext.logical_offset + ext.logical_len
                            && (is_ephem || !gsb.is_extent_protected_by_snap(ext.birth_gen))
                    })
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
                let rc = unsafe { bindings::generic_write_checks(iocb, from) };
                if rc <= 0 {
                    unsafe { bindings::granfs_inode_unlock_shared(inode) };
                    return rc;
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
                if ret == -(bindings::ENOTBLK as isize) {
                    fallback_to_buffered = true;
                } else {
                    if !is_non_wal && ret > 0 {
                        gsb.wal.note_data_write();
                    }
                    return ret;
                }
            }
        }

        if !fallback_to_buffered && gi.is_inline_atomic.load(Ordering::Acquire) {
            unsafe { bindings::granfs_inode_lock(inode) };
            let q = if is_non_wal {
                None
            } else {
                match gsb.begin_mutation() {
                    Ok(q) => Some(q),
                    Err(e) => {
                        unsafe { bindings::granfs_inode_unlock(inode) };
                        return e.to_errno() as isize;
                    }
                }
            };
            let pr = unsafe { promote_inline_to_extent(inode, gsb, gi) };
            drop(q);
            unsafe { bindings::granfs_inode_unlock(inode) };
            if let Err(e) = pr {
                if !is_non_wal {
                    let _ = gsb.post_mutation_flush();
                }
                return e.to_errno() as isize;
            }
            if !is_non_wal {
                if let Err(e) = gsb.post_mutation_flush() {
                    return e.to_errno() as isize;
                }
            }
        }

        // Fast Path B: Async parallel CoW O_DIRECT under `checksum=on` / `has_shared_extents`
        // for aligned, in-bounds, non-append overwrites (shared `inode_lock_shared` + `-EIOCBQUEUED`).
        if !fallback_to_buffered
            && !has_suid_sgid
            && aligned
            && !is_append
            && pos + (count as u64) <= isize_now
        {
            if !is_non_wal {
                if let Err(e) = gsb.check_cp_latch() {
                    return e.to_errno() as isize;
                }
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
                let req_box = match GranfsDioReq::new(true, is_ephem, is_tx) {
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
                        rollback_dio_req(gsb, gi, &req);
                    }
                    if err == -(bindings::ENOTBLK as isize) {
                        fallback_to_buffered = true;
                    } else {
                        return err;
                    }
                } else if dio.is_null() {
                    if let Some(req) = gsb.take_dio_req(iocb_key) {
                        rollback_dio_req(gsb, gi, &req);
                    }
                    return 0;
                } else {
                    // Synchronous or immediate completion (e.g. `/dev/ram0`): run `end_io` outside `i_rwsem` (H6).
                    let ret = unsafe { bindings::iomap_dio_complete(dio) };
                    if let Some(req) = gsb.take_dio_req(iocb_key) {
                        rollback_dio_req(gsb, gi, &req);
                    }
                    if ret == -(bindings::ENOTBLK as isize) {
                        fallback_to_buffered = true;
                    } else {
                        return ret;
                    }
                }
            } else {
                unsafe { bindings::granfs_inode_unlock_shared(inode) };
            }
        }

        // Sub-4K-aligned O_DIRECT when CoW/checksum active OR `-ENOTBLK` collision fallback ->
        // buffered RMW + flush + pagecache invalidation so sibling sectors and buffered writers stay coherent.
        if fallback_to_buffered || (!aligned && (checksum_on || maybe_shared)) {
            if !is_non_wal {
                if let Err(e) = gsb.check_cp_latch() {
                    return e.to_errno() as isize;
                }
            }
            unsafe { bindings::granfs_inode_lock(inode) };
            let rc = unsafe { bindings::generic_write_checks(iocb, from) };
            if rc <= 0 {
                unsafe { bindings::granfs_inode_unlock(inode) };
                return rc;
            }
            let wpos = unsafe { (*iocb).ki_pos };
            if gi.is_inline_atomic.load(Ordering::Acquire) {
                let q = if is_non_wal {
                    None
                } else {
                    match gsb.begin_mutation() {
                        Ok(q) => Some(q),
                        Err(e) => {
                            unsafe { bindings::granfs_inode_unlock(inode) };
                            return e.to_errno() as isize;
                        }
                    }
                };
                let pr = unsafe { promote_inline_to_extent(inode, gsb, gi) };
                drop(q);
                if let Err(e) = pr {
                    unsafe { bindings::granfs_inode_unlock(inode) };
                    return e.to_errno() as isize;
                }
            }
            let mut ret = unsafe {
                let _ = bindings::granfs_file_modified(file);
                bindings::iomap_file_buffered_write(
                    iocb,
                    from,
                    &GRANFS_IOMAP_OPS,
                    &GRANFS_WRITE_OPS,
                    ptr::null_mut(),
                )
            };
            if ret > 0 {
                let wrc = unsafe {
                    bindings::granfs_file_write_and_wait_range(file, wpos, wpos + (ret as i64) - 1)
                };
                let _ = unsafe { bindings::granfs_invalidate_inode_pages2((*inode).i_mapping) };
                if wrc < 0 {
                    unsafe { (*iocb).ki_pos = wpos };
                    ret = wrc as isize;
                }
            }
            unsafe { bindings::granfs_inode_unlock(inode) };
            if !is_non_wal {
                if let Err(e) = gsb.post_mutation_flush() {
                    if ret >= 0 {
                        return e.to_errno() as isize;
                    }
                }
            }
            return if ret > 0 {
                unsafe { bindings::granfs_generic_write_sync(iocb, ret) }
            } else {
                ret
            };
        }

        // Synchronous extending / hole / append / SUID CoW `O_DIRECT` via `GRANFS_DIO_OPS` + `IOMAP_DIO_FORCE_WAIT`.
        if !is_non_wal {
            if let Err(e) = gsb.check_cp_latch() {
                return e.to_errno() as isize;
            }
        }
        unsafe { bindings::granfs_inode_lock(inode) };
        let rc = unsafe { bindings::generic_write_checks(iocb, from) };
        if rc <= 0 {
            unsafe { bindings::granfs_inode_unlock(inode) };
            return rc;
        }
        let _ = unsafe { bindings::granfs_file_modified(file) };
        if !is_non_wal {
            let est_blks =
                ((count as u64).saturating_add(BLOCK_SIZE_U64 - 1) / BLOCK_SIZE_U64).clamp(1, 1024);
            if gsb.available_data_blocks() < est_blks {
                let _ = gsb.ensure_space_for_meta_or_data(est_blks);
            }
        }
        let req_box = match GranfsDioReq::new(false, is_ephem, is_tx) {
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
        let mut ret = if unsafe { bindings::granfs_is_err(dio.cast()) } {
            let err = unsafe { bindings::granfs_ptr_err(dio.cast()) } as isize;
            if let Some(req) = gsb.take_dio_req(iocb_key) {
                rollback_dio_req(gsb, gi, &req);
            }
            err
        } else if dio.is_null() {
            if let Some(req) = gsb.take_dio_req(iocb_key) {
                rollback_dio_req(gsb, gi, &req);
            }
            0
        } else {
            let r = unsafe { bindings::iomap_dio_complete(dio) };
            if let Some(req) = gsb.take_dio_req(iocb_key) {
                rollback_dio_req(gsb, gi, &req);
            }
            r
        };
        if ret == -(bindings::ENOTBLK as isize) {
            let wpos = unsafe { (*iocb).ki_pos };
            if is_non_wal || gsb.check_cp_latch().is_ok() {
                ret = unsafe {
                    bindings::iomap_file_buffered_write(
                        iocb,
                        from,
                        &GRANFS_IOMAP_OPS,
                        &GRANFS_WRITE_OPS,
                        ptr::null_mut(),
                    )
                };
                if ret > 0 {
                    let wrc = unsafe {
                        bindings::granfs_file_write_and_wait_range(
                            file,
                            wpos,
                            wpos + (ret as i64) - 1,
                        )
                    };
                    let _ = unsafe { bindings::granfs_invalidate_inode_pages2((*inode).i_mapping) };
                    if wrc < 0 {
                        unsafe { (*iocb).ki_pos = wpos };
                        ret = wrc as isize;
                    }
                }
                if !is_non_wal {
                    let _ = gsb.post_mutation_flush();
                }
            } else {
                ret = EIO.to_errno() as isize;
            }
        }
        unsafe { bindings::granfs_inode_unlock(inode) };
        if ret > 0 {
            ret = unsafe { bindings::granfs_generic_write_sync(iocb, ret) };
        }
        return ret;
    }

    // BUFFERED WRITE PATH (strict `i_rwsem -> checkpoint_quiesce` lock order; never hold
    // `checkpoint_quiesce` across user-memory copies / `mm->mmap_lock` faults):
    if !is_non_wal {
        if let Err(e) = gsb.check_cp_latch() {
            return e.to_errno() as isize;
        }
    }
    unsafe { bindings::granfs_inode_lock(inode) };
    let rc = unsafe { bindings::generic_write_checks(iocb, from) };
    if rc <= 0 {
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
        if !is_non_wal {
            let old_inline_len = gi.read(|m| if m.is_inline { m.inline_data.len() } else { usize::MAX });
            if old_inline_len != usize::MAX
                && (end_pos as usize) > old_inline_len
                && !gsb.ensure_space_for_meta_or_data(1)
            {
                unsafe { bindings::granfs_inode_unlock(inode) };
                return ENOSPC.to_errno() as isize;
            }
        }
        // Stage user copy OUTSIDE `checkpoint_quiesce` and `gi.write` so a page fault
        // reading an mmapped buffer of the same inode cannot invert `mm->mmap_lock` (H6).
        let mut stack_buf = [0u8; 512];
        let mut heap_buf: KVec<u8> = KVec::new();
        let copy_slice: &[u8] = if count <= stack_buf.len() {
            let copied = unsafe { bindings::granfs_copy_from_iter(stack_buf.as_mut_ptr().cast(), count, from) };
            if copied == 0 {
                unsafe { bindings::granfs_inode_unlock(inode) };
                return EFAULT.to_errno() as isize;
            }
            &stack_buf[..copied]
        } else {
            if heap_buf.resize(count, 0, GFP_KERNEL).is_err() {
                unsafe { bindings::granfs_inode_unlock(inode) };
                return ENOMEM.to_errno() as isize;
            }
            let copied = unsafe { bindings::granfs_copy_from_iter(heap_buf.as_mut_ptr().cast(), count, from) };
            if copied == 0 {
                unsafe { bindings::granfs_inode_unlock(inode) };
                return EFAULT.to_errno() as isize;
            }
            &heap_buf.as_slice()[..copied]
        };

        let q = if is_non_wal {
            None
        } else {
            match gsb.begin_mutation() {
                Ok(q) => Some(q),
                Err(e) => {
                    unsafe { bindings::granfs_inode_unlock(inode) };
                    return e.to_errno() as isize;
                }
            }
        };
        let copied = copy_slice.len();
        let _ = unsafe { bindings::granfs_file_modified(file) };
        let actual_end = pos + (copied as u64);
        let wres = gi.write(|m| -> Result<(usize, u64)> {
            if !m.is_inline {
                return Ok((usize::MAX, 0));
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
            unsafe {
                bindings::granfs_i_size_write(inode, m.size as i64);
                (*inode).i_blocks = stat_blocks_from_meta(m);
            }
            let (atime, mtime, ctime) = unsafe { read_vfs_times(inode) };
            m.atime = atime;
            m.mtime = mtime;
            m.ctime = ctime;
            let seq = if is_non_wal {
                0
            } else {
                gsb.wal.append(WalOp::SetInlineData {
                    ino: gi.ino,
                    data: &m.inline_data.as_slice()[..m.size as usize],
                    size: m.size,
                    mtime,
                })?
            };
            Ok((copied, seq))
        });
        if !is_non_wal {
            if let Ok((c, seq)) = wres {
                if c != usize::MAX {
                    gsb.mark_dirty(gi, DIRTY_INLINE | DIRTY_ATTR, seq);
                }
            }
        }
        drop(q);
        match wres {
            Ok((usize::MAX, _)) => {
                // Concurrently promoted by mmap; write already-copied buffer via iomap kvec.
                let kret = unsafe {
                    let _ = bindings::granfs_file_modified(file);
                    bindings::granfs_iomap_kvec_write(
                        iocb,
                        copy_slice.as_ptr().cast(),
                        copy_slice.len(),
                        &GRANFS_IOMAP_OPS,
                        &GRANFS_WRITE_OPS,
                    )
                };
                unsafe { bindings::granfs_inode_unlock(inode) };
                if !is_non_wal {
                    if let Err(e) = gsb.post_mutation_flush() {
                        if kret >= 0 {
                            return e.to_errno() as isize;
                        }
                    }
                }
                return if kret > 0 {
                    unsafe { bindings::granfs_generic_write_sync(iocb, kret) }
                } else {
                    kret
                };
            }
            Ok((copied, _)) => {
                unsafe {
                    (*iocb).ki_pos += copied as i64;
                    bindings::granfs_inode_unlock(inode);
                }
                if !is_non_wal {
                    if let Err(e) = gsb.post_mutation_flush() {
                        return e.to_errno() as isize;
                    }
                }
                return unsafe { bindings::granfs_generic_write_sync(iocb, copied as isize) };
            }
            Err(e) => {
                unsafe { bindings::granfs_inode_unlock(inode) };
                return e.to_errno() as isize;
            }
        }
    }

    // Growing past INLINE_MAX_SIZE -> promote to extent and hand straight to Linux `iomap`!
    // Drop `checkpoint_quiesce` BEFORE `iomap_file_buffered_write()` so user-buffer faults
    // (`mm->mmap_lock`) never nest inside `checkpoint_quiesce` (while `page_mkwrite` takes
    // `mm->mmap_lock -> checkpoint_quiesce`).
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        let q = if is_non_wal {
            None
        } else {
            match gsb.begin_mutation() {
                Ok(q) => Some(q),
                Err(e) => {
                    unsafe { bindings::granfs_inode_unlock(inode) };
                    return e.to_errno() as isize;
                }
            }
        };
        let pr = unsafe { promote_inline_to_extent(inode, gsb, gi) };
        drop(q);
        if let Err(e) = pr {
            unsafe { bindings::granfs_inode_unlock(inode) };
            return e.to_errno() as isize;
        }
    }

    let mut ret: isize = 0;
    for attempt in 0..3 {
        ret = unsafe {
            let _ = bindings::granfs_file_modified(file);
            bindings::iomap_file_buffered_write(
                iocb,
                from,
                &GRANFS_IOMAP_OPS,
                &GRANFS_WRITE_OPS,
                ptr::null_mut(),
            )
        };
        if ret != (ENOSPC.to_errno() as isize) || attempt == 2 {
            break;
        }
        let can_reclaim = gsb.allocator.deferred_blocks() > 0
            || gsb.wal.has_pending_to_flush()
            || gsb.wal.should_checkpoint()
            || gsb.dirty_inode_count.load(Ordering::Relaxed) > 0
            || gsb.wal.has_dirty_wal();
        if !can_reclaim {
            break;
        }
        let _ = gsb.post_mutation_flush();
        if gsb.allocator.deferred_blocks() > 0
            && gsb.wal.sync_to_with(gsb.wal.current_seq(), false).is_ok()
        {
            gsb.reap_deferred(gsb.wal.durable_seq());
        }
        if !is_non_wal
            && gsb.available_data_blocks() == 0
            && (gsb.dirty_inode_count.load(Ordering::Relaxed) > 0 || gsb.wal.has_dirty_wal())
        {
            let _ = gsb.write_checkpoint_if_needed(true);
        }
        if gsb.available_data_blocks() == 0 {
            break;
        }
    }
    unsafe { bindings::granfs_inode_unlock(inode) };
    if !is_non_wal {
        if let Err(e) = gsb.post_mutation_flush() {
            if ret >= 0 {
                return e.to_errno() as isize;
            }
        }
    }
    if ret > 0 {
        unsafe { bindings::granfs_generic_write_sync(iocb, ret) }
    } else {
        ret
    }
}

unsafe fn sync_inode_times_for_fsync(
    gsb: &GranfsSb,
    inode: *mut bindings::inode,
    gi: &GranfsInode,
) -> Result {
    let (va, vm, vc) = unsafe { read_vfs_times(inode) };
    let mut times_need_wal = gi.times_dirty.swap(false, Ordering::AcqRel);
    gi.write(|m| {
        if m.atime != va || m.mtime != vm || m.ctime != vc {
            m.atime = va;
            m.mtime = vm;
            m.ctime = vc;
            times_need_wal = true;
        }
    });
    if times_need_wal {
        let q = gsb.begin_mutation()?;
        let t_res = gsb.wal.append(WalOp::SetTimes {
            ino: gi.ino,
            atime: va,
            mtime: vm,
            ctime: vc,
        });
        if let Ok(seq) = t_res {
            gsb.mark_dirty(gi, DIRTY_ATTR, seq);
        }
        drop(q);
        if let Err(e) = t_res {
            gi.times_dirty.store(true, Ordering::Release);
            return Err(e);
        }
    }
    Ok(())
}

unsafe extern "C" fn granfs_file_fsync(
    file: *mut bindings::file,
    start: bindings::loff_t,
    end: bindings::loff_t,
    _datasync: c_int,
) -> c_int {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let sb = unsafe { (*inode).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno();
    }
    if unsafe { bindings::granfs_sb_rdonly(sb) } {
        return 0;
    }
    let gi = unsafe { get_gi(inode) };
    if gi.is_ephemeral_child()
        || gi.is_tx_staged()
        || (gi.is_ephemeral_root()
            && gi.dirty_flags.load(Ordering::Acquire) == 0
            && !gi.times_dirty.load(Ordering::Acquire))
    {
        return 0;
    }

    let is_inline = gi.is_inline_atomic.load(Ordering::Acquire);
    // Only flush page cache if extent-backed (inline files live purely in WAL!).
    if !is_inline {
        let rc = unsafe { bindings::granfs_file_write_and_wait_range(file, start, end) };
        if rc < 0 {
            return rc;
        }
    }

    // Sync any lazytime / dirtied VFS timestamps to WAL before capturing `wal_seq`.
    if let Err(e) = unsafe { sync_inode_times_for_fsync(gsb, inode, gi) } {
        return e.to_errno();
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

unsafe extern "C" fn granfs_page_mkwrite(
    vmf: *mut bindings::vm_fault,
) -> bindings::vm_fault_t {
    let file = unsafe { (*(*vmf).__bindgen_anon_1.vma).vm_file };
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    if gsb.is_shutdown() {
        return GRANFS_VM_FAULT_SIGBUS;
    }
    let gi = unsafe { get_gi(inode) };
    if gi.is_verity.load(Ordering::Acquire) {
        return GRANFS_VM_FAULT_SIGBUS;
    }
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        if gi.is_ephemeral_child() || gi.is_tx_staged() {
            if unsafe { promote_inline_to_extent(inode, gsb, gi) }.is_err() {
                return GRANFS_VM_FAULT_SIGBUS;
            }
        } else {
            let Ok(q) = gsb.begin_mutation() else {
                return GRANFS_VM_FAULT_SIGBUS;
            };
            let r = unsafe { promote_inline_to_extent(inode, gsb, gi) };
            let f = gsb.finish_mutation(q);
            if r.is_err() || f.is_err() {
                return GRANFS_VM_FAULT_SIGBUS;
            }
        }
    }
    if !gi.is_ephemeral_child() && !gi.is_tx_staged() && gsb.available_data_blocks() == 0 {
        let _ = gsb.ensure_space_for_meta_or_data(1);
    }
    unsafe { bindings::granfs_page_mkwrite_iomap(vmf, &GRANFS_IOMAP_OPS) }
}

static GRANFS_VM_OPS: bindings::vm_operations_struct = {
    let mut v: bindings::vm_operations_struct = unsafe { core::mem::zeroed() };
    v.fault = Some(bindings::granfs_filemap_fault);
    v.map_pages = Some(bindings::granfs_filemap_map_pages);
    v.page_mkwrite = Some(granfs_page_mkwrite);
    v
};

unsafe extern "C" fn granfs_file_mmap(
    file: *mut bindings::file,
    vma: *mut bindings::vm_area_struct,
) -> c_int {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let sb = unsafe { (*inode).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno();
    }
    let gi = unsafe { get_gi(inode) };
    let is_verity = gi.is_verity.load(Ordering::Acquire);
    // SAFETY: `vma` is valid during `file->f_op->mmap`.
    let shared_write = unsafe { bindings::granfs_vma_is_shared_write(vma) };
    if is_verity && shared_write {
        return EACCES.to_errno();
    }
    if !is_verity
        && gi.is_inline_atomic.load(Ordering::Acquire)
        && !unsafe { bindings::granfs_sb_rdonly(sb) }
        && shared_write
    {
        if gi.is_ephemeral_child() || gi.is_tx_staged() {
            if let Err(e) = unsafe { promote_inline_to_extent(inode, gsb, gi) } {
                return e.to_errno();
            }
        } else {
            let q = match gsb.begin_mutation() {
                Ok(q) => q,
                Err(e) => return e.to_errno(),
            };
            let r = unsafe { promote_inline_to_extent(inode, gsb, gi) };
            let f_res = gsb.finish_mutation(q);
            if let Err(e) = r {
                return e.to_errno();
            }
            if let Err(e) = f_res {
                return e.to_errno();
            }
        }
    }
    let rc = unsafe { bindings::generic_file_mmap(file, vma) };
    if rc == 0 {
        unsafe { (*vma).vm_ops = &GRANFS_VM_OPS };
    }
    rc
}

unsafe extern "C" fn granfs_file_llseek(
    file: *mut bindings::file,
    offset: bindings::loff_t,
    whence: c_int,
) -> bindings::loff_t {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno() as i64;
    }
    let gi = unsafe { get_gi(inode) };
    if whence == bindings::SEEK_DATA as c_int || whence == bindings::SEEK_HOLE as c_int {
        if offset < 0 {
            return ENXIO.to_errno() as i64;
        }
        if gi.is_inline_atomic.load(Ordering::Acquire) && gi.read(|m| m.is_inline) {
            let sz = unsafe { bindings::granfs_i_size_read(inode) };
            if offset >= sz {
                return ENXIO.to_errno() as i64;
            }
            let target = if whence == bindings::SEEK_DATA as c_int {
                offset
            } else {
                sz
            };
            let maxbytes = unsafe { (*(*inode).i_sb).s_maxbytes };
            return unsafe { bindings::granfs_vfs_setpos(file, target, maxbytes) };
        }
        let _ = unsafe { bindings::granfs_file_write_and_wait(file) };
        unsafe { bindings::granfs_inode_lock_shared(inode) };
        let res = if whence == bindings::SEEK_DATA as c_int {
            unsafe { bindings::iomap_seek_data(inode, offset, &GRANFS_IOMAP_OPS) }
        } else {
            unsafe { bindings::iomap_seek_hole(inode, offset, &GRANFS_IOMAP_OPS) }
        };
        unsafe { bindings::granfs_inode_unlock_shared(inode) };
        return res;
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
    let is_ephem = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let is_non_wal = is_ephem || is_tx;
    let checksum_on = !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed);
    if checksum_on && !gi.crcs_loaded.load(Ordering::Acquire) {
        gsb.ensure_gi_crcs_loaded(gi)?;
    }
    let blk_idx = blk_start / BLOCK_SIZE_U64;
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
    if checksum_on {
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

    let new_phys = if is_non_wal {
        gsb.alloc_volatile_with_reclaim(gi, gi.ino, 1)?
    } else {
        gsb.allocator
            .alloc_contiguous_with_reclaim(gi.ino, 1, &gsb.wal, gsb.discard_bdev())?
    };
    let new_crc = if checksum_on {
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
        if is_non_wal {
            let _ = gsb.free_volatile(gi, new_phys, 1);
        } else {
            let _ = gsb.allocator.dec_ref(new_phys, 1);
        }
        return Err(Error::from_errno(wrc));
    }
    if !is_non_wal {
        gsb.wal.note_data_write();
    }
    Ok(Some((new_phys, new_crc)))
}

unsafe extern "C" fn granfs_file_fallocate(
    file: *mut bindings::file,
    mode: c_int,
    offset: bindings::loff_t,
    len: bindings::loff_t,
) -> c_long {
    if offset < 0 || len <= 0 {
        return EINVAL.to_errno() as c_long;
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
        None => return EFBIG.to_errno() as c_long,
    };
    let max_bytes = unsafe { bindings::granfs_max_lfs_filesize() as u64 };
    if end > max_bytes {
        return EFBIG.to_errno() as c_long;
    }

    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    if gi.is_verity.load(Ordering::Acquire) {
        return EACCES.to_errno() as c_long;
    }
    let is_ephem = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let is_non_wal = is_ephem || is_tx;
    if is_tx {
        let tx_id = gi.tx_id.load(Ordering::Acquire);
        let Some(tp) = gsb.tx_table.get(tx_id) else {
            return estale_err().to_errno() as c_long;
        };
        // SAFETY: `tp` refcount is held by `tx_table.get`.
        let ok = unsafe { (*tp).is_open() };
        unsafe { TxTable::put(tp) };
        if !ok {
            return estale_err().to_errno() as c_long;
        }
    }

    unsafe {
        bindings::granfs_inode_lock(inode);
        bindings::granfs_inode_dio_wait(inode);
    }
    if !punch && !keep_size {
        let sz_rc = unsafe { bindings::granfs_inode_newsize_ok(inode, end as i64) };
        if sz_rc != 0 {
            unsafe { bindings::granfs_inode_unlock(inode) };
            return sz_rc as c_long;
        }
    }
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        let pq = if is_non_wal {
            None
        } else {
            match gsb.begin_mutation() {
                Ok(q) => Some(q),
                Err(e) => {
                    unsafe { bindings::granfs_inode_unlock(inode) };
                    return e.to_errno() as c_long;
                }
            }
        };
        let pr = unsafe { promote_inline_to_extent(inode, gsb, gi) };
        drop(pq);
        if let Err(e) = pr {
            unsafe { bindings::granfs_inode_unlock(inode) };
            if !is_non_wal {
                let _ = gsb.post_mutation_flush();
            }
            return e.to_errno() as c_long;
        }
    }
    if !is_non_wal && !punch {
        let est_blks = (align_up_u64(end, BLOCK_SIZE_U64)
            .saturating_sub(align_down_u64(offset as u64, BLOCK_SIZE_U64))
            / BLOCK_SIZE_U64)
            .max(1);
        if gsb.available_data_blocks() < est_blks {
            let _ = gsb.ensure_space_for_meta_or_data(est_blks);
        }
    }
    // Enforce `i_rwsem -> filemap_invalidate_lock -> folio/PG_writeback -> checkpoint_quiesce`
    // so `granfs_ioend_work_fn` can never stall behind a pending checkpoint writer (H6).
    let inv_guard = unsafe { FilemapInvalidateGuard::lock((*inode).i_mapping) };
    let start_off = offset as u64;
    let flush_rc = if punch {
        let old_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let eff_end = end.min(old_sz);
        if start_off < eff_end {
            let flush_s = align_down_u64(start_off, BLOCK_SIZE_U64) as i64;
            let flush_e = align_up_u64(eff_end, BLOCK_SIZE_U64).saturating_sub(1) as i64;
            let rc = unsafe { bindings::granfs_file_write_and_wait_range(file, flush_s, flush_e) };
            if rc == 0 {
                unsafe { bindings::granfs_truncate_pagecache_range(inode, flush_s, flush_e) };
            }
            rc
        } else {
            0
        }
    } else if zero {
        let flush_s = align_down_u64(start_off, BLOCK_SIZE_U64) as i64;
        let flush_e = align_up_u64(end, BLOCK_SIZE_U64).saturating_sub(1) as i64;
        let rc = unsafe { bindings::granfs_file_write_and_wait_range(file, flush_s, flush_e) };
        if rc == 0 {
            unsafe { bindings::granfs_truncate_pagecache_range(inode, flush_s, flush_e) };
        }
        rc
    } else {
        unsafe {
            bindings::granfs_file_write_and_wait_range(file, offset, (end.saturating_sub(1)) as i64)
        }
    };
    if flush_rc < 0 {
        drop(inv_guard);
        unsafe { bindings::granfs_inode_unlock(inode) };
        return flush_rc as c_long;
    }
    let q = if is_non_wal {
        None
    } else if punch {
        match gsb.begin_freeing_mutation() {
            Ok(q) => Some(q),
            Err(e) => {
                drop(inv_guard);
                unsafe { bindings::granfs_inode_unlock(inode) };
                return e.to_errno() as c_long;
            }
        }
    } else {
        match gsb.begin_mutation() {
            Ok(q) => Some(q),
            Err(e) => {
                drop(inv_guard);
                unsafe { bindings::granfs_inode_unlock(inode) };
                return e.to_errno() as c_long;
            }
        }
    };
    let _ = unsafe { bindings::granfs_file_modified(file) };
    let _ = unsafe { sync_vfs_times_to_gi(inode, gi) };

    let free_new_blk = |blk: u64, cnt: u64| {
        if is_non_wal {
            let _ = gsb.free_volatile(gi, blk, cnt);
        } else {
            let _ = gsb.allocator.dec_ref(blk, cnt);
        }
    };
    let res: Result = if punch {
        let old_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let eff_end = end.min(old_sz);
        if start_off >= eff_end {
            Ok(())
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
                        free_new_blk(np, 1);
                    }
                    Err(e)
                } else {
                    let mid_s = align_up_u64(start_off, BLOCK_SIZE_U64);
                    let mid_e = align_down_u64(eff_end, BLOCK_SIZE_U64);
                    let now = Timestamp::now();
                    let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
                    let birth_gen = if is_non_wal { 0 } else { gsb.current_birth_gen() };
                    if !is_ephem && mid_e > mid_s && !gi.crcs_loaded.load(Ordering::Acquire) {
                        let _ = gsb.ensure_gi_crcs_loaded(gi);
                    }

                    let meta_res = gi.write(|m| -> Result {
                        for &(eblk, _np, ecrc) in staged.iter() {
                            if let Some(c) = ecrc {
                                let b = eblk / BLOCK_SIZE_U64;
                                m.set_block_crc(b, c)?;
                                mark_crc_dirty_blk(m, b);
                            }
                        }
                        if mid_e > mid_s {
                            m.extents.splice_range_collect(
                                mid_s,
                                mid_e,
                                None,
                                Some(&mut old_freed),
                            )?;
                            if !is_ephem {
                                let s_blk = mid_s / BLOCK_SIZE_U64;
                                let n_blk = (mid_e - mid_s) / BLOCK_SIZE_U64;
                                m.clear_block_crc_range(s_blk, n_blk);
                                mark_crc_dirty_range(m, s_blk, n_blk as usize);
                            }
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
                                    birth_gen,
                                }),
                                Some(&mut old_freed),
                            )?;
                        }
                        m.mtime = now;
                        m.ctime = now;
                        unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
                        Ok(())
                    });

                    if let Err(e) = meta_res {
                        for &(_, np, _) in staged.iter() {
                            free_new_blk(np, 1);
                        }
                        Err(e)
                    } else {
                        if is_non_wal {
                            gsb.free_volatile_ranges(gi, old_freed.as_slice())
                        } else {
                            let disk_sz = gi.read(|m| m.size);
                            let wal_res = (|| -> Result {
                                gsb.wal.append(WalOp::PunchOrZero {
                                    ino: gi.ino,
                                    start: start_off,
                                    end: eff_end,
                                    new_size: disk_sz,
                                    mtime: now,
                                })?;
                                for &(eblk, np, ecrc) in staged.iter() {
                                    gsb.wal.append(WalOp::AddExtent {
                                        ino: gi.ino,
                                        logical_offset: eblk,
                                        logical_len: BLOCK_SIZE_U64,
                                        phys_block: np,
                                        phys_blocks: 1,
                                        size: disk_sz,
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
                                gsb.invalidate_inode_hot_pack(gi);
                                gsb.mark_dirty(
                                    gi,
                                    DIRTY_EXTENTS | DIRTY_ATTR | DIRTY_CRCS,
                                    wal_seq,
                                );
                                gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)
                            })();
                            wal_res
                        }
                    }
                }
        }
    } else if zero {
        let old_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let new_sz = if !keep_size && end > old_sz { end } else { old_sz };
            let head_blk = align_down_u64(start_off, BLOCK_SIZE_U64);
            let tail_blk = align_down_u64(end, BLOCK_SIZE_U64);
            let checksum_on = !is_ephem && gsb.checksum_enabled.load(Ordering::Relaxed);
            let mut zero_crc_err: Result = Ok(());
            let zero_crc = if checksum_on {
                match VmallocBuf::new_zeroed(BLOCK_SIZE_USIZE) {
                    Ok(zbuf) => Some(nonzero_crc(hw_crc32c(zbuf.as_slice()))),
                    Err(e) => {
                        zero_crc_err = Err(e);
                        None
                    }
                }
            } else {
                None
            };
            if let Err(e) = zero_crc_err {
                Err(e)
            } else {
            let alloc_zero_block = || -> Result<(u64, Option<u32>)> {
                let np = if is_non_wal {
                    gsb.alloc_volatile_with_reclaim(gi, gi.ino, 1)?
                } else {
                    if gsb.available_data_blocks() == 0 {
                        return Err(ENOSPC);
                    }
                    gsb.allocator.alloc_contiguous_with_reclaim(
                        gi.ino,
                        1,
                        &gsb.wal,
                        gsb.discard_bdev(),
                    )?
                };
                let zrc = unsafe {
                    bindings::granfs_bdev_zeroout(gsb.bdev, np * BLOCK_SIZE_U64, BLOCK_SIZE_U64)
                };
                if zrc < 0 {
                    free_new_blk(np, 1);
                    return Err(Error::from_errno(zrc));
                }
                if !is_non_wal {
                    gsb.wal.note_data_write();
                }
                Ok((np, zero_crc))
            };
            let mut staged: KVec<(u64, u64, Option<u32>)> = KVec::new();
            let stage_res = (|| -> Result {
                if head_blk == tail_blk && (start_off != head_blk || end != head_blk + BLOCK_SIZE_U64) {
                    let z_off = (start_off - head_blk) as usize;
                    let z_len = (end - start_off) as usize;
                    let pair = match unsafe { stage_cow_zero_block(gsb, gi, head_blk, z_off, z_len)? } {
                        Some(v) => v,
                        None => alloc_zero_block()?,
                    };
                    staged.push((head_blk, pair.0, pair.1), GFP_KERNEL)?;
                } else {
                    if start_off > head_blk {
                        let z_off = (start_off - head_blk) as usize;
                        let z_len = BLOCK_SIZE_USIZE - z_off;
                        let pair = match unsafe { stage_cow_zero_block(gsb, gi, head_blk, z_off, z_len)? } {
                            Some(v) => v,
                            None => alloc_zero_block()?,
                        };
                        staged.push((head_blk, pair.0, pair.1), GFP_KERNEL)?;
                    }
                    if end > tail_blk {
                        let z_len = (end - tail_blk) as usize;
                        let pair = match unsafe { stage_cow_zero_block(gsb, gi, tail_blk, 0, z_len)? } {
                            Some(v) => v,
                            None => alloc_zero_block()?,
                        };
                        staged.push((tail_blk, pair.0, pair.1), GFP_KERNEL)?;
                    }
                }
                Ok(())
            })();

            if let Err(e) = stage_res {
                for &(_, np, _) in staged.iter() {
                    free_new_blk(np, 1);
                }
                Err(e)
            } else {
                let mid_s = align_up_u64(start_off, BLOCK_SIZE_U64);
                let mid_e = align_down_u64(end, BLOCK_SIZE_U64);
                let now = Timestamp::now();
                let mut zero_err: Result = Ok(());
                let birth_gen = if is_non_wal { 0 } else { gsb.current_birth_gen() };

                // Replace any staged edge blocks first
                if !staged.is_empty() {
                    let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
                    let er = gi.write(|m| -> Result {
                        for &(eblk, np, ecrc) in staged.iter() {
                            if let Some(c) = ecrc {
                                let b = eblk / BLOCK_SIZE_U64;
                                m.set_block_crc(b, c)?;
                                mark_crc_dirty_blk(m, b);
                            }
                            m.extents.splice_range_collect(
                                eblk,
                                eblk + BLOCK_SIZE_U64,
                                Some(Extent {
                                    logical_offset: eblk,
                                    logical_len: BLOCK_SIZE_U64,
                                    phys_block: np,
                                    phys_blocks: 1,
                                    birth_gen,
                                }),
                                Some(&mut old_freed),
                            )?;
                        }
                        unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
                        Ok(())
                    });
                    if let Err(e) = er {
                        for &(_, np, _) in staged.iter() {
                            free_new_blk(np, 1);
                        }
                        zero_err = Err(e);
                    } else if is_non_wal {
                        if let Err(e) = gsb.free_volatile_ranges(gi, old_freed.as_slice()) {
                            zero_err = Err(e);
                        }
                    } else {
                        let disk_sz = gi.read(|m| m.size);
                        for &(eblk, np, ecrc) in staged.iter() {
                            if let Err(e) = gsb.wal.append(WalOp::AddExtent {
                                ino: gi.ino,
                                logical_offset: eblk,
                                logical_len: BLOCK_SIZE_U64,
                                phys_block: np,
                                phys_blocks: 1,
                                size: disk_sz,
                                mtime: now,
                            }) {
                                zero_err = Err(e);
                                break;
                            }
                            if let Some(c) = ecrc {
                                let arr = [c];
                                if let Err(e) = gsb.wal.append(WalOp::SetBlockCrcs {
                                    ino: gi.ino,
                                    start_blk: eblk / BLOCK_SIZE_U64,
                                    crcs: &arr,
                                }) {
                                    zero_err = Err(e);
                                    break;
                                }
                            }
                        }
                        let wal_seq = gsb.wal.current_seq();
                        gsb.invalidate_inode_hot_pack(gi);
                        gsb.mark_dirty(gi, DIRTY_EXTENTS | DIRTY_ATTR | DIRTY_CRCS, wal_seq);
                        if let Err(e) = gsb.free_physical_ranges(old_freed.as_slice(), wal_seq) {
                            if zero_err.is_ok() {
                                zero_err = Err(e);
                            }
                        }
                    }
                }

                // Allocate and zero aligned middle extents `[mid_s, mid_e)` without punching holes!
                let mut cur = mid_s;
                let mut zcrcs: KVec<u32> = KVec::new();
                while zero_err.is_ok() && cur < mid_e {
                    let avail = gsb.available_data_blocks();
                    if avail == 0 {
                        zero_err = Err(ENOSPC);
                        break;
                    }
                    let try_blks = ((mid_e - cur) / BLOCK_SIZE_U64).clamp(1, 1024).min(avail);
                    match alloc_contiguous_adaptive_mode(gsb, Some(gi), gi.ino, try_blks, is_non_wal) {
                        Ok((pblk, blks)) => {
                            let alen = blks * BLOCK_SIZE_U64;
                            let zrc = unsafe {
                                bindings::granfs_bdev_zeroout(gsb.bdev, pblk * BLOCK_SIZE_U64, alen)
                            };
                            if zrc < 0 {
                                free_new_blk(pblk, blks);
                                zero_err = Err(Error::from_errno(zrc));
                                break;
                            }
                            if !is_non_wal {
                                gsb.wal.note_data_write();
                            }
                            if let Some(zc) = zero_crc {
                                if zcrcs.len() < blks as usize
                                    && zcrcs.resize(blks as usize, zc, GFP_KERNEL).is_err()
                                {
                                    free_new_blk(pblk, blks);
                                    zero_err = Err(ENOMEM);
                                    break;
                                }
                            }
                            let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
                            let mr = gi.write(|m| -> Result {
                                if let Some(_) = zero_crc {
                                    let sb = cur / BLOCK_SIZE_U64;
                                    m.set_block_crc_range(
                                        sb,
                                        &zcrcs.as_slice()[..blks as usize],
                                    )?;
                                    mark_crc_dirty_range(m, sb, blks as usize);
                                }
                                m.extents.splice_range_collect(
                                    cur,
                                    cur + alen,
                                    Some(Extent {
                                        logical_offset: cur,
                                        logical_len: alen,
                                        phys_block: pblk,
                                        phys_blocks: blks,
                                        birth_gen,
                                    }),
                                    Some(&mut old_freed),
                                )?;
                                unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
                                Ok(())
                            });
                            if let Err(e) = mr {
                                free_new_blk(pblk, blks);
                                zero_err = Err(e);
                                break;
                            }
                            if is_non_wal {
                                if let Err(e) = gsb.free_volatile_ranges(gi, old_freed.as_slice()) {
                                    zero_err = Err(e);
                                    break;
                                }
                            } else {
                                let disk_sz = gi.read(|m| m.size);
                                if let Err(e) = gsb.wal.append(WalOp::AddExtent {
                                    ino: gi.ino,
                                    logical_offset: cur,
                                    logical_len: alen,
                                    phys_block: pblk,
                                    phys_blocks: blks,
                                    size: disk_sz,
                                    mtime: now,
                                }) {
                                    zero_err = Err(e);
                                    break;
                                }
                                if zero_crc.is_some() {
                                    if let Err(e) = append_block_crcs(
                                        &gsb.wal,
                                        gi.ino,
                                        cur / BLOCK_SIZE_U64,
                                        &zcrcs.as_slice()[..blks as usize],
                                    ) {
                                        zero_err = Err(e);
                                        break;
                                    }
                                }
                                let wal_seq = gsb.wal.current_seq();
                                gsb.mark_dirty(
                                    gi,
                                    DIRTY_EXTENTS
                                        | DIRTY_ATTR
                                        | if zero_crc.is_some() { DIRTY_CRCS } else { 0 },
                                    wal_seq,
                                );
                                if let Err(e) = gsb.free_physical_ranges(old_freed.as_slice(), wal_seq) {
                                    zero_err = Err(e);
                                    break;
                                }
                            }
                            cur += alen;
                        }
                        Err(e) => {
                            zero_err = Err(e);
                            break;
                        }
                    }
                }

                if zero_err.is_ok() {
                    if new_sz != old_sz {
                        let (mode, uid, gid, nlink, wal_sz) = gi.write(|m| {
                            if !keep_size && end > old_sz {
                                m.size = m.size.max(end);
                            }
                            m.mtime = now;
                            m.ctime = now;
                            (m.mode, m.uid, m.gid, m.nlink, m.size)
                        });
                        unsafe { bindings::granfs_i_size_write(inode, new_sz as i64) };
                        if !is_non_wal {
                            zero_err = gsb
                                .wal
                                .append(WalOp::UpdateAttr {
                                    ino: gi.ino,
                                    mode,
                                    uid,
                                    gid,
                                    nlink,
                                    size: wal_sz,
                                    mtime: now,
                                })
                                .map(|seq| {
                                    gsb.mark_dirty(gi, DIRTY_ATTR, seq);
                                });
                        }
                    }
                }
                zero_err
            }
            }
    } else {
        // Secure preallocation: dirty folios were already flushed outside `checkpoint_quiesce`
        // under `filemap_invalidate_lock`; allocate missing extents and zero via `blkdev_issue_zeroout`.
        let cur_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let start_blk = align_down_u64(start_off, BLOCK_SIZE_U64);
        let blk_end = align_up_u64(end, BLOCK_SIZE_U64);
        let needed_blks = gi.read(|m| {
            let mut probe = start_blk;
            let mut need = 0u64;
            while probe < blk_end {
                if let Some((_, ext)) = m.extents.find_covering(probe) {
                    probe = (ext.logical_offset + ext.logical_len).min(blk_end);
                } else {
                    let next_off = m
                        .extents
                        .next_extent_after(probe)
                        .map(|e| e.logical_offset)
                        .unwrap_or(blk_end);
                    let gap_end = next_off.min(blk_end);
                    need = need.saturating_add((gap_end - probe) / BLOCK_SIZE_U64);
                    probe = gap_end;
                }
            }
            need
        });
        if needed_blks > gsb.available_data_blocks() {
            Err(ENOSPC)
        } else {
        let mut cur = start_blk;
        let now = Timestamp::now();
        let mut added: KVec<(u64, u64, u64, u64)> = KVec::new();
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
            let avail = gsb.available_data_blocks();
            if avail == 0 {
                alloc_err = Err(ENOSPC);
                break;
            }
            let try_blks = (hole_len.1 / BLOCK_SIZE_U64).max(1).min(avail);
            match alloc_contiguous_adaptive_mode(gsb, Some(gi), gi.ino, try_blks, is_non_wal) {
                Ok((pblk, blks)) => {
                    let zrc = unsafe {
                        bindings::granfs_bdev_zeroout(
                            gsb.bdev,
                            pblk * BLOCK_SIZE_U64,
                            blks * BLOCK_SIZE_U64,
                        )
                    };
                    if zrc < 0 {
                        free_new_blk(pblk, blks);
                        alloc_err = Err(Error::from_errno(zrc));
                        break;
                    }
                    if !is_non_wal {
                        gsb.wal.note_data_write();
                    }
                    let alen = blks * BLOCK_SIZE_U64;
                    if added.push((cur, alen, pblk, blks), GFP_KERNEL).is_err() {
                        free_new_blk(pblk, blks);
                        alloc_err = Err(ENOMEM);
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
        if alloc_err.is_err() {
            for &(_lo, _alen, pblk, blks) in added.iter() {
                free_new_blk(pblk, blks);
            }
        } else {
            let final_sz = if !keep_size && end > cur_sz { end } else { cur_sz };
            let cur_disk_sz = gi.read(|m| m.size);
            let wal_sz = if !keep_size && end > cur_sz {
                cur_disk_sz.max(end)
            } else {
                cur_disk_sz
            };
            let birth_gen = if is_non_wal { 0 } else { gsb.current_birth_gen() };
            let ins_res = gi.write(|m| -> Result {
                for &(lo, alen, pblk, blks) in added.iter() {
                    m.extents.insert_merged(Extent {
                        logical_offset: lo,
                        logical_len: alen,
                        phys_block: pblk,
                        phys_blocks: blks,
                        birth_gen,
                    })?;
                }
                if !keep_size && end > cur_sz {
                    m.size = wal_sz;
                    m.mtime = now;
                    m.ctime = now;
                }
                unsafe {
                    if final_sz != cur_sz {
                        bindings::granfs_i_size_write(inode, final_sz as i64);
                    }
                    (*inode).i_blocks = stat_blocks_from_meta(m);
                }
                Ok(())
            });
            if let Err(e) = ins_res {
                let _ = gi.write(|m| {
                    for &(lo, alen, pblk, blks) in added.iter() {
                        let _ = m.extents.splice_range_collect(lo, lo + alen, None, None);
                        free_new_blk(pblk, blks);
                    }
                    unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
                });
                alloc_err = Err(e);
            } else if !is_non_wal {
                for &(lo, alen, pblk, blks) in added.iter() {
                    if let Err(e) = gsb.wal.append(WalOp::AddExtent {
                        ino: gi.ino,
                        logical_offset: lo,
                        logical_len: alen,
                        phys_block: pblk,
                        phys_blocks: blks,
                        size: wal_sz,
                        mtime: now,
                    }) {
                        alloc_err = Err(e);
                        break;
                    }
                }
                if alloc_err.is_ok() && !added.is_empty() {
                    gsb.mark_dirty(
                        gi,
                        DIRTY_EXTENTS | DIRTY_ATTR,
                        gsb.wal.current_seq(),
                    );
                }
                if alloc_err.is_ok() && !keep_size && end > cur_sz && added.is_empty() {
                    let (mode, uid, gid, nlink) = gi.read(|m| (m.mode, m.uid, m.gid, m.nlink));
                    alloc_err = gsb
                        .wal
                        .append(WalOp::UpdateAttr {
                            ino: gi.ino,
                            mode,
                            uid,
                            gid,
                            nlink,
                            size: wal_sz,
                            mtime: now,
                        })
                        .map(|seq| {
                            gsb.mark_dirty(gi, DIRTY_ATTR, seq);
                        });
                }
            }
        }
        alloc_err
        }
    };
    drop(q);
    drop(inv_guard);
    unsafe { bindings::granfs_inode_unlock(inode) };
    let fin = if is_non_wal { Ok(()) } else { gsb.post_mutation_flush() };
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
        return EINVAL.to_errno() as i64;
    }
    let ino_in = unsafe { bindings::granfs_file_inode(file_in) };
    let ino_out = unsafe { bindings::granfs_file_inode(file_out) };
    if (*unsafe { &*ino_in }).i_sb != (*unsafe { &*ino_out }).i_sb {
        return EXDEV.to_errno() as i64;
    }

    let gsb = unsafe { get_gsb((*ino_in).i_sb) };
    let gi_in = unsafe { get_gi(ino_in) };
    let gi_out = unsafe { get_gi(ino_out) };
    if gi_out.is_verity.load(Ordering::Acquire) {
        return EACCES.to_errno() as i64;
    }
    if gi_in.is_ephemeral_child() != gi_out.is_ephemeral_child() {
        return EXDEV.to_errno() as i64;
    }
    if gi_in.is_ephemeral_child() {
        return -(bindings::EOPNOTSUPP as i64);
    }
    let src_tx_id = gi_in.tx_id.load(Ordering::Acquire);
    let dst_tx_id = gi_out.tx_id.load(Ordering::Acquire);
    if src_tx_id != 0 {
        return EXDEV.to_errno() as i64;
    }
    let dst_is_tx = dst_tx_id != 0;
    let dst_tx_ptr = if dst_is_tx {
        let Some(tp) = gsb.tx_table.get(dst_tx_id) else {
            return estale_err().to_errno() as i64;
        };
        // SAFETY: `tp` is refcounted by `tx_table.get`.
        let open_ok = unsafe { (*tp).is_open() };
        if !open_ok {
            unsafe { TxTable::put(tp) };
            return estale_err().to_errno() as i64;
        }
        tp
    } else {
        ptr::null_mut()
    };

    // Lock both non-directories via VFS lockdep-aware address ordering and drain in-flight DIO BEFORE `begin_mutation()` (H6).
    unsafe {
        bindings::granfs_lock_two_nondirectories(ino_in, ino_out);
        if ino_in == ino_out {
            bindings::granfs_inode_dio_wait(ino_in);
        } else if (ino_in as usize) < (ino_out as usize) {
            bindings::granfs_inode_dio_wait(ino_in);
            bindings::granfs_inode_dio_wait(ino_out);
        } else {
            bindings::granfs_inode_dio_wait(ino_out);
            bindings::granfs_inode_dio_wait(ino_in);
        }
    }

    // Promote inline files and flush dirty pages BEFORE acquiring `checkpoint_quiesce`
    // so `granfs_file_write_and_wait` -> `ioend_wq` never deadlocks against a pending checkpoint.
    if gi_in.is_verity.load(Ordering::Acquire) && gi_in.is_inline_atomic.load(Ordering::Acquire) {
        unsafe {
            if dst_is_tx {
                TxTable::put(dst_tx_ptr);
            }
            bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
        }
        return -(bindings::EOPNOTSUPP as i64);
    }
    if gi_in.is_inline_atomic.load(Ordering::Acquire) {
        let pq = match gsb.begin_mutation() {
            Ok(pq) => pq,
            Err(e) => {
                unsafe {
                    if dst_is_tx {
                        TxTable::put(dst_tx_ptr);
                    }
                    bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
                }
                return e.to_errno() as i64;
            }
        };
        let pr = unsafe { promote_inline_to_extent(ino_in, gsb, gi_in) };
        drop(pq);
        if let Err(e) = pr {
            unsafe {
                if dst_is_tx {
                    TxTable::put(dst_tx_ptr);
                }
                bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
            }
            let _ = gsb.post_mutation_flush();
            return e.to_errno() as i64;
        }
    }
    if ino_out != ino_in && gi_out.is_inline_atomic.load(Ordering::Acquire) {
        let pq = if dst_is_tx {
            None
        } else {
            match gsb.begin_mutation() {
                Ok(pq) => Some(pq),
                Err(e) => {
                    unsafe {
                        if dst_is_tx {
                            TxTable::put(dst_tx_ptr);
                        }
                        bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
                    }
                    return e.to_errno() as i64;
                }
            }
        };
        let pr = unsafe { promote_inline_to_extent(ino_out, gsb, gi_out) };
        drop(pq);
        if let Err(e) = pr {
            unsafe {
                if dst_is_tx {
                    TxTable::put(dst_tx_ptr);
                }
                bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
            }
            if !dst_is_tx {
                let _ = gsb.post_mutation_flush();
            }
            return e.to_errno() as i64;
        }
    }
    {
        let rc = unsafe { bindings::granfs_file_write_and_wait(file_in) };
        if rc < 0 {
            unsafe {
                if dst_is_tx {
                    TxTable::put(dst_tx_ptr);
                }
                bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
            }
            return rc as i64;
        }
        if ino_out != ino_in {
            let rc_out = unsafe { bindings::granfs_file_write_and_wait(file_out) };
            if rc_out < 0 {
                unsafe {
                    if dst_is_tx {
                        TxTable::put(dst_tx_ptr);
                    }
                    bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
                }
                return rc_out as i64;
            }
        }
    }

    let mut req_len = len;
    let prep_rc = unsafe {
        bindings::granfs_vfs_remap_file_range_prep(
            file_in,
            pos_in,
            file_out,
            pos_out,
            &mut req_len,
            remap_flags,
        )
    };
    if prep_rc < 0 || req_len == 0 {
        unsafe {
            if dst_is_tx {
                TxTable::put(dst_tx_ptr);
            }
            bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
        }
        return if prep_rc < 0 { prep_rc as i64 } else { 0 };
    }

    let q = if dst_is_tx {
        None
    } else {
        match gsb.begin_mutation() {
            Ok(q) => Some(q),
            Err(e) => {
                unsafe {
                    bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
                }
                return e.to_errno() as i64;
            }
        }
    };

    let res: Result<i64> = (|| -> Result<i64> {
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

        // Promote inline source/dest if raced with mmap/concurrent write before lock.
        if gi_in.read(|m| m.is_inline) {
            unsafe { promote_inline_to_extent(ino_in, gsb, gi_in)? };
        }
        if gi_out.read(|m| m.is_inline) {
            unsafe { promote_inline_to_extent(ino_out, gsb, gi_out)? };
        }

        let start_in = pos_in as u64;
        let end_in = start_in + (req_len as u64);
        let end_out = align_up_u64(start_out + (req_len as u64), BLOCK_SIZE_U64);

        let mut cloned: KVVec<Extent> = KVVec::new();
        let mut cloned_crc_runs: KVVec<(u64, KVec<u32>)> = KVVec::new();
        let in_s_blk = start_in / BLOCK_SIZE_U64;
        let n_blk = align_up_u64(req_len as u64, BLOCK_SIZE_U64) / BLOCK_SIZE_U64;
        let out_s_blk = start_out / BLOCK_SIZE_U64;
        let _ = gsb.ensure_gi_crcs_loaded(gi_in);
        if ino_out != ino_in {
            let _ = gsb.ensure_gi_crcs_loaded(gi_out);
        }
        let clone_birth_gen = if dst_is_tx {
            TX_REFLINK_BIRTH_GEN
        } else {
            gsb.current_birth_gen()
        };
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
                    let pblk = ext.phys_block + skip;
                    if dst_is_tx {
                        gsb.allocator.pin_tx_ref(pblk, blks)?;
                    } else {
                        gsb.allocator.inc_ref(pblk, blks)?;
                    }
                    if cloned
                        .push(
                            Extent {
                                logical_offset: start_out + (ov_s - start_in),
                                logical_len: blks * BLOCK_SIZE_U64,
                                phys_block: pblk,
                                phys_blocks: blks,
                                birth_gen: clone_birth_gen,
                            },
                            GFP_KERNEL,
                        )
                        .is_err()
                    {
                        if dst_is_tx {
                            let _ = gsb.allocator.release_tx_pinned_range(pblk, blks);
                        } else {
                            let _ = gsb.allocator.dec_ref(pblk, blks);
                        }
                        return Err(ENOMEM);
                    }
                }
            }
            m.block_crcs
                .collect_runs(in_s_blk, n_blk, out_s_blk, &mut cloned_crc_runs)?;
            Ok(())
        });
        if let Err(e) = snap_res {
            for &ext in cloned.iter() {
                if dst_is_tx {
                    let _ = gsb
                        .allocator
                        .release_tx_pinned_range(ext.phys_block, ext.phys_blocks);
                } else {
                    let _ = gsb.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                }
            }
            return Err(e);
        }

        let mut now = Timestamp::now();
        let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
        let apply_res = gi_out.write(|m| -> Result<u64> {
            m.clear_block_crc_range(out_s_blk, n_blk);
            mark_crc_dirty_range(m, out_s_blk, n_blk as usize);
            for (dst_blk, crc_vec) in cloned_crc_runs.iter() {
                m.set_block_crc_range(*dst_blk, crc_vec.as_slice())?;
                mark_crc_dirty_range(m, *dst_blk, crc_vec.len());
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
            unsafe {
                bindings::granfs_i_size_write(ino_out, new_sz as i64);
                (*ino_out).i_blocks = stat_blocks_from_meta(m);
                bindings::granfs_inode_touch_mtime_ctime(ino_out);
                let (va, vm, vc) = read_vfs_times(ino_out);
                m.atime = va;
                m.mtime = vm;
                m.ctime = vc;
                now = vm;
            }
            Ok(new_sz)
        });
        let new_sz = match apply_res {
            Ok(s) => s,
            Err(e) => {
                for &ext in cloned.iter() {
                    if dst_is_tx {
                        let _ = gsb
                            .allocator
                            .release_tx_pinned_range(ext.phys_block, ext.phys_blocks);
                    } else {
                        let _ = gsb.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                    }
                }
                return Err(e);
            }
        };

        if dst_is_tx {
            gsb.free_volatile_ranges(gi_out, old_freed.as_slice())?;
            gsb.reflinks.fetch_add(1, Ordering::Relaxed);
            return Ok(req_len);
        }
        let wal_seq = match (|| -> Result<u64> {
            gsb.wal.append(WalOp::PunchOrZero {
                ino: gi_out.ino,
                start: start_out,
                end: end_out,
                new_size: new_sz,
                mtime: now,
            })?;
            for &ext in cloned.iter() {
                gsb.wal.append(WalOp::CloneExtent {
                    ino: gi_out.ino,
                    logical_offset: ext.logical_offset,
                    logical_len: ext.logical_len,
                    phys_block: ext.phys_block,
                    phys_blocks: ext.phys_blocks,
                    size: new_sz,
                    mtime: now,
                })?;
            }
            for (dst_blk, crc_vec) in cloned_crc_runs.iter() {
                append_block_crcs(&gsb.wal, gi_out.ino, *dst_blk, crc_vec.as_slice())?;
            }
            Ok(gsb.wal.current_seq())
        })() {
            Ok(seq) => seq,
            Err(e) => {
                let wal_seq = gsb.wal.current_seq();
                gsb.mark_dirty(gi_out, DIRTY_EXTENTS | DIRTY_ATTR | DIRTY_CRCS, wal_seq);
                let _ = gsb.free_physical_ranges(old_freed.as_slice(), wal_seq);
                return Err(e);
            }
        };
        gsb.invalidate_inode_hot_pack(gi_out);
        gsb.mark_dirty(gi_out, DIRTY_EXTENTS | DIRTY_ATTR | DIRTY_CRCS, wal_seq);
        gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)?;
        gsb.reflinks.fetch_add(1, Ordering::Relaxed);
        Ok(req_len)
    })();

    let need_sync = !dst_is_tx
        && unsafe {
            (((*file_out).f_flags & bindings::O_DSYNC) != 0)
                || bindings::granfs_inode_is_sync(ino_out)
        };
    drop(q);
    if res.is_ok() {
        let _ = unsafe { bindings::granfs_invalidate_inode_pages2((*ino_out).i_mapping) };
    }
    unsafe {
        if dst_is_tx {
            TxTable::put(dst_tx_ptr);
        }
        bindings::granfs_unlock_two_nondirectories(ino_in, ino_out);
    }
    let fin = if dst_is_tx {
        Ok(())
    } else {
        gsb.post_mutation_flush()
    };
    match res {
        Ok(n) => {
            if let Err(e) = fin {
                e.to_errno() as i64
            } else if n > 0 && need_sync {
                if let Err(e) = gsb.wal.sync_extent_fsync(gsb.wal.current_seq()) {
                    e.to_errno() as i64
                } else {
                    n
                }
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
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno();
    }
    if !unsafe { (*inode).i_private.is_null() } {
        let gi = unsafe { get_gi(inode) };
        // SAFETY: `file` is valid during `f_op->open`.
        if gi.is_verity.load(Ordering::Acquire) && unsafe { bindings::granfs_file_is_write(file) } {
            return EACCES.to_errno();
        }
    }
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
            if gsb.is_shutdown() {
                return EIO.to_errno() as c_long;
            }
            if !unsafe { bindings::granfs_capable_sys_admin() } {
                return EPERM.to_errno() as c_long;
            }
            if unsafe { bindings::granfs_sb_rdonly(sb) } || gsb.norecovery.load(Ordering::Acquire) {
                return EROFS.to_errno() as c_long;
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
                return EFAULT.to_errno() as c_long;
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
                        EFAULT.to_errno() as c_long
                    } else {
                        0
                    }
                }
                Err(e) => e.to_errno() as c_long,
            }
        }
        GRANFS_FS_IOC_SHUTDOWN => {
            if !unsafe { bindings::granfs_capable_sys_admin() } {
                return EPERM.to_errno() as c_long;
            }
            let mut flags: u32 = 0;
            let rem = unsafe {
                bindings::granfs_copy_from_user(
                    (&mut flags as *mut u32).cast(),
                    arg as *const c_void,
                    core::mem::size_of::<u32>(),
                )
            };
            if rem != 0 {
                return EFAULT.to_errno() as c_long;
            }
            if flags > GRANFS_SHUTDOWN_NOLOGFLUSH {
                return EINVAL.to_errno() as c_long;
            }
            if gsb.is_shutdown() {
                return 0;
            }
            let ro = unsafe { bindings::granfs_sb_rdonly(sb) };
            match flags {
                GRANFS_SHUTDOWN_DEFAULT => {
                    if !ro {
                        let _ = unsafe { bindings::granfs_sync_filesystem(sb) };
                        let _ = gsb.wal.flush_all(true);
                        let _ = gsb.write_checkpoint();
                        unsafe { bindings::granfs_rwsem_down_write(gsb.checkpoint_quiesce.get()) };
                        let _qw = QuiesceWriteGuard(&gsb.checkpoint_quiesce);
                        let _ = gsb.wal.flush_all(true);
                        gsb.forced_shutdown.store(true, Ordering::Release);
                    } else {
                        gsb.forced_shutdown.store(true, Ordering::Release);
                    }
                }
                GRANFS_SHUTDOWN_LOGFLUSH => {
                    unsafe { bindings::granfs_rwsem_down_write(gsb.checkpoint_quiesce.get()) };
                    let _qw = QuiesceWriteGuard(&gsb.checkpoint_quiesce);
                    if !ro {
                        let _ = gsb.wal.flush_all(true);
                    }
                    gsb.forced_shutdown.store(true, Ordering::Release);
                }
                GRANFS_SHUTDOWN_NOLOGFLUSH => {
                    gsb.forced_shutdown.store(true, Ordering::Release);
                }
                _ => return EINVAL.to_errno() as c_long,
            }
            unsafe {
                let _ = bindings::granfs_cancel_delayed_work_sync(gsb.ckpt_work.get());
                gsb.auto_snap_enabled.store(false, Ordering::Release);
                let _ = bindings::granfs_cancel_delayed_work_sync(gsb.auto_snap_work.dwork.get());
            }
            gsb.dedup.stop_and_drain();
            0
        }
        GRANFS_IOC_SNAP_INFO => {
            if gsb.is_shutdown() {
                return EIO.to_errno() as c_long;
            }
            if !unsafe { bindings::granfs_capable_sys_admin() } {
                return EPERM.to_errno() as c_long;
            }
            let mut req: GranfsSnapInfoArgs = unsafe { core::mem::zeroed() };
            let rem = unsafe {
                bindings::granfs_copy_from_user(
                    (&mut req as *mut GranfsSnapInfoArgs).cast(),
                    arg as *const c_void,
                    core::mem::size_of::<GranfsSnapInfoArgs>(),
                )
            };
            if rem != 0 {
                return EFAULT.to_errno() as c_long;
            }
            let nlen = req.name_len as usize;
            if nlen == 0 || nlen > format::MAX_NAME_LEN {
                return EINVAL.to_errno() as c_long;
            }
            let target_name = &req.snap_name[..nlen];
            let vctx = gsb.verify_ctx();
            let max_gen = gsb.cur_birth_gen.load(Ordering::Acquire);
            unsafe { bindings::granfs_rwsem_down_read(gsb.snap_lock.get()) };
            let found = unsafe { &*gsb.snapshots.get() }
                .iter()
                .find(|s| s.name.as_slice() == target_name)
                .map(|s| (s.id, s.created_ts, s.meta_root_block, s.meta_tree_height));
            let info_res = match found {
                Some((id, ts, rb, th)) => {
                    read_tree_root_gen(&gsb.metacache, gsb.bdev, &vctx, rb, th, max_gen)
                        .map(|sgen| (id, ts, sgen))
                }
                None => Err(ENOENT),
            };
            unsafe { bindings::granfs_rwsem_up_read(gsb.snap_lock.get()) };
            match info_res {
                Ok((id, ts, sgen)) => {
                    req.snap_id = id;
                    req.created_sec = ts.sec;
                    req.created_nsec = ts.nsec;
                    req.snap_gen = sgen;
                    req.vol_uuid = vctx.uuid;
                    let rem2 = unsafe {
                        bindings::granfs_copy_to_user(
                            arg as *mut c_void,
                            (&req as *const GranfsSnapInfoArgs).cast(),
                            core::mem::size_of::<GranfsSnapInfoArgs>(),
                        )
                    };
                    if rem2 != 0 {
                        EFAULT.to_errno() as c_long
                    } else {
                        0
                    }
                }
                Err(e) => e.to_errno() as c_long,
            }
        }
        GRANFS_IOC_SNAP_DIFF => {
            if gsb.is_shutdown() {
                return EIO.to_errno() as c_long;
            }
            if !unsafe { bindings::granfs_capable_sys_admin() } {
                return EPERM.to_errno() as c_long;
            }
            let mut req: GranfsSnapDiffArgs = unsafe { core::mem::zeroed() };
            let rem = unsafe {
                bindings::granfs_copy_from_user(
                    (&mut req as *mut GranfsSnapDiffArgs).cast(),
                    arg as *const c_void,
                    core::mem::size_of::<GranfsSnapDiffArgs>(),
                )
            };
            if rem != 0 {
                return EFAULT.to_errno() as c_long;
            }
            let cap = (req.out_cap as usize).min(4096);
            if cap > 0 && req.out_ptr == 0 {
                return EFAULT.to_errno() as c_long;
            }
            let vctx = gsb.verify_ctx();
            let max_gen = gsb.cur_birth_gen.load(Ordering::Acquire);
            unsafe { bindings::granfs_rwsem_down_read(gsb.snap_lock.get()) };
            let snaps = unsafe { &*gsb.snapshots.get() };
            let tgt_opt = snaps
                .iter()
                .find(|s| s.id == req.tgt_snap_id)
                .map(|s| (s.meta_root_block, s.meta_tree_height, max_gen));
            let base_opt = if req.base_snap_id != 0 {
                match snaps.iter().find(|s| s.id == req.base_snap_id) {
                    Some(s) => Some(Some((s.meta_root_block, s.meta_tree_height, max_gen))),
                    None => None,
                }
            } else {
                Some(None)
            };
            let diff_res = match (tgt_opt, base_opt) {
                (Some(tgt), Some(base)) => diff_meta_trees_pruned(
                    &gsb.metacache,
                    gsb.bdev,
                    &vctx,
                    base,
                    tgt,
                    req.resume_ino,
                    cap,
                ),
                _ => Err(ENOENT),
            };
            unsafe { bindings::granfs_rwsem_up_read(gsb.snap_lock.get()) };
            let d = match diff_res {
                Ok(v) => v,
                Err(e) => return e.to_errno() as c_long,
            };
            let mut io_ents: KVVec<GranfsSnapDiffEntIo> = KVVec::new();
            for e in d.entries.iter() {
                if io_ents
                    .push(
                        GranfsSnapDiffEntIo {
                            ino: e.ino,
                            kind: e.kind,
                            _pad: [0; 7],
                        },
                        GFP_KERNEL,
                    )
                    .is_err()
                {
                    return ENOMEM.to_errno() as c_long;
                }
            }
            if !io_ents.is_empty() {
                let bytes = io_ents.len() * core::mem::size_of::<GranfsSnapDiffEntIo>();
                let r_arr = unsafe {
                    bindings::granfs_copy_to_user(
                        req.out_ptr as *mut c_void,
                        io_ents.as_ptr().cast(),
                        bytes,
                    )
                };
                if r_arr != 0 {
                    return EFAULT.to_errno() as c_long;
                }
            }
            req.out_len = io_ents.len() as u32;
            req.has_more = if d.has_more { 1 } else { 0 };
            req.resume_ino = d.next_resume_ino;
            req.nodes_visited = d.nodes_visited;
            req.nodes_pruned = d.nodes_pruned;
            let rem2 = unsafe {
                bindings::granfs_copy_to_user(
                    arg as *mut c_void,
                    (&req as *const GranfsSnapDiffArgs).cast(),
                    core::mem::size_of::<GranfsSnapDiffArgs>(),
                )
            };
            if rem2 != 0 {
                EFAULT.to_errno() as c_long
            } else {
                0
            }
        }
        GRANFS_IOC_SNAP_READ_DATA => {
            if gsb.is_shutdown() {
                return EIO.to_errno() as c_long;
            }
            if !unsafe { bindings::granfs_capable_sys_admin() } {
                return EPERM.to_errno() as c_long;
            }
            let mut req: GranfsSnapReadDataArgs = unsafe { core::mem::zeroed() };
            let rem = unsafe {
                bindings::granfs_copy_from_user(
                    (&mut req as *mut GranfsSnapReadDataArgs).cast(),
                    arg as *const c_void,
                    core::mem::size_of::<GranfsSnapReadDataArgs>(),
                )
            };
            if rem != 0 {
                return EFAULT.to_errno() as c_long;
            }
            let cap = (req.out_cap as usize).min(1024 * 1024);
            if cap > 0 && req.out_ptr == 0 {
                return EFAULT.to_errno() as c_long;
            }
            let vctx = gsb.verify_ctx();
            let max_gen = gsb.cur_birth_gen.load(Ordering::Acquire);
            unsafe { bindings::granfs_rwsem_down_read(gsb.snap_lock.get()) };
            let snap_opt = unsafe { &*gsb.snapshots.get() }
                .iter()
                .find(|s| s.id == req.snap_id)
                .map(|s| MetaTreeRef {
                    root_block: s.meta_root_block,
                    tree_height: s.meta_tree_height,
                    max_gen,
                });
            let op_res: Result<(Option<VmallocBuf>, Option<KVVec<u8>>, bool, u8, u64)> =
                match snap_opt {
                    None => Err(ENOENT),
                    Some(stree) => match req.mode {
                        0 => gsb
                            .read_snap_file_verified(stree, req.ino, req.offset_or_key, cap)
                            .map(|vb| (Some(vb), None, false, 0, 0)),
                        1 => read_snapshot_meta_items(
                            &gsb.metacache,
                            gsb.bdev,
                            &vctx,
                            stree.root_block,
                            stree.tree_height,
                            stree.max_gen,
                            req.ino,
                            req.item_type,
                            req.offset_or_key,
                            cap,
                        )
                        .map(|(kv, hm, nt, nk)| (None, Some(kv), hm, nt, nk)),
                        _ => Err(EINVAL),
                    },
                };
            unsafe { bindings::granfs_rwsem_up_read(gsb.snap_lock.get()) };
            let (vb_opt, kv_opt, has_more, next_type, next_key) = match op_res {
                Ok(v) => v,
                Err(e) => return e.to_errno() as c_long,
            };
            let out_len = if let Some(ref vb) = vb_opt {
                let len = vb.as_slice().len();
                if len > 0 {
                    let r_cp = unsafe {
                        bindings::granfs_copy_to_user(
                            req.out_ptr as *mut c_void,
                            vb.as_ptr().cast(),
                            len,
                        )
                    };
                    if r_cp != 0 {
                        return EFAULT.to_errno() as c_long;
                    }
                }
                len as u32
            } else if let Some(ref kv) = kv_opt {
                let len = kv.len();
                if len > 0 {
                    let r_cp = unsafe {
                        bindings::granfs_copy_to_user(
                            req.out_ptr as *mut c_void,
                            kv.as_ptr().cast(),
                            len,
                        )
                    };
                    if r_cp != 0 {
                        return EFAULT.to_errno() as c_long;
                    }
                }
                len as u32
            } else {
                0
            };
            req.out_len = out_len;
            req.has_more = if has_more { 1 } else { 0 };
            if req.mode == 1 {
                req.item_type = next_type;
                req.offset_or_key = next_key;
            }
            let rem2 = unsafe {
                bindings::granfs_copy_to_user(
                    arg as *mut c_void,
                    (&req as *const GranfsSnapReadDataArgs).cast(),
                    core::mem::size_of::<GranfsSnapReadDataArgs>(),
                )
            };
            if rem2 != 0 {
                EFAULT.to_errno() as c_long
            } else {
                0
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
                EFAULT.to_errno() as c_long
            } else {
                0
            }
        }
        GRANFS_IOC_RESIZE_FS => {
            if gsb.is_shutdown() {
                return EIO.to_errno() as c_long;
            }
            // SAFETY: Capability and read-only checks follow standard kernel VFS helpers.
            if !unsafe { bindings::granfs_capable_sys_admin() } {
                return EPERM.to_errno() as c_long;
            }
            // SAFETY: `sb` is valid for an open file on this mount.
            if unsafe { bindings::granfs_sb_rdonly(sb) } || gsb.norecovery.load(Ordering::Acquire) {
                return EROFS.to_errno() as c_long;
            }
            let mut req = GranfsResizeArgs {
                new_total_blocks: 0,
                flags: 0,
            };
            // SAFETY: Copies `GranfsResizeArgs` from user pointer `arg`.
            let rem = unsafe {
                bindings::granfs_copy_from_user(
                    (&mut req as *mut GranfsResizeArgs).cast(),
                    arg as *const c_void,
                    core::mem::size_of::<GranfsResizeArgs>(),
                )
            };
            if rem != 0 {
                return EFAULT.to_errno() as c_long;
            }
            if req.flags != 0 {
                return EINVAL.to_errno() as c_long;
            }
            match gsb.resize_online(req.new_total_blocks) {
                Ok(()) => 0,
                Err(e) => e.to_errno() as c_long,
            }
        }
        // SAFETY: validated file/inode/sb pointers inside handlers.
        GRANFS_IOC_ENABLE_VERITY => unsafe { granfs_ioctl_enable_verity(file, inode, gsb, arg) },
        // SAFETY: validated inode/gsb pointers inside handler.
        GRANFS_IOC_MEASURE_VERITY => unsafe { granfs_ioctl_measure_verity(inode, gsb, arg) },
        // SAFETY: validated file/inode/gsb pointers inside TX ioctl handlers.
        GRANFS_IOC_TX_BEGIN => unsafe { granfs_ioctl_tx_begin(file, inode, gsb, arg) },
        GRANFS_IOC_TX_COMMIT => unsafe { granfs_ioctl_tx_commit(file, inode, gsb, arg) },
        GRANFS_IOC_TX_ABORT => unsafe { granfs_ioctl_tx_abort(inode, gsb) },
        GRANFS_IOC_TX_UNLINK => unsafe { granfs_ioctl_tx_unlink(inode, gsb, arg) },
        GRANFS_IOC_PACK_HOT => unsafe { granfs_ioctl_pack_hot(file, inode, gsb, arg) },
        _ => ENOTTY.to_errno() as c_long,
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
        let ephem_inos = gsb.ephemeral_inode_count.load(Ordering::Relaxed);
        let ephem_blks = gsb.allocator.ephemeral_blocks();
        let max_ephem = gsb.max_ephemeral_inodes.load(Ordering::Relaxed);
        let auto_on = gsb.auto_snap_enabled.load(Ordering::Acquire);
        let auto_s = gsb.auto_snap_interval_ms.load(Ordering::Acquire) / 1000;
        let snaps_cnt = gsb.active_snap_count.load(Ordering::Relaxed);
        let ds = gsb.dedup.stats();
        let hs = gsb.hot_pack_cache.stats();
        let mut msg_buf = [0u8; 1024];
        struct BufWriter<'a>(&'a mut [u8], usize);
        impl core::fmt::Write for BufWriter<'_> {
            fn write_str(&mut self, s: &str) -> core::fmt::Result {
                let b = s.as_bytes();
                let rem = self.0.len().saturating_sub(self.1);
                let take = b.len().min(rem);
                self.0[self.1..self.1 + take].copy_from_slice(&b[..take]);
                self.1 += take;
                Ok(())
            }
        }
        let written = {
            let mut w = BufWriter(&mut msg_buf, 0);
            let _ = core::fmt::Write::write_fmt(
                &mut w,
                format_args!(
                    "GRANFS (Granola Filesystem) Kernel Module v1 (iomap + inline + WAL + CoW)\nephemeral_inodes={} ephemeral_blocks={} max_ephemeral_inodes={} auto_snap={} auto_snap_interval_s={} snapshots={}\ndedup={} dedup_mb={} dedup_probes={} dedup_hits={} dedup_blocks_saved={} dedup_collisions={} dedup_dropped={}\nhot_packs={} hot_pack_prefetch_reads={} hot_pack_prefetch_hits={}\n",
                    ephem_inos, ephem_blks, max_ephem, if auto_on { "on" } else { "off" }, auto_s, snaps_cnt,
                    if ds.enabled { "on" } else { "off" }, ds.mb, ds.probes, ds.hits, ds.blocks_saved, ds.collisions, ds.dropped,
                    hs.packs_created, hs.prefetch_reads, hs.prefetch_hits
                ),
            );
            w.1
        };
        let msg = &msg_buf[..written];
        if pos >= msg.len() {
            return 0;
        }
        let n = (msg.len() - pos).min(count);
        let copied = unsafe { bindings::granfs_copy_to_iter(msg.as_ptr().add(pos).cast(), n, to) };
        unsafe { (*iocb).ki_pos += copied as i64 };
        return copied as isize;
    }

    if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
        let mut snap_tree: Option<MetaTreeRef> = None;
        unsafe { bindings::granfs_rwsem_down_read(gsb.snap_lock.get()) };
        for snap in unsafe { (*gsb.snapshots.get()).iter() } {
            if snap.id == snap_id {
                snap_tree = Some(MetaTreeRef {
                    root_block: snap.meta_root_block,
                    tree_height: snap.meta_tree_height,
                    max_gen: gsb.cur_birth_gen.load(Ordering::Acquire),
                });
                break;
            }
        }
        unsafe { bindings::granfs_rwsem_up_read(gsb.snap_lock.get()) };

        let Some(stree) = snap_tree else {
            return ENOENT.to_errno() as isize;
        };
        let ctx = gsb.verify_ctx();
        let Ok(Some(mi)) = snap_get_inode_attr(&gsb.metacache, gsb.bdev, &ctx, stree, orig_ino)
        else {
            return ENOENT.to_errno() as isize;
        };
        if (pos as u64) >= mi.size {
            return 0;
        }
        let want = ((mi.size - pos as u64) as usize).min(count);
        let is_inline = (mi.inline_flags & ondisk_btree::INODE_FLAG_INLINE) != 0;
        let Ok((inline_opt, extents)) =
            snap_read_inline_or_extents(&gsb.metacache, gsb.bdev, &ctx, stree, orig_ino, is_inline)
        else {
            return EIO.to_errno() as isize;
        };

        if let Some(idata) = inline_opt {
            let avail = idata.len().saturating_sub(pos).min(want);
            if avail == 0 {
                return 0;
            }
            let c = unsafe {
                bindings::granfs_copy_to_iter(idata.as_slice()[pos..].as_ptr().cast(), avail, to)
            };
            unsafe { (*iocb).ki_pos += c as i64 };
            return if c == 0 { EFAULT.to_errno() as isize } else { c as isize };
        }
        if let Some((_, ext)) = extents.find_covering(pos as u64) {
            let rel = (pos as u64 - ext.logical_offset) as usize;
            let take = ((ext.logical_len as usize) - rel).min(want).min(65536);
            let blk_off = rel / BLOCK_SIZE_USIZE;
            let inner = rel % BLOCK_SIZE_USIZE;
            let nblks = (inner + take + BLOCK_SIZE_USIZE - 1) / BLOCK_SIZE_USIZE;
            let Ok(mut buf) = VmallocBuf::new_zeroed(nblks * BLOCK_SIZE_USIZE) else {
                return ENOMEM.to_errno() as isize;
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
                bindings::granfs_copy_to_iter(buf.as_ptr().add(inner).cast(), take, to)
            };
            unsafe { (*iocb).ki_pos += c as i64 };
            return if c == 0 && take > 0 { EFAULT.to_errno() as isize } else { c as isize };
        }
        // Sparse hole inside snapshot regular file: copy zeroes!
        let take = want.min(65536);
        let Ok(zbuf) = VmallocBuf::new_zeroed(take) else {
            return ENOMEM.to_errno() as isize;
        };
        let c = unsafe { bindings::granfs_copy_to_iter(zbuf.as_ptr().cast(), take, to) };
        unsafe { (*iocb).ki_pos += c as i64 };
        return if c == 0 && take > 0 { EFAULT.to_errno() as isize } else { c as isize };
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
        return EROFS.to_errno() as isize;
    }
    // Defense-in-depth: require CAP_SYS_ADMIN and a read-write mount for `.granfs/ctl`!
    if !unsafe { bindings::granfs_capable_sys_admin() } {
        return EPERM.to_errno() as isize;
    }
    if unsafe { bindings::granfs_sb_rdonly(sb) } {
        return EROFS.to_errno() as isize;
    }
    let gsb = unsafe { get_gsb(sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno() as isize;
    }
    let count = unsafe { bindings::granfs_iov_iter_count(from) }.min(512);
    let mut buf = [0u8; 512];
    let copied = unsafe { bindings::granfs_copy_from_iter(buf.as_mut_ptr().cast(), count, from) };
    let Ok(cmd) = core::str::from_utf8(&buf[..copied]) else {
        return EINVAL.to_errno() as isize;
    };
    let mut parts = cmd.trim().split_whitespace();
    let res = match (parts.next(), parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some("snapshot"), Some("create"), Some(name), None, None) => {
            gsb.create_snapshot(name.as_bytes())
        }
        (Some("snapshot"), Some("delete"), Some(name), None, None) => {
            gsb.delete_snapshot(name.as_bytes())
        }
        (Some("checkpoint"), None, None, None, None) => gsb.write_checkpoint(),
        (Some("ephemeral"), Some(rel_path), opt_mode, None, None) => {
            let enable = match opt_mode {
                None | Some("on") | Some("1") | Some("true") => Some(true),
                Some("off") | Some("0") | Some("false") => Some(false),
                _ => None,
            };
            if let Some(en) = enable {
                unsafe { granfs_ctl_set_ephemeral(sb, gsb, rel_path.as_bytes(), en) }
            } else {
                Err(EINVAL)
            }
        }
        (Some("auto-snap"), Some("on"), opt_secs, None, None) => {
            let interval_ms = match opt_secs {
                None => DEFAULT_AUTO_SNAP_INTERVAL_MS,
                Some(s) => match s.parse::<u64>() {
                    Ok(v) if v >= 1 && v <= 86400 => v * 1000,
                    _ => return EINVAL.to_errno() as isize,
                },
            };
            gsb.auto_snap_interval_ms.store(interval_ms, Ordering::Release);
            gsb.auto_snap_enabled.store(true, Ordering::Release);
            unsafe {
                let _ = bindings::granfs_cancel_delayed_work_sync(gsb.auto_snap_work.dwork.get());
                bindings::granfs_schedule_delayed_work(
                    gsb.auto_snap_work.dwork.get(),
                    interval_ms as c_ulong,
                );
            }
            Ok(())
        }
        (Some("auto-snap"), Some("off"), None, None, None) => {
            gsb.auto_snap_enabled.store(false, Ordering::Release);
            unsafe {
                let _ = bindings::granfs_cancel_delayed_work_sync(gsb.auto_snap_work.dwork.get());
            }
            Ok(())
        }
        (Some("auto-snap"), Some("trigger"), None, None, None) => gsb.run_auto_snap_once(true),
        (Some("dedup"), Some(mode_arg), None, None, None) => {
            let gsb_ptr = (gsb as *const GranfsSb) as usize;
            match mode_arg {
                "off" | "0" => {
                    gsb.dedup_wanted_mb.store(0, Ordering::Release);
                    gsb.dedup.configure(None, gsb_ptr)
                }
                "on" | "opportunistic" => {
                    gsb.dedup_wanted_mb.store(DEDUP_DEFAULT_MB, Ordering::Release);
                    gsb.dedup.configure(Some(DEDUP_DEFAULT_MB), gsb_ptr)
                }
                s => match s.parse::<u32>() {
                    Ok(mb) if is_valid_dedup_mb(mb) => {
                        gsb.dedup_wanted_mb.store(mb, Ordering::Release);
                        gsb.dedup.configure(Some(mb), gsb_ptr)
                    }
                    _ => Err(EINVAL),
                },
            }
        }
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
    let gsb = unsafe { get_gsb(sb) };
    if gsb.is_shutdown() {
        return unsafe { bindings::granfs_err_ptr(EIO.to_errno() as c_long).cast() };
    }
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
        let mut snap_tree: Option<MetaTreeRef> = None;
        unsafe {
            bindings::granfs_rwsem_down_read(gsb.snap_lock.get());
            for snap in (*gsb.snapshots.get()).iter() {
                if snap.id == snap_id {
                    snap_tree = Some(MetaTreeRef {
                        root_block: snap.meta_root_block,
                        tree_height: snap.meta_tree_height,
                        max_gen: gsb.cur_birth_gen.load(Ordering::Acquire),
                    });
                    break;
                }
            }
            bindings::granfs_rwsem_up_read(gsb.snap_lock.get());
        }
        if let Some(stree) = snap_tree {
            let ctx = gsb.verify_ctx();
            match snap_lookup_dir(&gsb.metacache, gsb.bdev, &ctx, stree, orig_dir, name) {
                Ok(Some((c, _))) => {
                    let v = unsafe { granfs_iget(sb, encode_snap_ino(snap_id, c)) };
                    return unsafe { bindings::d_splice_alias(v, dentry) };
                }
                Ok(None) => {}
                Err(e) => return unsafe { bindings::granfs_err_ptr(e.to_errno() as c_long).cast() },
            }
        }
        unsafe { bindings::d_add(dentry, ptr::null_mut()) };
        return ptr::null_mut();
    }

    let gi = unsafe { get_gi(dir) };
    let child_ino = match lookup_dir_entry_v3(
        &gsb.metacache,
        gsb.bdev,
        &gsb.verify_ctx(),
        gsb.meta_tree_ref(),
        gi,
        name,
    ) {
        Ok(v) => v,
        Err(e) => return unsafe { bindings::granfs_err_ptr(e.to_errno() as c_long).cast() },
    };
    if let Some(cino) = child_ino {
        let child = unsafe { granfs_iget(sb, cino) };
        return unsafe { bindings::d_splice_alias(child, dentry) };
    }
    unsafe { bindings::d_add(dentry, ptr::null_mut()) };
    ptr::null_mut()
}

fn set_dir_ephemeral(
    gsb: &GranfsSb,
    inode: *mut bindings::inode,
    gi: &GranfsInode,
    enable: bool,
) -> Result {
    let mode = gi.read(|m| m.mode);
    if (mode & (bindings::S_IFMT as u32)) != (bindings::S_IFDIR as u32) {
        return Err(Error::from_errno(-(bindings::ENOTDIR as c_int)));
    }
    if gi.ino == ROOT_INO {
        return Err(EINVAL);
    }
    if gi.is_ephemeral_child() || gi.is_tx_staged() {
        return Err(EINVAL);
    }
    if enable {
        if gi.is_ephemeral_root() {
            return Ok(());
        }
        if dir_has_any_entry_v3(
            &gsb.metacache,
            gsb.bdev,
            &gsb.verify_ctx(),
            gsb.meta_tree_ref(),
            gi,
        )? {
            return Err(Error::from_errno(-(bindings::ENOTEMPTY as c_int)));
        }
    } else {
        if !gi.is_ephemeral_root() {
            return Ok(());
        }
        if !gi.read(|m| m.dir.is_empty()) {
            return Err(Error::from_errno(-(bindings::ENOTEMPTY as c_int)));
        }
    }

    let q = gsb.begin_mutation()?;
    let res = (|| -> Result {
        // Re-check emptiness inside mutation window.
        if enable {
            if dir_has_any_entry_v3(
                &gsb.metacache,
                gsb.bdev,
                &gsb.verify_ctx(),
                gsb.meta_tree_ref(),
                gi,
            )? {
                return Err(Error::from_errno(-(bindings::ENOTEMPTY as c_int)));
            }
        } else if !gi.read(|m| m.dir.is_empty()) {
            return Err(Error::from_errno(-(bindings::ENOTEMPTY as c_int)));
        }

        let now = Timestamp::now();
        let (prev_flags, next_flags, prev_ctime) = gi.write(|m| {
            let pf = m.fs_flags;
            let pc = m.ctime;
            if enable {
                m.fs_flags |= INODE_F_EPHEMERAL;
                m.dir = inode::FastDir::new();
                m.dir_deltas.clear();
                m.dir_entry_count = 0;
            } else {
                m.fs_flags &= !INODE_F_EPHEMERAL;
            }
            m.ctime = now;
            (pf, m.fs_flags, pc)
        });
        let w_seq = gsb.wal.append(WalOp::SetFlags {
            ino: gi.ino,
            fs_flags: next_flags,
            mtime: now,
        });
        match w_seq {
            Ok(seq) => {
                if enable {
                    gi.dir_loaded.store(true, Ordering::Release);
                    gi.ephemeral_state.store(EPHEM_ROOT, Ordering::Release);
                } else {
                    gi.ephemeral_state.store(EPHEM_DURABLE, Ordering::Release);
                }
                unsafe { bindings::granfs_inode_touch_ctime(inode) };
                gsb.mark_dirty(gi, DIRTY_ATTR, seq);
                Ok(())
            }
            Err(e) => {
                gi.write(|m| {
                    m.fs_flags = prev_flags;
                    m.ctime = prev_ctime;
                });
                Err(e)
            }
        }
    })();
    let fin = gsb.finish_mutation(q);
    res.and(fin)
}

unsafe fn granfs_ctl_set_ephemeral(
    sb: *mut bindings::super_block,
    gsb: &GranfsSb,
    rel_path: &[u8],
    enable: bool,
) -> Result {
    let trimmed = core::str::from_utf8(rel_path)
        .map_err(|_| EINVAL)?
        .trim_matches('/');
    if trimmed.is_empty() {
        return Err(EINVAL);
    }
    let mut cur_ino = ROOT_INO;
    for comp_str in trimmed.split('/') {
        if comp_str.is_empty() || comp_str == "." {
            continue;
        }
        if comp_str == ".." {
            return Err(EINVAL);
        }
        let comp = comp_str.as_bytes();
        validate_name(comp)?;
        let cur_vfs = unsafe { granfs_iget(sb, cur_ino) };
        if unsafe { bindings::granfs_is_err(cur_vfs.cast()) } {
            let rc = unsafe { bindings::granfs_ptr_err(cur_vfs.cast()) as c_int };
            return Err(Error::from_errno(rc));
        }
        let cur_gi = unsafe { get_gi(cur_vfs) };
        let is_dir = (cur_gi.read(|m| m.mode) & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32);
        if !is_dir {
            unsafe { bindings::iput(cur_vfs) };
            return Err(Error::from_errno(-(bindings::ENOTDIR as c_int)));
        }
        unsafe { bindings::granfs_inode_lock_shared(cur_vfs) };
        let next = lookup_dir_entry_v3(
            &gsb.metacache,
            gsb.bdev,
            &gsb.verify_ctx(),
            gsb.meta_tree_ref(),
            cur_gi,
            comp,
        );
        unsafe {
            bindings::granfs_inode_unlock_shared(cur_vfs);
            bindings::iput(cur_vfs);
        }
        cur_ino = match next? {
            Some(cino) => cino,
            None => return Err(ENOENT),
        };
    }
    let target_vfs = unsafe { granfs_iget(sb, cur_ino) };
    if unsafe { bindings::granfs_is_err(target_vfs.cast()) } {
        let rc = unsafe { bindings::granfs_ptr_err(target_vfs.cast()) as c_int };
        return Err(Error::from_errno(rc));
    }
    let target_gi = unsafe { get_gi(target_vfs) };
    unsafe { bindings::granfs_inode_lock(target_vfs) };
    let res = set_dir_ephemeral(gsb, target_vfs, target_gi, enable);
    unsafe {
        bindings::granfs_inode_unlock(target_vfs);
        bindings::iput(target_vfs);
    }
    res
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
    let is_ephem = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let is_non_wal = is_ephem || is_tx;
    if !is_non_wal {
        gsb.ensure_gi_xattrs_loaded(gi)?;
    }
    let seq = gi.write(|m| -> Result<u64> {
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
        if is_non_wal {
            return Ok(0);
        }
        let seq = gsb
            .wal
            .append(WalOp::SetXattr {
                ino: gi.ino,
                name: full_name,
                value: val_slice,
            })
            .unwrap_or(0);
        Ok(seq)
    })?;
    if !is_non_wal {
        gsb.mark_dirty(gi, DIRTY_XATTR, seq);
    }
    Ok(())
}

fn granfs_remove_inode_xattr(gsb: &GranfsSb, gi: &GranfsInode, full_name: &[u8]) {
    let is_ephem = gi.is_ephemeral_child() || gi.is_tx_staged();
    if !is_ephem && gsb.ensure_gi_xattrs_loaded(gi).is_err() {
        return;
    }
    let removed = gi.write(|m| {
        if let Some(pos) = m.xattrs.iter().position(|xa| xa.name.as_slice() == full_name) {
            let _ = m.xattrs.remove(pos);
            true
        } else {
            false
        }
    });
    if removed && !is_ephem {
        if let Ok(seq) = gsb.wal.append(WalOp::RemoveXattr {
            ino: gi.ino,
            name: full_name,
        }) {
            gsb.mark_dirty(gi, DIRTY_XATTR, seq);
        } else {
            gsb.mark_dirty(gi, DIRTY_XATTR, 0);
        }
    }
}

fn dir_meta_insert(
    dir_gi: &GranfsInode,
    m: &mut inode::InodeMeta,
    name: &[u8],
    child_ino: u64,
    dtype: u8,
) -> Result<(usize, Option<(u64, u8)>)> {
    let prev_deltas = m.dir_deltas.len();
    let seq = m.dir.next_seq;
    let is_ephem = dir_gi.is_ephemeral() || dir_gi.is_tx_staged();
    if !is_ephem {
        let mut nv = KVec::with_capacity(name.len(), GFP_KERNEL)?;
        nv.extend_from_slice(name, GFP_KERNEL)?;
        m.dir_deltas.push(
            DirDelta::Insert {
                hash: inode::fnv1a_hash(name),
                name: nv,
                child_ino,
                d_type: dtype,
                dir_seq: seq,
            },
            GFP_KERNEL,
        )?;
    }
    if is_ephem || dir_gi.dir_loaded.load(Ordering::Acquire) {
        let old = match m.dir.insert_with_seq(name, child_ino, dtype, seq) {
            Ok(v) => v,
            Err(e) => {
                m.dir_deltas.truncate(prev_deltas);
                return Err(e);
            }
        };
        m.dir_entry_count = m.dir.count as u64;
        Ok((prev_deltas, old.map(|o| (o, dtype))))
    } else {
        m.dir.next_seq = seq.saturating_add(1);
        m.dir_entry_count = m.dir_entry_count.saturating_add(1);
        Ok((prev_deltas, None))
    }
}

fn dir_meta_remove(
    dir_gi: &GranfsInode,
    m: &mut inode::InodeMeta,
    name: &[u8],
) -> Result<(usize, u64)> {
    let prev_deltas = m.dir_deltas.len();
    let is_ephem = dir_gi.is_ephemeral() || dir_gi.is_tx_staged();
    let mut nv = if !is_ephem {
        let mut v = KVec::with_capacity(name.len(), GFP_KERNEL)?;
        v.extend_from_slice(name, GFP_KERNEL)?;
        Some(v)
    } else {
        None
    };
    let seq = if is_ephem || dir_gi.dir_loaded.load(Ordering::Acquire) {
        let Some((_ino, s)) = m.dir.remove_with_seq(name) else {
            return Err(ENOENT);
        };
        m.dir_entry_count = m.dir.count as u64;
        s
    } else {
        m.dir_entry_count = m.dir_entry_count.saturating_sub(1);
        0
    };
    if let Some(nv_vec) = nv.take() {
        m.dir_deltas.push(
            DirDelta::Remove {
                hash: inode::fnv1a_hash(name),
                name: nv_vec,
                dir_seq: seq,
            },
            GFP_KERNEL,
        )?;
    }
    Ok((prev_deltas, seq))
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
    let parent_ephem = dir_gi.is_ephemeral();
    let parent_tx_id = dir_gi.tx_id.load(Ordering::Acquire);
    let parent_tx = parent_tx_id != 0;
    let tx_ptr_opt = if parent_tx {
        let Some(tp) = gsb.tx_table.get(parent_tx_id) else {
            return Err(estale_err());
        };
        // SAFETY: `tp` is refcounted by `tx_table.get`.
        let open_ok = unsafe { (*tp).is_open() };
        if !open_ok {
            unsafe { TxTable::put(tp) };
            return Err(estale_err());
        }
        Some(tp)
    } else {
        None
    };
    let q = if parent_ephem || parent_tx {
        if parent_ephem {
            if let Err(e) = gsb.check_ephemeral_inode_limit() {
                return Err(e);
            }
        } else if let Some(tp) = tx_ptr_opt {
            if let Err(e) = unsafe { (*tp).try_reserve_inode() } {
                unsafe { TxTable::put(tp) };
                return Err(e);
            }
        }
        None
    } else {
        if let Err(e) = gsb.check_inode_limit() {
            return Err(e);
        }
        if gsb.next_ino.load(Ordering::Relaxed) > format::MAX_REAL_INO {
            return Err(ENOSPC);
        }
        let need_blks = sym_target.map_or(1u64, |t| {
            ((t.len() as u64) / (ondisk_btree::SYMLINK_CHUNK_MAX as u64)).saturating_add(1)
        });
        if !gsb.ensure_space_for_meta_or_data(need_blks) {
            return Err(ENOSPC);
        }
        Some(gsb.begin_mutation()?)
    };
    struct TxInodeSlotGuard {
        tp: *mut TxState,
        active: bool,
    }
    impl Drop for TxInodeSlotGuard {
        fn drop(&mut self) {
            if self.active && !self.tp.is_null() {
                // SAFETY: guard owns the reserved slot and `tx_table.get` ref until disarmed.
                unsafe {
                    (*self.tp).release_inode_slot();
                    TxTable::put(self.tp);
                }
            }
        }
    }
    let mut tx_slot_guard = TxInodeSlotGuard {
        tp: tx_ptr_opt.unwrap_or(ptr::null_mut()),
        active: tx_ptr_opt.is_some(),
    };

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

    let ino = if parent_ephem {
        match gsb.alloc_ephem_ino() {
            Ok(i) => i,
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
        }
    } else {
        gsb.alloc_ino()
    };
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
    if let Some(tp) = tx_ptr_opt {
        if let Err(e) = unsafe { (*tp).record_staged_ino(ino) } {
            unsafe {
                GranfsInode::dec_ref(child_gi);
                if !default_acl.is_null() {
                    bindings::granfs_posix_acl_release(default_acl);
                }
                if !access_acl.is_null() {
                    bindings::granfs_posix_acl_release(access_acl);
                }
            }
            return Err(e);
        }
        unsafe {
            (*child_gi).tx_id.store(parent_tx_id, Ordering::Release);
            (*child_gi).dir_loaded.store(true, Ordering::Release);
            (*child_gi).xattrs_loaded.store(true, Ordering::Release);
            (*child_gi).crcs_loaded.store(true, Ordering::Release);
            TxTable::put(tp);
        }
        tx_slot_guard.active = false;
    } else if parent_ephem {
        unsafe {
            (*child_gi).ephemeral_state.store(EPHEM_CHILD, Ordering::Release);
            (*child_gi).dir_loaded.store(true, Ordering::Release);
            (*child_gi).xattrs_loaded.store(true, Ordering::Release);
            (*child_gi).crcs_loaded.store(true, Ordering::Release);
        }
    }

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
        populate_vfs_inode(sb, vfs_child, child_gi);
        bindings::granfs_inode_init_owner(idmap, vfs_child, dir, mode);
        bindings::granfs_inode_init_ts(vfs_child);
        // Sync effective mode (setgid inheritance), uid/gid, and VFS timestamps back to child_gi.
        let effective_mode = (*vfs_child).i_mode as u32;
        let effective_uid = bindings::granfs_inode_uid(vfs_child);
        let effective_gid = bindings::granfs_inode_gid(vfs_child);
        let (mut asec, mut ansec) = (0i64, 0u32);
        let (mut msec, mut mnsec) = (0i64, 0u32);
        let (mut csec, mut cnsec) = (0i64, 0u32);
        bindings::granfs_inode_get_atime(vfs_child, &mut asec, &mut ansec);
        bindings::granfs_inode_get_mtime(vfs_child, &mut msec, &mut mnsec);
        bindings::granfs_inode_get_ctime(vfs_child, &mut csec, &mut cnsec);
        (*child_gi).write(|m| {
            m.mode = effective_mode;
            m.uid = effective_uid;
            m.gid = effective_gid;
            if parent_ephem {
                m.fs_flags |= INODE_F_EPHEMERAL;
            }
            m.atime = Timestamp { sec: asec, nsec: ansec };
            m.mtime = Timestamp { sec: msec, nsec: mnsec };
            m.ctime = Timestamp { sec: csec, nsec: cnsec };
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
        let (final_mode, final_uid, final_gid, ts_now) = unsafe {
            (*child_gi).write(|m| m.nlink = 0);
            (
                (*vfs_child).i_mode as u32,
                bindings::granfs_inode_uid(vfs_child),
                bindings::granfs_inode_gid(vfs_child),
                (*child_gi).read(|m| m.mtime),
            )
        };
        // Emit CreateSpecial BEFORE any ACL/security xattr WAL records so replay finds the inode!
        // Leave VFS `i_nlink = 1` until `d_tmpfile` succeeds because `d_tmpfile` calls `drop_nlink`.
        if !parent_ephem && !parent_tx {
            if let Err(e) = gsb.wal.append(WalOp::CreateSpecial {
                ino,
                mode: final_mode,
                uid: final_uid,
                gid: final_gid,
                nlink: 0,
                rdev,
                mtime: ts_now,
            }) {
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
                if let Some(qg) = q {
                    let _ = gsb.finish_mutation(qg);
                }
                return Err(e);
            }
            gsb.live_inode_count.fetch_add(1, Ordering::Relaxed);
            gsb.orphan_count.fetch_add(1, Ordering::Relaxed);
            unsafe {
                gsb.mark_dirty(
                    &*child_gi,
                    DIRTY_NEW | DIRTY_ATTR | DIRTY_ORPHAN | DIRTY_INLINE,
                    gsb.wal.current_seq(),
                );
            }
        } else if parent_ephem {
            gsb.ephemeral_inode_count.fetch_add(1, Ordering::Relaxed);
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
            let _ = bindings::granfs_security_inode_init_security(
                vfs_child,
                dir,
                dentry,
                Some(granfs_initxattrs_cb),
                ptr::null_mut(),
            );
            bindings::granfs_d_tmpfile(tf, vfs_child);
            GranfsInode::dec_ref(child_gi);
        }
        if let Some(qg) = q {
            let _ = gsb.finish_mutation(qg);
        }
        return Ok(());
    }

    let dtype = GranfsInode::mode_to_dtype(mode as u32);
    let now = Timestamp::now();
    let exists_on_disk = if !parent_ephem && !parent_tx && !dir_gi.dir_loaded.load(Ordering::Acquire) {
        lookup_dir_entry_v3(
            &gsb.metacache,
            gsb.bdev,
            &gsb.verify_ctx(),
            gsb.meta_tree_ref(),
            dir_gi,
            name,
        )?
        .is_some()
    } else {
        false
    };
    let dir_res = if exists_on_disk {
        Err(EEXIST)
    } else {
        dir_gi.write(
            |m| -> Result<(usize, (u32, Timestamp, Timestamp), (u32, u32, u32, u32, u64))> {
                if (parent_ephem || parent_tx || dir_gi.dir_loaded.load(Ordering::Acquire))
                    && m.dir.lookup(name).is_some()
                {
                    return Err(EEXIST);
                }
                let prev = (m.nlink, m.mtime, m.ctime);
                let (prev_deltas, _) = dir_meta_insert(dir_gi, m, name, ino, dtype)?;
                if is_dir {
                    m.nlink += 1;
                }
                m.mtime = now;
                m.ctime = now;
                Ok((prev_deltas, prev, (m.mode, m.uid, m.gid, m.nlink, m.size)))
            },
        )
    };

    let (prev_deltas, dir_prev, dir_attr) = match dir_res {
        Ok(v) => v,
        Err(e) => {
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
            if let Some(qg) = q {
                let _ = gsb.finish_mutation(qg);
            }
            return Err(e);
        }
    };

    let final_mode = unsafe { (*vfs_child).i_mode as u32 };
    let final_uid = unsafe { bindings::granfs_inode_uid(vfs_child) };
    let final_gid = unsafe { bindings::granfs_inode_gid(vfs_child) };
    let child_ts = unsafe { (*child_gi).read(|m| m.mtime) };
    let wal_res = if parent_ephem || parent_tx {
        Ok(0u64)
    } else if rdev != 0 {
        gsb.wal.append_batch(&[
            WalOp::CreateSpecial {
                ino,
                mode: final_mode,
                uid: final_uid,
                gid: final_gid,
                nlink: init_nlink,
                rdev,
                mtime: child_ts,
            },
            WalOp::DirInsert {
                dir_ino: dir_gi.ino,
                name,
                child_ino: ino,
                mtime: now,
            },
        ])
    } else if let Some(target) = sym_target {
        gsb.wal.append_batch(&[
            WalOp::CreateInode {
                ino,
                mode: final_mode,
                uid: final_uid,
                gid: final_gid,
                nlink: init_nlink,
                size: target.len() as u64,
                mtime: child_ts,
            },
            WalOp::SetSymlink { ino, target },
            WalOp::DirInsert {
                dir_ino: dir_gi.ino,
                name,
                child_ino: ino,
                mtime: now,
            },
        ])
    } else if is_dir {
        gsb.wal.append_batch(&[
            WalOp::CreateInode {
                ino,
                mode: final_mode,
                uid: final_uid,
                gid: final_gid,
                nlink: init_nlink,
                size: 0,
                mtime: child_ts,
            },
            WalOp::DirInsert {
                dir_ino: dir_gi.ino,
                name,
                child_ino: ino,
                mtime: now,
            },
            WalOp::UpdateAttr {
                ino: dir_gi.ino,
                mode: dir_attr.0,
                uid: dir_attr.1,
                gid: dir_attr.2,
                nlink: dir_attr.3,
                size: dir_attr.4,
                mtime: now,
            },
        ])
    } else {
        gsb.wal.append_batch(&[
            WalOp::CreateInode {
                ino,
                mode: final_mode,
                uid: final_uid,
                gid: final_gid,
                nlink: init_nlink,
                size: 0,
                mtime: child_ts,
            },
            WalOp::DirInsert {
                dir_ino: dir_gi.ino,
                name,
                child_ino: ino,
                mtime: now,
            },
        ])
    };
    if let Err(e) = wal_res {
        dir_gi.write(|m| {
            m.dir_deltas.truncate(prev_deltas);
            if parent_ephem || dir_gi.dir_loaded.load(Ordering::Acquire) {
                m.dir.remove(name);
            }
            m.nlink = dir_prev.0;
            m.mtime = dir_prev.1;
            m.ctime = dir_prev.2;
        });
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
        if let Some(qg) = q {
            let _ = gsb.finish_mutation(qg);
        }
        return Err(e);
    }

    if !parent_ephem && !parent_tx {
        let wal_seq = gsb.wal.current_seq();
        gsb.live_inode_count.fetch_add(1, Ordering::Relaxed);
        let mut cflags = DIRTY_NEW | DIRTY_ATTR;
        if sym_target.is_some() {
            cflags |= DIRTY_SYMLINK;
        } else if !is_dir && rdev == 0 {
            cflags |= DIRTY_INLINE;
        }
        unsafe { gsb.mark_dirty(&*child_gi, cflags, wal_seq) };
        gsb.mark_dirty(
            dir_gi,
            DIRTY_DIR | if is_dir { DIRTY_ATTR } else { 0 },
            wal_seq,
        );
        gsb.bump_dir_tx_gen(dir_gi);
    } else if parent_ephem {
        gsb.ephemeral_inode_count.fetch_add(1, Ordering::Relaxed);
    }

    unsafe {
        if is_dir {
            bindings::granfs_inc_nlink(dir);
        }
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
        set_vfs_mtime_ctime_exact(dir, now);
        bindings::d_instantiate(dentry, vfs_child);
    }

    if let Some(qg) = q {
        let _ = gsb.finish_mutation(qg);
    }
    Ok(())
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
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        if let Some((snap_id, orig_ino)) = decode_snap_ino(unsafe { (*inode).i_ino as u64 }) {
            let mut snap_tree: Option<MetaTreeRef> = None;
            unsafe {
                bindings::granfs_rwsem_down_read(gsb.snap_lock.get());
                for snap in (*gsb.snapshots.get()).iter() {
                    if snap.id == snap_id {
                        snap_tree = Some(MetaTreeRef {
                            root_block: snap.meta_root_block,
                            tree_height: snap.meta_tree_height,
                            max_gen: gsb.cur_birth_gen.load(Ordering::Acquire),
                        });
                        break;
                    }
                }
                bindings::granfs_rwsem_up_read(gsb.snap_lock.get());
            }
            if let Some(stree) = snap_tree {
                let Ok(sym) =
                    snap_read_symlink(&gsb.metacache, gsb.bdev, &gsb.verify_ctx(), stree, orig_ino)
                else {
                    return unsafe { bindings::granfs_err_ptr(EIO.to_errno() as c_long).cast() };
                };
                if sym.is_empty() {
                    return cstr_ptr(c"");
                }
                let len = sym.len();
                let buf = unsafe { bindings::granfs_kmalloc(len + 1) } as *mut u8;
                if buf.is_null() {
                    return unsafe { bindings::granfs_err_ptr(ENOMEM.to_errno() as c_long).cast() };
                }
                unsafe {
                    ptr::copy_nonoverlapping(sym.as_ptr(), buf, len);
                    *buf.add(len) = 0;
                    (*done).fn_ = Some(granfs_free_link);
                    (*done).arg = buf.cast();
                }
                return buf.cast();
            }
        }
        return unsafe { bindings::granfs_err_ptr(ENOENT.to_errno() as c_long).cast() };
    }
    let gi = unsafe { get_gi(inode) };
    gi.read(|m| {
        if m.symlink.is_empty() {
            return cstr_ptr(c"");
        }
        let len = m.symlink.len();
        let buf = unsafe { bindings::granfs_kmalloc(len + 1) } as *mut u8;
        if buf.is_null() {
            return unsafe { bindings::granfs_err_ptr(ENOMEM.to_errno() as c_long).cast() };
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
    if target_gi.is_ephemeral() != dir_gi.is_ephemeral()
        || target_gi.tx_id.load(Ordering::Acquire) != dir_gi.tx_id.load(Ordering::Acquire)
    {
        return -(bindings::EXDEV as c_int);
    }
    let is_ephem = dir_gi.is_ephemeral() || dir_gi.is_tx_staged();
    let name = unsafe { dentry_name_slice(dentry) };
    if validate_name(name).is_err() {
        return EINVAL.to_errno();
    }
    let q = if is_ephem {
        None
    } else {
        if !gsb.ensure_space_for_meta_or_data(1) {
            return ENOSPC.to_errno();
        }
        match gsb.begin_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
    };
    let dtype = GranfsInode::mode_to_dtype(unsafe { (*target).i_mode as u32 });

    let now = Timestamp::now();
    let exists_on_disk = if !is_ephem && !dir_gi.dir_loaded.load(Ordering::Acquire) {
        match lookup_dir_entry_v3(
            &gsb.metacache,
            gsb.bdev,
            &gsb.verify_ctx(),
            gsb.meta_tree_ref(),
            dir_gi,
            name,
        ) {
            Ok(v) => v.is_some(),
            Err(e) => {
                if let Some(qg) = q {
                    let _ = gsb.finish_mutation(qg);
                }
                return e.to_errno();
            }
        }
    } else {
        false
    };
    let dir_prev = if exists_on_disk {
        Err(EEXIST)
    } else {
        dir_gi.write(|m| -> Result<(usize, Timestamp, Timestamp)> {
            if (is_ephem || dir_gi.dir_loaded.load(Ordering::Acquire)) && m.dir.lookup(name).is_some() {
                return Err(EEXIST);
            }
            let prev = (m.mtime, m.ctime);
            let (prev_deltas, _) = dir_meta_insert(dir_gi, m, name, target_gi.ino, dtype)?;
            m.mtime = now;
            m.ctime = now;
            Ok((prev_deltas, prev.0, prev.1))
        })
    };

    let res: Result = match dir_prev {
        Err(e) => Err(e),
        Ok((prev_deltas, prev_dm, prev_dc)) => {
            let (t_mode, t_uid, t_gid, t_nlink, t_size, t_atime, t_mtime, prev_tc) =
                target_gi.write(|m| {
                    let oc = m.ctime;
                    m.nlink += 1;
                    m.ctime = now;
                    (m.mode, m.uid, m.gid, m.nlink, m.size, m.atime, m.mtime, oc)
                });
            let wal_r = if is_ephem {
                Ok(())
            } else {
                gsb.wal
                    .append_batch(&[
                        WalOp::UpdateAttr {
                            ino: target_gi.ino,
                            mode: t_mode,
                            uid: t_uid,
                            gid: t_gid,
                            nlink: t_nlink,
                            size: t_size,
                            mtime: t_mtime,
                        },
                        WalOp::SetTimes {
                            ino: target_gi.ino,
                            atime: t_atime,
                            mtime: t_mtime,
                            ctime: now,
                        },
                        WalOp::DirInsert {
                            dir_ino: dir_gi.ino,
                            name,
                            child_ino: target_gi.ino,
                            mtime: now,
                        },
                    ])
                    .map(|_| ())
            };
            if let Err(e) = wal_r {
                dir_gi.write(|m| {
                    m.dir_deltas.truncate(prev_deltas);
                    if is_ephem || dir_gi.dir_loaded.load(Ordering::Acquire) {
                        m.dir.remove(name);
                    }
                    m.mtime = prev_dm;
                    m.ctime = prev_dc;
                });
                target_gi.write(|m| {
                    m.nlink = m.nlink.saturating_sub(1);
                    m.ctime = prev_tc;
                });
                Err(e)
            } else {
                if !is_ephem {
                    let seq = gsb.wal.current_seq();
                    gsb.mark_dirty(dir_gi, DIRTY_DIR | DIRTY_ATTR, seq);
                    gsb.mark_dirty(target_gi, DIRTY_ATTR, seq);
                    gsb.bump_dir_tx_gen(dir_gi);
                }
                unsafe {
                    bindings::granfs_inc_nlink(target);
                    bindings::ihold(target);
                    bindings::granfs_inode_touch_ctime(target);
                    set_vfs_mtime_ctime_exact(dir, now);
                    bindings::d_instantiate(dentry, target);
                }
                let _ = unsafe { sync_vfs_times_to_gi(target, target_gi) };
                Ok(())
            }
        }
    };
    if let Some(qg) = q {
        let _ = gsb.finish_mutation(qg);
    }
    match res {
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
    let dtype = GranfsInode::mode_to_dtype(unsafe { (*child).i_mode as u32 });

    let is_ephem = child_gi.is_ephemeral_child() || child_gi.is_tx_staged();
    let q = if is_ephem {
        None
    } else {
        match gsb.begin_freeing_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
    };

    let now = Timestamp::now();
    let dir_prev = dir_gi.write(|m| -> Result<(usize, u64, Timestamp, Timestamp)> {
        let (prev_deltas, removed_seq) = dir_meta_remove(dir_gi, m, name)?;
        let prev = (m.mtime, m.ctime);
        m.mtime = now;
        m.ctime = now;
        Ok((prev_deltas, removed_seq, prev.0, prev.1))
    });
    let (prev_deltas, removed_seq, prev_dm, prev_dc) = match dir_prev {
        Ok(v) => v,
        Err(e) => {
            if let Some(qg) = q {
                let _ = gsb.finish_mutation(qg);
            }
            return e.to_errno();
        }
    };

    let (mode, uid, gid, nlink, size, c_atime, c_mtime, prev_cc) = child_gi.write(|m| {
        let oc = m.ctime;
        m.nlink = m.nlink.saturating_sub(1);
        m.ctime = now;
        (m.mode, m.uid, m.gid, m.nlink, m.size, m.atime, m.mtime, oc)
    });

    // H7: Keep `nlink == 0` unlinked inode in `gsb.shards` and mark `nlink = 0` via WAL
    // (`UpdateAttr`) so open fds remain valid until `granfs_evict_inode`, and crashes reap cleanly!
    let w_res = if is_ephem {
        Ok(0u64)
    } else {
        gsb.wal.append_batch(&[
            WalOp::DirRemove {
                dir_ino: dir_gi.ino,
                name,
                mtime: now,
            },
            WalOp::UpdateAttr {
                ino: child_gi.ino,
                mode,
                uid,
                gid,
                nlink,
                size,
                mtime: c_mtime,
            },
            WalOp::SetTimes {
                ino: child_gi.ino,
                atime: c_atime,
                mtime: c_mtime,
                ctime: now,
            },
        ])
    };
    if let Err(e) = w_res {
        dir_gi.write(|m| {
            m.dir_deltas.truncate(prev_deltas);
            if is_ephem || dir_gi.dir_loaded.load(Ordering::Acquire) {
                let _ = m.dir.insert_with_seq(name, child_gi.ino, dtype, removed_seq);
            }
            m.mtime = prev_dm;
            m.ctime = prev_dc;
        });
        child_gi.write(|m| {
            m.nlink += 1;
            m.ctime = prev_cc;
        });
        if let Some(qg) = q {
            let _ = gsb.finish_mutation(qg);
        }
        return e.to_errno();
    }
    if !is_ephem {
        let wal_seq = gsb.wal.current_seq();
        gsb.mark_dirty(dir_gi, DIRTY_DIR | DIRTY_ATTR, wal_seq);
        gsb.bump_dir_tx_gen(dir_gi);
        if nlink == 0 {
            gsb.orphan_count.fetch_add(1, Ordering::Relaxed);
            gsb.mark_dirty(child_gi, DIRTY_ATTR | DIRTY_ORPHAN, wal_seq);
        } else {
            gsb.mark_dirty(child_gi, DIRTY_ATTR, wal_seq);
        }
    }
    unsafe {
        bindings::granfs_drop_nlink(child);
        bindings::granfs_inode_touch_ctime(child);
        set_vfs_mtime_ctime_exact(dir, now);
    }
    let _ = unsafe { sync_vfs_times_to_gi(child, child_gi) };
    if let Some(qg) = q {
        let _ = gsb.finish_mutation(qg);
    }
    0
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
    let is_ephem = child_gi.is_ephemeral_child() || child_gi.is_tx_staged();
    let nonempty = if is_ephem {
        Ok(child_gi.read(|m| !m.dir.is_empty()))
    } else {
        dir_has_any_entry_v3(
            &gsb.metacache,
            gsb.bdev,
            &gsb.verify_ctx(),
            gsb.meta_tree_ref(),
            child_gi,
        )
    };
    match nonempty {
        Ok(true) => return -(bindings::ENOTEMPTY as c_int),
        Ok(false) => {}
        Err(e) => return e.to_errno(),
    }

    let q = if is_ephem {
        None
    } else {
        match gsb.begin_freeing_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
    };
    let name = unsafe { dentry_name_slice(dentry) };
    let now = Timestamp::now();
    let dir_prev = dir_gi.write(
        |m| -> Result<(usize, u64, (u32, Timestamp, Timestamp), (u32, u32, u32, u32, u64))> {
            let (prev_deltas, removed_seq) = dir_meta_remove(dir_gi, m, name)?;
            let prev = (m.nlink, m.mtime, m.ctime);
            m.nlink = m.nlink.saturating_sub(1);
            m.mtime = now;
            m.ctime = now;
            Ok((
                prev_deltas,
                removed_seq,
                prev,
                (m.mode, m.uid, m.gid, m.nlink, m.size),
            ))
        },
    );
    let (prev_deltas, removed_seq, (prev_dn, prev_dm, prev_dc), (dmode, duid, dgid, dnlink, dsize)) =
        match dir_prev {
            Ok(v) => v,
            Err(e) => {
                if let Some(qg) = q {
                    let _ = gsb.finish_mutation(qg);
                }
                return e.to_errno();
            }
        };
    let (cmode, cuid, cgid, prev_cn, csize, c_atime, c_mtime, prev_cc) = child_gi.write(|m| {
        let on = m.nlink;
        let oc = m.ctime;
        m.nlink = 0;
        m.ctime = now;
        (m.mode, m.uid, m.gid, on, m.size, m.atime, m.mtime, oc)
    });

    let w_res = if is_ephem {
        Ok(0u64)
    } else {
        gsb.wal.append_batch(&[
            WalOp::DirRemove {
                dir_ino: dir_gi.ino,
                name,
                mtime: now,
            },
            WalOp::UpdateAttr {
                ino: child_gi.ino,
                mode: cmode,
                uid: cuid,
                gid: cgid,
                nlink: 0,
                size: csize,
                mtime: c_mtime,
            },
            WalOp::SetTimes {
                ino: child_gi.ino,
                atime: c_atime,
                mtime: c_mtime,
                ctime: now,
            },
            WalOp::UpdateAttr {
                ino: dir_gi.ino,
                mode: dmode,
                uid: duid,
                gid: dgid,
                nlink: dnlink,
                size: dsize,
                mtime: now,
            },
        ])
    };
    if let Err(e) = w_res {
        dir_gi.write(|m| {
            m.dir_deltas.truncate(prev_deltas);
            if is_ephem || dir_gi.dir_loaded.load(Ordering::Acquire) {
                let _ = m.dir.insert_with_seq(
                    name,
                    child_gi.ino,
                    bindings::DT_DIR as u8,
                    removed_seq,
                );
            }
            m.nlink = prev_dn;
            m.mtime = prev_dm;
            m.ctime = prev_dc;
        });
        child_gi.write(|m| {
            m.nlink = prev_cn;
            m.ctime = prev_cc;
        });
        if let Some(qg) = q {
            let _ = gsb.finish_mutation(qg);
        }
        return e.to_errno();
    }
    if !is_ephem {
        let wal_seq = gsb.wal.current_seq();
        gsb.orphan_count.fetch_add(1, Ordering::Relaxed);
        gsb.mark_dirty(dir_gi, DIRTY_DIR | DIRTY_ATTR, wal_seq);
        gsb.mark_dirty(child_gi, DIRTY_ATTR | DIRTY_ORPHAN, wal_seq);
        gsb.bump_dir_tx_gen(dir_gi);
    }
    unsafe {
        bindings::granfs_drop_nlink(dir);
        bindings::granfs_clear_nlink(child);
        bindings::granfs_inode_set_dead(child);
        bindings::granfs_inode_touch_ctime(child);
        set_vfs_mtime_ctime_exact(dir, now);
    }
    let _ = unsafe { sync_vfs_times_to_gi(child, child_gi) };
    if let Some(qg) = q {
        let _ = gsb.finish_mutation(qg);
    }
    0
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
    if old_gi.is_ephemeral() != new_gi.is_ephemeral()
        || old_gi.tx_id.load(Ordering::Acquire) != new_gi.tx_id.load(Ordering::Acquire)
    {
        return -(bindings::EXDEV as c_int);
    }
    let is_ephem = old_gi.is_ephemeral() || old_gi.is_tx_staged();
    let src_inode = unsafe { bindings::granfs_d_inode(old_dentry) };
    let dst_inode = unsafe { bindings::granfs_d_inode(new_dentry) };
    let old_name = unsafe { dentry_name_slice(old_dentry) };
    let new_name = unsafe { dentry_name_slice(new_dentry) };
    let same_dir = old_dir == new_dir;

    let q = if is_ephem {
        None
    } else {
        match gsb.begin_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
    };

    if (flags & bindings::RENAME_EXCHANGE) != 0 {
        if dst_inode.is_null() {
            if let Some(qg) = q {
                let _ = gsb.finish_mutation(qg);
            }
            return ENOENT.to_errno();
        }
        let src_gi = unsafe { get_gi(src_inode) };
        let dst_gi = unsafe { get_gi(dst_inode) };
        let src_ino = unsafe { (*src_inode).i_ino as u64 };
        let dst_ino = unsafe { (*dst_inode).i_ino as u64 };
        let src_mode = unsafe { (*src_inode).i_mode as u32 };
        let dst_mode = unsafe { (*dst_inode).i_mode as u32 };
        let src_dt = GranfsInode::mode_to_dtype(src_mode);
        let dst_dt = GranfsInode::mode_to_dtype(dst_mode);
        let src_is_dir = (src_mode & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32);
        let dst_is_dir = (dst_mode & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32);

        let now = Timestamp::now();
        let res = (|| -> Result {
            let mut old_prev_deltas = 0usize;
            let mut new_prev_deltas = 0usize;
            if same_dir {
                old_gi.write(|m| -> Result {
                    let prev_old = m.dir.lookup(old_name);
                    let (pd1, _) = dir_meta_insert(old_gi, m, old_name, dst_ino, dst_dt)?;
                    old_prev_deltas = pd1;
                    if let Err(e) = dir_meta_insert(old_gi, m, new_name, src_ino, src_dt) {
                        m.dir_deltas.truncate(pd1);
                        if old_gi.dir_loaded.load(Ordering::Acquire) {
                            if let Some(pino) = prev_old {
                                let _ = m.dir.insert(old_name, pino, src_dt);
                            }
                        }
                        return Err(e);
                    }
                    m.mtime = now;
                    m.ctime = now;
                    Ok(())
                })?;
            } else {
                let (pd1, prev_old) = old_gi.write(|m| -> Result<(usize, Option<u64>)> {
                    let p = m.dir.lookup(old_name);
                    let (pd, _) = dir_meta_insert(old_gi, m, old_name, dst_ino, dst_dt)?;
                    Ok((pd, p))
                })?;
                old_prev_deltas = pd1;
                match new_gi.write(|m| dir_meta_insert(new_gi, m, new_name, src_ino, src_dt)) {
                    Ok((pd2, _)) => new_prev_deltas = pd2,
                    Err(e) => {
                        old_gi.write(|m| {
                            m.dir_deltas.truncate(old_prev_deltas);
                            if old_gi.dir_loaded.load(Ordering::Acquire) {
                                if let Some(pino) = prev_old {
                                    let _ = m.dir.insert(old_name, pino, src_dt);
                                }
                            }
                        });
                        return Err(e);
                    }
                }
            }

            let mut old_dir_nlink_changed = false;
            let mut new_dir_nlink_changed = false;
            if !same_dir && src_is_dir != dst_is_dir {
                if src_is_dir {
                    old_gi.write(|m| m.nlink = m.nlink.saturating_sub(1));
                    new_gi.write(|m| m.nlink += 1);
                } else {
                    old_gi.write(|m| m.nlink += 1);
                    new_gi.write(|m| m.nlink = m.nlink.saturating_sub(1));
                }
                old_dir_nlink_changed = true;
                new_dir_nlink_changed = true;
            }
            let prev_old_t = old_gi.write(|m| {
                let pt = (m.mtime, m.ctime);
                m.mtime = now;
                m.ctime = now;
                pt
            });
            let prev_new_t = if !same_dir {
                new_gi.write(|m| {
                    let pt = (m.mtime, m.ctime);
                    m.mtime = now;
                    m.ctime = now;
                    pt
                })
            } else {
                prev_old_t
            };
            let prev_src_c = src_gi.write(|m| {
                let pc = m.ctime;
                m.ctime = now;
                pc
            });
            let prev_dst_c = dst_gi.write(|m| {
                let pc = m.ctime;
                m.ctime = now;
                pc
            });

            let wal_r = if is_ephem {
                Ok(())
            } else {
                let mut ops: KVec<WalOp<'_>> = KVec::with_capacity(4, GFP_KERNEL)?;
                ops.push(
                    WalOp::DirInsert {
                        dir_ino: old_gi.ino,
                        name: old_name,
                        child_ino: dst_ino,
                        mtime: now,
                    },
                    GFP_KERNEL,
                )?;
                ops.push(
                    WalOp::DirInsert {
                        dir_ino: new_gi.ino,
                        name: new_name,
                        child_ino: src_ino,
                        mtime: now,
                    },
                    GFP_KERNEL,
                )?;
                if old_dir_nlink_changed {
                    let a = old_gi.read(|m| (m.mode, m.uid, m.gid, m.nlink, m.size, m.mtime));
                    ops.push(
                        WalOp::UpdateAttr {
                            ino: old_gi.ino,
                            mode: a.0,
                            uid: a.1,
                            gid: a.2,
                            nlink: a.3,
                            size: a.4,
                            mtime: a.5,
                        },
                        GFP_KERNEL,
                    )?;
                }
                if new_dir_nlink_changed {
                    let a = new_gi.read(|m| (m.mode, m.uid, m.gid, m.nlink, m.size, m.mtime));
                    ops.push(
                        WalOp::UpdateAttr {
                            ino: new_gi.ino,
                            mode: a.0,
                            uid: a.1,
                            gid: a.2,
                            nlink: a.3,
                            size: a.4,
                            mtime: a.5,
                        },
                        GFP_KERNEL,
                    )?;
                }
                gsb.wal.append_batch(ops.as_slice()).map(|_| ())
            };
            if let Err(e) = wal_r {
                if same_dir {
                    old_gi.write(|m| {
                        m.dir_deltas.truncate(old_prev_deltas);
                        if old_gi.dir_loaded.load(Ordering::Acquire) {
                            let _ = m.dir.insert(old_name, src_ino, src_dt);
                            let _ = m.dir.insert(new_name, dst_ino, dst_dt);
                        }
                        m.mtime = prev_old_t.0;
                        m.ctime = prev_old_t.1;
                    });
                } else {
                    old_gi.write(|m| {
                        m.dir_deltas.truncate(old_prev_deltas);
                        if old_gi.dir_loaded.load(Ordering::Acquire) {
                            let _ = m.dir.insert(old_name, src_ino, src_dt);
                        }
                        if old_dir_nlink_changed {
                            if src_is_dir {
                                m.nlink += 1;
                            } else {
                                m.nlink = m.nlink.saturating_sub(1);
                            }
                        }
                        m.mtime = prev_old_t.0;
                        m.ctime = prev_old_t.1;
                    });
                    new_gi.write(|m| {
                        m.dir_deltas.truncate(new_prev_deltas);
                        if new_gi.dir_loaded.load(Ordering::Acquire) {
                            let _ = m.dir.insert(new_name, dst_ino, dst_dt);
                        }
                        if new_dir_nlink_changed {
                            if dst_is_dir {
                                m.nlink += 1;
                            } else {
                                m.nlink = m.nlink.saturating_sub(1);
                            }
                        }
                        m.mtime = prev_new_t.0;
                        m.ctime = prev_new_t.1;
                    });
                }
                src_gi.write(|m| m.ctime = prev_src_c);
                dst_gi.write(|m| m.ctime = prev_dst_c);
                return Err(e);
            }
            if !is_ephem {
                let seq = gsb.wal.current_seq();
                gsb.mark_dirty(old_gi, DIRTY_DIR | DIRTY_ATTR, seq);
                gsb.bump_dir_tx_gen(old_gi);
                if !same_dir {
                    gsb.mark_dirty(new_gi, DIRTY_DIR | DIRTY_ATTR, seq);
                    gsb.bump_dir_tx_gen(new_gi);
                }
                gsb.mark_dirty(src_gi, DIRTY_ATTR, seq);
                gsb.mark_dirty(dst_gi, DIRTY_ATTR, seq);
            }
            unsafe {
                if !same_dir && src_is_dir != dst_is_dir {
                    if src_is_dir {
                        bindings::granfs_drop_nlink(old_dir);
                        bindings::granfs_inc_nlink(new_dir);
                    } else {
                        bindings::granfs_inc_nlink(old_dir);
                        bindings::granfs_drop_nlink(new_dir);
                    }
                }
                set_vfs_mtime_ctime_exact(old_dir, now);
                if !same_dir {
                    set_vfs_mtime_ctime_exact(new_dir, now);
                }
                bindings::granfs_inode_touch_ctime(src_inode);
                bindings::granfs_inode_touch_ctime(dst_inode);
                let _ = sync_vfs_times_to_gi(src_inode, src_gi);
                let _ = sync_vfs_times_to_gi(dst_inode, dst_gi);
            }
            Ok(())
        })();
        if let Some(qg) = q {
            let _ = gsb.finish_mutation(qg);
        }
        return match res {
            Ok(()) => 0,
            Err(e) => e.to_errno(),
        };
    }

    let now = Timestamp::now();
    let mut dst_attr: Option<(u64, u32, u32, u32, u32, u64, Timestamp, Timestamp, Timestamp, u32, Timestamp)> = None;
    let mut dst_is_dir = false;
    let mut dst_dt: u8 = 0;
    if !dst_inode.is_null() {
        if (flags & bindings::RENAME_NOREPLACE) != 0 {
            if let Some(qg) = q {
                let _ = gsb.finish_mutation(qg);
            }
            return EEXIST.to_errno();
        }
        let dst_gi = unsafe { get_gi(dst_inode) };
        let dmode_raw = unsafe { (*dst_inode).i_mode as u32 };
        dst_is_dir = (dmode_raw & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32);
        dst_dt = GranfsInode::mode_to_dtype(dmode_raw);
        if dst_is_dir {
            let nonempty = if dst_gi.is_ephemeral_child() || dst_gi.is_tx_staged() {
                Ok(dst_gi.read(|m| !m.dir.is_empty()))
            } else {
                dir_has_any_entry_v3(
                    &gsb.metacache,
                    gsb.bdev,
                    &gsb.verify_ctx(),
                    gsb.meta_tree_ref(),
                    dst_gi,
                )
            };
            match nonempty {
                Ok(true) => {
                    if let Some(qg) = q {
                        let _ = gsb.finish_mutation(qg);
                    }
                    return -(bindings::ENOTEMPTY as c_int);
                }
                Ok(false) => {}
                Err(e) => {
                    if let Some(qg) = q {
                        let _ = gsb.finish_mutation(qg);
                    }
                    return e.to_errno();
                }
            }
        }
        let attr = dst_gi.write(|m| {
            let prev_n = m.nlink;
            let prev_c = m.ctime;
            m.nlink = if dst_is_dir { 0 } else { m.nlink.saturating_sub(1) };
            m.ctime = now;
            (m.mode, m.uid, m.gid, m.nlink, m.size, m.atime, m.mtime, prev_c, prev_n)
        });
        dst_attr = Some((
            dst_gi.ino, attr.0, attr.1, attr.2, attr.3, attr.4, attr.5, attr.6, attr.7, attr.8, now,
        ));
    }

    let src_gi = unsafe { get_gi(src_inode) };
    let src_ino = unsafe { (*src_inode).i_ino as u64 };
    let src_dt = GranfsInode::mode_to_dtype(unsafe { (*src_inode).i_mode as u32 });
    let src_is_dir =
        (unsafe { (*src_inode).i_mode as u32 } & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32);

    let prev_old_t = old_gi.read(|m| (m.nlink, m.mtime, m.ctime));
    let prev_new_t = new_gi.read(|m| (m.nlink, m.mtime, m.ctime));
    let mut old_prev_deltas = 0usize;
    let mut new_prev_deltas = 0usize;
    let ins_res: Result = if same_dir {
        old_gi.write(|m| -> Result {
            let (pd1, _) = dir_meta_insert(old_gi, m, new_name, src_ino, src_dt)?;
            old_prev_deltas = pd1;
            let _ = dir_meta_remove(old_gi, m, old_name);
            if dst_is_dir {
                m.nlink = m.nlink.saturating_sub(1);
            }
            m.mtime = now;
            m.ctime = now;
            Ok(())
        })
    } else {
        new_gi
            .write(|m| -> Result {
                let (pd2, _) = dir_meta_insert(new_gi, m, new_name, src_ino, src_dt)?;
                new_prev_deltas = pd2;
                if dst_is_dir {
                    m.nlink = m.nlink.saturating_sub(1);
                }
                if src_is_dir {
                    m.nlink += 1;
                }
                m.mtime = now;
                m.ctime = now;
                Ok(())
            })
            .and_then(|()| {
                old_gi.write(|m| {
                    old_prev_deltas = m.dir_deltas.len();
                    let _ = dir_meta_remove(old_gi, m, old_name);
                    if src_is_dir {
                        m.nlink = m.nlink.saturating_sub(1);
                    }
                    m.mtime = now;
                    m.ctime = now;
                });
                Ok(())
            })
    };

    let wal_res = (|| -> Result {
        ins_res?;
        if is_ephem {
            return Ok(());
        }
        let mut ops: KVec<WalOp<'_>> = KVec::with_capacity(7, GFP_KERNEL)?;
        if let Some((dino, dmode, duid, dgid, dnlink, dsize, datime, dmtime, _, _, dctime)) = dst_attr {
            ops.push(
                WalOp::UpdateAttr {
                    ino: dino,
                    mode: dmode,
                    uid: duid,
                    gid: dgid,
                    nlink: dnlink,
                    size: dsize,
                    mtime: dmtime,
                },
                GFP_KERNEL,
            )?;
            ops.push(
                WalOp::SetTimes {
                    ino: dino,
                    atime: datime,
                    mtime: dmtime,
                    ctime: dctime,
                },
                GFP_KERNEL,
            )?;
        }
        if dst_is_dir || (src_is_dir && !same_dir) {
            let na = new_gi.read(|m| (m.mode, m.uid, m.gid, m.nlink, m.size));
            ops.push(
                WalOp::UpdateAttr {
                    ino: new_gi.ino,
                    mode: na.0,
                    uid: na.1,
                    gid: na.2,
                    nlink: na.3,
                    size: na.4,
                    mtime: now,
                },
                GFP_KERNEL,
            )?;
        }
        if src_is_dir && !same_dir {
            let oa = old_gi.read(|m| (m.mode, m.uid, m.gid, m.nlink, m.size));
            ops.push(
                WalOp::UpdateAttr {
                    ino: old_gi.ino,
                    mode: oa.0,
                    uid: oa.1,
                    gid: oa.2,
                    nlink: oa.3,
                    size: oa.4,
                    mtime: now,
                },
                GFP_KERNEL,
            )?;
        }
        ops.push(
            WalOp::DirRemove {
                dir_ino: old_gi.ino,
                name: old_name,
                mtime: now,
            },
            GFP_KERNEL,
        )?;
        ops.push(
            WalOp::DirInsert {
                dir_ino: new_gi.ino,
                name: new_name,
                child_ino: src_ino,
                mtime: now,
            },
            GFP_KERNEL,
        )?;
        gsb.wal.append_batch(ops.as_slice())?;
        Ok(())
    })();
    if let Err(e) = wal_res {
        if let Some((dino, _, _, _, _, _, _, _, prev_dc, prev_dn, _)) = dst_attr {
            let dst_gi = unsafe { get_gi(dst_inode) };
            dst_gi.write(|m| {
                m.nlink = prev_dn;
                m.ctime = prev_dc;
            });
            if same_dir {
                old_gi.write(|m| {
                    m.dir_deltas.truncate(old_prev_deltas);
                    if old_gi.dir_loaded.load(Ordering::Acquire) {
                        let _ = m.dir.insert(new_name, dino, dst_dt);
                        let _ = m.dir.insert(old_name, src_ino, src_dt);
                    }
                    m.nlink = prev_old_t.0;
                    m.mtime = prev_old_t.1;
                    m.ctime = prev_old_t.2;
                });
            } else {
                new_gi.write(|m| {
                    m.dir_deltas.truncate(new_prev_deltas);
                    if new_gi.dir_loaded.load(Ordering::Acquire) {
                        let _ = m.dir.insert(new_name, dino, dst_dt);
                    }
                    m.nlink = prev_new_t.0;
                    m.mtime = prev_new_t.1;
                    m.ctime = prev_new_t.2;
                });
                old_gi.write(|m| {
                    m.dir_deltas.truncate(old_prev_deltas);
                    if old_gi.dir_loaded.load(Ordering::Acquire) {
                        let _ = m.dir.insert(old_name, src_ino, src_dt);
                    }
                    m.nlink = prev_old_t.0;
                    m.mtime = prev_old_t.1;
                    m.ctime = prev_old_t.2;
                });
            }
        } else if ins_res.is_ok() {
            if same_dir {
                old_gi.write(|m| {
                    m.dir_deltas.truncate(old_prev_deltas);
                    if old_gi.dir_loaded.load(Ordering::Acquire) {
                        m.dir.remove(new_name);
                        let _ = m.dir.insert(old_name, src_ino, src_dt);
                    }
                    m.nlink = prev_old_t.0;
                    m.mtime = prev_old_t.1;
                    m.ctime = prev_old_t.2;
                });
            } else {
                new_gi.write(|m| {
                    m.dir_deltas.truncate(new_prev_deltas);
                    if new_gi.dir_loaded.load(Ordering::Acquire) {
                        m.dir.remove(new_name);
                    }
                    m.nlink = prev_new_t.0;
                    m.mtime = prev_new_t.1;
                    m.ctime = prev_new_t.2;
                });
                old_gi.write(|m| {
                    m.dir_deltas.truncate(old_prev_deltas);
                    if old_gi.dir_loaded.load(Ordering::Acquire) {
                        let _ = m.dir.insert(old_name, src_ino, src_dt);
                    }
                    m.nlink = prev_old_t.0;
                    m.mtime = prev_old_t.1;
                    m.ctime = prev_old_t.2;
                });
            }
        }
        if let Some(qg) = q {
            let _ = gsb.finish_mutation(qg);
        }
        return e.to_errno();
    }

    if !is_ephem {
        let wal_seq = gsb.wal.current_seq();
        gsb.mark_dirty(old_gi, DIRTY_DIR | DIRTY_ATTR, wal_seq);
        gsb.bump_dir_tx_gen(old_gi);
        if !same_dir {
            gsb.mark_dirty(new_gi, DIRTY_DIR | DIRTY_ATTR, wal_seq);
            gsb.bump_dir_tx_gen(new_gi);
        }
        gsb.mark_dirty(src_gi, DIRTY_ATTR, wal_seq);
        if let Some((_, _, _, dnlink, _, _, _, _, _, _, _)) = dst_attr {
            let dst_gi = unsafe { get_gi(dst_inode) };
            if dnlink == 0 {
                gsb.orphan_count.fetch_add(1, Ordering::Relaxed);
                gsb.mark_dirty(dst_gi, DIRTY_ATTR | DIRTY_ORPHAN, wal_seq);
            } else {
                gsb.mark_dirty(dst_gi, DIRTY_ATTR, wal_seq);
            }
        }
    }

    unsafe {
        if !dst_inode.is_null() {
            bindings::granfs_drop_nlink(dst_inode);
            if dst_is_dir {
                bindings::granfs_clear_nlink(dst_inode);
                bindings::granfs_inode_set_dead(dst_inode);
                bindings::granfs_drop_nlink(new_dir);
            }
            bindings::granfs_inode_touch_ctime(dst_inode);
            let _ = sync_vfs_times_to_gi(dst_inode, get_gi(dst_inode));
        }
        if src_is_dir && !same_dir {
            bindings::granfs_drop_nlink(old_dir);
            bindings::granfs_inc_nlink(new_dir);
        }
        bindings::granfs_inode_touch_ctime(src_inode);
        set_vfs_mtime_ctime_exact(old_dir, now);
        if !same_dir {
            set_vfs_mtime_ctime_exact(new_dir, now);
        }
        let (_, _, src_ctime) = read_vfs_times(src_inode);
        src_gi.write(|m| m.ctime = src_ctime);
    }
    if let Some(qg) = q {
        let _ = gsb.finish_mutation(qg);
    }
    0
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
    if gi.is_verity.load(Ordering::Acquire) && (valid & bindings::ATTR_SIZE) != 0 {
        return EACCES.to_errno();
    }
    let mut size_changed = false;
    if (valid & bindings::ATTR_SIZE) != 0 {
        let new_sz = unsafe { (*attr).ia_size as u64 };
        let old_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        size_changed = new_sz != old_sz;
        // VFS holds exclusive `i_rwsem`: drain all in-flight async DIO before `begin_mutation()` (H6).
        unsafe { bindings::granfs_inode_dio_wait(inode) };
    }
    let is_ephem_child = gi.is_ephemeral_child();
    let is_tx = gi.is_tx_staged();
    let is_non_wal = is_ephem_child || is_tx;
    if is_tx {
        let tx_id = gi.tx_id.load(Ordering::Acquire);
        let Some(tp) = gsb.tx_table.get(tx_id) else {
            return estale_err().to_errno();
        };
        // SAFETY: `tp` refcount is held by `tx_table.get`.
        let ok = unsafe { (*tp).is_open() };
        unsafe { TxTable::put(tp) };
        if !ok {
            return estale_err().to_errno();
        }
    }
    let is_ephem_root = gi.is_ephemeral_root();
    let shrink_size = (valid & bindings::ATTR_SIZE) != 0
        && unsafe { ((*attr).ia_size as u64) < (bindings::granfs_i_size_read(inode) as u64) };
    let inv_guard = if size_changed {
        Some(unsafe { FilemapInvalidateGuard::lock((*inode).i_mapping) })
    } else {
        None
    };
    if size_changed {
        let new_sz = unsafe { (*attr).ia_size as u64 };
        let old_sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        let mapping = unsafe { (*inode).i_mapping };
        if new_sz < old_sz {
            if !gi.is_inline_atomic.load(Ordering::Acquire) {
                let _ = unsafe { bindings::granfs_filemap_write_and_wait(mapping) };
            }
            unsafe {
                bindings::granfs_truncate_pagecache_range(
                    inode,
                    align_down_u64(new_sz, BLOCK_SIZE_U64) as i64,
                    i64::MAX,
                );
            }
        } else {
            unsafe {
                bindings::granfs_truncate_pagecache_range(inode, new_sz as i64, i64::MAX);
            }
        }
    }
    let q = if is_non_wal {
        None
    } else if shrink_size {
        match gsb.begin_freeing_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
    } else {
        match gsb.begin_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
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
                            unsafe {
                                bindings::granfs_i_size_write(inode, new_sz as i64);
                                (*inode).i_blocks = stat_blocks_from_meta(m);
                            }
                        });
                    }
                    if !is_non_wal {
                        let still_inline = gi.is_inline_atomic.load(Ordering::Acquire);
                        let mut extra_flags = DIRTY_ATTR;
                        if still_inline {
                            extra_flags |= DIRTY_INLINE;
                        }
                        let tseq = if still_inline || new_sz < old_sz {
                            gsb.wal.append(WalOp::Truncate {
                                ino: gi.ino,
                                new_size: new_sz,
                                mtime: now,
                            })?
                        } else {
                            let (mode, uid, gid, nlink) = gi.read(|m| (m.mode, m.uid, m.gid, m.nlink));
                            gsb.wal.append(WalOp::UpdateAttr {
                                ino: gi.ino,
                                mode,
                                uid,
                                gid,
                                nlink,
                                size: new_sz,
                                mtime: now,
                            })?
                        };
                        gsb.mark_dirty(gi, extra_flags, tseq);
                    }
                    return Ok(());
                }

                if new_sz < old_sz && !is_ephem_child && !gi.crcs_loaded.load(Ordering::Acquire) {
                    let _ = gsb.ensure_gi_crcs_loaded(gi);
                }
                unsafe { bindings::granfs_i_size_write(inode, new_sz as i64) };
                let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
                let mut tail_cow: Option<(u64, u64, Option<u32>)> = None;
                let birth_gen = if is_non_wal { 0 } else { gsb.current_birth_gen() };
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
                                m.set_block_crc(tblk / BLOCK_SIZE_U64, c)?;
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
                                    birth_gen,
                                }),
                                Some(&mut old_freed),
                            )?;
                        }
                        if !is_ephem_child {
                            m.truncate_block_crcs(new_sz);
                            m.crc_dirty_all = true;
                        }
                        m.size = new_sz;
                        m.mtime = now;
                        unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
                        Ok(())
                    });
                    if let Err(e) = splice_res {
                        if let Some((_, np, _)) = tail_cow {
                            if is_non_wal {
                                let _ = gsb.free_volatile(gi, np, 1);
                            } else {
                                let _ = gsb.allocator.dec_ref(np, 1);
                            }
                        }
                        return Err(e);
                    }
                } else {
                    let attr = gi.write(|m| {
                        m.size = new_sz;
                        m.mtime = now;
                        unsafe { (*inode).i_blocks = stat_blocks_from_meta(m) };
                        (m.mode, m.uid, m.gid, m.nlink)
                    });
                    if !is_non_wal {
                        gsb.wal.append(WalOp::UpdateAttr {
                            ino: gi.ino,
                            mode: attr.0,
                            uid: attr.1,
                            gid: attr.2,
                            nlink: attr.3,
                            size: new_sz,
                            mtime: now,
                        })?;
                    }
                }

                if is_non_wal {
                    return gsb.free_volatile_ranges(gi, old_freed.as_slice());
                }
                if new_sz < old_sz {
                    gsb.wal.append(WalOp::Truncate {
                        ino: gi.ino,
                        new_size: new_sz,
                        mtime: now,
                    })?;
                }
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
                let mut dflags = DIRTY_EXTENTS | DIRTY_ATTR | DIRTY_CRCS;
                if new_sz < old_sz {
                    gsb.invalidate_inode_hot_pack(gi);
                    if new_sz == 0 && gi.has_hot_pack.swap(false, Ordering::AcqRel) {
                        gi.write(|m| {
                            m.hot_pack = None;
                        });
                        dflags |= DIRTY_HOT_PACK;
                    }
                }
                gsb.mark_dirty(gi, dflags, wal_seq);
                gsb.free_physical_ranges(old_freed.as_slice(), wal_seq)
            })();
            if let Err(e) = size_res {
                drop(q);
                drop(inv_guard);
                if !is_non_wal {
                    let _ = gsb.post_mutation_flush();
                }
                return e.to_errno();
            }
        }
    }

    unsafe { bindings::granfs_setattr_copy(idmap, inode, attr) };
    if size_changed && (valid & (bindings::ATTR_MTIME | bindings::ATTR_CTIME)) == 0 {
        unsafe { bindings::granfs_inode_touch_mtime_ctime(inode) };
    }
    if (valid & bindings::ATTR_MODE) != 0 {
        let _ = unsafe {
            bindings::granfs_posix_acl_chmod(idmap, dentry, (*inode).i_mode)
        };
    }
    let (atime, mtime, ctime) = unsafe { read_vfs_times(inode) };
    let (mode, uid, gid, nlink, size) = gi.write(|m| {
        m.mode = unsafe { (*inode).i_mode as u32 };
        m.uid = unsafe { bindings::granfs_inode_uid(inode) };
        m.gid = unsafe { bindings::granfs_inode_gid(inode) };
        m.atime = atime;
        m.mtime = mtime;
        m.ctime = ctime;
        (m.mode, m.uid, m.gid, m.nlink, m.size)
    });
    gi.times_dirty.store(false, Ordering::Release);
    if is_non_wal {
        return 0;
    }
    let disk_nlink = if is_ephem_root { 2 } else { nlink };
    let w_res = gsb.wal.append_batch(&[
        WalOp::UpdateAttr {
            ino: gi.ino,
            mode,
            uid,
            gid,
            nlink: disk_nlink,
            size,
            mtime,
        },
        WalOp::SetTimes {
            ino: gi.ino,
            atime,
            mtime,
            ctime,
        },
    ]);
    if let Ok(seq) = w_res {
        gsb.mark_dirty(gi, DIRTY_ATTR, seq);
    }
    drop(q);
    drop(inv_guard);
    let fin = if is_non_wal {
        Ok(())
    } else {
        gsb.post_mutation_flush()
    };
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
    if !unsafe { (*inode).i_private.is_null() } {
        let gi = unsafe { get_gi(inode) };
        let fl = gi.read(|m| m.fs_flags & GRANFS_REPORTED_FS_FLAGS);
        unsafe { bindings::granfs_statx_set_fs_flags(stat, fl) };
        if !gi.is_inline_atomic.load(Ordering::Acquire) {
            let pending = gi.pending_new_blks.load(Ordering::Relaxed);
            if pending > 0 {
                unsafe { (*stat).blocks += pending.saturating_mul((BLOCK_SIZE_USIZE / 512) as u64) };
            }
        }
    }
    0
}

unsafe extern "C" fn granfs_dir_iterate(
    file: *mut bindings::file,
    ctx: *mut bindings::dir_context,
) -> c_int {
    let inode = unsafe { bindings::granfs_file_inode(file) };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno();
    }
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

    struct DirEmitEnt {
        name: KVec<u8>,
        ino: u64,
        d_type: u32,
        slot_idx: usize,
    }
    const READDIR_BATCH: usize = 128;

    let emit_batch = |ctx: *mut bindings::dir_context,
                      batch: &[DirEmitEnt],
                      end_idx: usize|
     -> bool {
        for item in batch.iter() {
            if unsafe {
                !bindings::granfs_dir_emit(
                    ctx,
                    item.name.as_ptr().cast(),
                    item.name.len() as c_int,
                    item.ino,
                    item.d_type,
                )
            } {
                unsafe { (*ctx).pos = (item.slot_idx + 2) as i64 };
                return false;
            }
            unsafe { (*ctx).pos = (item.slot_idx + 3) as i64 };
        }
        unsafe { (*ctx).pos = (end_idx + 2) as i64 };
        true
    };

    if ino == VIRTUAL_SNAPSHOTS_DIR_INO {
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        let mut cursor = (unsafe { (*ctx).pos } as usize).saturating_sub(2);
        loop {
            let mut batch: KVec<DirEmitEnt> = KVec::new();
            let mut err = false;
            let mut done = false;
            unsafe { bindings::granfs_rwsem_down_read(gsb.snap_lock.get()) };
            let snaps = unsafe { &*gsb.snapshots.get() };
            while cursor < snaps.len() && batch.len() < READDIR_BATCH {
                let s = &snaps[cursor];
                let mut nv = KVec::new();
                if nv.extend_from_slice(&s.name, GFP_KERNEL).is_err()
                    || batch
                        .push(
                            DirEmitEnt {
                                name: nv,
                                ino: encode_snap_ino(s.id, ROOT_INO),
                                d_type: bindings::DT_DIR,
                                slot_idx: cursor,
                            },
                            GFP_KERNEL,
                        )
                        .is_err()
                {
                    err = true;
                    break;
                }
                cursor += 1;
            }
            if cursor >= snaps.len() {
                done = true;
            }
            unsafe { bindings::granfs_rwsem_up_read(gsb.snap_lock.get()) };
            if err {
                return ENOMEM.to_errno();
            }
            if !emit_batch(ctx, batch.as_slice(), cursor) || done {
                return 0;
            }
        }
    }

    if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        let mut snap_tree: Option<MetaTreeRef> = None;
        unsafe {
            bindings::granfs_rwsem_down_read(gsb.snap_lock.get());
            for snap in (*gsb.snapshots.get()).iter() {
                if snap.id == snap_id {
                    snap_tree = Some(MetaTreeRef {
                        root_block: snap.meta_root_block,
                        tree_height: snap.meta_tree_height,
                        max_gen: gsb.cur_birth_gen.load(Ordering::Acquire),
                    });
                    break;
                }
            }
            bindings::granfs_rwsem_up_read(gsb.snap_lock.get());
        }
        let Some(stree) = snap_tree else {
            return 0;
        };
        let vctx = gsb.verify_ctx();
        let mut cursor = (unsafe { (*ctx).pos } as usize).saturating_sub(2);
        loop {
            let mut batch: KVec<DirEmitEnt> = KVec::new();
            let mut err = false;
            let mut hit_cap = false;
            let mut last_seq = cursor;
            let scan_res = snap_stream_dir(
                &gsb.metacache,
                gsb.bdev,
                &vctx,
                stree,
                orig_ino,
                cursor as u64,
                |dir_seq, d_type, child_ino, name| {
                    let mut nv = KVec::new();
                    if nv.extend_from_slice(name, GFP_KERNEL).is_err()
                        || batch
                            .push(
                                DirEmitEnt {
                                    name: nv,
                                    ino: encode_snap_ino(snap_id, child_ino),
                                    d_type: d_type as u32,
                                    slot_idx: dir_seq as usize,
                                },
                                GFP_KERNEL,
                            )
                            .is_err()
                    {
                        err = true;
                        return Ok(false);
                    }
                    last_seq = dir_seq as usize;
                    if batch.len() >= READDIR_BATCH {
                        hit_cap = true;
                        return Ok(false);
                    }
                    Ok(true)
                },
            );
            if err {
                return ENOMEM.to_errno();
            }
            if let Err(e) = scan_res {
                return e.to_errno();
            }
            let next_cursor = if hit_cap { last_seq + 1 } else { last_seq };
            let done = !hit_cap;
            if !emit_batch(ctx, batch.as_slice(), next_cursor) || done {
                return 0;
            }
            cursor = next_cursor;
        }
    }

    let gi = unsafe { get_gi(inode) };
    if let Err(e) = gsb.ensure_gi_dir_loaded(gi) {
        return e.to_errno();
    }
    let mut cursor = (unsafe { (*ctx).pos } as usize).saturating_sub(2);
    loop {
        let mut batch: KVec<DirEmitEnt> = KVec::new();
        let mut err = false;
        let mut done = true;
        gi.read(|m| {
            while cursor < m.dir.slots.len() && batch.len() < READDIR_BATCH {
                if let Some(ent) = &m.dir.slots[cursor] {
                    let mut nv = KVec::new();
                    if nv.extend_from_slice(&ent.name, GFP_KERNEL).is_err()
                        || batch
                            .push(
                                DirEmitEnt {
                                    name: nv,
                                    ino: ent.ino,
                                    d_type: ent.d_type as u32,
                                    slot_idx: cursor,
                                },
                                GFP_KERNEL,
                            )
                            .is_err()
                    {
                        err = true;
                        break;
                    }
                }
                cursor += 1;
            }
            done = cursor >= m.dir.slots.len();
        });
        if err {
            return ENOMEM.to_errno();
        }
        if !emit_batch(ctx, batch.as_slice(), cursor) || done {
            return 0;
        }
    }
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
    let show_trusted = unsafe { bindings::granfs_capable_sys_admin() };
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    if !gi.is_ephemeral_child() {
        if let Err(e) = gsb.ensure_gi_xattrs_loaded(gi) {
            return e.to_errno() as isize;
        }
    }
    let show_ephem = gi.is_ephemeral();
    gi.read(|m| {
        let mut total = 0usize;
        if show_ephem {
            total += XATTR_GRANFS_EPHEMERAL.len() + 1;
        }
        for xa in m.xattrs.iter() {
            let n = xa.name.as_slice();
            if !show_trusted && n.starts_with(b"trusted.") {
                continue;
            }
            if show_ephem && n == XATTR_GRANFS_EPHEMERAL {
                continue;
            }
            total += n.len() + 1;
        }
        if size == 0 {
            return total as isize;
        }
        if total > size {
            return ERANGE.to_errno() as isize;
        }
        let mut pos = 0usize;
        if show_ephem {
            let en = XATTR_GRANFS_EPHEMERAL;
            unsafe {
                ptr::copy_nonoverlapping(en.as_ptr(), (buffer as *mut u8).add(pos), en.len());
                *(buffer as *mut u8).add(pos + en.len()) = 0;
            }
            pos += en.len() + 1;
        }
        for xa in m.xattrs.iter() {
            let n = xa.name.as_slice();
            if !show_trusted && n.starts_with(b"trusted.") {
                continue;
            }
            if show_ephem && n == XATTR_GRANFS_EPHEMERAL {
                continue;
            }
            unsafe {
                ptr::copy_nonoverlapping(n.as_ptr(), (buffer as *mut u8).add(pos), n.len());
                *(buffer as *mut u8).add(pos + n.len()) = 0;
            }
            pos += n.len() + 1;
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
    if full.as_slice() == XATTR_GRANFS_EPHEMERAL {
        if !gi.is_ephemeral() {
            return -(bindings::ENODATA as c_int);
        }
        if size == 0 {
            return 1;
        }
        if size < 1 {
            return ERANGE.to_errno();
        }
        unsafe { *(buffer as *mut u8) = b'1' };
        return 1;
    }
    if !gi.is_ephemeral_child() {
        if let Err(e) = gsb.ensure_gi_xattrs_loaded(gi) {
            return e.to_errno();
        }
    }
    gi.read(|m| {
        for xa in m.xattrs.iter() {
            if xa.name.as_slice() == full.as_slice() {
                if size == 0 {
                    return xa.value.len() as c_int;
                }
                if xa.value.len() > size {
                    return ERANGE.to_errno();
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
    if prefix.len() + suffix.len() > MAX_XATTR_NAME_LEN {
        return ERANGE.to_errno();
    }
    if size > MAX_XATTR_VALUE_LEN {
        return -(bindings::E2BIG as c_int);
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
    if full.as_slice() == XATTR_GRANFS_EPHEMERAL {
        let already = gi.is_ephemeral();
        if value.is_null() {
            if !already {
                return -(bindings::ENODATA as c_int);
            }
            return match set_dir_ephemeral(gsb, inode, gi, false) {
                Ok(()) => 0,
                Err(e) => e.to_errno(),
            };
        }
        if (flags & (bindings::XATTR_CREATE as c_int)) != 0 && already {
            return EEXIST.to_errno();
        }
        if (flags & (bindings::XATTR_REPLACE as c_int)) != 0 && !already {
            return -(bindings::ENODATA as c_int);
        }
        let val_slice = unsafe { core::slice::from_raw_parts(value.cast::<u8>(), size) };
        let enable = match val_slice {
            b"1" | b"true" | b"on" => true,
            b"0" | b"false" | b"off" => false,
            _ => return EINVAL.to_errno(),
        };
        return match set_dir_ephemeral(gsb, inode, gi, enable) {
            Ok(()) => 0,
            Err(e) => e.to_errno(),
        };
    }

    let is_ephem = gi.is_ephemeral_child() || gi.is_tx_staged();
    if !is_ephem {
        if let Err(e) = gsb.ensure_gi_xattrs_loaded(gi) {
            return e.to_errno();
        }
    }
    let existing = gi.read(|m| {
        m.xattrs
            .iter()
            .any(|xa| xa.name.as_slice() == full.as_slice())
    });

    if value.is_null() {
        if !existing {
            return -(bindings::ENODATA as c_int);
        }
        let q = if is_ephem {
            None
        } else {
            match gsb.begin_mutation() {
                Ok(q) => Some(q),
                Err(e) => return e.to_errno(),
            }
        };
        granfs_remove_inode_xattr(gsb, gi, full.as_slice());
        unsafe { bindings::granfs_inode_touch_ctime(inode) };
        let _ = unsafe { sync_vfs_times_to_gi(inode, gi) };
        return match q {
            Some(qg) => match gsb.finish_mutation(qg) {
                Ok(()) => 0,
                Err(e) => e.to_errno(),
            },
            None => 0,
        };
    }

    if (flags & (bindings::XATTR_CREATE as c_int)) != 0 && existing {
        return EEXIST.to_errno();
    }
    if (flags & (bindings::XATTR_REPLACE as c_int)) != 0 && !existing {
        return -(bindings::ENODATA as c_int);
    }

    let old_vlen = gi.read(|m| {
        m.xattrs
            .iter()
            .find(|xa| xa.name.as_slice() == full.as_slice())
            .map(|xa| xa.value.len())
    });
    if !is_ephem {
        let need_blks = match old_vlen {
            Some(ol) if size <= ol => 0u64,
            _ => ((size as u64) / (ondisk_btree::XATTR_CHUNK_MAX as u64)).saturating_add(1),
        };
        if need_blks > 0 && !gsb.ensure_space_for_meta_or_data(need_blks) {
            return ENOSPC.to_errno();
        }
    }

    let q = if is_ephem {
        None
    } else {
        match gsb.begin_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
    };
    let val_slice = unsafe { core::slice::from_raw_parts(value.cast::<u8>(), size) };
    let res = granfs_store_inode_xattr(gsb, gi, full.as_slice(), val_slice);
    if res.is_ok() {
        unsafe { bindings::granfs_inode_touch_ctime(inode) };
        let _ = unsafe { sync_vfs_times_to_gi(inode, gi) };
    }
    let fin = match q {
        Some(qg) => gsb.finish_mutation(qg),
        None => Ok(()),
    };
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
    let gsb = unsafe { get_gsb((*inode).i_sb) };
    let gi = unsafe { get_gi(inode) };
    if let Err(e) = gsb.ensure_gi_xattrs_loaded(gi) {
        return unsafe { bindings::granfs_err_ptr(e.to_errno() as c_long).cast() };
    }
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

    if acl_type == bindings::ACL_TYPE_DEFAULT as c_int
        && ((unsafe { (*inode).i_mode as u32 } & (bindings::S_IFMT as u32))
            != (bindings::S_IFDIR as u32))
    {
        return if acl.is_null() { 0 } else { EACCES.to_errno() };
    }

    let old_mode = unsafe { (*inode).i_mode };
    let mut next_mode = old_mode;
    if acl_type == bindings::ACL_TYPE_ACCESS as c_int && !acl.is_null() {
        let rc = unsafe {
            bindings::granfs_posix_acl_update_mode(idmap, inode, &mut next_mode, &mut acl)
        };
        if rc < 0 {
            return rc;
        }
    }

    let is_ephem = gi.is_ephemeral_child() || gi.is_tx_staged();
    let q = if is_ephem {
        None
    } else {
        match gsb.begin_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
    };
    if let Err(e) = unsafe { granfs_store_posix_acl_obj(gsb, gi, inode, acl_type, acl) } {
        if let Some(qg) = q {
            let _ = gsb.finish_mutation(qg);
        }
        return e.to_errno();
    }
    unsafe {
        (*inode).i_mode = next_mode;
        bindings::granfs_inode_touch_ctime(inode);
    }
    let (atime, mtime, ctime) = unsafe { read_vfs_times(inode) };
    let (mode, uid, gid, nlink, size) = gi.write(|m| {
        m.mode = next_mode as u32;
        m.ctime = ctime;
        (m.mode, m.uid, m.gid, m.nlink, m.size)
    });
    gi.times_dirty.store(false, Ordering::Release);
    if is_ephem {
        return 0;
    }
    let disk_nlink = if gi.is_ephemeral_root() { 2 } else { nlink };
    let w_res = gsb.wal.append_batch(&[
        WalOp::UpdateAttr {
            ino: gi.ino,
            mode,
            uid,
            gid,
            nlink: disk_nlink,
            size,
            mtime,
        },
        WalOp::SetTimes {
            ino: gi.ino,
            atime,
            mtime,
            ctime,
        },
    ]);
    if let Ok(seq) = w_res {
        gsb.mark_dirty(gi, DIRTY_ATTR, seq);
    }
    if let Err(e) = w_res {
        unsafe { (*inode).i_mode = old_mode };
        gi.write(|m| m.mode = old_mode as u32);
        if let Some(qg) = q {
            let _ = gsb.finish_mutation(qg);
        }
        return e.to_errno();
    }
    let fin = match q {
        Some(qg) => gsb.finish_mutation(qg),
        None => Ok(()),
    };
    match fin {
        Ok(()) => 0,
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
    let fl = gi.read(|m| m.fs_flags & GRANFS_REPORTED_FS_FLAGS);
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
    let old_verity = gi.is_verity.load(Ordering::Acquire);
    let raw_new_fl = unsafe { (*fa).flags };
    let req_verity = (raw_new_fl & INODE_F_VERITY) != 0;
    if req_verity != old_verity {
        return -(bindings::EOPNOTSUPP as c_int);
    }
    let new_fl = raw_new_fl & !INODE_F_VERITY;
    if (new_fl & !GRANFS_SUPPORTED_FS_FLAGS) != 0 {
        return -(bindings::EOPNOTSUPP as c_int);
    }
    let is_ephem = gi.is_ephemeral_child() || gi.is_tx_staged();
    let q = if is_ephem {
        None
    } else {
        match gsb.begin_mutation() {
            Ok(q) => Some(q),
            Err(e) => return e.to_errno(),
        }
    };
    let merged_fl = gi.write(|m| {
        let fl = (m.fs_flags & (GRANFS_INTERNAL_FS_FLAGS | INODE_F_VERITY)) | new_fl;
        m.fs_flags = fl;
        fl
    });
    unsafe {
        apply_fs_flags_to_vfs(inode, merged_fl);
        bindings::granfs_inode_touch_ctime(inode);
    }
    let (_, _, ctime) = unsafe { read_vfs_times(inode) };
    gi.write(|m| m.ctime = ctime);
    if is_ephem {
        return 0;
    }
    let w_res = gsb.wal.append(WalOp::SetFlags {
        ino: gi.ino,
        fs_flags: merged_fl,
        mtime: ctime,
    });
    if let Ok(seq) = w_res {
        gsb.mark_dirty(gi, DIRTY_ATTR, seq);
    }
    let fin = match q {
        Some(qg) => gsb.finish_mutation(qg),
        None => Ok(()),
    };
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
    let sb = unsafe { (*inode).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno();
    }
    if unsafe { (*inode).i_private.is_null() } {
        return 0;
    }
    if unsafe { bindings::granfs_sb_rdonly(sb) } {
        return 0;
    }
    let gi = unsafe { get_gi(inode) };
    if gi.is_ephemeral_child()
        || gi.is_tx_staged()
        || (gi.is_ephemeral_root()
            && gi.dirty_flags.load(Ordering::Acquire) == 0
            && !gi.times_dirty.load(Ordering::Acquire))
    {
        return 0;
    }
    if let Err(e) = unsafe { sync_inode_times_for_fsync(gsb, inode, gi) } {
        return e.to_errno();
    }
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

// =============================================================================
// Arbitrary-Directory Atomic Transactions (`GRANFS_IOC_TX_*`)
// =============================================================================

unsafe extern "C" fn granfs_tx_root_release(
    inode: *mut bindings::inode,
    _file: *mut bindings::file,
) -> c_int {
    if !inode.is_null() && !unsafe { (*inode).i_private.is_null() } {
        let gsb = unsafe { get_gsb((*inode).i_sb) };
        let gi = unsafe { get_gi(inode) };
        let tx_id = gi.tx_id.load(Ordering::Acquire);
        if tx_id != 0 {
            if let Some(tp) = gsb.tx_table.get(tx_id) {
                // SAFETY: `tp` is refcounted by `tx_table.get` and released below.
                unsafe {
                    let st = (*tp).state.load(Ordering::Acquire);
                    if st == TX_STATE_COMMITTED {
                        let d = (*tp).staging_dentry.swap(ptr::null_mut(), Ordering::AcqRel);
                        if !d.is_null() {
                            bindings::granfs_shrink_dcache_parent(d);
                            bindings::granfs_dput(d);
                        }
                        if let Some(rm) = gsb.tx_table.remove(tx_id) {
                            TxTable::put(rm);
                        }
                    } else {
                        granfs_tx_abort_and_reclaim(gsb, tp, true);
                    }
                    TxTable::put(tp);
                }
            }
        }
    }
    0
}

static GRANFS_TX_ROOT_FOPS: SyncFops = SyncFops({
    let mut f: bindings::file_operations = unsafe { core::mem::zeroed() };
    f.llseek = Some(bindings::generic_file_llseek);
    f.read = Some(bindings::generic_read_dir);
    f.iterate_shared = Some(granfs_dir_iterate);
    f.unlocked_ioctl = Some(granfs_ioctl);
    f.fsync = Some(granfs_dir_fsync);
    f.release = Some(granfs_tx_root_release);
    f
});

unsafe fn granfs_tx_abort_and_reclaim(
    gsb: &GranfsSb,
    tx_ptr: *mut TxState,
    remove_from_table: bool,
) {
    let tx = unsafe { &*tx_ptr };
    let (staged_inos, dentry_ptr) = tx.write_inner(|inner| {
        let cur = tx.state.load(Ordering::Acquire);
        if cur == TX_STATE_COMMITTED || cur == TX_STATE_ABORTED {
            return (KVVec::new(), ptr::null_mut());
        }
        tx.state.store(TX_STATE_ABORTED, Ordering::Release);
        let s = core::mem::take(&mut inner.staged_ino_list);
        inner.whiteouts.clear();
        let d = tx.staging_dentry.swap(ptr::null_mut(), Ordering::AcqRel);
        (s, d)
    });
    if !dentry_ptr.is_null() {
        // SAFETY: `dentry_ptr` ref was transferred from `granfs_tx_prep_dir_fd`.
        unsafe {
            bindings::granfs_shrink_dcache_parent(dentry_ptr);
            bindings::granfs_dput(dentry_ptr);
        }
    }
    let skip_ilookup = gsb.unmounting.load(Ordering::Acquire);
    for &ino in staged_inos.iter() {
        if !skip_ilookup {
            // Cancel dirty buffered folios & drain DIO before reclaiming `tx_runs` and `pending_alloc_blks`.
            // SAFETY: no GRANFS locks are held here (`op_rwsem` was released above).
            unsafe { bindings::granfs_tx_discard_pagecache_if_cached(gsb.sb_ptr, ino) };
        }
        if let Some(p) = gsb.get_inode(ino) {
            let mut freed_bytes = 0u64;
            unsafe {
                (*p).pending_new_blks.store(0, Ordering::Release);
                let rem_pending = (*p).pending_alloc_blks.swap(0, Ordering::AcqRel);
                if rem_pending > 0 {
                    let _ = gsb.pending_alloc_blks.try_update(
                        Ordering::AcqRel,
                        Ordering::Acquire,
                        |cur| Some(cur.saturating_sub(rem_pending)),
                    );
                }
                (*p).write(|m| {
                    if m.is_inline && !m.inline_data.is_empty() {
                        gsb.inline_ram_used
                            .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                        m.inline_data.clear();
                    }
                    for ext in m.extents.iter() {
                        if ext.birth_gen == TX_REFLINK_BIRTH_GEN {
                            let _ = gsb
                                .allocator
                                .release_tx_pinned_range(ext.phys_block, ext.phys_blocks);
                        } else {
                            let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
                            freed_bytes = freed_bytes
                                .saturating_add(ext.phys_blocks.saturating_mul(BLOCK_SIZE_U64));
                        }
                    }
                    for ext in m.verity_extents.iter() {
                        for b in 0..ext.phys_blocks {
                            gsb.metacache.invalidate_block(ext.phys_block + b);
                        }
                        let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
                        freed_bytes = freed_bytes
                            .saturating_add(ext.phys_blocks.saturating_mul(BLOCK_SIZE_U64));
                    }
                    m.extents.clear();
                    m.verity_extents.clear();
                    m.verity_root = None;
                    m.block_crcs.clear();
                    m.dir.clear();
                    m.nlink = 0;
                });
                tx.release_bytes(freed_bytes);
                gsb.remove_inode(ino);
                GranfsInode::dec_ref(p);
            }
        }
    }
    if let Some(p) = gsb.get_inode(tx.staging_root_ino) {
        unsafe {
            (*p).write(|m| {
                m.dir.clear();
                m.nlink = 0;
            });
            gsb.remove_inode(tx.staging_root_ino);
            GranfsInode::dec_ref(p);
        }
    }
    if remove_from_table {
        if let Some(rm) = gsb.tx_table.remove(tx.tx_id) {
            unsafe { TxTable::put(rm) };
        }
    } else {
        gsb.tx_table.refresh_stats();
    }
}

fn tx_find_or_push_cap<'a>(
    gsb: &GranfsSb,
    ino: u64,
    captured_inos: &mut KVVec<u64>,
    captured: &'a mut KVVec<CapturedDirtyInode>,
) -> Result<usize> {
    if let Some(idx) = captured.iter().position(|c| c.ino == ino) {
        return Ok(idx);
    }
    let Some(p) = gsb.get_inode(ino) else {
        return Err(ENOENT);
    };
    let cap = unsafe {
        let res = (*p).read(|m| -> Result<CapturedDirtyInode> {
            Ok(CapturedDirtyInode {
                ino,
                flags: DIRTY_ATTR,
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
                is_inline: m.is_inline,
                has_xattrs: if (*p).xattrs_loaded.load(Ordering::Acquire) {
                    !m.xattrs.is_empty()
                } else {
                    true
                },
                has_crcs: if (*p).crcs_loaded.load(Ordering::Acquire) {
                    !m.block_crcs.is_empty()
                } else {
                    true
                },
                has_verity: m.verity_root.is_some(),
                has_hot_pack: m.hot_pack.is_some(),
                dir_next_seq: m.dir.next_seq,
                extent_count_hint: m.extents.len() as u32,
                inline_data: KVec::new(),
                extents: KVec::new(),
                crc_dirty_all: false,
                dirty_crc_chunks: KVec::new(),
                dir_deltas: KVVec::new(),
                symlink: KVec::new(),
                xattrs: KVec::new(),
                verity_root: m.verity_root,
                verity_extents: KVec::new(),
                hot_pack: m.hot_pack,
            })
        });
        GranfsInode::dec_ref(p);
        res?
    };
    let idx = captured.len();
    captured_inos.push(ino, GFP_KERNEL)?;
    captured.push(cap, GFP_KERNEL)?;
    Ok(idx)
}

#[inline(never)]
fn plan_tx_commit(
    gsb: &GranfsSb,
    tx: &TxState,
    commit_birth_gen: u64,
    commit_now: Timestamp,
    captured_inos: &mut KVVec<u64>,
    captured: &mut KVVec<CapturedDirtyInode>,
    all_deleted: &mut KVVec<u64>,
) -> Result<TxCommitPlan> {
    let _nofs = NofsGuard::new();
    let mut plan = TxCommitPlan::new();

    // Virtual overlays kept strictly local during dry-run (zero mutation on failure).
    // `(dir_ino, name, removed_or_replaced, new_child_ino_and_dtype)`
    struct VirtEntry {
        dir_ino: u64,
        name: KVec<u8>,
        child: Option<(u64, u8)>,
    }
    let mut virt_entries: KVVec<VirtEntry> = KVVec::new();
    let mut virt_nlink: KVVec<(u64, u32)> = KVVec::new();
    let mut virt_next_seq: KVVec<(u64, u64)> = KVVec::new();
    let mut virt_dir_count: KVVec<(u64, u64)> = KVVec::new();

    let lookup_live_dir = |dir_ino: u64| -> Result<*mut GranfsInode> {
        let p = gsb.get_or_fault_inode(dir_ino)?;
        unsafe {
            let ok = (*p).read(|m| {
                m.nlink > 0
                    && ((*m).mode & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32)
            });
            if !ok || (*p).is_ephemeral() || (*p).is_tx_staged() {
                GranfsInode::dec_ref(p);
                return Err(estale_err());
            }
            if (*p).tx_gen.load(Ordering::Acquire) > tx.snapshot_dir_seq {
                GranfsInode::dec_ref(p);
                return Err(EAGAIN);
            }
            if let Err(e) = gsb.ensure_gi_dir_loaded(&*p) {
                GranfsInode::dec_ref(p);
                return Err(e);
            }
        }
        Ok(p)
    };

    let get_virt_nlink = |ino: u64, vn: &mut KVVec<(u64, u32)>| -> Result<u32> {
        if let Some(&(_, nl)) = vn.iter().find(|&&(k, _)| k == ino) {
            return Ok(nl);
        }
        let p = gsb.get_or_fault_inode(ino)?;
        let nl = unsafe { (*p).read(|m| m.nlink) };
        unsafe { GranfsInode::dec_ref(p) };
        vn.push((ino, nl), GFP_KERNEL)?;
        Ok(nl)
    };
    let set_virt_nlink = |ino: u64, val: u32, vn: &mut KVVec<(u64, u32)>| -> Result {
        if let Some(slot) = vn.iter_mut().find(|(k, _)| *k == ino) {
            slot.1 = val;
            return Ok(());
        }
        vn.push((ino, val), GFP_KERNEL)?;
        Ok(())
    };
    let touch_live_dir = |dir_ino: u64,
                          touched: &mut KVVec<u64>,
                          vseq: &mut KVVec<(u64, u64)>,
                          vcnt: &mut KVVec<(u64, u64)>|
     -> Result {
        if !touched.iter().any(|&d| d == dir_ino) {
            let p = lookup_live_dir(dir_ino)?;
            let (nseq, cnt) = unsafe { (*p).read(|m| (m.dir.next_seq, m.dir.count as u64)) };
            unsafe { GranfsInode::dec_ref(p) };
            touched.push(dir_ino, GFP_KERNEL)?;
            vseq.push((dir_ino, nseq), GFP_KERNEL)?;
            vcnt.push((dir_ino, cnt), GFP_KERNEL)?;
        }
        Ok(())
    };
    let alloc_virt_seq = |dir_ino: u64, vseq: &mut KVVec<(u64, u64)>| -> Result<u64> {
        if let Some(slot) = vseq.iter_mut().find(|(d, _)| *d == dir_ino) {
            let s = slot.1;
            slot.1 = s.saturating_add(1);
            return Ok(s);
        }
        Err(EIO)
    };
    let virt_lookup =
        |dir_ino: u64, name: &[u8], ve: &KVVec<VirtEntry>| -> Result<Option<(u64, u8)>> {
            for e in ve.iter().rev() {
                if e.dir_ino == dir_ino && e.name.as_slice() == name {
                    return Ok(e.child);
                }
            }
            let p = lookup_live_dir(dir_ino)?;
            let res = unsafe {
                (*p).read(|m| {
                    m.dir
                        .lookup_with_dtype(name)
                        .map(|(c, dt)| (c, dt))
                })
            };
            unsafe { GranfsInode::dec_ref(p) };
            Ok(res)
        };
    let record_live_drop = |ino: u64,
                            is_dir: bool,
                            vn: &mut KVVec<(u64, u32)>,
                            plan: &mut TxCommitPlan|
     -> Result {
        let cur = get_virt_nlink(ino, vn)?;
        let next = if is_dir { 0 } else { cur.saturating_sub(1) };
        set_virt_nlink(ino, next, vn)?;
        if let Some(existing) = plan.nlink_updates.iter_mut().find(|u| u.ino == ino) {
            existing.new_nlink = next;
            existing.is_orphan = next == 0;
        } else {
            plan.nlink_updates.push(
                TxInodeNlinkSync {
                    ino,
                    new_nlink: next,
                    is_orphan: next == 0,
                    is_dir,
                },
                GFP_KERNEL,
            )?;
        }
        Ok(())
    };

    // 1. Validate root target directory D (and pin in touched_live_dirs).
    touch_live_dir(
        tx.target_dir_ino,
        &mut plan.touched_live_dirs,
        &mut virt_next_seq,
        &mut virt_dir_count,
    )?;

    // 2. Process whiteouts sorted deepest-first (`path_depth` descending).
    let mut wo_order: KVVec<(usize, usize)> = KVVec::new();
    tx.read_inner(|inner| -> Result {
        for (idx, wo) in inner.whiteouts.iter().enumerate() {
            wo_order.push((path_depth(wo.rel_path.as_slice()), idx), GFP_KERNEL)?;
        }
        Ok(())
    })?;
    crate::format::heap_sort_by(wo_order.as_mut_slice(), |a, b| b.0.cmp(&a.0));

    let mut whiteout_buf: KVec<u8> = KVec::new();
    let mut wo_flags = 0u32;
    for &(_, idx) in wo_order.iter() {
        whiteout_buf.clear();
        tx.read_inner(|inner| -> Result {
            if let Some(wo) = inner.whiteouts.get(idx) {
                whiteout_buf.extend_from_slice(wo.rel_path.as_slice(), GFP_KERNEL)?;
                wo_flags = wo.flags;
            }
            Ok(())
        })?;
        let rel = whiteout_buf.as_slice();
        let is_rmdir = (wo_flags & TX_UNLINK_RMDIR) != 0;
        let missing_ok = (wo_flags & TX_UNLINK_MISSING_OK) != 0;

        // Walk parent components from `target_dir_ino`.
        let mut cur_dir = tx.target_dir_ino;
        let mut missing_parent = false;
        let mut last_slash = 0usize;
        let mut found_slash = false;
        for (i, &b) in rel.iter().enumerate() {
            if b == b'/' {
                last_slash = i;
                found_slash = true;
            }
        }
        if found_slash {
            let mut start = 0usize;
            for i in 0..=last_slash {
                if i == last_slash || rel[i] == b'/' {
                    let comp = &rel[start..i];
                    match virt_lookup(cur_dir, comp, &virt_entries)? {
                        Some((cino, dt)) => {
                            if dt != (bindings::DT_DIR as u8) {
                                return Err(Error::from_errno(-(bindings::ENOTDIR as c_int)));
                            }
                            touch_live_dir(
                                cino,
                                &mut plan.touched_live_dirs,
                                &mut virt_next_seq,
                                &mut virt_dir_count,
                            )?;
                            cur_dir = cino;
                        }
                        None => {
                            missing_parent = true;
                            break;
                        }
                    }
                    start = i + 1;
                }
            }
        }
        if missing_parent {
            if missing_ok {
                continue;
            }
            return Err(ENOENT);
        }
        let leaf = if found_slash {
            &rel[last_slash + 1..]
        } else {
            rel
        };
        let Some((target_ino, dt)) = virt_lookup(cur_dir, leaf, &virt_entries)? else {
            if missing_ok {
                continue;
            }
            return Err(ENOENT);
        };
        let target_is_dir = dt == (bindings::DT_DIR as u8);
        if is_rmdir && !target_is_dir {
            return Err(Error::from_errno(-(bindings::ENOTDIR as c_int)));
        }
        if !is_rmdir && target_is_dir {
            return Err(Error::from_errno(-(bindings::EISDIR as c_int)));
        }
        if is_rmdir {
            let dp = lookup_live_dir(target_ino)?;
            let mut rem_children = unsafe { (*dp).read(|m| m.dir.count as i64) };
            unsafe { GranfsInode::dec_ref(dp) };
            for ve in virt_entries.iter() {
                if ve.dir_ino == target_ino && ve.child.is_none() {
                    rem_children -= 1;
                }
            }
            if rem_children > 0 {
                return Err(Error::from_errno(-(bindings::ENOTEMPTY as c_int)));
            }
            let p_nl = get_virt_nlink(cur_dir, &mut virt_nlink)?;
            let next_nl = p_nl.saturating_sub(1);
            set_virt_nlink(cur_dir, next_nl, &mut virt_nlink)?;
            if let Some(existing) = plan.nlink_updates.iter_mut().find(|u| u.ino == cur_dir) {
                existing.new_nlink = next_nl;
                existing.is_orphan = false;
                existing.is_dir = true;
            } else {
                plan.nlink_updates.push(
                    TxInodeNlinkSync {
                        ino: cur_dir,
                        new_nlink: next_nl,
                        is_orphan: false,
                        is_dir: true,
                    },
                    GFP_KERNEL,
                )?;
            }
        }

        touch_live_dir(
            cur_dir,
            &mut plan.touched_live_dirs,
            &mut virt_next_seq,
            &mut virt_dir_count,
        )?;
        let mut nm_k = KVec::with_capacity(leaf.len(), GFP_KERNEL)?;
        nm_k.extend_from_slice(leaf, GFP_KERNEL)?;
        let mut nm_inval = KVec::with_capacity(leaf.len(), GFP_KERNEL)?;
        nm_inval.extend_from_slice(leaf, GFP_KERNEL)?;
        let mut nm_ve = KVec::with_capacity(leaf.len(), GFP_KERNEL)?;
        nm_ve.extend_from_slice(leaf, GFP_KERNEL)?;

        plan.dir_removes.push(
            TxDirRemovePlan {
                dir_ino: cur_dir,
                name: nm_k,
                dir_seq: 0,
                removed_ino: target_ino,
            },
            GFP_KERNEL,
        )?;
        plan.dcache_invals.push(
            TxDcacheInval {
                parent_ino: cur_dir,
                name: nm_inval,
            },
            GFP_KERNEL,
        )?;
        virt_entries.push(
            VirtEntry {
                dir_ino: cur_dir,
                name: nm_ve,
                child: None,
            },
            GFP_KERNEL,
        )?;
        record_live_drop(target_ino, target_is_dir, &mut virt_nlink, &mut plan)?;
        if let Some(c) = virt_dir_count.iter_mut().find(|(d, _)| *d == cur_dir) {
            c.1 = c.1.saturating_sub(1);
        }
    }

    // 3. Iteratively walk staged subtree: overlay-merge matching live subdirs, promote new subtrees.
    let mut merge_q: KVVec<(u64, u64)> = KVVec::new();
    merge_q.push((tx.staging_root_ino, tx.target_dir_ino), GFP_KERNEL)?;
    let mut new_dir_q: KVVec<u64> = KVVec::new();
    let mut new_dir_inos: KVVec<u64> = KVVec::new();

    let mut q_idx = 0usize;
    while q_idx < merge_q.len() {
        let (staged_dir_ino, live_dir_ino) = merge_q[q_idx];
        q_idx += 1;
        touch_live_dir(
            live_dir_ino,
            &mut plan.touched_live_dirs,
            &mut virt_next_seq,
            &mut virt_dir_count,
        )?;
        let Some(sdp) = gsb.get_inode(staged_dir_ino) else {
            continue;
        };
        let mut children: KVVec<(KVec<u8>, u64, u8)> = KVVec::new();
        let cread = unsafe {
            (*sdp).read(|m| -> Result {
                for slot_opt in m.dir.slots.iter() {
                    if let Some(slot) = slot_opt {
                        let mut nm = KVec::with_capacity(slot.name.len(), GFP_KERNEL)?;
                        nm.extend_from_slice(slot.name.as_slice(), GFP_KERNEL)?;
                        children.push((nm, slot.ino, slot.d_type), GFP_KERNEL)?;
                    }
                }
                Ok(())
            })
        };
        unsafe { GranfsInode::dec_ref(sdp) };
        cread?;

        for (cname, cino, cdt) in children.into_iter() {
            let is_dir = cdt == (bindings::DT_DIR as u8);
            let live_hit = virt_lookup(live_dir_ino, cname.as_slice(), &virt_entries)?;
            if is_dir {
                if let Some((ex_ino, ex_dt)) = live_hit {
                    if ex_dt != (bindings::DT_DIR as u8) {
                        return Err(Error::from_errno(-(bindings::ENOTDIR as c_int)));
                    }
                    touch_live_dir(
                        ex_ino,
                        &mut plan.touched_live_dirs,
                        &mut virt_next_seq,
                        &mut virt_dir_count,
                    )?;
                    plan.merged_away_staged_dirs.push(cino, GFP_KERNEL)?;
                    merge_q.push((cino, ex_ino), GFP_KERNEL)?;
                    continue;
                }
                // Brand-new directory inserted into `live_dir_ino`.
                let p_nl = get_virt_nlink(live_dir_ino, &mut virt_nlink)?;
                let next_nl = p_nl.saturating_add(1);
                set_virt_nlink(live_dir_ino, next_nl, &mut virt_nlink)?;
                if let Some(existing) = plan
                    .nlink_updates
                    .iter_mut()
                    .find(|u| u.ino == live_dir_ino)
                {
                    existing.new_nlink = next_nl;
                    existing.is_orphan = false;
                    existing.is_dir = true;
                } else {
                    plan.nlink_updates.push(
                        TxInodeNlinkSync {
                            ino: live_dir_ino,
                            new_nlink: next_nl,
                            is_orphan: false,
                            is_dir: true,
                        },
                        GFP_KERNEL,
                    )?;
                }
                if !plan.promoted_staged_inos.iter().any(|&x| x == cino) {
                    plan.promoted_staged_inos.push(cino, GFP_KERNEL)?;
                }
                new_dir_inos.push(cino, GFP_KERNEL)?;
                new_dir_q.push(cino, GFP_KERNEL)?;
            } else {
                let mut replaced_ino = None;
                if let Some((ex_ino, ex_dt)) = live_hit {
                    if ex_dt == (bindings::DT_DIR as u8) {
                        return Err(Error::from_errno(-(bindings::EISDIR as c_int)));
                    }
                    replaced_ino = Some(ex_ino);
                    record_live_drop(ex_ino, false, &mut virt_nlink, &mut plan)?;
                }
                if !plan.promoted_staged_inos.iter().any(|&x| x == cino) {
                    plan.promoted_staged_inos.push(cino, GFP_KERNEL)?;
                }
                let iseq = alloc_virt_seq(live_dir_ino, &mut virt_next_seq)?;
                let mut nm_inval = KVec::with_capacity(cname.len(), GFP_KERNEL)?;
                nm_inval.extend_from_slice(cname.as_slice(), GFP_KERNEL)?;
                let mut nm_ve = KVec::with_capacity(cname.len(), GFP_KERNEL)?;
                nm_ve.extend_from_slice(cname.as_slice(), GFP_KERNEL)?;
                plan.dir_inserts.push(
                    TxDirInsertPlan {
                        dir_ino: live_dir_ino,
                        name: cname,
                        child_ino: cino,
                        d_type: cdt,
                        dir_seq: iseq,
                        replaced_ino,
                    },
                    GFP_KERNEL,
                )?;
                plan.dcache_invals.push(
                    TxDcacheInval {
                        parent_ino: live_dir_ino,
                        name: nm_inval,
                    },
                    GFP_KERNEL,
                )?;
                virt_entries.push(
                    VirtEntry {
                        dir_ino: live_dir_ino,
                        name: nm_ve,
                        child: Some((cino, cdt)),
                    },
                    GFP_KERNEL,
                )?;
                if replaced_ino.is_none() {
                    if let Some(c) = virt_dir_count.iter_mut().find(|(d, _)| *d == live_dir_ino) {
                        c.1 = c.1.saturating_add(1);
                    }
                }
                continue;
            }
            let iseq = alloc_virt_seq(live_dir_ino, &mut virt_next_seq)?;
            let mut nm_inval = KVec::with_capacity(cname.len(), GFP_KERNEL)?;
            nm_inval.extend_from_slice(cname.as_slice(), GFP_KERNEL)?;
            let mut nm_ve = KVec::with_capacity(cname.len(), GFP_KERNEL)?;
            nm_ve.extend_from_slice(cname.as_slice(), GFP_KERNEL)?;
            plan.dir_inserts.push(
                TxDirInsertPlan {
                    dir_ino: live_dir_ino,
                    name: cname,
                    child_ino: cino,
                    d_type: cdt,
                    dir_seq: iseq,
                    replaced_ino: None,
                },
                GFP_KERNEL,
            )?;
            plan.dcache_invals.push(
                TxDcacheInval {
                    parent_ino: live_dir_ino,
                    name: nm_inval,
                },
                GFP_KERNEL,
            )?;
            virt_entries.push(
                VirtEntry {
                    dir_ino: live_dir_ino,
                    name: nm_ve,
                    child: Some((cino, cdt)),
                },
                GFP_KERNEL,
            )?;
            if let Some(c) = virt_dir_count.iter_mut().find(|(d, _)| *d == live_dir_ino) {
                c.1 = c.1.saturating_add(1);
            }
        }
    }

    // Walk brand-new staged subdirectories iteratively to promote all descendants.
    let mut nq_idx = 0usize;
    while nq_idx < new_dir_q.len() {
        let sdir = new_dir_q[nq_idx];
        nq_idx += 1;
        let Some(sdp) = gsb.get_inode(sdir) else {
            continue;
        };
        let walk_r = unsafe {
            (*sdp).read(|m| -> Result {
                for slot_opt in m.dir.slots.iter() {
                    if let Some(slot) = slot_opt {
                        if !plan.promoted_staged_inos.iter().any(|&x| x == slot.ino) {
                            plan.promoted_staged_inos.push(slot.ino, GFP_KERNEL)?;
                        }
                        if slot.d_type == (bindings::DT_DIR as u8) {
                            new_dir_inos.push(slot.ino, GFP_KERNEL)?;
                            new_dir_q.push(slot.ino, GFP_KERNEL)?;
                        }
                    }
                }
                Ok(())
            })
        };
        unsafe { GranfsInode::dec_ref(sdp) };
        walk_r?;
    }

    // 4. Classify dropped live inodes (`nlink == 0`) strictly via `refcount > 2` (zero VFS locks!).
    for nu in plan.nlink_updates.iter_mut() {
        if nu.new_nlink == 0 {
            let p = gsb.get_or_fault_inode(nu.ino)?;
            // 1 ref in `gsb.shards` + 1 ref from `get_or_fault_inode` => `> 2` means VFS icache holds it.
            let pinned_by_vfs = unsafe { (*p).refcount.load(Ordering::Acquire) > 2 };
            unsafe { GranfsInode::dec_ref(p) };
            if pinned_by_vfs {
                nu.is_orphan = true;
                plan.orphan_inos.push(nu.ino, GFP_KERNEL)?;
            } else {
                nu.is_orphan = false;
                plan.dead_inos.push(nu.ino, GFP_KERNEL)?;
            }
        }
    }

    // 5. Collect `tx_runs` extents to promote and build `CapturedDirtyInode`s for commit.
    for &sino in plan.promoted_staged_inos.iter() {
        let Some(p) = gsb.get_inode(sino) else {
            return Err(EIO);
        };
        let is_new_dir = new_dir_inos.iter().any(|&d| d == sino);
        let cap_r = unsafe {
            (*p).read(|m| -> Result {
                for ext in m.extents.iter() {
                    if ext.birth_gen == TX_REFLINK_BIRTH_GEN {
                        plan.tx_reflink_extents_to_promote
                            .push((ext.phys_block, ext.phys_blocks), GFP_KERNEL)?;
                    } else {
                        plan.tx_extents_to_promote
                            .push((ext.phys_block, ext.phys_blocks), GFP_KERNEL)?;
                    }
                }
                for ext in m.verity_extents.iter() {
                    plan.tx_extents_to_promote
                        .push((ext.phys_block, ext.phys_blocks), GFP_KERNEL)?;
                }
                Ok(())
            })?;
            capture_staged_inode_for_commit(&*p, commit_birth_gen, is_new_dir)
        };
        unsafe { GranfsInode::dec_ref(p) };
        captured_inos.push(sino, GFP_KERNEL)?;
        captured.push(cap_r?, GFP_KERNEL)?;
    }

    // Remove dead inodes from `captured` and push onto `all_deleted`.
    for &dino in plan.dead_inos.iter() {
        if let Some(idx) = captured.iter().position(|c| c.ino == dino) {
            let _ = captured.remove(idx);
        }
        if !all_deleted.iter().any(|&x| x == dino) {
            all_deleted.push(dino, GFP_KERNEL)?;
        }
    }

    // Update surviving `nlink_updates` in `captured`.
    for nu in plan.nlink_updates.iter() {
        if nu.new_nlink == 0 && !nu.is_orphan {
            continue;
        }
        let idx = tx_find_or_push_cap(gsb, nu.ino, captured_inos, captured)?;
        let c = &mut captured[idx];
        c.nlink = nu.new_nlink;
        c.ctime = commit_now;
        c.flags |= DIRTY_ATTR;
        if nu.is_orphan {
            c.flags |= DIRTY_ORPHAN;
        }
    }

    // Merge planned `dir_removes` / `dir_inserts` into touched live dirs' `CapturedDirtyInode`s.
    for &ldir in plan.touched_live_dirs.iter() {
        let idx = tx_find_or_push_cap(gsb, ldir, captured_inos, captured)?;
        let c = &mut captured[idx];
        c.flags |= DIRTY_DIR | DIRTY_ATTR;
        if let Some(&(_, nl)) = virt_nlink.iter().find(|&&(k, _)| k == ldir) {
            c.nlink = nl;
        }
        if let Some(&(_, ns)) = virt_next_seq.iter().find(|&&(k, _)| k == ldir) {
            c.dir_next_seq = ns;
        }
        c.mtime = commit_now;
        c.ctime = commit_now;
        for rem in plan.dir_removes.iter() {
            if rem.dir_ino == ldir {
                let mut nm = KVec::with_capacity(rem.name.len(), GFP_KERNEL)?;
                nm.extend_from_slice(rem.name.as_slice(), GFP_KERNEL)?;
                c.dir_deltas.push(
                    DirDelta::Remove {
                        hash: inode::fnv1a_hash(rem.name.as_slice()),
                        name: nm,
                        dir_seq: rem.dir_seq,
                    },
                    GFP_KERNEL,
                )?;
            }
        }
        for ins in plan.dir_inserts.iter() {
            if ins.dir_ino == ldir {
                let mut nm = KVec::with_capacity(ins.name.len(), GFP_KERNEL)?;
                nm.extend_from_slice(ins.name.as_slice(), GFP_KERNEL)?;
                c.dir_deltas.push(
                    DirDelta::Insert {
                        hash: inode::fnv1a_hash(ins.name.as_slice()),
                        name: nm,
                        child_ino: ins.child_ino,
                        d_type: ins.d_type,
                        dir_seq: ins.dir_seq,
                    },
                    GFP_KERNEL,
                )?;
            }
        }
        plan.dir_attr_syncs.push(
            TxDirAttrSync {
                dir_ino: ldir,
                new_size: c.size,
                mtime_sec: commit_now.sec,
                mtime_nsec: commit_now.nsec,
            },
            GFP_KERNEL,
        )?;
    }

    Ok(plan)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn finalize_tx_commit_in_ram(
    gsb: &GranfsSb,
    tx_ptr: *mut TxState,
    plan: &TxCommitPlan,
    commit_birth_gen: u64,
    wal_seq: u64,
    commit_now: Timestamp,
    new_live_inodes: u64,
    new_orphans: u64,
) {
    // 1. Apply removes & inserts to live directories and bump `tx_gen`.
    for rem in plan.dir_removes.iter() {
        if let Some(p) = gsb.get_inode(rem.dir_ino) {
            unsafe {
                (*p).write(|m| {
                    m.dir.remove(rem.name.as_slice());
                    m.mtime = commit_now;
                    m.ctime = commit_now;
                });
                gsb.bump_dir_tx_gen(&*p);
                GranfsInode::dec_ref(p);
            }
        }
    }
    for ins in plan.dir_inserts.iter() {
        if let Some(p) = gsb.get_inode(ins.dir_ino) {
            unsafe {
                (*p).write(|m| {
                    let _ = m.dir.insert_with_seq(
                        ins.name.as_slice(),
                        ins.child_ino,
                        ins.d_type,
                        ins.dir_seq,
                    );
                    if m.dir.next_seq <= ins.dir_seq {
                        m.dir.next_seq = ins.dir_seq.saturating_add(1);
                    }
                    m.mtime = commit_now;
                    m.ctime = commit_now;
                });
                gsb.bump_dir_tx_gen(&*p);
                GranfsInode::dec_ref(p);
            }
        }
    }
    for nu in plan.nlink_updates.iter() {
        if let Some(p) = gsb.get_inode(nu.ino) {
            unsafe {
                (*p).write(|m| {
                    m.nlink = nu.new_nlink;
                    m.ctime = commit_now;
                });
                GranfsInode::dec_ref(p);
            }
        }
    }

    // 2. Promote staged inodes into live durable namespace (`tx_id = 0`, real `birth_gen`).
    for &sino in plan.promoted_staged_inos.iter() {
        if let Some(p) = gsb.get_inode(sino) {
            unsafe {
                (*p).write(|m| {
                    m.extents.set_all_birth_gen(commit_birth_gen);
                    m.verity_extents.set_all_birth_gen(commit_birth_gen);
                });
                (*p).tx_id.store(0, Ordering::Release);
                clear_dirty_inode_after_commit(&*p);
                GranfsInode::dec_ref(p);
            }
        }
    }

    // 3. Remove merged-away staged dirs and staging root from `gsb.shards`.
    let tx = unsafe { &*tx_ptr };
    for &mdir in plan.merged_away_staged_dirs.iter() {
        if let Some(p) = gsb.get_inode(mdir) {
            unsafe {
                (*p).write(|m| {
                    m.dir.clear();
                    m.nlink = 0;
                });
                gsb.remove_inode(mdir);
                GranfsInode::dec_ref(p);
            }
        }
    }
    if let Some(p) = gsb.get_inode(tx.staging_root_ino) {
        unsafe {
            (*p).write(|m| {
                m.dir.clear();
                m.nlink = 0;
            });
            gsb.remove_inode(tx.staging_root_ino);
            GranfsInode::dec_ref(p);
        }
    }

    // 4. Defer-free unreferenced dead inodes removed by whiteouts/replacements.
    for &dino in plan.dead_inos.iter() {
        if let Some(p) = gsb.get_inode(dino) {
            unsafe {
                (*p).write(|m| {
                    if m.is_inline && !m.inline_data.is_empty() {
                        gsb.inline_ram_used
                            .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                        m.inline_data.clear();
                    }
                    for ext in m.extents.iter() {
                        if !gsb.is_extent_protected_by_snap(ext.birth_gen) {
                            let _ = gsb.allocator.dec_ref_deferred(
                                ext.phys_block,
                                ext.phys_blocks,
                                wal_seq,
                            );
                        }
                    }
                    for ext in m.verity_extents.iter() {
                        for b in 0..ext.phys_blocks {
                            gsb.metacache.invalidate_block(ext.phys_block + b);
                        }
                        if !gsb.is_extent_protected_by_snap(ext.birth_gen) {
                            let _ = gsb.allocator.dec_ref_deferred(
                                ext.phys_block,
                                ext.phys_blocks,
                                wal_seq,
                            );
                        }
                    }
                    m.extents.clear();
                    m.verity_extents.clear();
                    m.verity_root = None;
                    m.block_crcs.clear();
                });
                gsb.remove_inode(dino);
                GranfsInode::dec_ref(p);
            }
        }
    }

    gsb.live_inode_count
        .store(new_live_inodes, Ordering::Release);
    gsb.orphan_count.store(new_orphans, Ordering::Release);
    tx.state.store(TX_STATE_COMMITTED, Ordering::Release);
    tx.write_inner(|inner| {
        inner.staged_ino_list.clear();
        inner.whiteouts.clear();
    });
    tx.staged_bytes.store(0, Ordering::Release);
    tx.staged_inodes.store(0, Ordering::Release);
    if let Some(rm) = gsb.tx_table.remove(tx.tx_id) {
        unsafe { TxTable::put(rm) };
    }
}

unsafe fn granfs_ioctl_tx_begin(
    file: *mut bindings::file,
    inode: *mut bindings::inode,
    gsb: &GranfsSb,
    arg: c_ulong,
) -> c_long {
    if gsb.is_shutdown() {
        return EIO.to_errno() as c_long;
    }
    let sb = unsafe { (*inode).i_sb };
    if unsafe { bindings::granfs_sb_rdonly(sb) } || gsb.norecovery.load(Ordering::Acquire) {
        return EROFS.to_errno() as c_long;
    }
    if unsafe { (*inode).i_private.is_null() } {
        return EINVAL.to_errno() as c_long;
    }
    let mode_fmt = unsafe { (*inode).i_mode as u32 } & (bindings::S_IFMT as u32);
    if mode_fmt != (bindings::S_IFDIR as u32) {
        return (-(bindings::ENOTDIR as c_int)) as c_long;
    }
    let dir_gi = unsafe { get_gi(inode) };
    if dir_gi.is_ephemeral() || dir_gi.is_tx_staged() {
        return EINVAL.to_errno() as c_long;
    }
    let perm_rc = unsafe { bindings::granfs_inode_permission_write(file, inode) };
    if perm_rc < 0 {
        return perm_rc as c_long;
    }

    let mut req: GranfsTxBeginArgs = unsafe { core::mem::zeroed() };
    let rem = unsafe {
        bindings::granfs_copy_from_user(
            (&mut req as *mut GranfsTxBeginArgs).cast(),
            arg as *const c_void,
            core::mem::size_of::<GranfsTxBeginArgs>(),
        )
    };
    if rem != 0 {
        return EFAULT.to_errno() as c_long;
    }
    if req.flags != 0 {
        return EINVAL.to_errno() as c_long;
    }
    if gsb.next_ino.load(Ordering::Relaxed) > format::MAX_REAL_INO {
        return ENOSPC.to_errno() as c_long;
    }

    let snapshot_dir_seq = gsb.global_dir_seq.load(Ordering::Acquire);
    let staging_root_ino = gsb.alloc_ino();
    let uid = unsafe { bindings::granfs_current_uid() };
    let gid = unsafe { bindings::granfs_current_gid() };
    let staging_gi = match GranfsInode::new(
        staging_root_ino,
        (bindings::S_IFDIR as u32) | 0o700,
        uid,
        gid,
        2,
    ) {
        Ok(p) => p,
        Err(e) => return e.to_errno() as c_long,
    };
    let tx_ptr = match gsb
        .tx_table
        .insert_new(dir_gi.ino, staging_root_ino, snapshot_dir_seq)
    {
        Ok(tp) => tp,
        Err(e) => {
            unsafe { GranfsInode::dec_ref(staging_gi) };
            return e.to_errno() as c_long;
        }
    };
    let tx_id = unsafe { (*tx_ptr).tx_id };
    unsafe {
        (*staging_gi).tx_id.store(tx_id, Ordering::Release);
        (*staging_gi).is_tx_root.store(true, Ordering::Release);
        (*staging_gi).dir_loaded.store(true, Ordering::Release);
        (*staging_gi).xattrs_loaded.store(true, Ordering::Release);
        (*staging_gi).crcs_loaded.store(true, Ordering::Release);
    }
    if let Err(e) = gsb.insert_inode(staging_root_ino, staging_gi) {
        if let Some(rm) = gsb.tx_table.remove(tx_id) {
            unsafe { TxTable::put(rm) };
        }
        unsafe { GranfsInode::dec_ref(staging_gi) };
        return e.to_errno() as c_long;
    }
    let vfs_staging = unsafe { bindings::new_inode(sb) };
    if vfs_staging.is_null() {
        gsb.remove_inode(staging_root_ino);
        if let Some(rm) = gsb.tx_table.remove(tx_id) {
            unsafe { TxTable::put(rm) };
        }
        unsafe { GranfsInode::dec_ref(staging_gi) };
        return ENOMEM.to_errno() as c_long;
    }
    unsafe {
        (*vfs_staging).i_ino = staging_root_ino as c_ulong;
        populate_vfs_inode(sb, vfs_staging, staging_gi);
        bindings::granfs_inode_init_ts(vfs_staging);
    }

    let mut out_file: *mut bindings::file = ptr::null_mut();
    let mut out_dentry: *mut bindings::dentry = ptr::null_mut();
    let fd = unsafe {
        bindings::granfs_tx_prep_dir_fd(
            file,
            vfs_staging,
            &GRANFS_TX_ROOT_FOPS.0,
            &mut out_file,
            &mut out_dentry,
        )
    };
    // Release our local refs (`d_make_root(igrab)` took its own VFS ref).
    unsafe {
        bindings::iput(vfs_staging);
        GranfsInode::dec_ref(staging_gi);
    }
    if fd < 0 {
        gsb.remove_inode(staging_root_ino);
        if let Some(rm) = gsb.tx_table.remove(tx_id) {
            unsafe { TxTable::put(rm) };
        }
        return fd as c_long;
    }
    unsafe {
        (*tx_ptr)
            .staging_dentry
            .store(out_dentry, Ordering::Release);
    }

    req.tx_fd = fd;
    req.tx_id = tx_id;
    let rem2 = unsafe {
        bindings::granfs_copy_to_user(
            arg as *mut c_void,
            (&req as *const GranfsTxBeginArgs).cast(),
            core::mem::size_of::<GranfsTxBeginArgs>(),
        )
    };
    if rem2 != 0 {
        unsafe {
            let sd = (*tx_ptr)
                .staging_dentry
                .swap(ptr::null_mut(), Ordering::AcqRel);
            bindings::granfs_tx_abort_fd(fd, out_file, sd);
        }
        gsb.remove_inode(staging_root_ino);
        if let Some(rm) = gsb.tx_table.remove(tx_id) {
            unsafe { TxTable::put(rm) };
        }
        return EFAULT.to_errno() as c_long;
    }
    // SAFETY: `fd` and `out_file` are valid after `granfs_tx_prep_dir_fd` succeeded and
    // `tx.staging_dentry` is already published before exposing `fd` to userspace.
    unsafe { bindings::granfs_tx_install_fd(fd, out_file) };
    0
}

unsafe fn granfs_ioctl_tx_unlink(
    inode: *mut bindings::inode,
    gsb: &GranfsSb,
    arg: c_ulong,
) -> c_long {
    if gsb.is_shutdown() {
        return EIO.to_errno() as c_long;
    }
    if unsafe { (*inode).i_private.is_null() } {
        return EINVAL.to_errno() as c_long;
    }
    let gi = unsafe { get_gi(inode) };
    let tx_id = gi.tx_id.load(Ordering::Acquire);
    if tx_id == 0 || !gi.is_tx_root.load(Ordering::Acquire) {
        return EINVAL.to_errno() as c_long;
    }
    let mut req: GranfsTxUnlinkArgs = unsafe { core::mem::zeroed() };
    let rem = unsafe {
        bindings::granfs_copy_from_user(
            (&mut req as *mut GranfsTxUnlinkArgs).cast(),
            arg as *const c_void,
            core::mem::size_of::<GranfsTxUnlinkArgs>(),
        )
    };
    if rem != 0 {
        return EFAULT.to_errno() as c_long;
    }
    if (req.flags & !(TX_UNLINK_MISSING_OK | TX_UNLINK_RMDIR)) != 0
        || req.path_len == 0
        || req.path_len > 4096
    {
        return EINVAL.to_errno() as c_long;
    }
    let mut raw_path = KVec::new();
    if raw_path.resize(req.path_len as usize, 0, GFP_KERNEL).is_err() {
        return ENOMEM.to_errno() as c_long;
    }
    let rem_p = unsafe {
        bindings::granfs_copy_from_user(
            raw_path.as_mut_ptr().cast(),
            req.path_ptr as *const c_void,
            req.path_len as usize,
        )
    };
    if rem_p != 0 {
        return EFAULT.to_errno() as c_long;
    }
    let rel_path = match validate_tx_rel_path(raw_path.as_slice()) {
        Ok(v) => v,
        Err(e) => return e.to_errno() as c_long,
    };
    let Some(tp) = gsb.tx_table.get(tx_id) else {
        return estale_err().to_errno() as c_long;
    };
    let res = unsafe { (*tp).record_whiteout(rel_path, req.flags) };
    unsafe { TxTable::put(tp) };
    match res {
        Ok(()) => 0,
        Err(e) => e.to_errno() as c_long,
    }
}

unsafe fn granfs_ioctl_tx_abort(inode: *mut bindings::inode, gsb: &GranfsSb) -> c_long {
    if unsafe { (*inode).i_private.is_null() } {
        return EINVAL.to_errno() as c_long;
    }
    let gi = unsafe { get_gi(inode) };
    let tx_id = gi.tx_id.load(Ordering::Acquire);
    if tx_id == 0 || !gi.is_tx_root.load(Ordering::Acquire) {
        return EINVAL.to_errno() as c_long;
    }
    let Some(tp) = gsb.tx_table.get(tx_id) else {
        return estale_err().to_errno() as c_long;
    };
    unsafe {
        granfs_tx_abort_and_reclaim(gsb, tp, true);
        TxTable::put(tp);
    }
    0
}

unsafe fn granfs_ioctl_tx_commit(
    _file: *mut bindings::file,
    inode: *mut bindings::inode,
    gsb: &GranfsSb,
    arg: c_ulong,
) -> c_long {
    if gsb.is_shutdown() {
        return EIO.to_errno() as c_long;
    }
    let sb = unsafe { (*inode).i_sb };
    if unsafe { bindings::granfs_sb_rdonly(sb) } || gsb.norecovery.load(Ordering::Acquire) {
        return EROFS.to_errno() as c_long;
    }
    if unsafe { (*inode).i_private.is_null() } {
        return EINVAL.to_errno() as c_long;
    }
    let gi = unsafe { get_gi(inode) };
    let tx_id = gi.tx_id.load(Ordering::Acquire);
    if tx_id == 0 || !gi.is_tx_root.load(Ordering::Acquire) {
        return EINVAL.to_errno() as c_long;
    }
    let mut req: GranfsTxCommitArgs = unsafe { core::mem::zeroed() };
    let rem = unsafe {
        bindings::granfs_copy_from_user(
            (&mut req as *mut GranfsTxCommitArgs).cast(),
            arg as *const c_void,
            core::mem::size_of::<GranfsTxCommitArgs>(),
        )
    };
    if rem != 0 {
        return EFAULT.to_errno() as c_long;
    }
    if req.flags != 0 {
        return EINVAL.to_errno() as c_long;
    }
    let Some(tp) = gsb.tx_table.get(tx_id) else {
        return estale_err().to_errno() as c_long;
    };

    // Phase 0 (NO `sb_meta_lock`, NO `checkpoint_quiesce`): transition OPEN -> COMMITTING,
    // flush every staged inode's page cache + DIO, and issue M6 device flush.
    let flush_inos = unsafe {
        (*tp).write_inner(|inner| -> Result<KVVec<u64>> {
            let cur = (*tp).state.load(Ordering::Acquire);
            if cur != TX_STATE_OPEN {
                return Err(estale_err());
            }
            (*tp).state.store(TX_STATE_COMMITTING, Ordering::Release);
            let mut v = KVVec::new();
            for &ino in inner.staged_ino_list.iter() {
                v.push(ino, GFP_KERNEL)?;
            }
            v.push((*tp).staging_root_ino, GFP_KERNEL)?;
            Ok(v)
        })
    };
    let flush_inos = match flush_inos {
        Ok(v) => v,
        Err(e) => {
            unsafe { TxTable::put(tp) };
            return e.to_errno() as c_long;
        }
    };
    for &sino in flush_inos.iter() {
        let rc = unsafe { bindings::granfs_filemap_flush_if_cached(sb, sino) };
        if rc < 0 {
            unsafe {
                (*tp).state.store(TX_STATE_OPEN, Ordering::Release);
                TxTable::put(tp);
            }
            return rc as c_long;
        }
    }
    let frc = unsafe { bindings::granfs_bdev_flush(gsb.bdev) };
    if frc < 0 {
        unsafe {
            (*tp).state.store(TX_STATE_OPEN, Ordering::Release);
            TxTable::put(tp);
        }
        return frc as c_long;
    }

    // Phase 1 (under `sb_meta_lock -> checkpoint_quiesce(write)`): single atomic CoW flip!
    unsafe { bindings::granfs_mutex_lock(gsb.sb_meta_lock.get()) };
    let commit_res = gsb.write_checkpoint_locked_with_tx(tp);
    unsafe { bindings::granfs_mutex_unlock(gsb.sb_meta_lock.get()) };

    let (new_gen, plan) = match commit_res {
        Ok(v) => v,
        Err(e) => {
            unsafe { TxTable::put(tp) };
            return e.to_errno() as c_long;
        }
    };

    // Phase 2 (strictly AFTER releasing `checkpoint_quiesce` and `sb_meta_lock`):
    // 1. Drain staging dentry tree so no unhashed/stale aliases linger before `umount`.
    let sd = unsafe { (*tp).staging_dentry.swap(ptr::null_mut(), Ordering::AcqRel) };
    if !sd.is_null() {
        unsafe {
            bindings::granfs_shrink_dcache_parent(sd);
            bindings::granfs_dput(sd);
        }
    }
    // 2. Sync VFS icache nlink and directory attributes.
    for nu in plan.nlink_updates.iter() {
        unsafe { bindings::granfs_icache_sync_nlink(sb, nu.ino, nu.new_nlink) };
    }
    for da in plan.dir_attr_syncs.iter() {
        unsafe {
            bindings::granfs_icache_sync_dir_attr(
                sb,
                da.dir_ino,
                da.new_size,
                da.mtime_sec,
                da.mtime_nsec,
            );
        }
    }
    // 3. Invalidate BOTH positive & negative cached dentries!
    for inv in plan.dcache_invals.iter() {
        unsafe {
            bindings::granfs_dcache_invalidate_child(
                sb,
                inv.parent_ino,
                inv.name.as_ptr().cast(),
                inv.name.len(),
            );
        }
    }
    unsafe { TxTable::put(tp) };

    req.generation = new_gen;
    req.committed_inodes = plan.promoted_staged_inos.len() as u64;
    let rem2 = unsafe {
        bindings::granfs_copy_to_user(
            arg as *mut c_void,
            (&req as *const GranfsTxCommitArgs).cast(),
            core::mem::size_of::<GranfsTxCommitArgs>(),
        )
    };
    if rem2 != 0 {
        EFAULT.to_errno() as c_long
    } else {
        0
    }
}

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

unsafe extern "C" fn granfs_fiemap(
    inode: *mut bindings::inode,
    fieinfo: *mut bindings::fiemap_extent_info,
    start: u64,
    len: u64,
) -> c_int {
    if unsafe { (*inode).i_private.is_null() } {
        return -(bindings::EOPNOTSUPP as c_int);
    }
    let gi = unsafe { get_gi(inode) };
    if gi.is_inline_atomic.load(Ordering::Acquire) {
        let sz = unsafe { bindings::granfs_i_size_read(inode) as u64 };
        return unsafe { bindings::granfs_fiemap_inline(inode, fieinfo, start, len, sz) };
    }
    unsafe {
        bindings::granfs_inode_lock_shared(inode);
        let rc = bindings::granfs_iomap_fiemap(inode, fieinfo, start, len, &GRANFS_IOMAP_OPS);
        bindings::granfs_inode_unlock_shared(inode);
        rc
    }
}

static GRANFS_FILE_IOPS: bindings::inode_operations = {
    let mut i: bindings::inode_operations = unsafe { core::mem::zeroed() };
    i.setattr = Some(granfs_setattr);
    i.getattr = Some(granfs_getattr);
    i.listxattr = Some(granfs_listxattr);
    i.get_inode_acl = Some(granfs_get_inode_acl);
    i.set_acl = Some(granfs_set_acl);
    i.fileattr_get = Some(granfs_fileattr_get);
    i.fileattr_set = Some(granfs_fileattr_set);
    i.fiemap = Some(granfs_fiemap);
    i
};

static GRANFS_SYMLINK_IOPS: bindings::inode_operations = {
    let mut i: bindings::inode_operations = unsafe { core::mem::zeroed() };
    i.get_link = Some(granfs_get_link);
    i.getattr = Some(granfs_getattr);
    i.setattr = Some(granfs_setattr);
    i.listxattr = Some(granfs_listxattr);
    i
};

// =============================================================================
// Superblock Operations & Mount / Unmount / Crash Recovery
// =============================================================================

unsafe extern "C" fn granfs_dirty_inode(inode: *mut bindings::inode, _flags: c_int) {
    if unsafe { (*inode).i_private.is_null() } {
        return;
    }
    let sb = unsafe { (*inode).i_sb };
    if unsafe { bindings::granfs_sb_rdonly(sb) } {
        return;
    }
    let gi = unsafe { get_gi(inode) };
    let _ = unsafe { sync_vfs_times_to_gi(inode, gi) };
    if gi.is_ephemeral_child() || gi.is_tx_staged() {
        gi.times_dirty.store(false, Ordering::Release);
    }
}

unsafe extern "C" fn granfs_write_inode(
    inode: *mut bindings::inode,
    _wbc: *mut bindings::writeback_control,
) -> c_int {
    if unsafe { (*inode).i_private.is_null() } {
        return 0;
    }
    let sb = unsafe { (*inode).i_sb };
    let gsb = unsafe { get_gsb(sb) };
    if unsafe { bindings::granfs_sb_rdonly(sb) } || gsb.is_shutdown() {
        return 0;
    }
    let gi = unsafe { get_gi(inode) };
    let _ = unsafe { sync_vfs_times_to_gi(inode, gi) };
    if gi.is_ephemeral_child() || gi.is_tx_staged() {
        gi.times_dirty.store(false, Ordering::Release);
        return 0;
    }
    if gi.times_dirty.swap(false, Ordering::AcqRel) {
        let q = match gsb.begin_mutation() {
            Ok(q) => q,
            Err(e) => {
                gi.times_dirty.store(true, Ordering::Release);
                return e.to_errno();
            }
        };
        let (atime, mtime, ctime) = gi.read(|m| (m.atime, m.mtime, m.ctime));
        let w_res = gsb.wal.append(WalOp::SetTimes {
            ino: gi.ino,
            atime,
            mtime,
            ctime,
        });
        if let Ok(seq) = w_res {
            gsb.mark_dirty(gi, DIRTY_ATTR, seq);
        }
        let _ = gsb.finish_mutation(q);
        if let Err(e) = w_res {
            gi.times_dirty.store(true, Ordering::Release);
            return e.to_errno();
        }
    }
    0
}

unsafe extern "C" fn granfs_evict_inode(inode: *mut bindings::inode) {
    let sb = unsafe { (*inode).i_sb };
    let pre_ro = unsafe { bindings::granfs_sb_rdonly(sb) };
    let gsb_pre = if unsafe { (*inode).i_private.is_null() } {
        None
    } else {
        Some(unsafe { get_gsb(sb) })
    };
    if !pre_ro
        && !unsafe { (*inode).i_private.is_null() }
        && unsafe { (*inode).__bindgen_anon_1.i_nlink } > 0
    {
        let gi = unsafe { get_gi(inode) };
        let _ = unsafe { sync_vfs_times_to_gi(inode, gi) };
        if gi.is_ephemeral_child() || gi.is_tx_staged() {
            gi.times_dirty.store(false, Ordering::Release);
        } else if let Some(gsb) = gsb_pre {
            if !gsb.is_shutdown()
                && !gsb.unmounting.load(Ordering::Acquire)
                && gi.times_dirty.swap(false, Ordering::AcqRel)
            {
                if let Ok(q) = gsb.begin_mutation() {
                    let (atime, mtime, ctime) = gi.read(|m| (m.atime, m.mtime, m.ctime));
                    if let Ok(seq) = gsb.wal.append(WalOp::SetTimes {
                        ino: gi.ino,
                        atime,
                        mtime,
                        ctime,
                    }) {
                        gsb.mark_dirty(gi, DIRTY_ATTR, seq);
                    }
                    let _ = gsb.finish_mutation(q);
                }
            }
        }
    }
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
        gi.pending_new_blks.store(0, Ordering::Release);
        let rem_pending = gi.pending_alloc_blks.swap(0, Ordering::AcqRel);
        if rem_pending > 0 {
            let _ = gsb.pending_alloc_blks.try_update(
                Ordering::AcqRel,
                Ordering::Acquire,
                |cur| Some(cur.saturating_sub(rem_pending)),
            );
        }
        if unsafe { (*inode).__bindgen_anon_1.i_nlink } == 0 {
            if gi.is_tx_staged() {
                let tx_id = gi.tx_id.load(Ordering::Acquire);
                let mut freed_bytes = 0u64;
                gi.write(|m| {
                    if m.is_inline && !m.inline_data.is_empty() {
                        gsb.inline_ram_used
                            .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                        m.inline_data.clear();
                    }
                    for ext in m.extents.iter() {
                        if ext.birth_gen == TX_REFLINK_BIRTH_GEN {
                            let _ = gsb
                                .allocator
                                .release_tx_pinned_range(ext.phys_block, ext.phys_blocks);
                        } else {
                            let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
                            freed_bytes = freed_bytes
                                .saturating_add(ext.phys_blocks.saturating_mul(BLOCK_SIZE_U64));
                        }
                    }
                    for ext in m.verity_extents.iter() {
                        for b in 0..ext.phys_blocks {
                            gsb.metacache.invalidate_block(ext.phys_block + b);
                        }
                        let _ = gsb.allocator.free_tx_range(ext.phys_block, ext.phys_blocks);
                        freed_bytes = freed_bytes
                            .saturating_add(ext.phys_blocks.saturating_mul(BLOCK_SIZE_U64));
                    }
                    m.extents.clear();
                    m.verity_extents.clear();
                    m.verity_root = None;
                    m.block_crcs.clear();
                });
                gsb.remove_inode(gi.ino);
                if let Some(tp) = gsb.tx_table.get(tx_id) {
                    // SAFETY: `tp` is refcounted by `tx_table.get`.
                    unsafe {
                        (*tp).release_bytes(freed_bytes);
                        (*tp).release_inode_slot();
                        TxTable::put(tp);
                    }
                }
            } else if gi.is_ephemeral_child() {
                gi.write(|m| {
                    if m.is_inline && !m.inline_data.is_empty() {
                        gsb.inline_ram_used
                            .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                        m.inline_data.clear();
                    }
                    for ext in m.extents.iter() {
                        let _ = gsb.allocator.free_ephemeral(ext.phys_block, ext.phys_blocks);
                    }
                    m.extents.clear();
                    m.block_crcs.clear();
                });
                gsb.remove_inode(gi.ino);
                gsb.ephemeral_inode_count.fetch_sub(1, Ordering::Relaxed);
            } else {
                let ro = unsafe { bindings::granfs_sb_rdonly(sb) } || gsb.is_shutdown();
                let evict_q = if !ro {
                    unsafe { bindings::granfs_rwsem_down_read(gsb.checkpoint_quiesce.get()) };
                    Some(QuiesceReadGuard(&gsb.checkpoint_quiesce))
                } else {
                    None
                };
                let was_uncheckpointed = (gi.dirty_flags.load(Ordering::Acquire) & DIRTY_NEW) != 0;
                let mut del_seq = None;
                if !ro {
                    if gsb.wal.append(WalOp::DeleteInode { ino: gi.ino }).is_ok() {
                        del_seq = Some(gsb.wal.current_seq());
                    }
                }
                gsb.invalidate_inode_hot_pack(gi);
                // Free physical extents & inline RAM when last link AND last open fd close!
                gi.write(|m| {
                    if m.is_inline && !m.inline_data.is_empty() {
                        gsb.inline_ram_used
                            .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                        m.inline_data.clear();
                    }
                    for ext in m.extents.iter() {
                        if gsb.is_extent_protected_by_snap(ext.birth_gen) {
                            continue;
                        }
                        if let Some(dseq) = del_seq {
                            let _ = gsb
                                .allocator
                                .dec_ref_deferred(ext.phys_block, ext.phys_blocks, dseq);
                        } else if ro {
                            let _ = gsb.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                        }
                    }
                    for ext in m.verity_extents.iter() {
                        for b in 0..ext.phys_blocks {
                            gsb.metacache.invalidate_block(ext.phys_block + b);
                        }
                        if gsb.is_extent_protected_by_snap(ext.birth_gen) {
                            continue;
                        }
                        if let Some(dseq) = del_seq {
                            let _ = gsb
                                .allocator
                                .dec_ref_deferred(ext.phys_block, ext.phys_blocks, dseq);
                        } else if ro {
                            let _ = gsb.allocator.dec_ref(ext.phys_block, ext.phys_blocks);
                        }
                    }
                    m.extents.clear();
                    m.verity_extents.clear();
                    m.verity_root = None;
                    m.block_crcs.clear();
                });
                let (old, newly_marked) = gsb.shards[GranfsSb::shard_idx(gi.ino)]
                    .remove_and_mark_deleted(gi.ino, del_seq.is_some() && !was_uncheckpointed);
                if let Some(old_p) = old {
                    gsb.approx_inodes.fetch_sub(1, Ordering::Relaxed);
                    unsafe { GranfsInode::dec_ref(old_p) };
                }
                atomic_saturating_sub_u64(&gsb.live_inode_count, 1);
                atomic_saturating_sub_u64(&gsb.orphan_count, 1);
                if newly_marked {
                    gsb.dirty_inode_count.fetch_add(1, Ordering::Relaxed);
                }
                drop(evict_q);
                if !ro {
                    gsb.maybe_checkpoint_backpressure();
                    if gsb.allocator.deferred_blocks() > 0
                        && gsb.wal.sync_to_with(gsb.wal.current_seq(), false).is_ok()
                    {
                        gsb.reap_deferred(gsb.wal.durable_seq());
                    }
                }
            }
        } else if gi.ino > ROOT_INO
            && !gi.is_ephemeral_child()
            && !gi.is_tx_staged()
            && (!gi.is_ephemeral_root() || gi.read(|m| m.dir.is_empty()))
            && gi.dirty_flags.load(Ordering::Acquire) == 0
            && !gi.dirty_listed.load(Ordering::Acquire)
            && !gi.times_dirty.load(Ordering::Acquire)
        {
            // Evict clean `i_nlink > 0` inode from `gsb.shards` so live-inode RAM stays bounded!
            let open_tx = gsb.tx_table.open_tx_count.load(Ordering::Acquire);
            let min_seq = gsb.tx_table.min_open_tx_seq.load(Ordering::Acquire);
            if let Some(old) = gsb.shards[GranfsSb::shard_idx(gi.ino)].remove_if_clean(
                gi.ino,
                &gsb.checkpoint_persisting,
                open_tx,
                min_seq,
            ) {
                gsb.approx_inodes.fetch_sub(1, Ordering::Relaxed);
                unsafe {
                    (*old).read(|m| {
                        if m.is_inline && !m.inline_data.is_empty() {
                            gsb.inline_ram_used
                                .fetch_sub(m.inline_data.len() as u64, Ordering::Relaxed);
                        }
                    });
                    GranfsInode::dec_ref(old);
                }
            }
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
    let free = gsb.available_data_blocks();
    let quota_max = gsb.max_inodes.load(Ordering::Relaxed);
    let used_files = gsb.live_inode_count.load(Ordering::Relaxed);
    let (max_files, free_files) = if quota_max > 0 {
        (quota_max, quota_max.saturating_sub(used_files))
    } else {
        (used_files.saturating_add(free), free)
    };
    unsafe {
        (*buf).f_type = GRANFS_SUPER_MAGIC as c_long;
        (*buf).f_bsize = BLOCK_SIZE as c_long;
        (*buf).f_frsize = BLOCK_SIZE as c_long;
        (*buf).f_blocks = total;
        (*buf).f_bfree = free;
        (*buf).f_bavail = free;
        (*buf).f_files = max_files;
        (*buf).f_ffree = free_files;
        (*buf).f_namelen = 255;
        bindings::granfs_statfs_set_fsid(buf, (*gsb.sb_disk.get()).uuid.as_ptr());
    }
    0
}

unsafe extern "C" fn granfs_sync_fs(sb: *mut bindings::super_block, wait: c_int) -> c_int {
    let gsb = unsafe { get_gsb(sb) };
    if gsb.is_shutdown() {
        return EIO.to_errno();
    }
    if unsafe { bindings::granfs_sb_rdonly(sb) } {
        return 0;
    }
    if let Err(e) = gsb.wal.flush_all(wait != 0) {
        return e.to_errno();
    }
    gsb.reap_deferred(gsb.wal.durable_seq());
    if wait != 0 && (gsb.wal.should_checkpoint() || gsb.dirty_watermark_due()) {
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
            gsb.auto_snap_enabled.store(false, Ordering::Release);
            let _ = bindings::granfs_cancel_delayed_work_sync(gsb.ckpt_work.get());
            let _ = bindings::granfs_cancel_delayed_work_sync(gsb.auto_snap_work.dwork.get());
            gsb.dedup.stop_and_drain();
            if !gsb.ioend_wq.is_null() {
                bindings::granfs_flush_wq(gsb.ioend_wq);
            }
            let leftover_txs = gsb.tx_table.drain_all();
            for &tp in leftover_txs.iter() {
                // SAFETY: `put_super` owns the drained table entries.
                granfs_tx_abort_and_reclaim(gsb, tp, false);
                TxTable::put(tp);
            }
            if !bindings::granfs_sb_rdonly(sb) && !gsb.is_shutdown() {
                if let Err(e) = gsb.reap_orphans() {
                    pr_err!("granfs: unmount orphan reap failed: {}\n", e.to_errno());
                }
                if let Err(e) = gsb.wal.flush_all(true) {
                    pr_err!("granfs: unmount WAL flush failed: {}\n", e.to_errno());
                }
                gsb.reap_deferred(gsb.wal.durable_seq());
                if let Err(e) = gsb.write_checkpoint() {
                    pr_err!("granfs: unmount checkpoint failed: {}\n", e.to_errno());
                }
            }
            gsb.hot_pack_cache.clear_all();
            (*sb).s_fs_info = ptr::null_mut();
            drop(KBox::from_raw(ptr));
        }
    }
}

static GRANFS_SOPS: bindings::super_operations = {
    let mut s: bindings::super_operations = unsafe { core::mem::zeroed() };
    s.dirty_inode = Some(granfs_dirty_inode);
    s.write_inode = Some(granfs_write_inode);
    s.evict_inode = Some(granfs_evict_inode);
    s.statfs = Some(granfs_statfs);
    s.sync_fs = Some(granfs_sync_fs);
    s.put_super = Some(granfs_put_super);
    s
};

struct LoadedV3Trees {
    allocator: KBox<ExtentAllocator>,
    snapshots: KVec<SnapDescriptor>,
    next_snap_id: u64,
}

#[inline(never)]
unsafe fn load_v3_trees(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    sb: &Superblock,
) -> Result<LoadedV3Trees> {
    let mut ag_descs: KVec<(u64, u64, u64)> = KVec::new();
    let mut free_runs: KVec<(u64, u64, u64)> = KVec::new();
    let mut shared_runs: KVec<(u64, u64, u64, u32)> = KVec::new();
    let mut scan_err: Option<Error> = None;

    scan_range(
        cache,
        bdev,
        ctx,
        sb.alloc_root_block,
        sb.alloc_tree_height,
        format::NODE_TYPE_ALLOC,
        sb.generation,
        BTreeKey::new(0, 0, 0),
        BTreeKey::new(u64::MAX, u8::MAX, u64::MAX),
        |k, val| {
            match k.item_type {
                ALLOC_ITEM_FREE_RUN => {
                    if val.len() != 8 {
                        scan_err = Some(EIO);
                        return Ok(false);
                    }
                    let len = u64::from_le_bytes([
                        val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
                    ]);
                    if len == 0 {
                        scan_err = Some(EIO);
                        return Ok(false);
                    }
                    if let Err(e) = free_runs.push((k.obj_id, k.item_key, len), GFP_KERNEL) {
                        scan_err = Some(e.into());
                        return Ok(false);
                    }
                }
                ALLOC_ITEM_SHARED_REF => match ondisk_btree::decode_alloc_shared_ref(val) {
                    Ok((len, rc)) => {
                        if let Err(e) =
                            shared_runs.push((k.obj_id, k.item_key, len, rc), GFP_KERNEL)
                        {
                            scan_err = Some(e.into());
                            return Ok(false);
                        }
                    }
                    Err(e) => {
                        scan_err = Some(e);
                        return Ok(false);
                    }
                },
                ALLOC_ITEM_AG_DESC => match ondisk_btree::decode_alloc_ag_desc(val) {
                    Ok((s, l)) => {
                        if let Err(e) = ag_descs.push((k.obj_id, s, l), GFP_KERNEL) {
                            scan_err = Some(e.into());
                            return Ok(false);
                        }
                    }
                    Err(e) => {
                        scan_err = Some(e);
                        return Ok(false);
                    }
                },
                _ => {}
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }

    let allocator = ExtentAllocator::from_alloc_tree(
        sb.data_start_block,
        sb.total_blocks,
        sb.num_alloc_groups,
        sb.ag_size_blocks,
        ag_descs.as_slice(),
        free_runs.as_slice(),
        shared_runs.as_slice(),
    )?;

    let mut snapshots: KVec<SnapDescriptor> = KVec::new();
    let mut next_snap_id = sb.next_snap_id.max(1);
    if sb.snap_root_block != 0 && sb.snap_tree_height != 0 {
        scan_range(
            cache,
            bdev,
            ctx,
            sb.snap_root_block,
            sb.snap_tree_height,
            NODE_TYPE_SNAP,
            sb.generation,
            BTreeKey::new(0, 0, 0),
            BTreeKey::new(u64::MAX, u8::MAX, u64::MAX),
            |k, val| {
                if k.item_type == SNAP_ITEM_LIVE {
                    match ondisk_btree::decode_snap_live(val) {
                        Ok((ts, root, h, name)) => {
                            if k.obj_id == 0
                                || k.obj_id > format::MAX_SNAPSHOT_ID
                                || snapshots.len() >= MAX_SNAPSHOTS
                                || snapshots.iter().any(|s| {
                                    s.id == k.obj_id || s.name.as_slice() == name.as_slice()
                                })
                            {
                                scan_err = Some(EINVAL);
                                return Ok(false);
                            }
                            next_snap_id = next_snap_id.max(k.obj_id + 1);
                            if let Err(e) = snapshots.push(
                                SnapDescriptor {
                                    id: k.obj_id,
                                    created_ts: ts,
                                    meta_root_block: root,
                                    meta_tree_height: h,
                                    name,
                                },
                                GFP_KERNEL,
                            ) {
                                scan_err = Some(e.into());
                                return Ok(false);
                            }
                        }
                        Err(e) => {
                            scan_err = Some(e);
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            },
        )?;
        if let Some(e) = scan_err {
            return Err(e);
        }
    }

    Ok(LoadedV3Trees {
        allocator,
        snapshots,
        next_snap_id,
    })
}

struct ReplayMountState<'a> {
    bdev: *mut bindings::block_device,
    metacache: &'a MetaCache,
    verify_ctx: &'a VerifyCtx,
    meta_tree: MetaTreeRef,
    allocator: &'a ExtentAllocator,
    shards: &'a [InodeShard],
    dirty_inos: &'a mut KVVec<u64>,
    data_start_block: u64,
    total_blocks: u64,
    active_snap_cnt: u32,
    last_snap_gen: u64,
    replay_birth_gen: u64,
    next_ino: u64,
    live_inode_count: u64,
    orphan_count: u64,
}

impl ReplayMountState<'_> {
    #[inline(never)]
    fn mark(&mut self, p: *mut GranfsInode, flags: u32) -> Result {
        unsafe {
            (*p).dirty_flags.fetch_or(flags, Ordering::AcqRel);
            if !(*p).dirty_listed.swap(true, Ordering::AcqRel) {
                self.dirty_inos.push((*p).ino, GFP_KERNEL)?;
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn fault_inode(&self, ino: u64) -> Result<Option<*mut GranfsInode>> {
        let idx = GranfsSb::shard_idx(ino);
        if let Some(p) = self.shards[idx].get(ino) {
            return Ok(Some(p));
        }
        if self.shards[idx].is_deleted(ino) {
            return Ok(None);
        }
        let Some(fresh) = fault_inode_from_meta_tree(
            self.metacache,
            self.bdev,
            self.verify_ctx,
            self.meta_tree,
            self.allocator,
            ino,
        )?
        else {
            return Ok(None);
        };
        self.shards[GranfsSb::shard_idx(ino)].insert(ino, fresh)?;
        Ok(Some(fresh))
    }

    #[inline(never)]
    fn free_ranges(&self, runs: &[(u64, u64, u64)]) -> Result {
        for &(phys, len, bgen) in runs {
            if self.active_snap_cnt > 0 && bgen <= self.last_snap_gen {
                continue;
            }
            self.allocator.dec_ref(phys, len)?;
        }
        Ok(())
    }
}

#[inline(never)]
fn replay_wal_inode_life(st: &mut ReplayMountState<'_>, tag: u8, r: &mut BinReader<'_>) -> Result {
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
            st.next_ino = st.next_ino.max(ino + 1);
            let p = GranfsInode::new(ino, mode, uid, gid, nlink)?;
            unsafe {
                (*p).write(|m| {
                    m.size = size;
                    m.atime = mtime;
                    m.mtime = mtime;
                    m.ctime = mtime;
                });
            }
            if let Some(prev) = st.fault_inode(ino)? {
                unsafe { GranfsInode::dec_ref(prev) };
            } else {
                st.live_inode_count = st.live_inode_count.saturating_add(1);
                if nlink == 0 {
                    st.orphan_count = st.orphan_count.saturating_add(1);
                }
            }
            st.shards[GranfsSb::shard_idx(ino)].insert(ino, p)?;
            let mut fl = DIRTY_NEW | DIRTY_ATTR;
            if (mode & (bindings::S_IFMT as u32)) == (bindings::S_IFREG as u32) {
                fl |= DIRTY_INLINE;
            }
            if nlink == 0 {
                fl |= DIRTY_ORPHAN;
            }
            st.mark(p, fl)?;
            unsafe { GranfsInode::dec_ref(p) };
        }
        2 => {
            let ino = r.read_u64()?;
            if let Some(p) = st.fault_inode(ino)? {
                let was_new = unsafe {
                    ((*p).dirty_flags.load(Ordering::Acquire) & DIRTY_NEW) != 0
                };
                let mut old_exts: KVec<(u64, u64, u64)> = KVec::new();
                let mut was_orphan = false;
                unsafe {
                    (*p).read(|m| {
                        was_orphan = m.nlink == 0;
                        for e in m.extents.iter() {
                            let _ = old_exts.push(
                                (e.phys_block, e.phys_blocks, e.birth_gen),
                                GFP_KERNEL,
                            );
                        }
                        for e in m.verity_extents.iter() {
                            let _ = old_exts.push(
                                (e.phys_block, e.phys_blocks, e.birth_gen),
                                GFP_KERNEL,
                            );
                        }
                    });
                }
                st.free_ranges(old_exts.as_slice())?;
                let (old, _) =
                    st.shards[GranfsSb::shard_idx(ino)].remove_and_mark_deleted(ino, !was_new);
                if let Some(old_p) = old {
                    unsafe { GranfsInode::dec_ref(old_p) };
                }
                unsafe { GranfsInode::dec_ref(p) };
                st.live_inode_count = st.live_inode_count.saturating_sub(1);
                if was_orphan {
                    st.orphan_count = st.orphan_count.saturating_sub(1);
                }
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
            if let Some(p) = st.fault_inode(ino)? {
                let mut fl = DIRTY_ATTR;
                unsafe {
                    (*p).write(|m| {
                        if m.nlink > 0 && nlink == 0 {
                            st.orphan_count = st.orphan_count.saturating_add(1);
                            fl |= DIRTY_ORPHAN;
                        } else if m.nlink == 0 && nlink > 0 {
                            st.orphan_count = st.orphan_count.saturating_sub(1);
                            fl |= DIRTY_ORPHAN;
                        }
                        m.mode = mode;
                        m.uid = uid;
                        m.gid = gid;
                        m.nlink = nlink;
                        m.size = size;
                        m.mtime = mtime;
                        m.ctime = mtime;
                    });
                    st.mark(p, fl)?;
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
            st.next_ino = st.next_ino.max(ino + 1);
            let p = GranfsInode::new_with_rdev(ino, mode, uid, gid, nlink, rdev)?;
            unsafe {
                (*p).write(|m| {
                    m.atime = mtime;
                    m.mtime = mtime;
                    m.ctime = mtime;
                });
            }
            if let Some(prev) = st.fault_inode(ino)? {
                unsafe { GranfsInode::dec_ref(prev) };
            } else {
                st.live_inode_count = st.live_inode_count.saturating_add(1);
                if nlink == 0 {
                    st.orphan_count = st.orphan_count.saturating_add(1);
                }
            }
            st.shards[GranfsSb::shard_idx(ino)].insert(ino, p)?;
            let fl = DIRTY_NEW | DIRTY_ATTR | if nlink == 0 { DIRTY_ORPHAN } else { 0 };
            st.mark(p, fl)?;
            unsafe { GranfsInode::dec_ref(p) };
        }
        _ => {}
    }
    Ok(())
}

#[inline(never)]
fn replay_wal_dir(st: &mut ReplayMountState<'_>, tag: u8, r: &mut BinReader<'_>) -> Result {
    match tag {
        4 => {
            let dir_ino = r.read_u64()?;
            let name = r.read_len_prefixed_capped(format::MAX_NAME_LEN)?;
            validate_name(name)?;
            let child_ino = r.read_u64()?;
            if child_ino == 0 || child_ino > format::MAX_REAL_INO {
                return Err(EINVAL);
            }
            let mtime = Timestamp::decode(r)?;
            if let Some(p) = st.fault_inode(dir_ino)? {
                unsafe {
                    let _ = (*p).write(|m| -> Result {
                        let _ = dir_meta_insert(
                            &*p,
                            m,
                            name,
                            child_ino,
                            bindings::DT_UNKNOWN as u8,
                        )?;
                        m.mtime = mtime;
                        m.ctime = mtime;
                        Ok(())
                    });
                    st.mark(p, DIRTY_DIR | DIRTY_ATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        5 => {
            let dir_ino = r.read_u64()?;
            let name = r.read_len_prefixed_capped(format::MAX_NAME_LEN)?;
            let mtime = Timestamp::decode(r)?;
            if let Some(p) = st.fault_inode(dir_ino)? {
                unsafe {
                    (*p).write(|m| {
                        let _ = dir_meta_remove(&*p, m, name);
                        m.mtime = mtime;
                        m.ctime = mtime;
                    });
                    st.mark(p, DIRTY_DIR | DIRTY_ATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[inline(never)]
fn replay_wal_data(st: &mut ReplayMountState<'_>, tag: u8, r: &mut BinReader<'_>) -> Result {
    match tag {
        6 => {
            let ino = r.read_u64()?;
            let data = r.read_len_prefixed_capped(INLINE_MAX_SIZE)?;
            let size = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(p) = st.fault_inode(ino)? {
                let mut old_exts: KVec<(u64, u64, u64)> = KVec::new();
                unsafe {
                    let _ = (*p).write(|m| -> Result {
                        for e in m.extents.iter() {
                            let _ = old_exts.push(
                                (e.phys_block, e.phys_blocks, e.birth_gen),
                                GFP_KERNEL,
                            );
                        }
                        m.is_inline = true;
                        (*p).is_inline_atomic.store(true, Ordering::Release);
                        m.extents.clear();
                        m.block_crcs.clear();
                        m.crc_dirty_all = true;
                        m.inline_data.clear();
                        m.inline_data.extend_from_slice(data, GFP_KERNEL)?;
                        m.size = size;
                        m.mtime = mtime;
                        m.ctime = mtime;
                        Ok(())
                    });
                    st.free_ranges(old_exts.as_slice())?;
                    st.mark(p, DIRTY_INLINE | DIRTY_EXTENTS | DIRTY_CRCS | DIRTY_ATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        7 | 18 => {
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
                birth_gen: st.replay_birth_gen,
            };
            validate_extent(&ext, st.data_start_block, st.total_blocks)?;
            if tag == 7 {
                st.allocator.replay_mark_allocated(pblk, pblks)?;
            } else {
                st.allocator.replay_add_extent(pblk, pblks)?;
            }
            if let Some(p) = st.fault_inode(ino)? {
                let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
                unsafe {
                    let _ = (*p).write(|m| -> Result {
                        if m.is_inline {
                            m.is_inline = false;
                            m.inline_data.clear();
                            (*p).is_inline_atomic.store(false, Ordering::Release);
                        }
                        if tag == 18 {
                            (*p).has_shared_extents.store(true, Ordering::Release);
                        }
                        m.extents.splice_range_collect(
                            loff,
                            loff + llen,
                            Some(ext),
                            Some(&mut old_freed),
                        )?;
                        m.size = m.size.max(size);
                        m.mtime = mtime;
                        m.ctime = mtime;
                        Ok(())
                    });
                    st.free_ranges(old_freed.as_slice())?;
                    st.mark(p, DIRTY_EXTENTS | DIRTY_INLINE | DIRTY_ATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        8 => {
            let ino = r.read_u64()?;
            let new_size = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(p) = st.fault_inode(ino)? {
                unsafe {
                    if !(*p).crcs_loaded.load(Ordering::Acquire) {
                        let _ = ensure_crcs_loaded(
                            st.metacache,
                            st.bdev,
                            st.verify_ctx,
                            st.meta_tree,
                            &*p,
                        );
                    }
                    let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
                    (*p).write(|m| {
                        if m.is_inline && new_size <= INLINE_MAX_SIZE as u64 {
                            if (new_size as usize) <= m.inline_data.len() {
                                m.inline_data.truncate(new_size as usize);
                            } else {
                                let _ = m.inline_data.resize(new_size as usize, 0, GFP_KERNEL);
                            }
                        } else {
                            if m.is_inline {
                                m.is_inline = false;
                                m.inline_data.clear();
                                (*p).is_inline_atomic.store(false, Ordering::Release);
                            }
                            let cut = align_up_u64(new_size, BLOCK_SIZE_U64);
                            let _ = m.extents.splice_range_collect(
                                cut,
                                u64::MAX,
                                None,
                                Some(&mut old_freed),
                            );
                            m.truncate_block_crcs(new_size);
                            m.crc_dirty_all = true;
                        }
                        m.size = new_size;
                        m.mtime = mtime;
                        m.ctime = mtime;
                    });
                    st.free_ranges(old_freed.as_slice())?;
                    st.mark(
                        p,
                        DIRTY_EXTENTS | DIRTY_INLINE | DIRTY_CRCS | DIRTY_ATTR,
                    )?;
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
            if let Some(p) = st.fault_inode(ino)? {
                unsafe {
                    if !(*p).crcs_loaded.load(Ordering::Acquire) {
                        let _ = ensure_crcs_loaded(
                            st.metacache,
                            st.bdev,
                            st.verify_ctx,
                            st.meta_tree,
                            &*p,
                        );
                    }
                    let mut old_freed: KVec<(u64, u64, u64)> = KVec::new();
                    (*p).write(|m| {
                        if m.is_inline {
                            m.is_inline = false;
                            m.inline_data.clear();
                            (*p).is_inline_atomic.store(false, Ordering::Release);
                        }
                        let mid_s = align_up_u64(start, BLOCK_SIZE_U64);
                        let mid_e = align_down_u64(end, BLOCK_SIZE_U64);
                        if mid_e > mid_s {
                            let _ = m.extents.splice_range_collect(
                                mid_s,
                                mid_e,
                                None,
                                Some(&mut old_freed),
                            );
                            let s_blk = mid_s / BLOCK_SIZE_U64;
                            let n_blk = (mid_e - mid_s) / BLOCK_SIZE_U64;
                            m.clear_block_crc_range(s_blk, n_blk);
                            mark_crc_dirty_range(m, s_blk, n_blk as usize);
                        }
                        m.size = new_size;
                        m.mtime = mtime;
                        m.ctime = mtime;
                    });
                    st.free_ranges(old_freed.as_slice())?;
                    st.mark(
                        p,
                        DIRTY_EXTENTS | DIRTY_INLINE | DIRTY_CRCS | DIRTY_ATTR,
                    )?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[inline(never)]
fn replay_wal_meta(st: &mut ReplayMountState<'_>, tag: u8, r: &mut BinReader<'_>) -> Result {
    match tag {
        9 => {
            let ino = r.read_u64()?;
            let target = r.read_len_prefixed_capped(MAX_SYMLINK_LEN)?;
            if let Some(p) = st.fault_inode(ino)? {
                unsafe {
                    let _ = (*p).write(|m| -> Result {
                        m.symlink.clear();
                        m.symlink.extend_from_slice(target, GFP_KERNEL)?;
                        m.size = target.len() as u64;
                        Ok(())
                    });
                    st.mark(p, DIRTY_SYMLINK | DIRTY_ATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        10 => {
            let ino = r.read_u64()?;
            let name = r.read_len_prefixed_capped(MAX_XATTR_NAME_LEN)?;
            let val = r.read_len_prefixed_capped(MAX_XATTR_VALUE_LEN)?;
            if let Some(p) = st.fault_inode(ino)? {
                unsafe {
                    if !(*p).xattrs_loaded.load(Ordering::Acquire) {
                        let _ = ensure_xattrs_loaded(
                            st.metacache,
                            st.bdev,
                            st.verify_ctx,
                            st.meta_tree,
                            &*p,
                        );
                    }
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
                    st.mark(p, DIRTY_XATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        11 => {
            let ino = r.read_u64()?;
            let name = r.read_len_prefixed_capped(MAX_XATTR_NAME_LEN)?;
            if let Some(p) = st.fault_inode(ino)? {
                unsafe {
                    if !(*p).xattrs_loaded.load(Ordering::Acquire) {
                        let _ = ensure_xattrs_loaded(
                            st.metacache,
                            st.bdev,
                            st.verify_ctx,
                            st.meta_tree,
                            &*p,
                        );
                    }
                    (*p).write(|m| {
                        if let Some(pos) =
                            m.xattrs.iter().position(|x| x.name.as_slice() == name)
                        {
                            let _ = m.xattrs.remove(pos);
                        }
                    });
                    st.mark(p, DIRTY_XATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        13 => {
            let ino = r.read_u64()?;
            let fs_flags = r.read_u32()? & (GRANFS_SUPPORTED_FS_FLAGS | GRANFS_INTERNAL_FS_FLAGS);
            let mtime = Timestamp::decode(r)?;
            if let Some(p) = st.fault_inode(ino)? {
                unsafe {
                    (*p).write(|m| {
                        m.fs_flags = (m.fs_flags & INODE_F_VERITY) | fs_flags;
                        m.mtime = mtime;
                    });
                    let is_dir = (*p).read(|m| {
                        (m.mode & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32)
                    });
                    if is_dir && (fs_flags & INODE_F_EPHEMERAL) != 0 {
                        (*p).ephemeral_state.store(EPHEM_ROOT, Ordering::Release);
                        (*p).dir_loaded.store(true, Ordering::Release);
                    } else if is_dir {
                        (*p).ephemeral_state.store(EPHEM_DURABLE, Ordering::Release);
                    }
                    st.mark(p, DIRTY_ATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        14 => {
            let ino = r.read_u64()?;
            let start_blk = r.read_u64()?;
            let cnt = r.read_u32()? as usize;
            if cnt.saturating_mul(4) > r.remaining() {
                return Err(EINVAL);
            }
            let mut crcs = KVec::with_capacity(cnt, GFP_KERNEL)?;
            for _ in 0..cnt {
                crcs.push(r.read_u32()?, GFP_KERNEL)?;
            }
            if let Some(p) = st.fault_inode(ino)? {
                unsafe {
                    if !(*p).crcs_loaded.load(Ordering::Acquire) {
                        let _ = ensure_crcs_loaded(
                            st.metacache,
                            st.bdev,
                            st.verify_ctx,
                            st.meta_tree,
                            &*p,
                        );
                    }
                    let _ = (*p).write(|m| -> Result {
                        m.set_block_crc_range(start_blk, crcs.as_slice())?;
                        mark_crc_dirty_range(m, start_blk, crcs.len());
                        Ok(())
                    });
                    st.mark(p, DIRTY_CRCS)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        16 => {
            let _snap_id = r.read_u64()?;
            let name_b = r.read_len_prefixed_capped(format::MAX_NAME_LEN)?;
            validate_name(name_b)?;
        }
        17 => {
            let ino = r.read_u64()?;
            let atime = Timestamp::decode(r)?;
            let mtime = Timestamp::decode(r)?;
            let ctime = Timestamp::decode(r)?;
            if let Some(p) = st.fault_inode(ino)? {
                unsafe {
                    (*p).write(|m| {
                        m.atime = atime;
                        m.mtime = mtime;
                        m.ctime = ctime;
                    });
                    st.mark(p, DIRTY_ATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        19 => {
            let ino = r.read_u64()?;
            let raw_vr = r.read_bytes(blake3::VERITY_ROOT_ENCODED_LEN)?;
            let vr = MetaVerityRootItem::decode(raw_vr)?;
            let ext_cnt = r.read_u32()? as usize;
            if ext_cnt > 8192 || ext_cnt.saturating_mul(32) > r.remaining() {
                return Err(EINVAL);
            }
            let mut vexts = ExtentList::new();
            let mut covered = 0u64;
            for _ in 0..ext_cnt {
                let loff = r.read_u64()?;
                let llen = r.read_u64()?;
                let pblk = r.read_u64()?;
                let pblks = r.read_u64()?;
                let ext = Extent {
                    logical_offset: loff,
                    logical_len: llen,
                    phys_block: pblk,
                    phys_blocks: pblks,
                    birth_gen: st.replay_birth_gen,
                };
                validate_extent(&ext, st.data_start_block, st.total_blocks)?;
                if loff != covered {
                    return Err(EINVAL);
                }
                covered = covered.checked_add(llen).ok_or(EINVAL)?;
                vexts.push_ordered(ext)?;
            }
            let mtime = Timestamp::decode(r)?;
            let expected_bytes = vr
                .hash_block_count
                .checked_mul(VERITY_BLOCK_SIZE_U64)
                .ok_or(EINVAL)?;
            if covered != expected_bytes {
                return Err(EINVAL);
            }
            // M6/H1: mark every replayed Merkle hash extent allocated in ExtentAllocator.
            for ext in vexts.iter() {
                st.allocator
                    .replay_mark_allocated(ext.phys_block, ext.phys_blocks)?;
            }
            if let Some(p) = st.fault_inode(ino)? {
                // SAFETY: `p` is refcounted by `fault_inode` and released below.
                unsafe {
                    (*p).write(|m| {
                        m.verity_root = Some(vr);
                        m.verity_extents = vexts;
                        m.fs_flags |= INODE_F_VERITY;
                        m.mtime = mtime;
                    });
                    (*p).is_verity.store(true, Ordering::Release);
                    st.mark(p, DIRTY_VERITY | DIRTY_ATTR)?;
                    GranfsInode::dec_ref(p);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[inline(never)]
fn replay_wal_record_v3(
    st: &mut ReplayMountState<'_>,
    tag: u8,
    r: &mut BinReader<'_>,
) -> Result {
    match tag {
        1 | 2 | 3 | 12 => replay_wal_inode_life(st, tag, r),
        4 | 5 => replay_wal_dir(st, tag, r),
        6 | 7 | 8 | 15 | 18 => replay_wal_data(st, tag, r),
        9 | 10 | 11 | 13 | 14 | 16 | 17 | 19 => replay_wal_meta(st, tag, r),
        _ => Ok(()),
    }
}

#[inline(never)]
fn mount_run_wal_replay(
    sb_disk: &Superblock,
    st: &mut ReplayMountState<'_>,
) -> Result<wal::WalRecovery> {
    if let Some(existing_root) = st.shards[GranfsSb::shard_idx(ROOT_INO)].get(ROOT_INO) {
        unsafe { GranfsInode::dec_ref(existing_root) };
    } else if let Some(faulted_root) = st.fault_inode(ROOT_INO)? {
        unsafe { GranfsInode::dec_ref(faulted_root) };
    } else {
        let root = GranfsInode::new(ROOT_INO, (bindings::S_IFDIR | 0o755) as u32, 0, 0, 2)?;
        st.shards[GranfsSb::shard_idx(ROOT_INO)].insert(ROOT_INO, root)?;
        let _ = st.mark(root, DIRTY_NEW | DIRTY_ATTR);
        unsafe { GranfsInode::dec_ref(root) };
    }

    KernelWal::replay(
        st.bdev,
        &sb_disk.uuid,
        sb_disk.wal_start_block,
        sb_disk.wal_block_count,
        sb_disk.wal_head_seq,
        sb_disk.wal_epoch,
        |tag, r| replay_wal_record_v3(st, tag, r),
    )
}

#[inline(never)]
fn mount_read_superblock(
    bdev: *mut bindings::block_device,
    bdev_blocks: u64,
) -> Result<KBox<Superblock>> {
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
    let winner = match (s0, s1) {
        (Some(a), Some(b)) => if a.generation >= b.generation { a } else { b },
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => {
            pr_err!("granfs: invalid or out-of-bounds GRANFS01 superblock on device\n");
            return Err(EINVAL);
        }
    };
    Ok(KBox::new(winner, GFP_KERNEL)?)
}

#[inline(never)]
fn mount_init_shards() -> Result<KVec<InodeShard>> {
    let mut shards = KVec::with_capacity(INODE_SHARDS, GFP_KERNEL)?;
    for _ in 0..INODE_SHARDS {
        shards.push(InodeShard::new(), GFP_KERNEL)?;
    }
    // Initialize rw_semaphores in-place now that `shards` heap buffer will never move.
    for shard in shards.iter() {
        unsafe { shard.init_lock() };
    }
    Ok(shards)
}

#[inline(never)]
fn mount_finalize_shards(
    shards: &KVec<InodeShard>,
    dirty_inos_replayed: &[u64],
    allocator: &ExtentAllocator,
) -> (u64, u64, u64) {
    let mut cached_inodes = 0u64;
    let mut inline_ram_total = 0u64;
    let mut deleted_inodes_total = 0u64;
    for &dino in dirty_inos_replayed.iter() {
        let _ = shards[GranfsSb::shard_idx(dino)].push_dirty(dino);
    }
    for shard in shards.iter() {
        unsafe {
            bindings::granfs_rwsem_down_read(shard.lock.get());
            let vec = &*shard.entries.get();
            cached_inodes += vec.len() as u64;
            deleted_inodes_total =
                deleted_inodes_total.saturating_add((*shard.deleted_inos.get()).len() as u64);
            for &(_, p) in vec.iter() {
                (*p).read(|m| {
                    if m.is_inline {
                        inline_ram_total += m.inline_data.len() as u64;
                    }
                    if m.extents
                        .iter()
                        .any(|ext| !allocator.is_exclusive(ext.phys_block, ext.phys_blocks))
                    {
                        (*p).has_shared_extents.store(true, Ordering::Release);
                    }
                });
            }
            bindings::granfs_rwsem_up_read(shard.lock.get());
        }
    }
    (cached_inodes, inline_ram_total, deleted_inodes_total)
}

#[inline(never)]
fn mount_alloc_gsb(
    sb: *mut bindings::super_block,
    bdev: *mut bindings::block_device,
    sb_disk: KBox<Superblock>,
    shards: KVec<InodeShard>,
    allocator: KBox<ExtentAllocator>,
    wal: KBox<KernelWal>,
    metacache: KBox<MetaCache>,
    snapshots: KVec<SnapDescriptor>,
    next_ino: u64,
    next_snap_id: u64,
    live_inode_count: u64,
    orphan_count: u64,
    dirty_cnt_init: u64,
    cached_inodes: u64,
    inline_ram_total: u64,
    discard_on: bool,
    checksum_on: bool,
    norecovery: bool,
    max_ino_limit: u64,
    max_ephem_ino_limit: u64,
) -> Result<KBox<GranfsSb>> {
    let ioend_wq = unsafe { bindings::granfs_alloc_ioend_wq() };
    if ioend_wq.is_null() {
        return Err(ENOMEM);
    }
    let mut dio_inflight = match KVec::with_capacity(DIO_INFLIGHT_SHARDS, GFP_KERNEL) {
        Ok(v) => v,
        Err(e) => {
            unsafe { bindings::granfs_destroy_wq(ioend_wq) };
            return Err(e.into());
        }
    };
    for _ in 0..DIO_INFLIGHT_SHARDS {
        if let Err(e) = dio_inflight.push(
            match DioInflightShard::new() {
                Ok(d) => d,
                Err(e2) => {
                    unsafe { bindings::granfs_destroy_wq(ioend_wq) };
                    return Err(e2);
                }
            },
            GFP_KERNEL,
        ) {
            unsafe { bindings::granfs_destroy_wq(ioend_wq) };
            return Err(e.into());
        }
    }

    let dedup = match DedupTable::new(Some(granfs_dedup_work_fn)) {
        Ok(d) => d,
        Err(e) => {
            unsafe { bindings::granfs_destroy_wq(ioend_wq) };
            return Err(e);
        }
    };

    let mut gsb_box = match KBox::<GranfsSb>::new_uninit(GFP_KERNEL) {
        Ok(b) => b,
        Err(e) => {
            unsafe { bindings::granfs_destroy_wq(ioend_wq) };
            return Err(e.into());
        }
    };

    let hot_pack_cache = match HotPackCache::new() {
        Ok(b) => b,
        Err(e) => {
            unsafe { bindings::granfs_destroy_wq(ioend_wq) };
            return Err(e.into());
        }
    };

    let active_snap_cnt = snapshots.len() as u32;
    let last_snap_gen = if active_snap_cnt > 0 { sb_disk.generation } else { 0 };
    let total_blks_init = sb_disk.total_blocks;
    let gen_init = sb_disk.generation;
    let sb_val = sb_disk.clone();
    let now_j = unsafe { bindings::granfs_jiffies() } as u64;
    let ram_pages = unsafe { bindings::granfs_totalram_pages() } as u64;
    let total_ram_bytes = unsafe { bindings::granfs_totalram_bytes() };
    let dirty_wm = (ram_pages / 16)
        .clamp(2_048, DIRTY_INODE_CKPT_WATERMARK)
        .min((total_blks_init / 8).max(512));

    let gsb = unsafe {
        let p = gsb_box.as_mut_ptr();
        ptr::write_bytes(p, 0, 1);
        ptr::write(ptr::addr_of_mut!((*p).sb_ptr), sb);
        ptr::write(ptr::addr_of_mut!((*p).bdev), bdev);
        ptr::write(ptr::addr_of_mut!((*p).ioend_wq), ioend_wq);
        ptr::write(ptr::addr_of_mut!((*p).sb_disk), UnsafeCell::new(sb_val));
        ptr::write(ptr::addr_of_mut!((*p).shards), shards);
        ptr::write(ptr::addr_of_mut!((*p).dio_inflight), dio_inflight);
        ptr::write(ptr::addr_of_mut!((*p).allocator), allocator);
        ptr::write(ptr::addr_of_mut!((*p).wal), wal);
        ptr::write(ptr::addr_of_mut!((*p).metacache), metacache);
        ptr::write(ptr::addr_of_mut!((*p).snapshots), UnsafeCell::new(snapshots));
        ptr::write(ptr::addr_of_mut!((*p).total_blocks_atomic), AtomicU64::new(total_blks_init));
        ptr::write(ptr::addr_of_mut!((*p).active_snap_count), AtomicU32::new(active_snap_cnt));
        ptr::write(ptr::addr_of_mut!((*p).last_snap_gen), AtomicU64::new(last_snap_gen));
        ptr::write(ptr::addr_of_mut!((*p).cur_birth_gen), AtomicU64::new(gen_init + 1));
        ptr::write(ptr::addr_of_mut!((*p).live_inode_count), AtomicU64::new(live_inode_count));
        ptr::write(ptr::addr_of_mut!((*p).orphan_count), AtomicU64::new(orphan_count));
        ptr::write(ptr::addr_of_mut!((*p).dirty_inode_count), AtomicU64::new(dirty_cnt_init));
        ptr::write(ptr::addr_of_mut!((*p).next_ino), AtomicU64::new(next_ino));
        ptr::write(ptr::addr_of_mut!((*p).next_ephem_ino), AtomicU64::new(EPHEMERAL_INO_BASE));
        ptr::write(ptr::addr_of_mut!((*p).ephemeral_inode_count), AtomicU64::new(0));
        ptr::write(ptr::addr_of_mut!((*p).max_ephemeral_inodes), AtomicU64::new(max_ephem_ino_limit));
        ptr::write(ptr::addr_of_mut!((*p).dedup), dedup);
        ptr::write(ptr::addr_of_mut!((*p).dedup_wanted_mb), AtomicU32::new(0));
        ptr::write(ptr::addr_of_mut!((*p).hot_pack_cache), hot_pack_cache);
        ptr::write(
            ptr::addr_of_mut!((*p).next_pack_seq),
            AtomicU64::new((gen_init.max(1) << 32) | 1),
        );
        ptr::write(ptr::addr_of_mut!((*p).tx_table), TxTable::new(total_ram_bytes / 4));
        ptr::write(ptr::addr_of_mut!((*p).global_dir_seq), AtomicU64::new(0));
        ptr::write(ptr::addr_of_mut!((*p).next_snap_id), AtomicU64::new(next_snap_id));
        ptr::write(ptr::addr_of_mut!((*p).last_ckpt_jiffies), AtomicU64::new(now_j));
        ptr::write(ptr::addr_of_mut!((*p).discard_enabled), AtomicBool::new(discard_on));
        ptr::write(ptr::addr_of_mut!((*p).checksum_enabled), AtomicBool::new(checksum_on));
        ptr::write(ptr::addr_of_mut!((*p).norecovery), AtomicBool::new(norecovery));
        ptr::write(ptr::addr_of_mut!((*p).max_inodes), AtomicU64::new(max_ino_limit));
        ptr::write(ptr::addr_of_mut!((*p).approx_inodes), AtomicU64::new(cached_inodes));
        ptr::write(ptr::addr_of_mut!((*p).dirty_ckpt_watermark), dirty_wm);
        ptr::write(ptr::addr_of_mut!((*p).inline_ram_used), AtomicU64::new(inline_ram_total));
        ptr::write(ptr::addr_of_mut!((*p).inline_ram_budget), AtomicU64::new(MAX_INLINE_RAM_BUDGET));
        ptr::write(ptr::addr_of_mut!((*p).auto_snap_enabled), AtomicBool::new(false));
        ptr::write(ptr::addr_of_mut!((*p).auto_snap_in_flight), AtomicBool::new(false));
        ptr::write(ptr::addr_of_mut!((*p).auto_snap_interval_ms), AtomicU64::new(DEFAULT_AUTO_SNAP_INTERVAL_MS));
        ptr::write(ptr::addr_of_mut!((*p).auto_snap_last_seq), AtomicU64::new(0));
        ptr::write(ptr::addr_of_mut!((*p).auto_snap_work.gsb), AtomicUsize::new(0));
        gsb_box.assume_init()
    };

    // Initialize all self-referential kernel locks & workqueues IN-PLACE at `gsb`'s final heap address!
    unsafe {
        bindings::granfs_mutex_init_class(gsb.sb_meta_lock.get(), 2);
        bindings::granfs_rwsem_init_class(gsb.checkpoint_quiesce.get(), 1);
        bindings::granfs_rwsem_init_class(gsb.snap_lock.get(), 2);
        bindings::granfs_rwsem_init_class(gsb.tree_root_lock.get(), 4);
        gsb.tx_table.init();
        gsb.dedup.init_locks((&*gsb as *const GranfsSb) as usize);
        gsb.allocator.init_locks();
        gsb.wal.init_locks();
        for ds in gsb.dio_inflight.iter() {
            ds.init_lock();
        }
        gsb.auto_snap_work
            .gsb
            .store((&*gsb as *const GranfsSb) as usize, Ordering::Release);
        bindings::granfs_delayed_work_init(gsb.ckpt_work.get(), Some(granfs_ckpt_work_fn));
        bindings::granfs_delayed_work_init(
            gsb.auto_snap_work.dwork.get(),
            Some(granfs_auto_snap_work_fn),
        );
    }
    Ok(gsb)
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
        let sb_disk = mount_read_superblock(bdev, bdev_blocks)?;
        let shards = mount_init_shards()?;

        let opts = if !fc.is_null() && !unsafe { (*fc).fs_private.is_null() } {
            Some(unsafe { &*((*fc).fs_private as *const GranfsMountOpts) })
        } else {
            None
        };
        let norecovery = opts.map_or(false, |o| o.norecovery);
        if norecovery && !unsafe { bindings::granfs_sb_rdonly(sb) } {
            pr_err!("granfs: norecovery requires read-only mount\n");
            return Err(EINVAL);
        }

        let metacache = MetaCache::new()?;
        let verify_ctx = VerifyCtx {
            uuid: sb_disk.uuid,
            data_start_block: sb_disk.data_start_block,
            total_blocks: sb_disk.total_blocks,
        };
        let loaded_trees = unsafe { load_v3_trees(&metacache, bdev, &verify_ctx, &sb_disk)? };
        let allocator = loaded_trees.allocator;
        let snapshots = loaded_trees.snapshots;
        let next_snap_id = loaded_trees.next_snap_id;
        let active_snap_cnt = snapshots.len() as u32;
        let last_snap_gen = if active_snap_cnt > 0 {
            sb_disk.generation
        } else {
            0
        };
        let next_ino = sb_disk.next_ino.max(ROOT_INO + 1);
        let live_inode_count = sb_disk.live_inode_count.max(1);
        let orphan_count = sb_disk.orphan_count;
        let replay_birth_gen = sb_disk.generation + 1;
        let meta_tree = MetaTreeRef {
            root_block: sb_disk.meta_root_block,
            tree_height: sb_disk.meta_tree_height,
            max_gen: sb_disk.generation,
        };

        let mut dirty_inos_replayed: KVVec<u64> = KVVec::new();
        let mut rstate = ReplayMountState {
            bdev,
            metacache: &metacache,
            verify_ctx: &verify_ctx,
            meta_tree,
            allocator: &allocator,
            shards: shards.as_slice(),
            dirty_inos: &mut dirty_inos_replayed,
            data_start_block: sb_disk.data_start_block,
            total_blocks: sb_disk.total_blocks,
            active_snap_cnt,
            last_snap_gen,
            replay_birth_gen,
            next_ino,
            live_inode_count,
            orphan_count,
        };

        // 2. Lazy WAL replay: faults only WAL-touched inodes from `MetaTree` (`O(wal_ops * log N)`).
        let recovery = if norecovery {
            if let Some(existing_root) = rstate.shards[GranfsSb::shard_idx(ROOT_INO)].get(ROOT_INO) {
                unsafe { GranfsInode::dec_ref(existing_root) };
            } else if let Some(faulted_root) = rstate.fault_inode(ROOT_INO)? {
                unsafe { GranfsInode::dec_ref(faulted_root) };
            } else {
                let root = GranfsInode::new(ROOT_INO, (bindings::S_IFDIR | 0o755) as u32, 0, 0, 2)?;
                rstate.shards[GranfsSb::shard_idx(ROOT_INO)].insert(ROOT_INO, root)?;
                let _ = rstate.mark(root, DIRTY_NEW | DIRTY_ATTR);
                unsafe { GranfsInode::dec_ref(root) };
            }
            wal::WalRecovery {
                max_seq: sb_disk.wal_head_seq,
                frames: KVec::new(),
                next_cursor: sb_disk.wal_start_block,
                max_epoch: sb_disk.wal_epoch,
                replayed: 0,
            }
        } else {
            mount_run_wal_replay(&sb_disk, &mut rstate)?
        };
        let next_ino = rstate.next_ino;
        let live_inode_count = rstate.live_inode_count;
        let orphan_count = rstate.orphan_count;

        let replayed = recovery.replayed;
        if !norecovery && replayed > 0 && unsafe { bindings::granfs_bdev_read_only(bdev) } {
            for shard in shards.iter() {
                unsafe {
                    bindings::granfs_rwsem_down_write(shard.lock.get());
                    let vec = &mut *shard.entries.get();
                    while let Some((_, p)) = vec.pop() {
                        GranfsInode::dec_ref(p);
                    }
                    bindings::granfs_rwsem_up_write(shard.lock.get());
                }
            }
            pr_err!("granfs: recovery required on write-protected device\n");
            return Err(EROFS);
        }
        let mount_epoch = sb_disk.wal_epoch.max(recovery.max_epoch).saturating_add(1);
        let (cached_inodes, inline_ram_total, deleted_cnt_init) =
            mount_finalize_shards(&shards, dirty_inos_replayed.as_slice(), &allocator);
        let dirty_cnt_init = (dirty_inos_replayed.len() as u64).saturating_add(deleted_cnt_init);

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

        let discard_on = opts.and_then(|o| o.discard).unwrap_or(false);
        let checksum_on = opts.and_then(|o| o.checksum).unwrap_or(true);
        let dedup_init_mb = match (opts.and_then(|o| o.dedup), opts.and_then(|o| o.dedup_mb)) {
            (Some(false), _) => 0u32,
            (_, Some(mb)) => mb,
            (Some(true), None) => DEDUP_DEFAULT_MB,
            (None, None) => 0u32,
        };
        let max_ino_limit = opts
            .and_then(|o| o.max_inodes)
            .unwrap_or_else(default_max_inodes);
        let max_ephem_ino_limit = opts.and_then(|o| o.max_ephemeral_inodes).unwrap_or_else(|| {
            let ram_pages = unsafe { bindings::granfs_totalram_pages() } as u64;
            (ram_pages / 8).clamp(8_192, DEFAULT_MAX_EPHEMERAL_INODES.max(262_144))
        });

        let gsb = mount_alloc_gsb(
            sb,
            bdev,
            sb_disk,
            shards,
            allocator,
            wal,
            metacache,
            snapshots,
            next_ino,
            next_snap_id,
            live_inode_count,
            orphan_count,
            dirty_cnt_init,
            cached_inodes,
            inline_ram_total,
            discard_on,
            checksum_on,
            norecovery,
            max_ino_limit,
            max_ephem_ino_limit,
        )?;

        const GRANFS_SB_POSIXACL: c_ulong = 1 << 16;
        gsb.dedup_wanted_mb.store(dedup_init_mb, Ordering::Release);
        let gsb_raw = KBox::into_raw(gsb);
        unsafe {
            (*sb).s_fs_info = gsb_raw.cast();
            (*sb).s_magic = GRANFS_SUPER_MAGIC as c_ulong;
            (*sb).s_maxbytes = bindings::granfs_max_lfs_filesize();
            bindings::granfs_sb_set_time_limits(sb, i64::MIN, i64::MAX);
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
                let _ = (*gsb_raw).resume_dropped_snapshots();
                let _ = (*gsb_raw).reap_orphans();
                let dmb = (*gsb_raw).dedup_wanted_mb.load(Ordering::Acquire);
                if dmb > 0 {
                    if let Err(e) = (*gsb_raw).dedup.configure(Some(dmb), gsb_raw as usize) {
                        pr_err!("granfs: failed to initialize dedup ring ({} MiB): {}\n", dmb, e.to_errno());
                    }
                }
                bindings::granfs_schedule_delayed_work((*gsb_raw).ckpt_work.get(), BG_CKPT_INTERVAL_MS);
            }
        }

        pr_info!(
            "granfs: mounted GRANFS v3 (paged CoW B+trees)! live_inodes={}, wal_replayed={}, checksum={}, discard={}, max_inodes={}\n",
            live_inode_count,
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
        b"dedup" => match val_str {
            None | Some(b"opportunistic") | Some(b"on") | Some(b"1") | Some(b"true") => {
                opts.dedup = Some(true);
                0
            }
            Some(b"off") | Some(b"0") | Some(b"false") => {
                opts.dedup = Some(false);
                0
            }
            _ => EINVAL.to_errno(),
        },
        b"nodedup" => {
            opts.dedup = Some(false);
            0
        }
        b"dedup_mb" => {
            let Some(vs) = val_str else {
                return EINVAL.to_errno();
            };
            let Ok(s) = core::str::from_utf8(vs) else {
                return EINVAL.to_errno();
            };
            match s.parse::<u32>() {
                Ok(v) if is_valid_dedup_mb(v) => {
                    opts.dedup_mb = Some(v);
                    if opts.dedup.is_none() {
                        opts.dedup = Some(true);
                    }
                    0
                }
                _ => EINVAL.to_errno(),
            }
        }
        b"norecovery" => {
            opts.norecovery = true;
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
        b"max_ephemeral_inodes" => {
            let Some(vs) = val_str else {
                return EINVAL.to_errno();
            };
            let Ok(s) = core::str::from_utf8(vs) else {
                return EINVAL.to_errno();
            };
            match s.parse::<u64>() {
                Ok(v) => {
                    opts.max_ephemeral_inodes = Some(v);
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
    if gsb.is_shutdown() {
        return EIO.to_errno();
    }
    let opts = unsafe { &*((*fc).fs_private as *const GranfsMountOpts) };
    const GRANFS_SB_RDONLY: u32 = 1;
    let was_ro = unsafe { bindings::granfs_sb_rdonly(sb) };
    let want_ro = (unsafe { (*fc).sb_flags } & GRANFS_SB_RDONLY) != 0;
    if gsb.norecovery.load(Ordering::Acquire) && !want_ro {
        return EINVAL.to_errno();
    }

    if let Some(d) = opts.discard {
        gsb.discard_enabled.store(d, Ordering::Relaxed);
    }
    if let Some(c) = opts.checksum {
        gsb.checksum_enabled.store(c, Ordering::Relaxed);
    }
    if let Some(m) = opts.max_inodes {
        gsb.max_inodes.store(m, Ordering::Relaxed);
    }
    if let Some(me) = opts.max_ephemeral_inodes {
        gsb.max_ephemeral_inodes.store(me, Ordering::Relaxed);
    }

    let gsb_ptr = (gsb as *const GranfsSb) as usize;
    if opts.dedup == Some(false) {
        gsb.dedup_wanted_mb.store(0, Ordering::Release);
        gsb.dedup.stop_and_drain();
        let _ = gsb.dedup.configure(None, gsb_ptr);
    } else if opts.dedup == Some(true) || opts.dedup_mb.is_some() {
        let mb = opts.dedup_mb.unwrap_or_else(|| {
            let cur = gsb.dedup_wanted_mb.load(Ordering::Acquire);
            if cur > 0 { cur } else { DEDUP_DEFAULT_MB }
        });
        gsb.dedup_wanted_mb.store(mb, Ordering::Release);
        if !want_ro && gsb.dedup.configured_mb() != mb {
            if let Err(e) = gsb.dedup.configure(Some(mb), gsb_ptr) {
                return e.to_errno();
            }
        }
    }

    if !was_ro && want_ro {
        // Clean rw -> ro remount (e.g. root shutdown): stop dedup & auto-snap workers, flush page cache, WAL, and checkpoint!
        unsafe {
            let _ = bindings::granfs_cancel_delayed_work_sync(gsb.auto_snap_work.dwork.get());
        }
        gsb.dedup.stop_and_drain();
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
        // ro -> rw remount (standard Linux boot!): resume snapshot drops, reap orphans, arm checkpointer!
        if let Err(e) = gsb.resume_dropped_snapshots() {
            return e.to_errno();
        }
        if let Err(e) = gsb.reap_orphans() {
            return e.to_errno();
        }
        let dmb = gsb.dedup_wanted_mb.load(Ordering::Acquire);
        if dmb > 0 && !gsb.dedup.is_enabled() {
            if let Err(e) = gsb.dedup.configure(Some(dmb), gsb_ptr) {
                return e.to_errno();
            }
        }
        unsafe {
            bindings::granfs_schedule_delayed_work(gsb.ckpt_work.get(), BG_CKPT_INTERVAL_MS);
            if gsb.auto_snap_enabled.load(Ordering::Acquire) {
                let delay = gsb.auto_snap_interval_ms.load(Ordering::Acquire) as c_ulong;
                bindings::granfs_schedule_delayed_work(gsb.auto_snap_work.dwork.get(), delay);
            }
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

unsafe extern "C" fn granfs_kill_sb(sb: *mut bindings::super_block) {
    // SAFETY: `s_fs_info` may be NULL if `granfs_fill_super` failed before installing `GranfsSb`.
    let ptr = unsafe { (*sb).s_fs_info as *mut GranfsSb };
    if !ptr.is_null() {
        // SAFETY: `generic_shutdown_super` has not evicted inodes or called `put_super` yet.
        let gsb = unsafe { &*ptr };
        gsb.unmounting.store(true, Ordering::Release);
        gsb.auto_snap_enabled.store(false, Ordering::Release);
        // SAFETY: work structs remain valid until `GranfsSb` drops inside `put_super`.
        unsafe {
            let _ = bindings::granfs_cancel_delayed_work_sync(gsb.ckpt_work.get());
            let _ = bindings::granfs_cancel_delayed_work_sync(gsb.auto_snap_work.dwork.get());
        }
        gsb.dedup.stop_and_drain();
    }
    // SAFETY: delegates standard block superblock shutdown and `put_super` teardown.
    unsafe { bindings::kill_block_super(sb) };
}

static GRANFS_FS_TYPE: SyncFsType = SyncFsType(UnsafeCell::new({
    let mut t: bindings::file_system_type = unsafe { core::mem::zeroed() };
    t.name = cstr_ptr(c"granfs");
    t.fs_flags = (bindings::FS_REQUIRES_DEV | bindings::FS_MGTIME) as c_int;
    t.init_fs_context = Some(granfs_init_fs_context);
    t.kill_sb = Some(granfs_kill_sb);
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
