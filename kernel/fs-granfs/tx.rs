// SPDX-License-Identifier: GPL-2.0
//! Arbitrary-directory atomic transaction engine (`GRANFS_IOC_TX_BEGIN/COMMIT/ABORT/UNLINK`).
//!
//! Each open transaction owns a private, non-durable, unlinked staging root directory inode
//! pinned to a VFS dirfd (`GRANFS_TX_ROOT_FOPS`) whose `.release` handler automatically aborts
//! and reclaims every staged inode, `tx_runs` block, and `tx_pins` hold on `close()` / `SIGKILL`.
//! All planning and validation routines are strictly iterative (zero kernel stack recursion).

use crate::format::{validate_name, NofsGuard};
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::prelude::*;

pub const MAX_OPEN_TX: u32 = 16;
pub const MAX_TX_STAGED_INODES: u64 = 16_384;
pub const MAX_TX_WHITEOUTS: usize = 16_384;
pub const MAX_TX_PATH_DEPTH: usize = 64;
pub const TX_MAX_DIRTY_BYTES_CAP: u64 = 256 * 1024 * 1024;
pub const TX_MIN_DIRTY_BYTES_FLOOR: u64 = 4 * 1024 * 1024;

pub const TX_STATE_OPEN: u32 = 0;
pub const TX_STATE_COMMITTING: u32 = 1;
pub const TX_STATE_COMMITTED: u32 = 2;
pub const TX_STATE_ABORTED: u32 = 3;

pub const TX_UNLINK_MISSING_OK: u32 = 1 << 0;
pub const TX_UNLINK_RMDIR: u32 = 1 << 1;

#[inline]
pub fn estale_err() -> Error {
    Error::from_errno(-(bindings::ESTALE as c_int))
}

pub struct TxWhiteout {
    pub rel_path: KVec<u8>,
    pub flags: u32,
}

pub struct TxStateInner {
    pub staged_ino_list: KVVec<u64>,
    pub whiteouts: KVVec<TxWhiteout>,
}

pub struct TxState {
    pub tx_id: u64,
    pub target_dir_ino: u64,
    pub staging_root_ino: u64,
    pub snapshot_dir_seq: u64,
    pub state: AtomicU32,
    pub refcount: AtomicU32,
    pub staged_inodes: AtomicU64,
    pub staged_bytes: AtomicU64,
    pub max_dirty_bytes: u64,
    pub staging_dentry: AtomicPtr<bindings::dentry>,
    /// Lockdep class 5 (`granfs_tx_op_rwsem`): protects `inner` and serializes `OPEN -> COMMITTING/ABORTED`.
    pub op_rwsem: UnsafeCell<bindings::rw_semaphore>,
    pub inner: UnsafeCell<TxStateInner>,
}

// SAFETY: Access to `inner` is synchronized by `op_rwsem`; scalar fields are immutable or atomic.
unsafe impl Send for TxState {}
// SAFETY: Access to `inner` is synchronized by `op_rwsem`; scalar fields are immutable or atomic.
unsafe impl Sync for TxState {}

impl TxState {
    pub fn new(
        tx_id: u64,
        target_dir_ino: u64,
        staging_root_ino: u64,
        snapshot_dir_seq: u64,
        max_dirty_bytes: u64,
    ) -> Result<KBox<Self>> {
        let _nofs = NofsGuard::new();
        let tx = KBox::new(
            Self {
                tx_id,
                target_dir_ino,
                staging_root_ino,
                snapshot_dir_seq,
                state: AtomicU32::new(TX_STATE_OPEN),
                refcount: AtomicU32::new(1),
                staged_inodes: AtomicU64::new(1),
                staged_bytes: AtomicU64::new(0),
                max_dirty_bytes,
                staging_dentry: AtomicPtr::new(ptr::null_mut()),
                op_rwsem: UnsafeCell::new(unsafe { core::mem::zeroed() }),
                inner: UnsafeCell::new(TxStateInner {
                    staged_ino_list: KVVec::new(),
                    whiteouts: KVVec::new(),
                }),
            },
            GFP_KERNEL,
        )?;
        // SAFETY: `tx.op_rwsem` is newly allocated and initialized once before publication (lockdep class 5).
        unsafe { bindings::granfs_rwsem_init_class(tx.op_rwsem.get(), 5) };
        Ok(tx)
    }

    #[inline]
    pub fn is_open(&self) -> bool {
        self.state.load(Ordering::Acquire) == TX_STATE_OPEN
    }

    #[inline]
    pub fn is_open_or_committing(&self) -> bool {
        let s = self.state.load(Ordering::Acquire);
        s == TX_STATE_OPEN || s == TX_STATE_COMMITTING
    }

    #[inline]
    pub fn read_inner<R>(&self, f: impl FnOnce(&TxStateInner) -> R) -> R {
        let _nofs = NofsGuard::new();
        // SAFETY: `op_rwsem` is initialized in `TxState::new` and guards `inner`.
        unsafe {
            bindings::granfs_rwsem_down_read(self.op_rwsem.get());
            let r = f(&*self.inner.get());
            bindings::granfs_rwsem_up_read(self.op_rwsem.get());
            r
        }
    }

    #[inline]
    pub fn write_inner<R>(&self, f: impl FnOnce(&mut TxStateInner) -> R) -> R {
        let _nofs = NofsGuard::new();
        // SAFETY: `op_rwsem` is initialized in `TxState::new` and exclusively guards `inner`.
        unsafe {
            bindings::granfs_rwsem_down_write(self.op_rwsem.get());
            let r = f(&mut *self.inner.get());
            bindings::granfs_rwsem_up_write(self.op_rwsem.get());
            r
        }
    }

    pub fn try_reserve_inode(&self) -> Result {
        let mut cur = self.staged_inodes.load(Ordering::Relaxed);
        loop {
            if cur >= MAX_TX_STAGED_INODES {
                return Err(ENOSPC);
            }
            match self.staged_inodes.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(next) => cur = next,
            }
        }
    }

    pub fn release_inode_slot(&self) {
        let cur = self.staged_inodes.load(Ordering::Relaxed);
        if cur > 0 {
            let _ = self.staged_inodes.fetch_sub(1, Ordering::Relaxed);
        }
    }

    pub fn try_reserve_bytes(&self, bytes: u64) -> Result {
        if bytes == 0 {
            return Ok(());
        }
        let mut cur = self.staged_bytes.load(Ordering::Relaxed);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return Err(ENOSPC);
            };
            if next > self.max_dirty_bytes {
                return Err(ENOSPC);
            }
            match self.staged_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(obs) => cur = obs,
            }
        }
    }

    pub fn release_bytes(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut cur = self.staged_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.staged_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(obs) => cur = obs,
            }
        }
    }

    /// Record a newly allocated staged inode under `op_rwsem` write lock (checks `OPEN`).
    pub fn record_staged_ino(&self, ino: u64) -> Result {
        self.write_inner(|inner| {
            if !self.is_open() {
                return Err(estale_err());
            }
            inner.staged_ino_list.push(ino, GFP_KERNEL)?;
            Ok(())
        })
    }

    /// Record a validated relative whiteout path (`GRANFS_IOC_TX_UNLINK`).
    pub fn record_whiteout(&self, rel_path: KVec<u8>, flags: u32) -> Result {
        self.write_inner(|inner| {
            if !self.is_open() {
                return Err(estale_err());
            }
            if inner.whiteouts.len() >= MAX_TX_WHITEOUTS {
                return Err(ENOSPC);
            }
            inner
                .whiteouts
                .push(TxWhiteout { rel_path, flags }, GFP_KERNEL)?;
            Ok(())
        })
    }
}

/// Active open transaction registry owned by `GranfsSb`.
pub struct TxTable {
    /// Lockdep class 5 (`granfs_tx_table_mutex`).
    lock: UnsafeCell<bindings::mutex>,
    entries: UnsafeCell<KVVec<*mut TxState>>,
    next_tx_id: UnsafeCell<u64>,
    pub open_tx_count: AtomicU32,
    pub min_open_tx_seq: AtomicU64,
    pub max_dirty_bytes: u64,
}

// SAFETY: `entries` and `next_tx_id` are guarded by `lock`; atomics are thread-safe.
unsafe impl Send for TxTable {}
// SAFETY: `entries` and `next_tx_id` are guarded by `lock`; atomics are thread-safe.
unsafe impl Sync for TxTable {}

impl TxTable {
    pub fn new(max_dirty_bytes: u64) -> Self {
        Self {
            lock: UnsafeCell::new(unsafe { core::mem::zeroed() }),
            entries: UnsafeCell::new(KVVec::new()),
            next_tx_id: UnsafeCell::new(1),
            open_tx_count: AtomicU32::new(0),
            min_open_tx_seq: AtomicU64::new(u64::MAX),
            max_dirty_bytes: max_dirty_bytes.clamp(TX_MIN_DIRTY_BYTES_FLOOR, TX_MAX_DIRTY_BYTES_CAP),
        }
    }

    pub fn init(&self) {
        // SAFETY: called once during mount before publishing `GranfsSb` (lockdep class 5).
        unsafe { bindings::granfs_mutex_init_class(self.lock.get(), 5) };
    }

    fn recompute_min_seq_locked(entries: &KVVec<*mut TxState>) -> (u32, u64) {
        let mut cnt = 0u32;
        let mut min_seq = u64::MAX;
        for &ptr in entries.iter() {
            // SAFETY: pointers in `entries` remain valid until removed and freed after `refcount == 0`.
            let st = unsafe { &*ptr };
            let s = st.state.load(Ordering::Acquire);
            if s == TX_STATE_OPEN || s == TX_STATE_COMMITTING {
                cnt = cnt.saturating_add(1);
                if st.snapshot_dir_seq < min_seq {
                    min_seq = st.snapshot_dir_seq;
                }
            }
        }
        (cnt, min_seq)
    }

    pub fn insert_new(
        &self,
        target_dir_ino: u64,
        staging_root_ino: u64,
        snapshot_dir_seq: u64,
    ) -> Result<*mut TxState> {
        let _nofs = NofsGuard::new();
        // SAFETY: `self.lock` guards `entries` and `next_tx_id`.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let entries = &mut *self.entries.get();
            if self.open_tx_count.load(Ordering::Relaxed) >= MAX_OPEN_TX {
                bindings::granfs_mutex_unlock(self.lock.get());
                return Err(ENOSPC);
            }
            let tx_id = *self.next_tx_id.get();
            let boxed = match TxState::new(
                tx_id,
                target_dir_ino,
                staging_root_ino,
                snapshot_dir_seq,
                self.max_dirty_bytes,
            ) {
                Ok(b) => b,
                Err(e) => {
                    bindings::granfs_mutex_unlock(self.lock.get());
                    return Err(e);
                }
            };
            let raw = KBox::into_raw(boxed);
            if entries.push(raw, GFP_KERNEL).is_err() {
                drop(KBox::from_raw(raw));
                bindings::granfs_mutex_unlock(self.lock.get());
                return Err(ENOMEM);
            }
            *self.next_tx_id.get() = tx_id.saturating_add(1).max(1);
            let (cnt, min_seq) = Self::recompute_min_seq_locked(entries);
            self.open_tx_count.store(cnt, Ordering::Release);
            self.min_open_tx_seq.store(min_seq, Ordering::Release);
            bindings::granfs_mutex_unlock(self.lock.get());
            Ok(raw)
        }
    }

    /// Look up a `TxState` pointer and increment its `refcount` so it cannot be freed while in use.
    pub fn get(&self, tx_id: u64) -> Option<*mut TxState> {
        if tx_id == 0 {
            return None;
        }
        let _nofs = NofsGuard::new();
        // SAFETY: `self.lock` guards `entries`.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let entries = &*self.entries.get();
            let mut found = None;
            for &ptr in entries.iter() {
                if (*ptr).tx_id == tx_id {
                    (*ptr).refcount.fetch_add(1, Ordering::AcqRel);
                    found = Some(ptr);
                    break;
                }
            }
            bindings::granfs_mutex_unlock(self.lock.get());
            found
        }
    }

    /// Remove a `TxState` from the active table (on final commit or abort) and refresh `min_open_tx_seq`.
    /// Returns true if removed (caller then owns the table's reference and calls `put`).
    pub fn remove(&self, tx_id: u64) -> Option<*mut TxState> {
        let _nofs = NofsGuard::new();
        // SAFETY: `self.lock` guards `entries`.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let entries = &mut *self.entries.get();
            let mut idx_opt = None;
            for (i, &ptr) in entries.iter().enumerate() {
                if (*ptr).tx_id == tx_id {
                    idx_opt = Some(i);
                    break;
                }
            }
            let removed = idx_opt.and_then(|idx| entries.remove(idx).ok());
            let (cnt, min_seq) = Self::recompute_min_seq_locked(entries);
            self.open_tx_count.store(cnt, Ordering::Release);
            self.min_open_tx_seq.store(min_seq, Ordering::Release);
            bindings::granfs_mutex_unlock(self.lock.get());
            removed
        }
    }

    pub fn refresh_stats(&self) {
        let _nofs = NofsGuard::new();
        // SAFETY: `self.lock` guards `entries`.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let entries = &*self.entries.get();
            let (cnt, min_seq) = Self::recompute_min_seq_locked(entries);
            self.open_tx_count.store(cnt, Ordering::Release);
            self.min_open_tx_seq.store(min_seq, Ordering::Release);
            bindings::granfs_mutex_unlock(self.lock.get());
        }
    }

    pub fn drain_all(&self) -> KVVec<*mut TxState> {
        let _nofs = NofsGuard::new();
        // SAFETY: `self.lock` guards `entries`.
        unsafe {
            bindings::granfs_mutex_lock(self.lock.get());
            let out = core::mem::take(&mut *self.entries.get());
            self.open_tx_count.store(0, Ordering::Release);
            self.min_open_tx_seq.store(u64::MAX, Ordering::Release);
            bindings::granfs_mutex_unlock(self.lock.get());
            out
        }
    }

    /// Drop one refcount on `tx`; frees `KBox<TxState>` when the final ref drops.
    pub unsafe fn put(tx: *mut TxState) {
        if tx.is_null() {
            return;
        }
        // SAFETY: caller owns one refcount on `tx`.
        if unsafe { (*tx).refcount.fetch_sub(1, Ordering::AcqRel) } == 1 {
            // SAFETY: final ref dropped; no concurrent readers remain.
            drop(unsafe { KBox::from_raw(tx) });
        }
    }
}

/// Validate a relative transaction path (`a/b/c`) iteratively with zero recursion.
/// Rejects leading/trailing `/`, `//`, `.`, `..`, `\0`, component > 255 B, or depth > 64.
pub fn validate_tx_rel_path(raw: &[u8]) -> Result<KVec<u8>> {
    if raw.is_empty() || raw.len() > 4096 {
        return Err(EINVAL);
    }
    if raw[0] == b'/' || raw[raw.len() - 1] == b'/' {
        return Err(EINVAL);
    }
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i <= raw.len() {
        if i == raw.len() || raw[i] == b'/' {
            let comp = &raw[start..i];
            validate_name(comp)?;
            depth += 1;
            if depth > MAX_TX_PATH_DEPTH {
                return Err(EINVAL);
            }
            start = i + 1;
        } else if raw[i] == 0 {
            return Err(EINVAL);
        }
        i += 1;
    }
    let _nofs = NofsGuard::new();
    let mut out = KVec::with_capacity(raw.len(), GFP_KERNEL)?;
    out.extend_from_slice(raw, GFP_KERNEL)?;
    Ok(out)
}

/// Return path depth (number of `/`-separated components).
#[inline]
pub fn path_depth(rel: &[u8]) -> usize {
    if rel.is_empty() {
        return 0;
    }
    let mut d = 1usize;
    for &b in rel {
        if b == b'/' {
            d += 1;
        }
    }
    d
}

pub struct TxDirInsertPlan {
    pub dir_ino: u64,
    pub name: KVec<u8>,
    pub child_ino: u64,
    pub d_type: u8,
    pub dir_seq: u64,
    pub replaced_ino: Option<u64>,
}

pub struct TxDirRemovePlan {
    pub dir_ino: u64,
    pub name: KVec<u8>,
    pub dir_seq: u64,
    pub removed_ino: u64,
}

pub struct TxDcacheInval {
    pub parent_ino: u64,
    pub name: KVec<u8>,
}

pub struct TxInodeNlinkSync {
    pub ino: u64,
    pub new_nlink: u32,
    pub is_orphan: bool,
    pub is_dir: bool,
}

pub struct TxDirAttrSync {
    pub dir_ino: u64,
    pub new_size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
}

pub struct TxCommitPlan {
    pub dir_inserts: KVVec<TxDirInsertPlan>,
    pub dir_removes: KVVec<TxDirRemovePlan>,
    pub touched_live_dirs: KVVec<u64>,
    pub nlink_updates: KVVec<TxInodeNlinkSync>,
    pub dir_attr_syncs: KVVec<TxDirAttrSync>,
    pub orphan_inos: KVVec<u64>,
    pub dead_inos: KVVec<u64>,
    pub dcache_invals: KVVec<TxDcacheInval>,
    pub promoted_staged_inos: KVVec<u64>,
    pub merged_away_staged_dirs: KVVec<u64>,
    pub tx_extents_to_promote: KVVec<(u64, u64)>,
    pub tx_reflink_extents_to_promote: KVVec<(u64, u64)>,
}

impl TxCommitPlan {
    pub fn new() -> Self {
        Self {
            dir_inserts: KVVec::new(),
            dir_removes: KVVec::new(),
            touched_live_dirs: KVVec::new(),
            nlink_updates: KVVec::new(),
            dir_attr_syncs: KVVec::new(),
            orphan_inos: KVVec::new(),
            dead_inos: KVVec::new(),
            dcache_invals: KVVec::new(),
            promoted_staged_inos: KVVec::new(),
            merged_away_staged_dirs: KVVec::new(),
            tx_extents_to_promote: KVVec::new(),
            tx_reflink_extents_to_promote: KVVec::new(),
        }
    }
}
