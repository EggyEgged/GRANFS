// SPDX-License-Identifier: GPL-2.0
//! 64-way sharded bounded LRU metadata block cache (`MetaCache`) with
//! zero-trust `GBT3` verify-on-read and Linux 6.18 dynamic shrinker reclaim.

use crate::blake3::{blake3_keyed_le4k, VERITY_KEY_NODE};
use crate::format::{
    heap_sort_by, hw_crc32c_node, NofsGuard, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, BTREE_CHILD_LEN,
    BTREE_LEAF_SLOT_LEN, BTREE_NODE_HEADER_LEN, GBT3_MAGIC, MAX_BTREE_HEIGHT,
    NODE_TYPE_VERITY_HASH,
};
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use kernel::alloc::KVec;
use kernel::bindings;
use kernel::ffi::{c_char, c_ulong, c_void};
use kernel::prelude::*;

const META_CACHE_SHARDS: usize = 64;
const HASH_BUCKETS_PER_SHARD: usize = 256;
const MAX_INTERNAL_CHILDREN: usize =
    (BLOCK_SIZE_USIZE - BTREE_NODE_HEADER_LEN) / BTREE_CHILD_LEN; // 122
const MAX_LEAF_SLOTS: usize =
    (BLOCK_SIZE_USIZE - BTREE_NODE_HEADER_LEN) / BTREE_LEAF_SLOT_LEN; // 192

const SHRINK_STOP_VAL: c_ulong = c_ulong::MAX;
const SHRINK_EMPTY_VAL: c_ulong = c_ulong::MAX - 1;

/// 17-byte lexicographically ordered key shared by `MetaTree`, `AllocTree`, and `SnapTree`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct BTreeKey {
    pub obj_id: u64,
    pub item_type: u8,
    pub item_key: u64,
}

impl BTreeKey {
    #[inline]
    pub const fn new(obj_id: u64, item_type: u8, item_key: u64) -> Self {
        Self {
            obj_id,
            item_type,
            item_key,
        }
    }

    #[inline]
    pub fn encode(&self, out: &mut [u8; 17]) {
        out[0..8].copy_from_slice(&self.obj_id.to_le_bytes());
        out[8] = self.item_type;
        out[9..17].copy_from_slice(&self.item_key.to_le_bytes());
    }

    #[inline]
    pub fn decode(raw: &[u8]) -> BTreeKey {
        BTreeKey {
            obj_id: u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            item_type: raw[8],
            item_key: u64::from_le_bytes([
                raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15], raw[16],
            ]),
        }
    }
}

#[derive(Clone, Copy)]
pub struct VerifyCtx {
    pub uuid: [u8; 16],
    pub data_start_block: u64,
    pub total_blocks: u64,
}

#[derive(Clone, Copy)]
pub struct NodeExpectation {
    pub node_type: u8,
    pub expected_level: u8,
    pub expected_gen: Option<u64>,
    pub max_parent_gen: u64,
    pub self_block: u64,
    pub key_lo: Option<BTreeKey>,
    pub key_hi: Option<BTreeKey>,
}

/// Strict `H5` validation of a raw 4 KiB `GBT3` node BEFORE it may enter `MetaCache`.
pub fn verify_raw_node(
    raw: &[u8; BLOCK_SIZE_USIZE],
    ctx: &VerifyCtx,
    exp: &NodeExpectation,
) -> Result<u64> {
    if exp.self_block < ctx.data_start_block || exp.self_block >= ctx.total_blocks {
        return Err(EIO);
    }
    if raw[0..4] != GBT3_MAGIC {
        return Err(EIO);
    }
    let node_type = raw[4];
    let level = raw[5];
    let item_count = u16::from_le_bytes([raw[6], raw[7]]) as usize;
    let stored_crc = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    let generation = u64::from_le_bytes([
        raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
    ]);
    let self_block = u64::from_le_bytes([
        raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
    ]);
    if raw[40..56] != ctx.uuid {
        return Err(EIO);
    }
    if hw_crc32c_node(raw) != stored_crc {
        return Err(EIO);
    }
    if node_type != exp.node_type || level != exp.expected_level || level >= MAX_BTREE_HEIGHT {
        return Err(EIO);
    }
    if self_block != exp.self_block || generation > exp.max_parent_gen {
        return Err(EIO);
    }
    if let Some(eg) = exp.expected_gen {
        if generation != eg {
            return Err(EIO);
        }
    }

    if level >= 1 {
        if item_count == 0 || item_count > MAX_INTERNAL_CHILDREN {
            return Err(EIO);
        }
        let mut prev_key: Option<BTreeKey> = None;
        for i in 0..item_count {
            let off = BTREE_NODE_HEADER_LEN + i * BTREE_CHILD_LEN;
            let min_key = BTreeKey::decode(&raw[off..off + 17]);
            let child_block = u64::from_le_bytes([
                raw[off + 17],
                raw[off + 18],
                raw[off + 19],
                raw[off + 20],
                raw[off + 21],
                raw[off + 22],
                raw[off + 23],
                raw[off + 24],
            ]);
            let child_gen = u64::from_le_bytes([
                raw[off + 25],
                raw[off + 26],
                raw[off + 27],
                raw[off + 28],
                raw[off + 29],
                raw[off + 30],
                raw[off + 31],
                raw[off + 32],
            ]);
            if let Some(pk) = prev_key {
                if min_key <= pk {
                    return Err(EIO);
                }
            }
            if let Some(lo) = exp.key_lo {
                if min_key < lo {
                    return Err(EIO);
                }
            }
            if let Some(hi) = exp.key_hi {
                if min_key >= hi {
                    return Err(EIO);
                }
            }
            if child_block < ctx.data_start_block
                || child_block >= ctx.total_blocks
                || child_gen > generation
            {
                return Err(EIO);
            }
            prev_key = Some(min_key);
        }
    } else {
        if item_count > MAX_LEAF_SLOTS {
            return Err(EIO);
        }
        let data_floor = BTREE_NODE_HEADER_LEN + item_count * BTREE_LEAF_SLOT_LEN;
        if data_floor > BLOCK_SIZE_USIZE {
            return Err(EIO);
        }
        let mut spans = [(0u16, 0u16); MAX_LEAF_SLOTS];
        let mut span_cnt = 0usize;
        let mut prev_key: Option<BTreeKey> = None;
        for i in 0..item_count {
            let off = BTREE_NODE_HEADER_LEN + i * BTREE_LEAF_SLOT_LEN;
            let key = BTreeKey::decode(&raw[off..off + 17]);
            let val_off = u16::from_le_bytes([raw[off + 17], raw[off + 18]]) as usize;
            let val_len = u16::from_le_bytes([raw[off + 19], raw[off + 20]]) as usize;
            if let Some(pk) = prev_key {
                if key <= pk {
                    return Err(EIO);
                }
            }
            if let Some(lo) = exp.key_lo {
                if key < lo {
                    return Err(EIO);
                }
            }
            if let Some(hi) = exp.key_hi {
                if key >= hi {
                    return Err(EIO);
                }
            }
            let val_end = val_off.checked_add(val_len).ok_or(EIO)?;
            if val_off < data_floor || val_end > BLOCK_SIZE_USIZE {
                return Err(EIO);
            }
            if val_len > 0 {
                spans[span_cnt] = (val_off as u16, val_end as u16);
                span_cnt += 1;
            }
            prev_key = Some(key);
        }
        if span_cnt > 1 {
            heap_sort_by(&mut spans[..span_cnt], |a, b| a.cmp(b));
            for i in 1..span_cnt {
                if spans[i - 1].1 > spans[i].0 {
                    return Err(EIO);
                }
            }
        }
    }
    Ok(generation)
}

struct MetaEntry {
    phys_block: u64,
    generation: u64,
    node_type: u8,
    level: u8,
    verity_digest: [u8; 32],
    refcount: AtomicU32,
    lru_prev: *mut MetaEntry,
    lru_next: *mut MetaEntry,
    hash_next: *mut MetaEntry,
    data: KBox<[u8; BLOCK_SIZE_USIZE]>,
}

/// Pinned guard keeping a cached 4 KiB `GBT3` or verity hash block alive while reading.
pub struct MetaBlockGuard {
    entry: *const MetaEntry,
    owned: Option<KBox<[u8; BLOCK_SIZE_USIZE]>>,
}

impl MetaBlockGuard {
    #[inline]
    pub fn as_bytes(&self) -> &[u8; BLOCK_SIZE_USIZE] {
        if let Some(ref b) = self.owned {
            return b;
        }
        // SAFETY: `entry` has `refcount >= 1`, so no shrinker/evictor may free it until Drop.
        unsafe { &(*self.entry).data }
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        if self.entry.is_null() {
            return 0;
        }
        // SAFETY: `entry` is non-null and pinned with `refcount >= 1`.
        unsafe { (*self.entry).generation }
    }
}

impl Drop for MetaBlockGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.entry.is_null() {
            // SAFETY: `entry` was pinned with `refcount >= 1` when creating this guard.
            unsafe {
                (*self.entry).refcount.fetch_sub(1, Ordering::Release);
            }
        }
    }
}

struct ShardInner {
    head: *mut MetaEntry,
    tail: *mut MetaEntry,
    buckets: [*mut MetaEntry; HASH_BUCKETS_PER_SHARD],
}

struct MetaCacheShard {
    lock: UnsafeCell<bindings::mutex>,
    inner: UnsafeCell<ShardInner>,
    count: AtomicUsize,
}

unsafe impl Send for MetaCacheShard {}
unsafe impl Sync for MetaCacheShard {}

impl MetaCacheShard {
    fn new() -> Self {
        Self {
            lock: UnsafeCell::new(unsafe { core::mem::zeroed() }),
            inner: UnsafeCell::new(ShardInner {
                head: ptr::null_mut(),
                tail: ptr::null_mut(),
                buckets: [ptr::null_mut(); HASH_BUCKETS_PER_SHARD],
            }),
            count: AtomicUsize::new(0),
        }
    }

    unsafe fn init_lock(&self) {
        unsafe { bindings::granfs_mutex_init_class(self.lock.get(), 4) };
    }

    #[inline]
    fn bucket_idx(phys_block: u64) -> usize {
        ((phys_block ^ (phys_block >> 11)) as usize) & (HASH_BUCKETS_PER_SHARD - 1)
    }

    unsafe fn link_head(inner: &mut ShardInner, e: *mut MetaEntry) {
        unsafe {
            (*e).lru_prev = ptr::null_mut();
            (*e).lru_next = inner.head;
            if !inner.head.is_null() {
                (*inner.head).lru_prev = e;
            } else {
                inner.tail = e;
            }
            inner.head = e;
        }
    }

    unsafe fn unlink_lru(inner: &mut ShardInner, e: *mut MetaEntry) {
        unsafe {
            let p = (*e).lru_prev;
            let n = (*e).lru_next;
            if !p.is_null() {
                (*p).lru_next = n;
            } else {
                inner.head = n;
            }
            if !n.is_null() {
                (*n).lru_prev = p;
            } else {
                inner.tail = p;
            }
            (*e).lru_prev = ptr::null_mut();
            (*e).lru_next = ptr::null_mut();
        }
    }

    unsafe fn unlink_hash(inner: &mut ShardInner, e: *mut MetaEntry) {
        unsafe {
            let b = Self::bucket_idx((*e).phys_block);
            let mut prev: *mut MetaEntry = ptr::null_mut();
            let mut cur = inner.buckets[b];
            while !cur.is_null() {
                if cur == e {
                    if prev.is_null() {
                        inner.buckets[b] = (*cur).hash_next;
                    } else {
                        (*prev).hash_next = (*cur).hash_next;
                    }
                    (*cur).hash_next = ptr::null_mut();
                    return;
                }
                prev = cur;
                cur = (*cur).hash_next;
            }
        }
    }

    unsafe fn find_entry(inner: &ShardInner, phys_block: u64) -> *mut MetaEntry {
        unsafe {
            let b = Self::bucket_idx(phys_block);
            let mut cur = inner.buckets[b];
            while !cur.is_null() {
                if (*cur).phys_block == phys_block {
                    return cur;
                }
                cur = (*cur).hash_next;
            }
            ptr::null_mut()
        }
    }

    /// Evict up to `limit` unreferenced entries from the LRU tail while holding `self.lock`.
    unsafe fn evict_tail_locked(&self, limit: usize) -> usize {
        unsafe {
            let inner = &mut *self.inner.get();
            let mut freed = 0usize;
            let mut cur = inner.tail;
            while !cur.is_null() && freed < limit {
                let prev = (*cur).lru_prev;
                if (*cur).refcount.load(Ordering::Acquire) == 0 {
                    Self::unlink_lru(inner, cur);
                    Self::unlink_hash(inner, cur);
                    drop(KBox::from_raw(cur));
                    self.count.fetch_sub(1, Ordering::Relaxed);
                    freed += 1;
                }
                cur = prev;
            }
            freed
        }
    }
}

impl Drop for MetaCacheShard {
    fn drop(&mut self) {
        unsafe {
            let inner = &mut *self.inner.get();
            let mut cur = inner.head;
            while !cur.is_null() {
                let next = (*cur).lru_next;
                drop(KBox::from_raw(cur));
                cur = next;
            }
            inner.head = ptr::null_mut();
            inner.tail = ptr::null_mut();
            inner.buckets.fill(ptr::null_mut());
            self.count.store(0, Ordering::Relaxed);
        }
    }
}

pub struct MetaCache {
    shards: KVec<MetaCacheShard>,
    max_per_shard: usize,
    total_entries: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    shrinker_handle: AtomicPtr<c_void>,
}

unsafe impl Send for MetaCache {}
unsafe impl Sync for MetaCache {}

unsafe extern "C" fn granfs_meta_shrink_count(priv_ptr: *mut c_void) -> c_ulong {
    if priv_ptr.is_null() {
        return SHRINK_EMPTY_VAL;
    }
    let mc = unsafe { &*(priv_ptr as *const MetaCache) };
    let cnt = mc.total_entries.load(Ordering::Relaxed);
    if cnt == 0 {
        SHRINK_EMPTY_VAL
    } else {
        cnt as c_ulong
    }
}

unsafe extern "C" fn granfs_meta_shrink_scan(
    priv_ptr: *mut c_void,
    nr_to_scan: c_ulong,
) -> c_ulong {
    if priv_ptr.is_null() {
        return SHRINK_STOP_VAL;
    }
    let mc = unsafe { &*(priv_ptr as *const MetaCache) };
    let target = (nr_to_scan as usize).max(1);
    let mut freed = 0usize;
    let mut locked_any = false;
    for shard in mc.shards.iter() {
        if freed >= target {
            break;
        }
        if unsafe { bindings::granfs_mutex_trylock(shard.lock.get()) } {
            locked_any = true;
            let got = unsafe { shard.evict_tail_locked(target - freed) };
            unsafe { bindings::granfs_mutex_unlock(shard.lock.get()) };
            if got > 0 {
                mc.total_entries.fetch_sub(got, Ordering::Relaxed);
                freed += got;
            }
        }
    }
    if freed == 0 && !locked_any {
        SHRINK_STOP_VAL
    } else {
        freed as c_ulong
    }
}

/// Heap-allocate and zero-initialize a 4 KiB metadata block buffer without a 4 KiB stack temp.
#[inline(never)]
fn alloc_meta_block_buf() -> Result<KBox<[u8; BLOCK_SIZE_USIZE]>> {
    let mut b = KBox::<[u8; BLOCK_SIZE_USIZE]>::new_uninit(GFP_KERNEL)?;
    // SAFETY: `b` points to allocated `BLOCK_SIZE_USIZE` bytes; zero-init in place.
    unsafe {
        ptr::write_bytes(b.as_mut_ptr(), 0, 1);
        Ok(b.assume_init())
    }
}

impl MetaCache {
    pub fn new() -> Result<KBox<Self>> {
        let ram_pages = unsafe { bindings::granfs_totalram_pages() } as usize;
        let total_cap = (ram_pages / 16).clamp(4_096, 262_144);
        let max_per_shard = (total_cap / META_CACHE_SHARDS).max(64);

        let mut shards = KVec::with_capacity(META_CACHE_SHARDS, GFP_KERNEL)?;
        for _ in 0..META_CACHE_SHARDS {
            shards.push(MetaCacheShard::new(), GFP_KERNEL)?;
        }
        for shard in shards.iter() {
            unsafe { shard.init_lock() };
        }

        let mc = KBox::new(
            Self {
                shards,
                max_per_shard,
                total_entries: AtomicUsize::new(0),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                shrinker_handle: AtomicPtr::new(ptr::null_mut()),
            },
            GFP_KERNEL,
        )?;
        let priv_ptr = (&*mc as *const Self) as *mut c_void;
        let name = b"granfs-meta\0";
        let sh = unsafe {
            bindings::granfs_shrinker_create(
                name.as_ptr() as *const c_char,
                priv_ptr,
                Some(granfs_meta_shrink_count),
                Some(granfs_meta_shrink_scan),
            )
        };
        if !sh.is_null() {
            mc.shrinker_handle.store(sh, Ordering::Release);
        }
        Ok(mc)
    }

    #[inline]
    fn shard(&self, phys_block: u64) -> &MetaCacheShard {
        let idx = ((phys_block ^ (phys_block >> 7)) as usize) & (META_CACHE_SHARDS - 1);
        &self.shards[idx]
    }

    pub fn stats(&self) -> (usize, u64, u64) {
        (
            self.total_entries.load(Ordering::Relaxed),
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    pub fn invalidate_block(&self, phys_block: u64) {
        let shard = self.shard(phys_block);
        unsafe {
            bindings::granfs_mutex_lock(shard.lock.get());
            let inner = &mut *shard.inner.get();
            let e = MetaCacheShard::find_entry(inner, phys_block);
            if !e.is_null() && (*e).refcount.load(Ordering::Acquire) == 0 {
                MetaCacheShard::unlink_lru(inner, e);
                MetaCacheShard::unlink_hash(inner, e);
                drop(KBox::from_raw(e));
                shard.count.fetch_sub(1, Ordering::Relaxed);
                self.total_entries.fetch_sub(1, Ordering::Relaxed);
            }
            bindings::granfs_mutex_unlock(shard.lock.get());
        }
    }

    pub fn insert_verified_written(
        &self,
        phys_block: u64,
        generation: u64,
        node_type: u8,
        level: u8,
        raw: &[u8; BLOCK_SIZE_USIZE],
    ) {
        let _nofs = NofsGuard::new();
        let Ok(mut buf) = alloc_meta_block_buf() else {
            return;
        };
        buf.copy_from_slice(raw);
        let Ok(new_entry) = KBox::new(
            MetaEntry {
                phys_block,
                generation,
                node_type,
                level,
                verity_digest: [0u8; 32],
                refcount: AtomicU32::new(0),
                lru_prev: ptr::null_mut(),
                lru_next: ptr::null_mut(),
                hash_next: ptr::null_mut(),
                data: buf,
            },
            GFP_KERNEL,
        ) else {
            return;
        };
        let new_ptr = KBox::into_raw(new_entry);

        let shard = self.shard(phys_block);
        unsafe {
            bindings::granfs_mutex_lock(shard.lock.get());
            let inner = &mut *shard.inner.get();
            let existing = MetaCacheShard::find_entry(inner, phys_block);
            if !existing.is_null() {
                if (*existing).refcount.load(Ordering::Acquire) == 0 {
                    MetaCacheShard::unlink_lru(inner, existing);
                    MetaCacheShard::unlink_hash(inner, existing);
                    drop(KBox::from_raw(existing));
                    shard.count.fetch_sub(1, Ordering::Relaxed);
                    self.total_entries.fetch_sub(1, Ordering::Relaxed);
                } else {
                    bindings::granfs_mutex_unlock(shard.lock.get());
                    drop(KBox::from_raw(new_ptr));
                    return;
                }
            }
            let b = MetaCacheShard::bucket_idx(phys_block);
            (*new_ptr).hash_next = inner.buckets[b];
            inner.buckets[b] = new_ptr;
            MetaCacheShard::link_head(inner, new_ptr);
            let sc = shard.count.fetch_add(1, Ordering::Relaxed) + 1;
            self.total_entries.fetch_add(1, Ordering::Relaxed);
            if sc > self.max_per_shard {
                let freed = shard.evict_tail_locked(sc - self.max_per_shard);
                if freed > 0 {
                    self.total_entries.fetch_sub(freed, Ordering::Relaxed);
                }
            }
            bindings::granfs_mutex_unlock(shard.lock.get());
        }
    }

    /// Fetch and `H5`-verify a 4 KiB `GBT3` node. Lock is never held across block I/O.
    pub fn read_verified_block(
        &self,
        bdev: *mut bindings::block_device,
        ctx: &VerifyCtx,
        exp: &NodeExpectation,
    ) -> Result<MetaBlockGuard> {
        let shard = self.shard(exp.self_block);
        unsafe {
            bindings::granfs_mutex_lock(shard.lock.get());
            let inner = &mut *shard.inner.get();
            let e = MetaCacheShard::find_entry(inner, exp.self_block);
            if !e.is_null() {
                let gen_ok = (*e).node_type == exp.node_type
                    && (*e).level == exp.expected_level
                    && (*e).generation <= exp.max_parent_gen
                    && exp.expected_gen.map_or(true, |eg| (*e).generation == eg);
                if gen_ok {
                    (*e).refcount.fetch_add(1, Ordering::Acquire);
                    MetaCacheShard::unlink_lru(inner, e);
                    MetaCacheShard::link_head(inner, e);
                    bindings::granfs_mutex_unlock(shard.lock.get());
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(MetaBlockGuard {
                        entry: e,
                        owned: None,
                    });
                }
                if (*e).refcount.load(Ordering::Acquire) == 0 {
                    MetaCacheShard::unlink_lru(inner, e);
                    MetaCacheShard::unlink_hash(inner, e);
                    drop(KBox::from_raw(e));
                    shard.count.fetch_sub(1, Ordering::Relaxed);
                    self.total_entries.fetch_sub(1, Ordering::Relaxed);
                }
            }
            bindings::granfs_mutex_unlock(shard.lock.get());
        }

        self.misses.fetch_add(1, Ordering::Relaxed);
        let _nofs = NofsGuard::new();
        let mut buf = alloc_meta_block_buf()?;
        let rc = unsafe {
            bindings::granfs_bdev_read(
                bdev,
                exp.self_block * BLOCK_SIZE_U64,
                buf.as_mut_ptr().cast(),
                BLOCK_SIZE_USIZE,
            )
        };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }

        let actual_gen = verify_raw_node(&buf, ctx, exp)?;
        let new_entry = KBox::new(
            MetaEntry {
                phys_block: exp.self_block,
                generation: actual_gen,
                node_type: exp.node_type,
                level: exp.expected_level,
                verity_digest: [0u8; 32],
                refcount: AtomicU32::new(1),
                lru_prev: ptr::null_mut(),
                lru_next: ptr::null_mut(),
                hash_next: ptr::null_mut(),
                data: buf,
            },
            GFP_KERNEL,
        )?;
        let new_ptr = KBox::into_raw(new_entry);

        unsafe {
            bindings::granfs_mutex_lock(shard.lock.get());
            let inner = &mut *shard.inner.get();
            let race = MetaCacheShard::find_entry(inner, exp.self_block);
            if !race.is_null() {
                if (*race).generation == actual_gen
                    && (*race).node_type == exp.node_type
                    && (*race).level == exp.expected_level
                {
                    (*race).refcount.fetch_add(1, Ordering::Acquire);
                    MetaCacheShard::unlink_lru(inner, race);
                    MetaCacheShard::link_head(inner, race);
                    bindings::granfs_mutex_unlock(shard.lock.get());
                    drop(KBox::from_raw(new_ptr));
                    return Ok(MetaBlockGuard {
                        entry: race,
                        owned: None,
                    });
                }
                if (*race).refcount.load(Ordering::Acquire) == 0 {
                    MetaCacheShard::unlink_lru(inner, race);
                    MetaCacheShard::unlink_hash(inner, race);
                    drop(KBox::from_raw(race));
                    shard.count.fetch_sub(1, Ordering::Relaxed);
                    self.total_entries.fetch_sub(1, Ordering::Relaxed);
                }
            }
            let b = MetaCacheShard::bucket_idx(exp.self_block);
            (*new_ptr).hash_next = inner.buckets[b];
            inner.buckets[b] = new_ptr;
            MetaCacheShard::link_head(inner, new_ptr);
            let sc = shard.count.fetch_add(1, Ordering::Relaxed) + 1;
            self.total_entries.fetch_add(1, Ordering::Relaxed);
            if sc > self.max_per_shard {
                let freed = shard.evict_tail_locked(sc - self.max_per_shard);
                if freed > 0 {
                    self.total_entries.fetch_sub(freed, Ordering::Relaxed);
                }
            }
            bindings::granfs_mutex_unlock(shard.lock.get());
        }

        Ok(MetaBlockGuard {
            entry: new_ptr,
            owned: None,
        })
    }

    /// Fetch and BLAKE3-verify a 4 KiB verity Merkle hash block (`NODE_TYPE_VERITY_HASH`).
    /// Never holds shard lock across block I/O or BLAKE3 hashing; never caches mismatched blocks.
    pub fn read_verified_verity_block(
        &self,
        bdev: *mut bindings::block_device,
        ctx: &VerifyCtx,
        phys_block: u64,
        merkle_level: u8,
        expected_hash: &[u8; 32],
    ) -> Result<MetaBlockGuard> {
        if phys_block < ctx.data_start_block || phys_block >= ctx.total_blocks {
            return Err(EIO);
        }
        let shard = self.shard(phys_block);
        // SAFETY: shard mutex guards `shard.inner` LRU/hash buckets during fast hit check.
        unsafe {
            bindings::granfs_mutex_lock(shard.lock.get());
            let inner = &mut *shard.inner.get();
            let e = MetaCacheShard::find_entry(inner, phys_block);
            if !e.is_null() {
                if (*e).node_type == NODE_TYPE_VERITY_HASH
                    && (*e).level == merkle_level
                    && (*e).verity_digest == *expected_hash
                {
                    (*e).refcount.fetch_add(1, Ordering::Acquire);
                    MetaCacheShard::unlink_lru(inner, e);
                    MetaCacheShard::link_head(inner, e);
                    bindings::granfs_mutex_unlock(shard.lock.get());
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(MetaBlockGuard {
                        entry: e,
                        owned: None,
                    });
                }
                if (*e).refcount.load(Ordering::Acquire) == 0 {
                    MetaCacheShard::unlink_lru(inner, e);
                    MetaCacheShard::unlink_hash(inner, e);
                    drop(KBox::from_raw(e));
                    shard.count.fetch_sub(1, Ordering::Relaxed);
                    self.total_entries.fetch_sub(1, Ordering::Relaxed);
                }
            }
            bindings::granfs_mutex_unlock(shard.lock.get());
        }

        self.misses.fetch_add(1, Ordering::Relaxed);
        let _nofs = NofsGuard::new();
        let mut buf = alloc_meta_block_buf()?;
        let byte_off = phys_block.checked_mul(BLOCK_SIZE_U64).ok_or(EIO)?;
        // SAFETY: `bdev` is valid for this mount and `buf` holds `BLOCK_SIZE_USIZE` writable bytes.
        let rc = unsafe {
            bindings::granfs_bdev_read(bdev, byte_off, buf.as_mut_ptr().cast(), BLOCK_SIZE_USIZE)
        };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }

        let actual = blake3_keyed_le4k(&VERITY_KEY_NODE, buf.as_slice());
        if actual != *expected_hash {
            return Err(EIO);
        }

        let new_entry = KBox::new(
            MetaEntry {
                phys_block,
                generation: 0,
                node_type: NODE_TYPE_VERITY_HASH,
                level: merkle_level,
                verity_digest: *expected_hash,
                refcount: AtomicU32::new(1),
                lru_prev: ptr::null_mut(),
                lru_next: ptr::null_mut(),
                hash_next: ptr::null_mut(),
                data: buf,
            },
            GFP_KERNEL,
        )?;
        let new_ptr = KBox::into_raw(new_entry);

        // SAFETY: shard mutex guards hash/LRU list insertion and eviction of unreferenced entries.
        unsafe {
            bindings::granfs_mutex_lock(shard.lock.get());
            let inner = &mut *shard.inner.get();
            let race = MetaCacheShard::find_entry(inner, phys_block);
            if !race.is_null() {
                if (*race).node_type == NODE_TYPE_VERITY_HASH
                    && (*race).level == merkle_level
                    && (*race).verity_digest == *expected_hash
                {
                    (*race).refcount.fetch_add(1, Ordering::Acquire);
                    MetaCacheShard::unlink_lru(inner, race);
                    MetaCacheShard::link_head(inner, race);
                    bindings::granfs_mutex_unlock(shard.lock.get());
                    drop(KBox::from_raw(new_ptr));
                    return Ok(MetaBlockGuard {
                        entry: race,
                        owned: None,
                    });
                }
                if (*race).refcount.load(Ordering::Acquire) == 0 {
                    MetaCacheShard::unlink_lru(inner, race);
                    MetaCacheShard::unlink_hash(inner, race);
                    drop(KBox::from_raw(race));
                    shard.count.fetch_sub(1, Ordering::Relaxed);
                    self.total_entries.fetch_sub(1, Ordering::Relaxed);
                } else {
                    bindings::granfs_mutex_unlock(shard.lock.get());
                    let owned_box = KBox::from_raw(new_ptr);
                    return Ok(MetaBlockGuard {
                        entry: ptr::null(),
                        owned: Some(KBox::into_inner(owned_box).data),
                    });
                }
            }
            let b = MetaCacheShard::bucket_idx(phys_block);
            (*new_ptr).hash_next = inner.buckets[b];
            inner.buckets[b] = new_ptr;
            MetaCacheShard::link_head(inner, new_ptr);
            let sc = shard.count.fetch_add(1, Ordering::Relaxed) + 1;
            self.total_entries.fetch_add(1, Ordering::Relaxed);
            if sc > self.max_per_shard {
                let freed = shard.evict_tail_locked(sc - self.max_per_shard);
                if freed > 0 {
                    self.total_entries.fetch_sub(freed, Ordering::Relaxed);
                }
            }
            bindings::granfs_mutex_unlock(shard.lock.get());
        }

        Ok(MetaBlockGuard {
            entry: new_ptr,
            owned: None,
        })
    }
}

impl Drop for MetaCache {
    fn drop(&mut self) {
        let sh = self.shrinker_handle.swap(ptr::null_mut(), Ordering::AcqRel);
        if !sh.is_null() {
            unsafe { bindings::granfs_shrinker_destroy(sh) };
        }
        for shard in self.shards.iter() {
            unsafe {
                bindings::granfs_mutex_lock(shard.lock.get());
                let inner = &mut *shard.inner.get();
                let mut cur = inner.head;
                inner.head = ptr::null_mut();
                inner.tail = ptr::null_mut();
                inner.buckets = [ptr::null_mut(); HASH_BUCKETS_PER_SHARD];
                while !cur.is_null() {
                    let next = (*cur).lru_next;
                    drop(KBox::from_raw(cur));
                    cur = next;
                }
                bindings::granfs_mutex_unlock(shard.lock.get());
            }
        }
    }
}
