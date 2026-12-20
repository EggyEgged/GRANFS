// SPDX-License-Identifier: GPL-2.0
//! GRANFS01 on-disk binary format, Superblock Primary/Mirror, and compact little-endian codec.

use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::prelude::*;

pub const GRANFS_MAGIC: [u8; 8] = *b"GRANFS01";
pub const GRANFS_SUPER_MAGIC: i64 = 0x4752_414E; // "GRAN"
pub const GRANFS_VERSION: u32 = 3;
pub const BLOCK_SIZE: u32 = 4096;
pub const BLOCK_SIZE_U64: u64 = 4096;
pub const BLOCK_SIZE_USIZE: usize = 4096;

pub const GBT3_MAGIC: [u8; 4] = *b"GBT3";
pub const BTREE_NODE_HEADER_LEN: usize = 64;
pub const BTREE_CHILD_LEN: usize = 33;
pub const BTREE_LEAF_SLOT_LEN: usize = 21;
pub const MAX_BTREE_HEIGHT: u8 = 8;
pub const MAX_BTREE_ITEM_PAYLOAD: usize =
    BLOCK_SIZE_USIZE - BTREE_NODE_HEADER_LEN - BTREE_LEAF_SLOT_LEN;
pub const NODE_TYPE_META: u8 = 1;
pub const NODE_TYPE_ALLOC: u8 = 2;
pub const NODE_TYPE_SNAP: u8 = 3;
/// RAM-only `MetaCache` tag for BLAKE3-verified 4 KiB verity Merkle hash blocks.
pub const NODE_TYPE_VERITY_HASH: u8 = 4;

/// Files <= 3,584 bytes live inline inside `GranfsInode` & WAL — zero block allocation & zero page cache overhead!
pub const INLINE_MAX_SIZE: usize = 3584;

/// Hard security & DoS-defense limits for untrusted disk images and multi-user root volumes.
pub const MAX_WAL_BLOCKS: u64 = 262_144; // 1 GiB
pub const MIN_ENCODED_INODE_BYTES: usize = 90;
pub const MAX_NAME_LEN: usize = 255;
pub const MAX_SYMLINK_LEN: usize = 4096;
pub const MAX_XATTR_NAME_LEN: usize = 255;
pub const MAX_XATTR_VALUE_LEN: usize = 65536;
pub const MAX_XATTRS_PER_INODE: usize = 128;
pub const MAX_SNAPSHOTS: usize = 256;
pub const MAX_EXTENTS_PER_INODE: usize = 1_048_576;
pub const MAX_INLINE_RAM_BUDGET: u64 = 128 * 1024 * 1024;
pub const MAX_REAL_INO: u64 = (1u64 << 40) - 1;
pub const EPHEMERAL_INO_BASE: u64 = 1u64 << 59;
pub const MAX_EPHEMERAL_INO: u64 = (1u64 << 60) - 1;
pub const DEFAULT_MAX_EPHEMERAL_INODES: u64 = 65_536;
pub const MAX_SNAPSHOT_ID: u64 = (1u64 << 21) - 1;

/// RAII guard for `memalloc_nofs_save()` / `memalloc_nofs_restore()` so all kernel allocations
/// inside writeback/reclaim/allocator paths honor `GFP_NOFS` without filesystem recursion deadlocks.
pub struct NofsGuard(u32);

impl NofsGuard {
    #[inline]
    pub fn new() -> Self {
        Self(unsafe { bindings::granfs_nofs_save() })
    }
}

impl Drop for NofsGuard {
    #[inline]
    fn drop(&mut self) {
        unsafe { bindings::granfs_nofs_restore(self.0) };
    }
}

/// Map any CRC32C value into non-zero space (0 means "unset/hole" in `block_crcs`).
#[inline]
pub const fn nonzero_crc(crc: u32) -> u32 {
    if crc == 0 {
        1
    } else {
        crc
    }
}

/// Strictly validate a directory entry name (no empty, `.`, `..`, `/`, `\0`, or >255 bytes).
#[inline]
pub fn validate_name(name: &[u8]) -> Result {
    if name.is_empty() || name.len() > MAX_NAME_LEN {
        return Err(EINVAL);
    }
    if name == b"." || name == b".." {
        return Err(EINVAL);
    }
    if name.iter().any(|&b| b == 0 || b == b'/') {
        return Err(EINVAL);
    }
    Ok(())
}

pub const ROOT_INO: u64 = 1;
pub const VIRTUAL_CONTROL_BASE: u64 = 1u64 << 60;
pub const VIRTUAL_GRANFS_DIR_INO: u64 = VIRTUAL_CONTROL_BASE;
pub const VIRTUAL_STATS_INO: u64 = VIRTUAL_CONTROL_BASE + 1;
pub const VIRTUAL_SNAPSHOTS_DIR_INO: u64 = VIRTUAL_CONTROL_BASE + 2;
pub const VIRTUAL_CTL_INO: u64 = VIRTUAL_CONTROL_BASE + 3;

#[inline]
pub fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

#[inline]
pub fn align_down_u64(val: u64, align: u64) -> u64 {
    val & !(align - 1)
}

#[inline]
pub fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

/// Hardware-accelerated Castagnoli CRC32C matching userspace `crc32c::crc32c` bit-for-bit!
#[inline]
pub fn hw_crc32c(data: &[u8]) -> u32 {
    if data.is_empty() {
        return 0;
    }
    let raw = unsafe {
        bindings::granfs_crc32c(!0u32, data.as_ptr().cast(), data.len())
    };
    raw ^ !0u32
}

#[inline]
pub fn hw_crc32c_node(raw: &[u8; BLOCK_SIZE_USIZE]) -> u32 {
    let c = unsafe { bindings::granfs_crc32c(!0u32, raw[0..12].as_ptr().cast(), 12) };
    let c = unsafe {
        bindings::granfs_crc32c(
            c,
            raw[16..BLOCK_SIZE_USIZE].as_ptr().cast(),
            BLOCK_SIZE_USIZE - 16,
        )
    };
    c ^ !0u32
}

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timestamp {
    pub sec: i64,
    pub nsec: u32,
}

impl Timestamp {
    #[inline]
    pub fn now() -> Self {
        let mut sec: i64 = 0;
        let mut nsec: u32 = 0;
        unsafe {
            bindings::granfs_now_ts(&mut sec, &mut nsec);
        }
        Self { sec, nsec }
    }

    pub fn encode(&self, w: &mut BinWriter) -> Result {
        w.write_i64(self.sec)?;
        w.write_u32(self.nsec)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self> {
        Ok(Self {
            sec: r.read_i64()?,
            nsec: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Superblock {
    pub magic: [u8; 8],
    pub version: u32,
    pub block_size: u32,
    pub total_blocks: u64,
    pub generation: u64,
    pub wal_start_block: u64,
    pub wal_block_count: u64,
    pub wal_head_seq: u64,
    pub checkpoint_a_block: u64,
    pub checkpoint_b_block: u64,
    pub checkpoint_max_blocks: u64,
    pub checkpoint_a_bytes: u64,
    pub checkpoint_b_bytes: u64,
    pub active_checkpoint: u8,
    pub compression_mode: u8,
    pub checksum_mode: u8,
    pub flags: u8,
    pub data_start_block: u64,
    pub num_alloc_groups: u32,
    pub root_ino: u64,
    pub next_ino: u64,
    pub uuid: [u8; 16],
    pub label: [u8; 64],
    pub wal_epoch: u64,
    pub meta_root_block: u64,
    pub alloc_root_block: u64,
    pub snap_root_block: u64,
    pub meta_tree_height: u8,
    pub alloc_tree_height: u8,
    pub snap_tree_height: u8,
    pub node_size_shift: u8,
    pub active_snap_count: u32,
    pub live_inode_count: u64,
    pub free_blocks_hint: u64,
    pub last_snap_gen: u64,
    pub next_snap_id: u64,
    pub orphan_count: u64,
    pub ag_size_blocks: u64,
}

impl Superblock {
    pub fn encode(&self, out: &mut [u8; BLOCK_SIZE_USIZE]) -> Result {
        out.fill(0);
        let mut w = BinWriter::with_capacity(320)?;
        w.write_bytes(&self.magic)?;
        w.write_u32(self.version)?;
        w.write_u32(self.block_size)?;
        w.write_u64(self.total_blocks)?;
        w.write_u64(self.generation)?;
        w.write_u64(self.wal_start_block)?;
        w.write_u64(self.wal_block_count)?;
        w.write_u64(self.wal_head_seq)?;
        w.write_u64(self.checkpoint_a_block)?;
        w.write_u64(self.checkpoint_b_block)?;
        w.write_u64(self.checkpoint_max_blocks)?;
        w.write_u64(self.checkpoint_a_bytes)?;
        w.write_u64(self.checkpoint_b_bytes)?;
        w.write_u8(self.active_checkpoint)?;
        w.write_u8(self.compression_mode)?;
        w.write_u8(self.checksum_mode)?;
        w.write_u8(self.flags)?;
        w.write_u64(self.data_start_block)?;
        w.write_u32(self.num_alloc_groups)?;
        w.write_u64(self.root_ino)?;
        w.write_u64(self.next_ino)?;
        w.write_bytes(&self.uuid)?;
        w.write_bytes(&self.label)?;
        w.write_u64(self.wal_epoch)?;
        w.write_u64(self.meta_root_block)?;
        w.write_u64(self.alloc_root_block)?;
        w.write_u64(self.snap_root_block)?;
        w.write_u8(self.meta_tree_height)?;
        w.write_u8(self.alloc_tree_height)?;
        w.write_u8(self.snap_tree_height)?;
        w.write_u8(self.node_size_shift)?;
        w.write_u32(self.active_snap_count)?;
        w.write_u64(self.live_inode_count)?;
        w.write_u64(self.free_blocks_hint)?;
        w.write_u64(self.last_snap_gen)?;
        w.write_u64(self.next_snap_id)?;
        w.write_u64(self.orphan_count)?;
        w.write_u64(self.ag_size_blocks)?;
        w.write_bytes(&[0u8; 16])?;

        let body = w.as_slice();
        if body.len() > BLOCK_SIZE_USIZE - 4 {
            return Err(EINVAL);
        }
        let csum = hw_crc32c(body);
        out[..body.len()].copy_from_slice(body);
        out[BLOCK_SIZE_USIZE - 4..].copy_from_slice(&csum.to_le_bytes());
        Ok(())
    }

    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() < BLOCK_SIZE_USIZE {
            return Err(EINVAL);
        }
        let mut r = BinReader::new(raw);
        let magic = r.read_fixed::<8>()?;
        if magic != GRANFS_MAGIC {
            return Err(EINVAL);
        }
        let version = r.read_u32()?;
        if version != GRANFS_VERSION {
            return Err(EINVAL);
        }
        let block_size = r.read_u32()?;
        if block_size != BLOCK_SIZE {
            return Err(EINVAL);
        }
        let total_blocks = r.read_u64()?;
        let generation = r.read_u64()?;
        let wal_start_block = r.read_u64()?;
        let wal_block_count = r.read_u64()?;
        let wal_head_seq = r.read_u64()?;
        let checkpoint_a_block = r.read_u64()?;
        let checkpoint_b_block = r.read_u64()?;
        let checkpoint_max_blocks = r.read_u64()?;
        let checkpoint_a_bytes = r.read_u64()?;
        let checkpoint_b_bytes = r.read_u64()?;
        let active_checkpoint = r.read_u8()?;
        let compression_mode = r.read_u8()?;
        let checksum_mode = r.read_u8()?;
        let flags = r.read_u8()?;
        let data_start_block = r.read_u64()?;
        let num_alloc_groups = r.read_u32()?;
        let root_ino = r.read_u64()?;
        let next_ino = r.read_u64()?;
        let uuid = r.read_fixed::<16>()?;
        let label = r.read_fixed::<64>()?;
        let wal_epoch = r.read_u64()?;
        let meta_root_block = r.read_u64()?;
        let alloc_root_block = r.read_u64()?;
        let snap_root_block = r.read_u64()?;
        let meta_tree_height = r.read_u8()?;
        let alloc_tree_height = r.read_u8()?;
        let snap_tree_height = r.read_u8()?;
        let node_size_shift = r.read_u8()?;
        let active_snap_count = r.read_u32()?;
        let live_inode_count = r.read_u64()?;
        let free_blocks_hint = r.read_u64()?;
        let last_snap_gen = r.read_u64()?;
        let next_snap_id = r.read_u64()?;
        let orphan_count = r.read_u64()?;
        let ag_size_blocks = r.read_u64()?;
        let _reserved = r.read_fixed::<16>()?;

        let body_len = r.pos();
        if body_len > BLOCK_SIZE_USIZE - 4 {
            return Err(EINVAL);
        }
        let expected_csum = u32::from_le_bytes([
            raw[BLOCK_SIZE_USIZE - 4],
            raw[BLOCK_SIZE_USIZE - 3],
            raw[BLOCK_SIZE_USIZE - 2],
            raw[BLOCK_SIZE_USIZE - 1],
        ]);
        let actual_csum = hw_crc32c(&raw[..body_len]);
        if actual_csum != expected_csum {
            return Err(EIO);
        }

        Ok(Self {
            magic,
            version,
            block_size,
            total_blocks,
            generation,
            wal_start_block,
            wal_block_count,
            wal_head_seq,
            checkpoint_a_block,
            checkpoint_b_block,
            checkpoint_max_blocks,
            checkpoint_a_bytes,
            checkpoint_b_bytes,
            active_checkpoint,
            compression_mode,
            checksum_mode,
            flags,
            data_start_block,
            num_alloc_groups,
            root_ino,
            next_ino,
            uuid,
            label,
            wal_epoch,
            meta_root_block,
            alloc_root_block,
            snap_root_block,
            meta_tree_height,
            alloc_tree_height,
            snap_tree_height,
            node_size_shift,
            active_snap_count,
            live_inode_count,
            free_blocks_hint,
            last_snap_gen,
            next_snap_id,
            orphan_count,
            ag_size_blocks,
        })
    }

    /// Zero-trust validation against malformed or attacker-crafted v3 disk images.
    pub fn validate(&self, bdev_blocks: u64) -> Result {
        if self.magic != GRANFS_MAGIC
            || self.version != GRANFS_VERSION
            || self.block_size != BLOCK_SIZE
        {
            return Err(EINVAL);
        }
        if self.total_blocks < 64 || self.total_blocks > bdev_blocks {
            return Err(EINVAL);
        }
        if self.root_ino != ROOT_INO || self.next_ino <= ROOT_INO {
            return Err(EINVAL);
        }
        if self.compression_mode > 2 || self.checksum_mode > 1 {
            return Err(EINVAL);
        }
        if self.num_alloc_groups == 0 || self.num_alloc_groups > 64 {
            return Err(EINVAL);
        }
        if self.wal_start_block < 2
            || self.wal_block_count < 16
            || self.wal_block_count > MAX_WAL_BLOCKS
        {
            return Err(EINVAL);
        }
        let wal_end = self
            .wal_start_block
            .checked_add(self.wal_block_count)
            .ok_or(EINVAL)?;
        if self.data_start_block < wal_end || self.data_start_block >= self.total_blocks {
            return Err(EINVAL);
        }
        if self.node_size_shift != 12 {
            return Err(EINVAL);
        }
        if self.meta_tree_height == 0
            || self.meta_tree_height > MAX_BTREE_HEIGHT
            || self.meta_root_block < self.data_start_block
            || self.meta_root_block >= self.total_blocks
        {
            return Err(EINVAL);
        }
        if self.alloc_tree_height == 0
            || self.alloc_tree_height > MAX_BTREE_HEIGHT
            || self.alloc_root_block < self.data_start_block
            || self.alloc_root_block >= self.total_blocks
            || self.alloc_root_block == self.meta_root_block
        {
            return Err(EINVAL);
        }
        if self.active_snap_count > MAX_SNAPSHOTS as u32 {
            return Err(EINVAL);
        }
        if self.snap_root_block == 0 {
            if self.snap_tree_height != 0 || self.active_snap_count != 0 {
                return Err(EINVAL);
            }
        } else if self.snap_tree_height == 0
            || self.snap_tree_height > MAX_BTREE_HEIGHT
            || self.snap_root_block < self.data_start_block
            || self.snap_root_block >= self.total_blocks
            || self.snap_root_block == self.meta_root_block
            || self.snap_root_block == self.alloc_root_block
        {
            return Err(EINVAL);
        }
        if self.ag_size_blocks == 0 {
            return Err(EINVAL);
        }
        Ok(())
    }
}

pub struct BinWriter {
    buf: KVVec<u8>,
}

impl BinWriter {
    pub fn with_capacity(cap: usize) -> Result<Self> {
        let buf = KVVec::with_capacity(cap, GFP_KERNEL)?;
        Ok(Self { buf })
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) -> Result {
        self.buf.push(v, GFP_KERNEL).map_err(|_| ENOMEM)
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) -> Result {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) -> Result {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_i64(&mut self, v: i64) -> Result {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) -> Result {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    pub fn write_bytes(&mut self, b: &[u8]) -> Result {
        self.buf.extend_from_slice(b, GFP_KERNEL).map_err(|_| ENOMEM)
    }

    #[inline]
    pub fn write_len_prefixed(&mut self, b: &[u8]) -> Result {
        let len_u32 = u32::try_from(b.len()).map_err(|_| EINVAL)?;
        self.write_u32(len_u32)?;
        self.write_bytes(b)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline]
    pub fn into_vec(self) -> KVVec<u8> {
        self.buf
    }
}

pub struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    #[inline]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn bounded_capacity(&self, count: usize, min_item_bytes: usize) -> usize {
        count.min(self.remaining() / min_item_bytes.max(1))
    }

    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.remaining() < len {
            return Err(EIO);
        }
        let s = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(s)
    }

    #[inline]
    pub fn read_fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    pub fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_fixed::<2>()?))
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_fixed::<4>()?))
    }

    #[inline]
    pub fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_fixed::<8>()?))
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_fixed::<8>()?))
    }

    #[inline]
    pub fn read_len_prefixed(&mut self) -> Result<&'a [u8]> {
        let len = self.read_u32()? as usize;
        self.read_bytes(len)
    }

    #[inline]
    pub fn read_len_prefixed_capped(&mut self, max_len: usize) -> Result<&'a [u8]> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(EINVAL);
        }
        self.read_bytes(len)
    }
}

#[inline]
pub fn kvec_insert<T>(vec: &mut KVec<T>, pos: usize, val: T, flags: kernel::alloc::Flags) -> Result {
    vec.push(val, flags).map_err(|_| ENOMEM)?;
    if pos + 1 < vec.len() {
        vec[pos..].rotate_right(1);
    }
    Ok(())
}

/// Iterative, O(1)-stack heapsort safe for Linux's 16 KiB kernel stacks (avoids
/// `core::slice::sort_unstable_by` recursive quicksort stack-guard overflows).
pub fn heap_sort_by<T, F>(slice: &mut [T], mut cmp: F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    let n = slice.len();
    if n <= 1 {
        return;
    }
    let sift_down = |arr: &mut [T], mut root: usize, end: usize, cmp: &mut F| {
        loop {
            let left = root * 2 + 1;
            if left >= end {
                break;
            }
            let mut swap_idx = root;
            if cmp(&arr[swap_idx], &arr[left]) == core::cmp::Ordering::Less {
                swap_idx = left;
            }
            let right = left + 1;
            if right < end && cmp(&arr[swap_idx], &arr[right]) == core::cmp::Ordering::Less {
                swap_idx = right;
            }
            if swap_idx == root {
                break;
            }
            arr.swap(root, swap_idx);
            root = swap_idx;
        }
    };

    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down(slice, start, n, &mut cmp);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        slice.swap(0, end);
        sift_down(slice, 0, end, &mut cmp);
    }
}

/// Safe `vmalloc`-backed buffer for arbitrarily large disk I/O (WAL/Checkpoint/LZ4).
pub struct VmallocBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for VmallocBuf {}
unsafe impl Sync for VmallocBuf {}

impl VmallocBuf {
    pub fn new_zeroed(len: usize) -> Result<Self> {
        let alloc_len = len.max(1);
        let ptr = unsafe { bindings::granfs_vzalloc(alloc_len as kernel::ffi::c_ulong) } as *mut u8;
        if ptr.is_null() {
            return Err(ENOMEM);
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for VmallocBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                bindings::granfs_vfree(self.ptr.cast());
            }
        }
    }
}
