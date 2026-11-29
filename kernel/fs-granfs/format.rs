// SPDX-License-Identifier: GPL-2.0
//! GRANFS01 on-disk binary format, Superblock Primary/Mirror, and compact little-endian codec.

use kernel::alloc::KVec;
use kernel::bindings;
use kernel::prelude::*;

pub const GRANFS_MAGIC: [u8; 8] = *b"GRANFS01";
pub const GRANFS_SUPER_MAGIC: i64 = 0x4752_414E; // "GRAN"
pub const GRANFS_VERSION: u32 = 1;
pub const BLOCK_SIZE: u32 = 4096;
pub const BLOCK_SIZE_U64: u64 = 4096;
pub const BLOCK_SIZE_USIZE: usize = 4096;

/// Files <= 3,584 bytes live inline inside `GranfsInode` & WAL — zero block allocation & zero page cache overhead!
pub const INLINE_MAX_SIZE: usize = 3584;

/// Hard security & DoS-defense limits for untrusted disk images and multi-user root volumes.
pub const MAX_CHECKPOINT_RAW_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_NAME_LEN: usize = 255;
pub const MAX_SYMLINK_LEN: usize = 4096;
pub const MAX_XATTR_NAME_LEN: usize = 255;
pub const MAX_XATTR_VALUE_LEN: usize = 65536;
pub const MAX_XATTRS_PER_INODE: usize = 128;
pub const MAX_SNAPSHOTS: usize = 256;
pub const MAX_EXTENTS_PER_INODE: usize = 1_048_576;
pub const MAX_INLINE_RAM_BUDGET: u64 = 128 * 1024 * 1024;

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
}

impl Superblock {
    pub fn encode(&self, out: &mut [u8; BLOCK_SIZE_USIZE]) -> Result {
        out.fill(0);
        let mut w = BinWriter::with_capacity(256)?;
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

        let body = w.as_slice();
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

        let body_len = r.pos();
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
        })
    }

    pub fn active_checkpoint_location(&self) -> (u64, u64) {
        if self.active_checkpoint == 0 {
            (self.checkpoint_a_block, self.checkpoint_a_bytes)
        } else {
            (self.checkpoint_b_block, self.checkpoint_b_bytes)
        }
    }

    pub fn inactive_checkpoint_block(&self) -> u64 {
        if self.active_checkpoint == 0 {
            self.checkpoint_b_block
        } else {
            self.checkpoint_a_block
        }
    }

    /// Zero-trust validation against malformed or attacker-crafted disk images.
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
        if self.root_ino != ROOT_INO || self.active_checkpoint > 1 {
            return Err(EINVAL);
        }
        if self.num_alloc_groups == 0 || self.num_alloc_groups > 64 {
            return Err(EINVAL);
        }

        // Validate WAL region [wal_start_block, wal_end) >= 2 and within total_blocks
        if self.wal_start_block < 2 || self.wal_block_count < 16 {
            return Err(EINVAL);
        }
        let wal_end = self
            .wal_start_block
            .checked_add(self.wal_block_count)
            .ok_or(EINVAL)?;
        if wal_end > self.total_blocks {
            return Err(EINVAL);
        }

        // Validate Checkpoint A & B regions (non-overlapping, within disk, before data region)
        if self.checkpoint_max_blocks == 0
            || self.checkpoint_a_block < 2
            || self.checkpoint_b_block < 2
        {
            return Err(EINVAL);
        }
        let cp_a_end = self
            .checkpoint_a_block
            .checked_add(self.checkpoint_max_blocks)
            .ok_or(EINVAL)?;
        let cp_b_end = self
            .checkpoint_b_block
            .checked_add(self.checkpoint_max_blocks)
            .ok_or(EINVAL)?;
        if cp_a_end > self.total_blocks || cp_b_end > self.total_blocks {
            return Err(EINVAL);
        }

        // Check non-overlapping between WAL, CP A, CP B, and Data Region
        let overlaps = |s1: u64, e1: u64, s2: u64, e2: u64| s1 < e2 && s2 < e1;
        if overlaps(self.wal_start_block, wal_end, self.checkpoint_a_block, cp_a_end)
            || overlaps(self.wal_start_block, wal_end, self.checkpoint_b_block, cp_b_end)
            || overlaps(self.checkpoint_a_block, cp_a_end, self.checkpoint_b_block, cp_b_end)
        {
            return Err(EINVAL);
        }

        if self.data_start_block < wal_end
            || self.data_start_block < cp_a_end
            || self.data_start_block < cp_b_end
            || self.data_start_block >= self.total_blocks
        {
            return Err(EINVAL);
        }

        let max_cp_bytes = self
            .checkpoint_max_blocks
            .checked_mul(BLOCK_SIZE_U64)
            .ok_or(EINVAL)?;
        if self.checkpoint_a_bytes > max_cp_bytes || self.checkpoint_b_bytes > max_cp_bytes {
            return Err(EINVAL);
        }

        Ok(())
    }
}

pub struct BinWriter {
    buf: KVec<u8>,
}

impl BinWriter {
    pub fn with_capacity(cap: usize) -> Result<Self> {
        let buf = KVec::with_capacity(cap, GFP_KERNEL)?;
        Ok(Self { buf })
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) -> Result {
        self.buf.push(v, GFP_KERNEL).map_err(|_| ENOMEM)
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
        self.write_u32(b.len() as u32)?;
        self.write_bytes(b)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline]
    pub fn into_vec(self) -> KVec<u8> {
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
