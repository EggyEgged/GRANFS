// SPDX-License-Identifier: GPL-2.0
//! In-kernel v2 Sequential Group-Commit Write-Ahead Log (WAL) with 64-byte authenticated
//! chained frames, C1 non-destructive error recovery, C2 ring-wrap backpressure,
//! M4/M5 strict prefix replay, and M6 data=ordered barriers.

use crate::blake3::VERITY_ROOT_ENCODED_LEN;
use crate::format::{
    align_up, heap_sort_by, hw_crc32c, BinReader, NofsGuard, Timestamp, VmallocBuf,
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, MAX_WAL_BLOCKS,
};
use crate::inode::Extent;
use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::ffi::{c_int, c_void};
use kernel::prelude::*;

pub const WAL_FRAME_MAGIC: u32 = 0x4C41_5747; // "GWAL" LE
pub const WAL_FRAME_HEADER_LEN: usize = 64;
const WAL_MAX_FRAME_BLOCKS: u64 = 256; // 1 MiB max per on-disk GWAL frame
const WAL_STAGING_MAX_BLOCKS: u64 = 2048; // 8 MiB multi-frame staging buffer
const WAL_AUTO_FLUSH_TARGET_BYTES: usize = 4 * 1024 * 1024;
const WAL_PLUG_BATCH_MAX: usize = 16;

pub const CKPT_NONE: u8 = 0;
pub const CKPT_PENDING: u8 = 1;
pub const CKPT_PERSISTING: u8 = 2;

/// Decoded v2 WAL frame header (64 bytes, little-endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub frame_blocks: u32,
    pub batch_seq: u64,
    pub prev_seq: u64,
    pub epoch: u64,
    pub uuid: [u8; 16],
    pub payload_len: u32,
    pub payload_crc: u32,
}

impl FrameHeader {
    pub fn parse(block: &[u8]) -> Option<Self> {
        if block.len() < WAL_FRAME_HEADER_LEN {
            return None;
        }
        let magic = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
        if magic != WAL_FRAME_MAGIC {
            return None;
        }
        let hdr_crc = u32::from_le_bytes([block[56], block[57], block[58], block[59]]);
        if hw_crc32c(&block[0..56]) != hdr_crc {
            return None;
        }
        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(&block[32..48]);
        Some(Self {
            frame_blocks: u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
            batch_seq: u64::from_le_bytes([
                block[8], block[9], block[10], block[11], block[12], block[13], block[14],
                block[15],
            ]),
            prev_seq: u64::from_le_bytes([
                block[16], block[17], block[18], block[19], block[20], block[21], block[22],
                block[23],
            ]),
            epoch: u64::from_le_bytes([
                block[24], block[25], block[26], block[27], block[28], block[29], block[30],
                block[31],
            ]),
            uuid,
            payload_len: u32::from_le_bytes([block[48], block[49], block[50], block[51]]),
            payload_crc: u32::from_le_bytes([block[52], block[53], block[54], block[55]]),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInfo {
    pub batch_seq: u64,
    pub start: u64,
    pub blocks: u64,
}

pub struct WalRecovery {
    pub max_seq: u64,
    pub frames: KVec<FrameInfo>,
    pub next_cursor: u64,
    pub max_epoch: u64,
    pub replayed: u64,
}

/// Compact binary WAL records for crash-consistent metadata & inline-data durability.
pub enum WalOp<'a> {
    CreateInode {
        ino: u64,
        mode: u32,
        uid: u32,
        gid: u32,
        nlink: u32,
        size: u64,
        mtime: Timestamp,
    },
    DeleteInode {
        ino: u64,
    },
    UpdateAttr {
        ino: u64,
        mode: u32,
        uid: u32,
        gid: u32,
        nlink: u32,
        size: u64,
        mtime: Timestamp,
    },
    DirInsert {
        dir_ino: u64,
        name: &'a [u8],
        child_ino: u64,
        mtime: Timestamp,
    },
    DirRemove {
        dir_ino: u64,
        name: &'a [u8],
        mtime: Timestamp,
    },
    SetInlineData {
        ino: u64,
        data: &'a [u8],
        size: u64,
        mtime: Timestamp,
    },
    AddExtent {
        ino: u64,
        logical_offset: u64,
        logical_len: u64,
        phys_block: u64,
        phys_blocks: u64,
        size: u64,
        mtime: Timestamp,
    },
    Truncate {
        ino: u64,
        new_size: u64,
        mtime: Timestamp,
    },
    SetSymlink {
        ino: u64,
        target: &'a [u8],
    },
    SetXattr {
        ino: u64,
        name: &'a [u8],
        value: &'a [u8],
    },
    RemoveXattr {
        ino: u64,
        name: &'a [u8],
    },
    CreateSpecial {
        ino: u64,
        mode: u32,
        uid: u32,
        gid: u32,
        nlink: u32,
        rdev: u32,
        mtime: Timestamp,
    },
    SetFlags {
        ino: u64,
        fs_flags: u32,
        mtime: Timestamp,
    },
    SetBlockCrcs {
        ino: u64,
        start_blk: u64,
        crcs: &'a [u32],
    },
    PunchOrZero {
        ino: u64,
        start: u64,
        end: u64,
        new_size: u64,
        mtime: Timestamp,
    },
    CreateSnapshot {
        id: u64,
        name: &'a [u8],
    },
    SetTimes {
        ino: u64,
        atime: Timestamp,
        mtime: Timestamp,
        ctime: Timestamp,
    },
    CloneExtent {
        ino: u64,
        logical_offset: u64,
        logical_len: u64,
        phys_block: u64,
        phys_blocks: u64,
        size: u64,
        mtime: Timestamp,
    },
    SetVerity {
        ino: u64,
        root: [u8; VERITY_ROOT_ENCODED_LEN],
        extents: &'a [Extent],
        mtime: Timestamp,
    },
}

struct SliceWriter<'a> {
    dst: &'a mut [u8],
    pos: usize,
}

impl<'a> SliceWriter<'a> {
    #[inline]
    fn new(dst: &'a mut [u8]) -> Self {
        Self { dst, pos: 0 }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) -> Result {
        if self.pos >= self.dst.len() {
            return Err(ENOSPC);
        }
        self.dst[self.pos] = v;
        self.pos += 1;
        Ok(())
    }

    #[inline]
    fn write_bytes(&mut self, b: &[u8]) -> Result {
        let end = self.pos.checked_add(b.len()).ok_or(ENOSPC)?;
        if end > self.dst.len() {
            return Err(ENOSPC);
        }
        self.dst[self.pos..end].copy_from_slice(b);
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn write_u32(&mut self, v: u32) -> Result {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_u64(&mut self, v: u64) -> Result {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_i64(&mut self, v: i64) -> Result {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn write_ts(&mut self, ts: Timestamp) -> Result {
        self.write_i64(ts.sec)?;
        self.write_u32(ts.nsec)
    }

    #[inline]
    fn write_len_prefixed(&mut self, data: &[u8]) -> Result {
        let len_u32 = u32::try_from(data.len()).map_err(|_| EINVAL)?;
        self.write_u32(len_u32)?;
        self.write_bytes(data)
    }
}

impl WalOp<'_> {
    #[inline]
    fn marks_extent_data(&self) -> bool {
        matches!(
            *self,
            WalOp::AddExtent { .. } | WalOp::CloneExtent { .. } | WalOp::SetVerity { .. }
        )
    }

    #[inline]
    fn encoded_len(&self) -> Result<usize> {
        let len = match *self {
            WalOp::CreateInode { .. } | WalOp::UpdateAttr { .. } => 1 + 8 + 4 * 4 + 8 + 12,
            WalOp::DeleteInode { .. } => 1 + 8,
            WalOp::DirInsert { name, .. } => 1 + 8 + 4 + 8 + 12 + name.len(),
            WalOp::DirRemove { name, .. } => 1 + 8 + 4 + 12 + name.len(),
            WalOp::SetInlineData { data, .. } => 1 + 8 + 4 + 8 + 12 + data.len(),
            WalOp::AddExtent { .. } | WalOp::CloneExtent { .. } => 1 + 8 * 6 + 12,
            WalOp::Truncate { .. } => 1 + 8 + 8 + 12,
            WalOp::SetSymlink { target, .. } => 1 + 8 + 4 + target.len(),
            WalOp::SetXattr { name, value, .. } => 1usize
                .checked_add(8 + 4 + 4)
                .and_then(|v| v.checked_add(name.len()))
                .and_then(|v| v.checked_add(value.len()))
                .ok_or(EINVAL)?,
            WalOp::RemoveXattr { name, .. } => 1 + 8 + 4 + name.len(),
            WalOp::CreateSpecial { .. } => 1 + 8 + 4 * 5 + 12,
            WalOp::SetFlags { .. } => 1 + 8 + 4 + 12,
            WalOp::SetBlockCrcs { crcs, .. } => crcs
                .len()
                .checked_mul(4)
                .and_then(|v| v.checked_add(1 + 8 + 8 + 4))
                .ok_or(EINVAL)?,
            WalOp::PunchOrZero { .. } => 1 + 8 * 4 + 12,
            WalOp::CreateSnapshot { name, .. } => 1 + 8 + 4 + name.len(),
            WalOp::SetTimes { .. } => 1 + 8 + 12 * 3,
            WalOp::SetVerity { extents, .. } => extents
                .len()
                .checked_mul(32)
                .and_then(|v| v.checked_add(1 + 8 + VERITY_ROOT_ENCODED_LEN + 4 + 12))
                .ok_or(EINVAL)?,
        };
        Ok(len)
    }

    fn encode_into(&self, dst: &mut [u8]) -> Result<usize> {
        let mut w = SliceWriter::new(dst);
        match *self {
            WalOp::CreateInode {
                ino,
                mode,
                uid,
                gid,
                nlink,
                size,
                mtime,
            } => {
                w.write_u8(1)?;
                w.write_u64(ino)?;
                w.write_u32(mode)?;
                w.write_u32(uid)?;
                w.write_u32(gid)?;
                w.write_u32(nlink)?;
                w.write_u64(size)?;
                w.write_ts(mtime)?;
            }
            WalOp::DeleteInode { ino } => {
                w.write_u8(2)?;
                w.write_u64(ino)?;
            }
            WalOp::UpdateAttr {
                ino,
                mode,
                uid,
                gid,
                nlink,
                size,
                mtime,
            } => {
                w.write_u8(3)?;
                w.write_u64(ino)?;
                w.write_u32(mode)?;
                w.write_u32(uid)?;
                w.write_u32(gid)?;
                w.write_u32(nlink)?;
                w.write_u64(size)?;
                w.write_ts(mtime)?;
            }
            WalOp::DirInsert {
                dir_ino,
                name,
                child_ino,
                mtime,
            } => {
                w.write_u8(4)?;
                w.write_u64(dir_ino)?;
                w.write_len_prefixed(name)?;
                w.write_u64(child_ino)?;
                w.write_ts(mtime)?;
            }
            WalOp::DirRemove {
                dir_ino,
                name,
                mtime,
            } => {
                w.write_u8(5)?;
                w.write_u64(dir_ino)?;
                w.write_len_prefixed(name)?;
                w.write_ts(mtime)?;
            }
            WalOp::SetInlineData {
                ino,
                data,
                size,
                mtime,
            } => {
                w.write_u8(6)?;
                w.write_u64(ino)?;
                w.write_len_prefixed(data)?;
                w.write_u64(size)?;
                w.write_ts(mtime)?;
            }
            WalOp::AddExtent {
                ino,
                logical_offset,
                logical_len,
                phys_block,
                phys_blocks,
                size,
                mtime,
            } => {
                w.write_u8(7)?;
                w.write_u64(ino)?;
                w.write_u64(logical_offset)?;
                w.write_u64(logical_len)?;
                w.write_u64(phys_block)?;
                w.write_u64(phys_blocks)?;
                w.write_u64(size)?;
                w.write_ts(mtime)?;
            }
            WalOp::Truncate {
                ino,
                new_size,
                mtime,
            } => {
                w.write_u8(8)?;
                w.write_u64(ino)?;
                w.write_u64(new_size)?;
                w.write_ts(mtime)?;
            }
            WalOp::SetSymlink { ino, target } => {
                w.write_u8(9)?;
                w.write_u64(ino)?;
                w.write_len_prefixed(target)?;
            }
            WalOp::SetXattr { ino, name, value } => {
                w.write_u8(10)?;
                w.write_u64(ino)?;
                w.write_len_prefixed(name)?;
                w.write_len_prefixed(value)?;
            }
            WalOp::RemoveXattr { ino, name } => {
                w.write_u8(11)?;
                w.write_u64(ino)?;
                w.write_len_prefixed(name)?;
            }
            WalOp::CreateSpecial {
                ino,
                mode,
                uid,
                gid,
                nlink,
                rdev,
                mtime,
            } => {
                w.write_u8(12)?;
                w.write_u64(ino)?;
                w.write_u32(mode)?;
                w.write_u32(uid)?;
                w.write_u32(gid)?;
                w.write_u32(nlink)?;
                w.write_u32(rdev)?;
                w.write_ts(mtime)?;
            }
            WalOp::SetFlags {
                ino,
                fs_flags,
                mtime,
            } => {
                w.write_u8(13)?;
                w.write_u64(ino)?;
                w.write_u32(fs_flags)?;
                w.write_ts(mtime)?;
            }
            WalOp::SetBlockCrcs {
                ino,
                start_blk,
                crcs,
            } => {
                w.write_u8(14)?;
                w.write_u64(ino)?;
                w.write_u64(start_blk)?;
                w.write_u32(u32::try_from(crcs.len()).map_err(|_| EINVAL)?)?;
                for &c in crcs {
                    w.write_u32(c)?;
                }
            }
            WalOp::PunchOrZero {
                ino,
                start,
                end,
                new_size,
                mtime,
            } => {
                w.write_u8(15)?;
                w.write_u64(ino)?;
                w.write_u64(start)?;
                w.write_u64(end)?;
                w.write_u64(new_size)?;
                w.write_ts(mtime)?;
            }
            WalOp::CreateSnapshot { id, name } => {
                w.write_u8(16)?;
                w.write_u64(id)?;
                w.write_len_prefixed(name)?;
            }
            WalOp::SetTimes {
                ino,
                atime,
                mtime,
                ctime,
            } => {
                w.write_u8(17)?;
                w.write_u64(ino)?;
                w.write_ts(atime)?;
                w.write_ts(mtime)?;
                w.write_ts(ctime)?;
            }
            WalOp::CloneExtent {
                ino,
                logical_offset,
                logical_len,
                phys_block,
                phys_blocks,
                size,
                mtime,
            } => {
                w.write_u8(18)?;
                w.write_u64(ino)?;
                w.write_u64(logical_offset)?;
                w.write_u64(logical_len)?;
                w.write_u64(phys_block)?;
                w.write_u64(phys_blocks)?;
                w.write_u64(size)?;
                w.write_ts(mtime)?;
            }
            WalOp::SetVerity {
                ino,
                root,
                extents,
                mtime,
            } => {
                w.write_u8(19)?;
                w.write_u64(ino)?;
                w.write_bytes(&root)?;
                w.write_u32(u32::try_from(extents.len()).map_err(|_| EINVAL)?)?;
                for ext in extents {
                    w.write_u64(ext.logical_offset)?;
                    w.write_u64(ext.logical_len)?;
                    w.write_u64(ext.phys_block)?;
                    w.write_u64(ext.phys_blocks)?;
                }
                w.write_ts(mtime)?;
            }
        }
        Ok(w.pos)
    }
}

/// Decide where a `blocks`-long frame may be written without touching live frames.
/// Returns the start block, or `None` if the ring has no room (backpressure).
fn place_frame(count: u64, cursor: u64, front_start: Option<u64>, blocks: u64) -> Option<u64> {
    if blocks == 0 || blocks > count {
        return None;
    }
    match front_start {
        None => Some(if cursor + blocks <= count { cursor } else { 0 }),
        Some(s) => {
            if cursor > s {
                // Live data occupies [s, cursor): free space is [cursor, count) then [0, s).
                if cursor + blocks <= count {
                    Some(cursor)
                } else if blocks <= s {
                    Some(0)
                } else {
                    None
                }
            } else if cursor < s && cursor + blocks <= s {
                // Wrapped: live data occupies [s, count) + [0, cursor); free space is [cursor, s).
                Some(cursor)
            } else {
                // cursor == s with live frames present means the ring is completely full.
                None
            }
        }
    }
}

fn fill_frame(
    out: &mut [u8],
    uuid: &[u8; 16],
    epoch: u64,
    prev_seq: u64,
    batch_seq: u64,
    payload_len: usize,
) {
    let frame_blocks = (out.len() / BLOCK_SIZE_USIZE) as u32;
    let payload_end = WAL_FRAME_HEADER_LEN + payload_len;
    if out.len() > payload_end {
        out[payload_end..].fill(0);
    }
    let payload_csum = hw_crc32c(&out[WAL_FRAME_HEADER_LEN..payload_end]);
    out[0..4].copy_from_slice(&WAL_FRAME_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&frame_blocks.to_le_bytes());
    out[8..16].copy_from_slice(&batch_seq.to_le_bytes());
    out[16..24].copy_from_slice(&prev_seq.to_le_bytes());
    out[24..32].copy_from_slice(&epoch.to_le_bytes());
    out[32..48].copy_from_slice(uuid);
    out[48..52].copy_from_slice(&(payload_len as u32).to_le_bytes());
    out[52..56].copy_from_slice(&payload_csum.to_le_bytes());
    let hdr_csum = hw_crc32c(&out[0..56]);
    out[56..60].copy_from_slice(&hdr_csum.to_le_bytes());
    out[60..64].copy_from_slice(b"KRNL");
}

#[derive(Clone, Copy)]
struct StagedFrame {
    buf_off: usize,
    payload_len: usize,
    base_seq: u64,
    count: u64,
    has_extents: bool,
}

struct WalState {
    /// Pre-allocated multi-frame staging buffer (up to 8 MiB): holds packed `[64B gap][records]`
    /// 4 KiB-aligned frames ready for zero-memcpy `core::mem::swap` into `flush_buf`.
    active_buf: VmallocBuf,
    active_frames: KVec<StagedFrame>,
    cur_off: usize,
    cur_len: usize,
    cur_count: u64,
    cur_base_seq: u64,
    cur_has_extents: bool,
    /// Overflow staging when > `buf_cap` is buffered before flush drains it.
    overflow: KVVec<u8>,
    /// Atomic batch groups inside `overflow`: `(byte_len, record_count)` so multi-op
    /// transactions from `append_batch` are never split across two WAL frames.
    overflow_groups: KVVec<(usize, u32)>,
    overflow_count: u64,
    overflow_base_seq: u64,
    overflow_seal_end: usize,
    /// In-flight / failed-retry frame buffer (C1): unwritten frames stay intact in `flush_buf`
    /// and MUST be written before any newer records.
    flush_buf: VmallocBuf,
    failed_frames: KVec<StagedFrame>,
    next_seq: u64,
    flushed_seq: u64,
    synced_seq: u64,
    cursor_block: u64,
    last_frame_seq: u64,
    live: KVec<FrameInfo>,
    flushing: bool,
    ckpt_phase: u8,
    sync_failed: Option<i32>,
}

impl WalState {
    #[inline]
    fn active_bytes(&self) -> usize {
        if self.active_frames.is_empty() && self.cur_count == 0 {
            0
        } else {
            self.cur_off + self.cur_len
        }
    }

    #[inline]
    fn active_has_data(&self) -> bool {
        !self.active_frames.is_empty() || self.cur_count > 0
    }
}

/// Sequential Group-Commit v2 WAL manager.
pub struct KernelWal {
    bdev: *mut bindings::block_device,
    uuid: [u8; 16],
    epoch: u64,
    wal_start_block: u64,
    wal_block_count: u64,
    buf_cap: usize,
    max_frame_bytes: usize,
    auto_flush_limit: usize,
    state_lock: UnsafeCell<bindings::mutex>,
    state: UnsafeCell<WalState>,
    commit_wq: UnsafeCell<bindings::wait_queue_head_t>,
    space_wq: UnsafeCell<bindings::wait_queue_head_t>,
    data_write_gen: AtomicU64,
    data_synced_gen: AtomicU64,
    flush_gen: AtomicU64,
    flush_done: AtomicU64,
    durable_seq_atomic: AtomicU64,
    live_span_atomic: AtomicU64,
    auto_flush_ready: AtomicBool,
    pub commits: AtomicU64,
}

unsafe impl Send for KernelWal {}
unsafe impl Sync for KernelWal {}

impl KernelWal {
    pub fn new(
        bdev: *mut bindings::block_device,
        uuid: [u8; 16],
        epoch: u64,
        wal_start_block: u64,
        wal_block_count: u64,
        initial_seq: u64,
        initial_cursor: u64,
        live_frames: KVec<FrameInfo>,
    ) -> Result<KBox<Self>> {
        let wal_blocks = wal_block_count.max(16);
        let buf_blocks = (wal_blocks / 4)
            .clamp(18, WAL_STAGING_MAX_BLOCKS)
            .min(wal_blocks) as usize;
        let buf_cap = buf_blocks * BLOCK_SIZE_USIZE;
        let max_frame_bytes = ((WAL_MAX_FRAME_BLOCKS as usize) * BLOCK_SIZE_USIZE).min(buf_cap);
        let auto_flush_limit = (buf_cap / 2)
            .min(WAL_AUTO_FLUSH_TARGET_BYTES)
            .max((max_frame_bytes - WAL_FRAME_HEADER_LEN) * 3 / 4);
        let active_buf = VmallocBuf::new_zeroed(buf_cap)?;
        let flush_buf = VmallocBuf::new_zeroed(buf_cap)?;
        let active_frames = KVec::with_capacity(32, GFP_KERNEL)?;
        let failed_frames = KVec::with_capacity(32, GFP_KERNEL)?;

        let init_cursor = initial_cursor % wal_blocks;
        let init_span = match live_frames.first() {
            None => 0,
            Some(f) => {
                let d = (init_cursor + wal_blocks - f.start) % wal_blocks;
                if d == 0 {
                    wal_blocks
                } else {
                    d
                }
            }
        };

        let mut wal_box = KBox::<Self>::new_uninit(GFP_KERNEL)?;
        let p = wal_box.as_mut_ptr();
        unsafe {
            ptr::write_bytes(p, 0, 1);
            ptr::write(ptr::addr_of_mut!((*p).bdev), bdev);
            ptr::write(ptr::addr_of_mut!((*p).uuid), uuid);
            ptr::write(ptr::addr_of_mut!((*p).epoch), epoch);
            ptr::write(ptr::addr_of_mut!((*p).wal_start_block), wal_start_block);
            ptr::write(ptr::addr_of_mut!((*p).wal_block_count), wal_blocks);
            ptr::write(ptr::addr_of_mut!((*p).buf_cap), buf_cap);
            ptr::write(ptr::addr_of_mut!((*p).max_frame_bytes), max_frame_bytes);
            ptr::write(ptr::addr_of_mut!((*p).auto_flush_limit), auto_flush_limit);
            ptr::write(
                ptr::addr_of_mut!((*p).state),
                UnsafeCell::new(WalState {
                    active_buf,
                    active_frames,
                    cur_off: 0,
                    cur_len: WAL_FRAME_HEADER_LEN,
                    cur_count: 0,
                    cur_base_seq: initial_seq + 1,
                    cur_has_extents: false,
                    overflow: KVVec::new(),
                    overflow_groups: KVVec::new(),
                    overflow_count: 0,
                    overflow_base_seq: initial_seq + 1,
                    overflow_seal_end: 0,
                    flush_buf,
                    failed_frames,
                    next_seq: initial_seq,
                    flushed_seq: initial_seq,
                    synced_seq: initial_seq,
                    cursor_block: init_cursor,
                    last_frame_seq: initial_seq,
                    live: live_frames,
                    flushing: false,
                    ckpt_phase: CKPT_NONE,
                    sync_failed: None,
                }),
            );
            ptr::write(
                ptr::addr_of_mut!((*p).durable_seq_atomic),
                AtomicU64::new(initial_seq),
            );
            ptr::write(
                ptr::addr_of_mut!((*p).live_span_atomic),
                AtomicU64::new(init_span),
            );
            Ok(wal_box.assume_init())
        }
    }

    /// Initialize kernel synchronization primitives in-place AFTER `KernelWal` is pinned.
    pub unsafe fn init_locks(&self) {
        unsafe {
            bindings::granfs_mutex_init_class(self.state_lock.get(), 3);
            bindings::granfs_wq_init(self.commit_wq.get());
            bindings::granfs_wq_init(self.space_wq.get());
        }
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn note_data_write(&self) {
        self.data_write_gen.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    fn with_state<R>(&self, f: impl FnOnce(&mut WalState) -> R) -> R {
        unsafe {
            bindings::granfs_mutex_lock(self.state_lock.get());
            let r = f(&mut *self.state.get());
            bindings::granfs_mutex_unlock(self.state_lock.get());
            r
        }
    }

    #[inline]
    fn refresh_atomics_locked(&self, st: &WalState) {
        self.durable_seq_atomic
            .store(st.synced_seq, Ordering::Release);
        let span = self.live_span_locked(st);
        self.live_span_atomic.store(span, Ordering::Release);
        let ready = !st.failed_frames.is_empty()
            || !st.overflow.is_empty()
            || st.active_bytes() >= self.auto_flush_limit;
        self.auto_flush_ready.store(ready, Ordering::Release);
    }

    #[inline]
    pub fn current_seq(&self) -> u64 {
        self.with_state(|st| st.next_seq)
    }

    #[inline]
    pub fn durable_seq(&self) -> u64 {
        self.durable_seq_atomic.load(Ordering::Acquire)
    }

    fn live_span_locked(&self, st: &WalState) -> u64 {
        match st.live.first() {
            None => 0,
            Some(f) => {
                let d = (st.cursor_block + self.wal_block_count - f.start) % self.wal_block_count;
                if d == 0 {
                    self.wal_block_count
                } else {
                    d
                }
            }
        }
    }

    #[inline]
    pub fn live_span_blocks(&self) -> u64 {
        self.live_span_atomic.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn should_checkpoint(&self) -> bool {
        let thresh = (self.wal_block_count * 60 / 100)
            .max(64)
            .min(self.wal_block_count);
        self.live_span_atomic.load(Ordering::Relaxed) >= thresh
    }

    #[inline]
    pub fn needs_urgent_checkpoint(&self) -> bool {
        let thresh = (self.wal_block_count * 80 / 100)
            .max(96)
            .min(self.wal_block_count);
        self.live_span_atomic.load(Ordering::Relaxed) >= thresh
    }

    #[inline]
    pub fn has_dirty_wal(&self) -> bool {
        self.with_state(|st| {
            !st.live.is_empty()
                || !st.failed_frames.is_empty()
                || st.active_has_data()
                || !st.overflow.is_empty()
        })
    }

    #[inline]
    pub fn has_pending_to_flush(&self) -> bool {
        self.with_state(|st| {
            !st.failed_frames.is_empty() || st.active_has_data() || !st.overflow.is_empty()
        })
    }

    #[inline]
    pub fn needs_auto_flush(&self) -> bool {
        self.auto_flush_ready.load(Ordering::Relaxed)
    }

    fn finalize_open_frame_locked(&self, st: &mut WalState) -> Result {
        if st.cur_count == 0 {
            return Ok(());
        }
        st.active_frames.reserve(1, GFP_KERNEL)?;
        let plen = st.cur_len - WAL_FRAME_HEADER_LEN;
        let _ = st.active_frames.push(
            StagedFrame {
                buf_off: st.cur_off,
                payload_len: plen,
                base_seq: st.cur_base_seq,
                count: st.cur_count,
                has_extents: st.cur_has_extents,
            },
            GFP_KERNEL,
        );
        st.cur_off = st.cur_off + align_up(st.cur_len, BLOCK_SIZE_USIZE);
        st.cur_len = WAL_FRAME_HEADER_LEN;
        st.cur_count = 0;
        st.cur_base_seq = st.next_seq + 1;
        st.cur_has_extents = false;
        Ok(())
    }

    /// Seal any open frame / overflow boundary at `wal_seq` under exclusive `checkpoint_quiesce`
    /// so no record appended *after* a checkpoint can ever mix into a frame with records `<= wal_seq`.
    pub fn seal_checkpoint_frame(&self) -> Result {
        let _nofs = NofsGuard::new();
        self.with_state(|st| -> Result {
            if st.cur_count > 0 {
                self.finalize_open_frame_locked(st)?;
            }
            if !st.overflow.is_empty() {
                st.overflow_seal_end = st.overflow.len();
            }
            self.refresh_atomics_locked(st);
            Ok(())
        })
    }

    /// Stage a single WAL record in memory with ZERO disk I/O and ZERO checkpoint wait.
    /// Call `finish_mutation` outside inode/quiesce locks afterwards to apply backpressure.
    pub fn append(&self, op: WalOp<'_>) -> Result<u64> {
        let op_len = op.encoded_len()?;
        let need = 4usize.checked_add(op_len).ok_or(EINVAL)?;
        if WAL_FRAME_HEADER_LEN + need > self.max_frame_bytes {
            return Err(ENOSPC);
        }
        let is_ext = op.marks_extent_data();

        let _nofs = NofsGuard::new();
        self.with_state(|st| -> Result<u64> {
            let len_u32 = u32::try_from(op_len).map_err(|_| EINVAL)?;
            if st.overflow.is_empty() {
                let fits_cur = st.cur_len + need <= self.max_frame_bytes
                    && st.cur_off + st.cur_len + need <= self.buf_cap;
                if fits_cur {
                    let off = st.cur_off + st.cur_len;
                    let slice = st.active_buf.as_mut_slice();
                    slice[off..off + 4].copy_from_slice(&len_u32.to_le_bytes());
                    let written = op.encode_into(&mut slice[off + 4..off + need])?;
                    if st.cur_count == 0 {
                        st.cur_base_seq = st.next_seq + 1;
                    }
                    st.cur_len += 4 + written;
                    st.cur_count += 1;
                    st.cur_has_extents |= is_ext;
                    st.next_seq += 1;
                    self.refresh_atomics_locked(st);
                    return Ok(st.next_seq);
                }
                if st.cur_count > 0 {
                    let next_off = st.cur_off + align_up(st.cur_len, BLOCK_SIZE_USIZE);
                    if next_off + WAL_FRAME_HEADER_LEN + need <= self.buf_cap
                        && self.finalize_open_frame_locked(st).is_ok()
                    {
                        let off = st.cur_off + st.cur_len;
                        let slice = st.active_buf.as_mut_slice();
                        slice[off..off + 4].copy_from_slice(&len_u32.to_le_bytes());
                        let written = op.encode_into(&mut slice[off + 4..off + need])?;
                        st.cur_base_seq = st.next_seq + 1;
                        st.cur_len += 4 + written;
                        st.cur_count = 1;
                        st.cur_has_extents = is_ext;
                        st.next_seq += 1;
                        self.refresh_atomics_locked(st);
                        return Ok(st.next_seq);
                    }
                }
            }

            let cur_len = st.overflow.len();
            let new_len = cur_len.checked_add(need).ok_or(ENOMEM)?;
            let prev_g = st.overflow_groups.len();
            st.overflow_groups.push((need, 1), GFP_KERNEL)?;
            if let Err(e) = st.overflow.resize(new_len, 0, GFP_KERNEL) {
                st.overflow_groups.truncate(prev_g);
                return Err(e.into());
            }
            let slice = st.overflow.as_mut_slice();
            slice[cur_len..cur_len + 4].copy_from_slice(&len_u32.to_le_bytes());
            let _ = op.encode_into(&mut slice[cur_len + 4..new_len])?;
            if st.overflow_count == 0 {
                st.overflow_base_seq = st.next_seq + 1;
            }
            st.overflow_count += 1;
            st.next_seq += 1;
            self.refresh_atomics_locked(st);
            Ok(st.next_seq)
        })
    }

    pub fn append_batch(&self, ops: &[WalOp<'_>]) -> Result<u64> {
        if ops.is_empty() {
            return Ok(self.current_seq());
        }
        let mut total_need = 0usize;
        let mut any_ext = false;
        for op in ops {
            let l = op.encoded_len()?;
            let entry_need = 4usize.checked_add(l).ok_or(EINVAL)?;
            if WAL_FRAME_HEADER_LEN + entry_need > self.max_frame_bytes {
                return Err(ENOSPC);
            }
            any_ext |= op.marks_extent_data();
            total_need = total_need.checked_add(entry_need).ok_or(EINVAL)?;
        }
        if WAL_FRAME_HEADER_LEN + total_need > self.max_frame_bytes {
            return Err(ENOSPC);
        }
        let gcount = u32::try_from(ops.len()).map_err(|_| EINVAL)?;

        let _nofs = NofsGuard::new();
        self.with_state(|st| -> Result<u64> {
            if st.overflow.is_empty() && WAL_FRAME_HEADER_LEN + total_need <= self.max_frame_bytes {
                let mut fits = st.cur_len + total_need <= self.max_frame_bytes
                    && st.cur_off + st.cur_len + total_need <= self.buf_cap;
                if !fits && st.cur_count > 0 {
                    let next_off = st.cur_off + align_up(st.cur_len, BLOCK_SIZE_USIZE);
                    if next_off + WAL_FRAME_HEADER_LEN + total_need <= self.buf_cap
                        && self.finalize_open_frame_locked(st).is_ok()
                    {
                        fits = true;
                    }
                }
                if fits {
                    let mut off = st.cur_off + st.cur_len;
                    let slice = st.active_buf.as_mut_slice();
                    for op in ops {
                        let l = op.encoded_len()?;
                        let len_u32 = u32::try_from(l).map_err(|_| EINVAL)?;
                        slice[off..off + 4].copy_from_slice(&len_u32.to_le_bytes());
                        let written = op.encode_into(&mut slice[off + 4..off + 4 + l])?;
                        off += 4 + written;
                    }
                    if st.cur_count == 0 {
                        st.cur_base_seq = st.next_seq + 1;
                    }
                    st.cur_len = off - st.cur_off;
                    st.cur_count += ops.len() as u64;
                    st.cur_has_extents |= any_ext;
                    st.next_seq += ops.len() as u64;
                    self.refresh_atomics_locked(st);
                    return Ok(st.next_seq);
                }
            }

            let start_off = st.overflow.len();
            let new_len = start_off.checked_add(total_need).ok_or(ENOMEM)?;
            let prev_g = st.overflow_groups.len();
            st.overflow_groups.push((total_need, gcount), GFP_KERNEL)?;
            if let Err(e) = st.overflow.resize(new_len, 0, GFP_KERNEL) {
                st.overflow_groups.truncate(prev_g);
                return Err(e.into());
            }
            let mut off = start_off;
            {
                let slice = st.overflow.as_mut_slice();
                for op in ops {
                    let l = op.encoded_len()?;
                    let len_u32 = u32::try_from(l).map_err(|_| EINVAL)?;
                    slice[off..off + 4].copy_from_slice(&len_u32.to_le_bytes());
                    let written = op.encode_into(&mut slice[off + 4..off + 4 + l])?;
                    off += 4 + written;
                }
            }
            if st.overflow_count == 0 {
                st.overflow_base_seq = st.next_seq + 1;
            }
            st.overflow_count += ops.len() as u64;
            st.next_seq += ops.len() as u64;
            self.refresh_atomics_locked(st);
            Ok(st.next_seq)
        })
    }

    pub fn auto_flush(&self) -> Result {
        if !self.auto_flush_ready.load(Ordering::Relaxed) {
            return Ok(());
        }
        self.flush_batch_with(false, true, true)
    }

    pub fn flush_all(&self, sync_fua: bool) -> Result {
        self.flush_batch_with(sync_fua, true, false)
    }

    pub fn sync_to(&self, target_seq: u64) -> Result {
        self.sync_to_with(target_seq, true)
    }

    /// Group-commit `fsync` up to `target_seq`: coalesces concurrent callers and never
    /// reports success unless `target_seq` is genuinely durable on storage (C1).
    pub fn sync_to_with(&self, target_seq: u64, may_wait_for_capture: bool) -> Result {
        if self.durable_seq() >= target_seq {
            return Ok(());
        }
        for _ in 0..8 {
            unsafe {
                bindings::granfs_mutex_lock(self.state_lock.get());
                loop {
                    let st = &*self.state.get();
                    if let Some(e) = st.sync_failed {
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                        return Err(Error::from_errno(-e.abs()));
                    }
                    if st.synced_seq >= target_seq {
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                        return Ok(());
                    }
                    if !st.flushing {
                        break;
                    }
                    bindings::granfs_wq_wait_timeout(
                        self.commit_wq.get(),
                        self.state_lock.get(),
                        5000,
                    );
                }
                bindings::granfs_mutex_unlock(self.state_lock.get());
            }
            self.flush_batch_with(true, may_wait_for_capture, false)?;
        }
        self.with_state(|st| {
            if let Some(e) = st.sync_failed {
                Err(Error::from_errno(-e.abs()))
            } else if st.synced_seq >= target_seq {
                Ok(())
            } else {
                Err(EIO)
            }
        })
    }

    /// Coalesced durable `fsync` for extent-backed files (M6):
    /// ensures data barriers precede WAL `REQ_FUA`, and coalesces `blkdev_issue_flush`.
    pub fn sync_extent_fsync(&self, target_seq: u64) -> Result {
        let my_gen = self.flush_gen.fetch_add(1, Ordering::AcqRel) + 1;
        self.sync_to(target_seq)?;
        self.ensure_data_barrier()?;
        if self.flush_done.load(Ordering::Acquire) < my_gen {
            let batch_gen = self.flush_gen.load(Ordering::Acquire);
            let wg = self.data_write_gen.load(Ordering::Acquire);
            let rc = unsafe { bindings::granfs_bdev_flush(self.bdev) };
            if rc < 0 {
                self.with_state(|st| {
                    if st.sync_failed.is_none() {
                        st.sync_failed = Some(-rc);
                    }
                });
                return Err(Error::from_errno(rc));
            }
            self.advance_data_synced(wg);
            self.flush_done.store(batch_gen, Ordering::Release);
        }
        Ok(())
    }

    #[inline]
    fn advance_data_synced(&self, wg: u64) {
        let mut cur = self.data_synced_gen.load(Ordering::Acquire);
        while cur < wg {
            match self.data_synced_gen.compare_exchange_weak(
                cur,
                wg,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn ensure_data_barrier(&self) -> Result {
        let wg = self.data_write_gen.load(Ordering::Acquire);
        if self.data_synced_gen.load(Ordering::Acquire) >= wg {
            return Ok(());
        }
        let rc = unsafe { bindings::granfs_bdev_flush(self.bdev) };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }
        self.advance_data_synced(wg);
        Ok(())
    }

    fn drain_overflow_into_active(&self, st: &mut WalState) {
        if st.overflow.is_empty() || st.active_has_data() {
            return;
        }
        let max_payload = self.max_frame_bytes - WAL_FRAME_HEADER_LEN;
        let ov_limit = if st.overflow_seal_end > 0 {
            st.overflow_seal_end.min(st.overflow.len())
        } else {
            st.overflow.len()
        };
        let mut total_consumed = 0usize;
        let mut total_cnt = 0u64;
        let mut groups_consumed = 0usize;

        while total_consumed < ov_limit
            && st.cur_off + WAL_FRAME_HEADER_LEN < self.buf_cap
        {
            let avail_in_buf = self.buf_cap - st.cur_off - WAL_FRAME_HEADER_LEN;
            let frame_cap = max_payload.min(avail_in_buf);
            let mut end = total_consumed;
            let mut cnt = 0u64;
            let mut has_ext = false;
            let frame_groups_start = groups_consumed;
            {
                let ov = st.overflow.as_slice();
                let groups = st.overflow_groups.as_slice();
                while groups_consumed < groups.len() {
                    let (gbytes, grecs) = groups[groups_consumed];
                    let next = end.saturating_add(gbytes);
                    if next > ov_limit {
                        break;
                    }
                    let frame_bytes = next - total_consumed;
                    if frame_bytes > frame_cap {
                        break;
                    }
                    let mut rec_off = end;
                    while rec_off + 4 <= next {
                        let rl = u32::from_le_bytes([
                            ov[rec_off],
                            ov[rec_off + 1],
                            ov[rec_off + 2],
                            ov[rec_off + 3],
                        ]) as usize;
                        if rl > 0
                            && rec_off + 4 < next
                            && (ov[rec_off + 4] == 7 || ov[rec_off + 4] == 18)
                        {
                            has_ext = true;
                        }
                        rec_off = rec_off.saturating_add(4).saturating_add(rl);
                    }
                    end = next;
                    cnt += grecs as u64;
                    groups_consumed += 1;
                }
            }
            if cnt == 0 {
                break;
            }
            if st.active_frames.reserve(1, GFP_KERNEL).is_err() {
                groups_consumed = frame_groups_start;
                break;
            }
            let frame_plen = end - total_consumed;
            let dst_start = st.cur_off + WAL_FRAME_HEADER_LEN;
            st.active_buf.as_mut_slice()[dst_start..dst_start + frame_plen]
                .copy_from_slice(&st.overflow.as_slice()[total_consumed..end]);
            let base_seq = st.overflow_base_seq + total_cnt;
            let _ = st.active_frames.push(
                StagedFrame {
                    buf_off: st.cur_off,
                    payload_len: frame_plen,
                    base_seq,
                    count: cnt,
                    has_extents: has_ext,
                },
                GFP_KERNEL,
            );
            st.cur_off += align_up(WAL_FRAME_HEADER_LEN + frame_plen, BLOCK_SIZE_USIZE);
            st.cur_len = WAL_FRAME_HEADER_LEN;
            st.cur_count = 0;
            st.cur_has_extents = false;
            total_consumed = end;
            total_cnt += cnt;
        }

        if total_consumed == 0 {
            return;
        }
        let rem = st.overflow.len() - total_consumed;
        if st.overflow_seal_end > 0 {
            st.overflow_seal_end = st.overflow_seal_end.saturating_sub(total_consumed);
        }
        if rem == 0 {
            st.overflow.clear();
            st.overflow_groups.clear();
            st.overflow_count = 0;
            st.overflow_base_seq = st.next_seq + 1;
            st.overflow_seal_end = 0;
        } else {
            st.overflow.as_mut_slice().copy_within(total_consumed.., 0);
            st.overflow.truncate(rem);
            if groups_consumed > 0 {
                let rem_g = st.overflow_groups.len() - groups_consumed;
                if rem_g == 0 {
                    st.overflow_groups.clear();
                } else {
                    st.overflow_groups.as_mut_slice().copy_within(groups_consumed.., 0);
                    st.overflow_groups.truncate(rem_g);
                }
            }
            st.overflow_count -= total_cnt;
            st.overflow_base_seq += total_cnt;
        }
    }

    fn stash_failed_frames(&self, st: &mut WalState, frames: &[StagedFrame]) {
        st.failed_frames.clear();
        for &f in frames {
            let _ = st.failed_frames.push(f, GFP_KERNEL);
        }
    }

    fn flush_batch_with(
        &self,
        do_sync: bool,
        may_wait_for_capture: bool,
        nonblocking_claim: bool,
    ) -> Result {
        let _nofs = NofsGuard::new();
        let mut job_frames: KVec<StagedFrame> = KVec::new();
        loop {
            job_frames.clear();
            let has_job: bool = unsafe {
                bindings::granfs_mutex_lock(self.state_lock.get());
                let st = &mut *self.state.get();
                if nonblocking_claim && st.flushing {
                    bindings::granfs_mutex_unlock(self.state_lock.get());
                    return Ok(());
                }
                while st.flushing {
                    bindings::granfs_wq_wait_timeout(
                        self.commit_wq.get(),
                        self.state_lock.get(),
                        5000,
                    );
                }
                if do_sync {
                    if let Some(e) = st.sync_failed {
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                        return Err(Error::from_errno(-e.abs()));
                    }
                }
                if nonblocking_claim
                    && st.failed_frames.is_empty()
                    && st.overflow.is_empty()
                    && st.active_bytes() < self.auto_flush_limit
                {
                    self.refresh_atomics_locked(st);
                    bindings::granfs_mutex_unlock(self.state_lock.get());
                    return Ok(());
                }
                if !st.failed_frames.is_empty() {
                    if job_frames.reserve(st.failed_frames.len(), GFP_KERNEL).is_err() {
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                        return Err(ENOMEM);
                    }
                    for &f in st.failed_frames.iter() {
                        let _ = job_frames.push(f, GFP_KERNEL);
                    }
                    st.flushing = true;
                    bindings::granfs_mutex_unlock(self.state_lock.get());
                    true
                } else {
                    self.drain_overflow_into_active(st);
                    if st.active_has_data() {
                        if let Err(e) = self.finalize_open_frame_locked(st) {
                            bindings::granfs_mutex_unlock(self.state_lock.get());
                            return Err(e);
                        }
                        if job_frames.reserve(st.active_frames.len(), GFP_KERNEL).is_err() {
                            bindings::granfs_mutex_unlock(self.state_lock.get());
                            return Err(ENOMEM);
                        }
                        for &f in st.active_frames.iter() {
                            let _ = job_frames.push(f, GFP_KERNEL);
                        }
                        st.active_frames.clear();
                        core::mem::swap(&mut st.active_buf, &mut st.flush_buf);
                        st.cur_off = 0;
                        st.cur_len = WAL_FRAME_HEADER_LEN;
                        st.cur_count = 0;
                        st.cur_base_seq = st.next_seq + 1;
                        st.cur_has_extents = false;
                        self.drain_overflow_into_active(st);
                        st.flushing = true;
                        self.refresh_atomics_locked(st);
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                        true
                    } else if do_sync && st.synced_seq < st.flushed_seq {
                        st.flushing = true;
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                        false
                    } else {
                        self.refresh_atomics_locked(st);
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                        return Ok(());
                    }
                }
            };

            if !has_job {
                // Nothing to write, only flush device write cache for already-written frames.
                let wg = self.data_write_gen.load(Ordering::Acquire);
                let rc = unsafe { bindings::granfs_bdev_flush(self.bdev) };
                if rc >= 0 {
                    self.advance_data_synced(wg);
                }
                unsafe {
                    bindings::granfs_mutex_lock(self.state_lock.get());
                    let st = &mut *self.state.get();
                    st.flushing = false;
                    if rc < 0 {
                        st.sync_failed = Some(-rc);
                    } else {
                        st.synced_seq = st.synced_seq.max(st.flushed_seq);
                    }
                    self.refresh_atomics_locked(st);
                    bindings::granfs_wq_wake_all(self.commit_wq.get());
                    bindings::granfs_mutex_unlock(self.state_lock.get());
                }
                return if rc < 0 {
                    Err(Error::from_errno(rc))
                } else {
                    Ok(())
                };
            }

            let submit_max = job_frames.len().min(WAL_PLUG_BATCH_MAX);
            let mut batch_has_extents = false;
            let mut fblocks_arr = [0u64; WAL_PLUG_BATCH_MAX];
            let mut aligned_arr = [0usize; WAL_PLUG_BATCH_MAX];
            for i in 0..submit_max {
                let f = job_frames[i];
                batch_has_extents |= f.has_extents;
                let total_len = WAL_FRAME_HEADER_LEN + f.payload_len;
                let aligned_len = align_up(total_len, BLOCK_SIZE_USIZE);
                aligned_arr[i] = aligned_len;
                fblocks_arr[i] = (aligned_len / BLOCK_SIZE_USIZE) as u64;
            }

            // M6: ensure data blocks are flushed before any WAL frame referencing extents hits disk.
            if batch_has_extents {
                if let Err(e) = self.ensure_data_barrier() {
                    unsafe {
                        bindings::granfs_mutex_lock(self.state_lock.get());
                        let st = &mut *self.state.get();
                        self.stash_failed_frames(st, job_frames.as_slice());
                        st.flushing = false;
                        self.refresh_atomics_locked(st);
                        bindings::granfs_wq_wake_all(self.commit_wq.get());
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                    }
                    return Err(e);
                }
            }

            // C2: reserve ring slots for as many contiguous frames [0..placed_cnt] as fit without
            // overwriting live un-checkpointed frames (handles wraparound cleanly).
            let mut starts_arr = [0u64; WAL_PLUG_BATCH_MAX];
            let mut prev_seq_arr = [0u64; WAL_PLUG_BATCH_MAX];
            let placed_cnt = match self.reserve_frame_slots(
                &fblocks_arr[..submit_max],
                &job_frames.as_slice()[..submit_max],
                &mut starts_arr[..submit_max],
                &mut prev_seq_arr[..submit_max],
                may_wait_for_capture,
            ) {
                Ok(n) => n,
                Err(e) => {
                    unsafe {
                        bindings::granfs_mutex_lock(self.state_lock.get());
                        let st = &mut *self.state.get();
                        self.stash_failed_frames(st, job_frames.as_slice());
                        st.flushing = false;
                        self.refresh_atomics_locked(st);
                        bindings::granfs_wq_wake_all(self.commit_wq.get());
                        bindings::granfs_mutex_unlock(self.state_lock.get());
                    }
                    return Err(e);
                }
            };

            let fbuf = unsafe { &mut (*self.state.get()).flush_buf };
            let mut disk_offsets = [0u64; WAL_PLUG_BATCH_MAX];
            let mut bufs: [*const c_void; WAL_PLUG_BATCH_MAX] =
                [core::ptr::null(); WAL_PLUG_BATCH_MAX];
            let mut lens = [0usize; WAL_PLUG_BATCH_MAX];
            let mut out_errs = [0 as c_int; WAL_PLUG_BATCH_MAX];

            {
                let fslice = fbuf.as_mut_slice();
                for i in 0..placed_cnt {
                    let f = job_frames[i];
                    let batch_seq = f.base_seq + f.count - 1;
                    let alen = aligned_arr[i];
                    fill_frame(
                        &mut fslice[f.buf_off..f.buf_off + alen],
                        &self.uuid,
                        self.epoch,
                        prev_seq_arr[i],
                        batch_seq,
                        f.payload_len,
                    );
                }
            }
            let fptr = fbuf.as_ptr();
            for i in 0..placed_cnt {
                let f = job_frames[i];
                disk_offsets[i] = (self.wal_start_block + starts_arr[i]) * BLOCK_SIZE_U64;
                // SAFETY: `f.buf_off + aligned_arr[i] <= self.buf_cap` for every staged frame.
                bufs[i] = unsafe { fptr.add(f.buf_off).cast() };
                lens[i] = aligned_arr[i];
            }

            let rc = unsafe {
                bindings::granfs_bdev_write_segs(
                    self.bdev,
                    disk_offsets.as_ptr(),
                    bufs.as_ptr(),
                    lens.as_ptr(),
                    out_errs.as_mut_ptr(),
                    placed_cnt,
                    do_sync,
                )
            };

            let mut ok_prefix = 0usize;
            while ok_prefix < placed_cnt && out_errs[ok_prefix] == 0 && (rc >= 0 || out_errs[ok_prefix] == 0) {
                if rc < 0 && out_errs[ok_prefix] < 0 {
                    break;
                }
                ok_prefix += 1;
            }
            if rc < 0 && ok_prefix == placed_cnt {
                // Defensive: if overall rc < 0 without per-seg err, treat whole batch as unverified.
                ok_prefix = 0;
            }

            let more_to_drain: bool;
            unsafe {
                bindings::granfs_mutex_lock(self.state_lock.get());
                let st = &mut *self.state.get();
                st.flushing = false;
                for i in 0..ok_prefix {
                    let f = job_frames[i];
                    let batch_seq = f.base_seq + f.count - 1;
                    let fblocks = fblocks_arr[i];
                    let start_blk = starts_arr[i];
                    st.cursor_block = (start_blk + fblocks) % self.wal_block_count;
                    st.last_frame_seq = batch_seq;
                    st.flushed_seq = st.flushed_seq.max(batch_seq);
                    let _ = st.live.push(
                        FrameInfo {
                            batch_seq,
                            start: start_blk,
                            blocks: fblocks,
                        },
                        GFP_KERNEL,
                    );
                    if do_sync {
                        st.synced_seq = st.synced_seq.max(batch_seq);
                    }
                    self.commits.fetch_add(1, Ordering::Relaxed);
                }
                if ok_prefix < job_frames.len() {
                    // C1: keep any unwritten / unplaced suffix intact in `flush_buf`.
                    self.stash_failed_frames(st, &job_frames.as_slice()[ok_prefix..]);
                    if rc < 0 && do_sync {
                        st.sync_failed = Some(-rc);
                    }
                    more_to_drain = rc >= 0;
                } else {
                    st.failed_frames.clear();
                    more_to_drain = !st.overflow.is_empty()
                        || (do_sync && st.active_has_data());
                }
                self.refresh_atomics_locked(st);
                bindings::granfs_wq_wake_all(self.commit_wq.get());
                bindings::granfs_mutex_unlock(self.state_lock.get());
            }

            if rc < 0 {
                return Err(Error::from_errno(rc));
            }
            if !more_to_drain {
                return Ok(());
            }
        }
    }

    fn reserve_frame_slots(
        &self,
        fblocks: &[u64],
        frames: &[StagedFrame],
        out_starts: &mut [u64],
        out_prev_seqs: &mut [u64],
        may_wait_for_capture: bool,
    ) -> Result<usize> {
        unsafe {
            bindings::granfs_mutex_lock(self.state_lock.get());
            let mut waited_ms = 0u64;
            loop {
                let st = &*self.state.get();
                let mut sim_cursor = st.cursor_block;
                let mut sim_prev = st.last_frame_seq;
                let mut sim_front = st.live.first().map(|f| f.start);
                let mut placed = 0usize;

                for i in 0..fblocks.len() {
                    if let Some(start) =
                        place_frame(self.wal_block_count, sim_cursor, sim_front, fblocks[i])
                    {
                        out_starts[i] = start;
                        out_prev_seqs[i] = sim_prev;
                        if sim_front.is_none() {
                            sim_front = Some(start);
                        }
                        sim_cursor = (start + fblocks[i]) % self.wal_block_count;
                        sim_prev = frames[i].base_seq + frames[i].count - 1;
                        placed += 1;
                    } else {
                        break;
                    }
                }
                if placed > 0 {
                    bindings::granfs_mutex_unlock(self.state_lock.get());
                    return Ok(placed);
                }
                let can_wait = st.ckpt_phase == CKPT_PERSISTING
                    || (st.ckpt_phase == CKPT_PENDING && may_wait_for_capture);
                if !can_wait || waited_ms >= 30_000 {
                    bindings::granfs_mutex_unlock(self.state_lock.get());
                    return Err(ENOSPC);
                }
                bindings::granfs_wq_wait_timeout(self.space_wq.get(), self.state_lock.get(), 1000);
                waited_ms += 1000;
            }
        }
    }

    pub fn set_checkpoint_phase(&self, phase: u8) {
        unsafe {
            bindings::granfs_mutex_lock(self.state_lock.get());
            (*self.state.get()).ckpt_phase = phase;
            if phase == CKPT_NONE {
                bindings::granfs_wq_wake_all(self.space_wq.get());
            }
            bindings::granfs_mutex_unlock(self.state_lock.get());
        }
    }

    pub fn mark_checkpointed(&self, head_seq: u64) {
        unsafe {
            bindings::granfs_mutex_lock(self.state_lock.get());
            let st = &mut *self.state.get();
            let mut drop_n = 0usize;
            while drop_n < st.live.len() && st.live[drop_n].batch_seq <= head_seq {
                drop_n += 1;
            }
            if drop_n > 0 {
                let rem = st.live.len() - drop_n;
                for i in 0..rem {
                    st.live[i] = st.live[i + drop_n];
                }
                st.live.truncate(rem);
            }
            self.refresh_atomics_locked(st);
            bindings::granfs_wq_wake_all(self.space_wq.get());
            bindings::granfs_mutex_unlock(self.state_lock.get());
        }
    }

    /// M4/M5: Scan the WAL ring and replay only the longest strict `prev_seq` chain
    /// matching `uuid` and `epoch >= min_epoch`, stopping immediately at any gap or fork.
    pub fn replay<F>(
        bdev: *mut bindings::block_device,
        uuid: &[u8; 16],
        wal_start_block: u64,
        wal_block_count: u64,
        wal_head_seq: u64,
        min_epoch: u64,
        mut apply: F,
    ) -> Result<WalRecovery>
    where
        F: FnMut(u8, &mut BinReader<'_>) -> Result,
    {
        if wal_block_count == 0 || wal_block_count > MAX_WAL_BLOCKS {
            return Err(EINVAL);
        }
        let total_blocks = usize::try_from(wal_block_count).map_err(|_| EINVAL)?;
        let total_bytes = total_blocks.checked_mul(BLOCK_SIZE_USIZE).ok_or(EINVAL)?;
        let mut raw = VmallocBuf::new_zeroed(total_bytes)?;
        let rc = unsafe {
            bindings::granfs_bdev_read(
                bdev,
                wal_start_block * BLOCK_SIZE_U64,
                raw.as_mut_ptr().cast(),
                total_bytes,
            )
        };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }

        let data = raw.as_slice();
        #[derive(Clone, Copy)]
        struct Candidate {
            hdr: FrameHeader,
            start: usize,
        }
        let mut all: KVec<Candidate> = KVec::new();
        let mut idx = 0usize;
        while idx < total_blocks {
            let off = idx * BLOCK_SIZE_USIZE;
            let Some(hdr) = FrameHeader::parse(&data[off..off + WAL_FRAME_HEADER_LEN]) else {
                idx += 1;
                continue;
            };
            let fb = hdr.frame_blocks as usize;
            let plen = hdr.payload_len as usize;
            let fb_bytes = fb.checked_mul(BLOCK_SIZE_USIZE).unwrap_or(0);
            if hdr.uuid != *uuid
                || fb == 0
                || idx.checked_add(fb).is_none_or(|e| e > total_blocks)
                || WAL_FRAME_HEADER_LEN.checked_add(plen).is_none_or(|e| e > fb_bytes)
            {
                idx += 1;
                continue;
            }
            let p_start = off + WAL_FRAME_HEADER_LEN;
            if hw_crc32c(&data[p_start..p_start + plen]) != hdr.payload_crc {
                idx += 1;
                continue;
            }
            all.push(Candidate { hdr, start: idx }, GFP_KERNEL)?;
            idx += fb;
        }

        let mut max_epoch = 0u64;
        let mut newest_seq = 0u64;
        let mut newest_end: Option<u64> = None;
        for c in all.iter() {
            if c.hdr.epoch > max_epoch {
                max_epoch = c.hdr.epoch;
            }
            if newest_end.is_none() || c.hdr.batch_seq > newest_seq {
                newest_seq = c.hdr.batch_seq;
                newest_end = Some(((c.start + c.hdr.frame_blocks as usize) as u64) % wal_block_count);
            }
        }

        let mut cands: KVec<Candidate> = KVec::new();
        for c in all.iter().copied() {
            if c.hdr.batch_seq > wal_head_seq && c.hdr.epoch >= min_epoch {
                cands.push(c, GFP_KERNEL)?;
            }
        }
        // Sort by `(prev_seq, epoch, batch_seq)` using O(1)-stack heapsort.
        heap_sort_by(cands.as_mut_slice(), |a, b| {
            a.hdr
                .prev_seq
                .cmp(&b.hdr.prev_seq)
                .then(a.hdr.epoch.cmp(&b.hdr.epoch))
                .then(a.hdr.batch_seq.cmp(&b.hdr.batch_seq))
        });

        let mut first_idx: Option<usize> = None;
        for (i, c) in cands.iter().enumerate() {
            if c.hdr.prev_seq <= wal_head_seq {
                first_idx = match first_idx {
                    None => Some(i),
                    Some(prev_i) => {
                        let p = &cands[prev_i].hdr;
                        let better = (c.hdr.epoch > p.epoch)
                            || (c.hdr.epoch == p.epoch && c.hdr.batch_seq < p.batch_seq);
                        if better {
                            Some(i)
                        } else {
                            Some(prev_i)
                        }
                    }
                };
            }
        }

        let mut chain: KVec<usize> = KVec::new();
        if let Some(mut cur) = first_idx {
            chain.push(cur, GFP_KERNEL)?;
            loop {
                let cur_hdr = cands[cur].hdr;
                // Find range of candidates with `prev_seq == cur_hdr.batch_seq`.
                let lo = cands.partition_point(|c| c.hdr.prev_seq < cur_hdr.batch_seq);
                let mut next_match: Option<usize> = None;
                let mut count_matches = 0usize;
                let mut j = lo;
                while j < cands.len() && cands[j].hdr.prev_seq == cur_hdr.batch_seq {
                    if cands[j].hdr.batch_seq > cur_hdr.batch_seq
                        && cands[j].hdr.epoch >= cur_hdr.epoch
                    {
                        next_match = Some(j);
                        count_matches += 1;
                    }
                    j += 1;
                }
                if count_matches != 1 {
                    break;
                }
                if let Some(nxt) = next_match {
                    cur = nxt;
                    chain.push(cur, GFP_KERNEL)?;
                } else {
                    break;
                }
            }
        }

        let mut max_seq = wal_head_seq;
        let mut frames: KVec<FrameInfo> = KVec::with_capacity(chain.len(), GFP_KERNEL)?;
        let mut replayed = 0u64;
        for &ci in chain.iter() {
            let c = cands[ci];
            let p_start = c.start * BLOCK_SIZE_USIZE + WAL_FRAME_HEADER_LEN;
            let p_len = c.hdr.payload_len as usize;
            let mut r = BinReader::new(&data[p_start..p_start + p_len]);
            while r.remaining() > 0 {
                let rec_len = r.read_u32()? as usize;
                let rec_bytes = r.read_bytes(rec_len)?;
                let mut rr = BinReader::new(rec_bytes);
                let tag = rr.read_u8()?;
                apply(tag, &mut rr)?;
                replayed += 1;
            }
            max_seq = max_seq.max(c.hdr.batch_seq);
            frames.push(
                FrameInfo {
                    batch_seq: c.hdr.batch_seq,
                    start: c.start as u64,
                    blocks: c.hdr.frame_blocks as u64,
                },
                GFP_KERNEL,
            )?;
        }

        let next_cursor = match chain.last() {
            Some(&ci) => {
                let c = cands[ci];
                ((c.start + c.hdr.frame_blocks as usize) as u64) % wal_block_count
            }
            None => newest_end.unwrap_or(0),
        };

        Ok(WalRecovery {
            max_seq,
            frames,
            next_cursor,
            max_epoch,
            replayed,
        })
    }
}
