// SPDX-License-Identifier: GPL-2.0
//! In-kernel Sequential Group-Commit Write-Ahead Log (WAL) using direct REQ_FUA bios.

use crate::format::{
    align_up, hw_crc32c, BinReader, Timestamp, VmallocBuf, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE,
};
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU64, Ordering};
use kernel::bindings;
use kernel::prelude::*;

const WAL_FRAME_MAGIC: u32 = 0x4C41_5747; // "GWAL"
const WAL_FRAME_HEADER_LEN: usize = 32;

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
    fn write_u8(&mut self, v: u8) {
        self.dst[self.pos] = v;
        self.pos += 1;
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.dst[self.pos..self.pos + 4].copy_from_slice(&v.to_le_bytes());
        self.pos += 4;
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.dst[self.pos..self.pos + 8].copy_from_slice(&v.to_le_bytes());
        self.pos += 8;
    }

    #[inline]
    fn write_i64(&mut self, v: i64) {
        self.dst[self.pos..self.pos + 8].copy_from_slice(&v.to_le_bytes());
        self.pos += 8;
    }

    #[inline]
    fn write_ts(&mut self, ts: Timestamp) {
        self.write_i64(ts.sec);
        self.write_u32(ts.nsec);
    }

    #[inline]
    fn write_len_prefixed(&mut self, data: &[u8]) {
        self.write_u32(data.len() as u32);
        let end = self.pos + data.len();
        self.dst[self.pos..end].copy_from_slice(data);
        self.pos = end;
    }
}

impl WalOp<'_> {
    #[inline]
    fn encoded_len(&self) -> usize {
        match *self {
            WalOp::CreateInode { .. } | WalOp::UpdateAttr { .. } => 1 + 8 + 4 * 4 + 8 + 12,
            WalOp::DeleteInode { .. } => 1 + 8,
            WalOp::DirInsert { name, .. } => 1 + 8 + 4 + name.len() + 8 + 12,
            WalOp::DirRemove { name, .. } => 1 + 8 + 4 + name.len() + 12,
            WalOp::SetInlineData { data, .. } => 1 + 8 + 4 + data.len() + 8 + 12,
            WalOp::AddExtent { .. } => 1 + 8 * 6 + 12,
            WalOp::Truncate { .. } => 1 + 8 + 8 + 12,
            WalOp::SetSymlink { target, .. } => 1 + 8 + 4 + target.len(),
            WalOp::SetXattr { name, value, .. } => 1 + 8 + 4 + name.len() + 4 + value.len(),
            WalOp::RemoveXattr { name, .. } => 1 + 8 + 4 + name.len(),
            WalOp::CreateSpecial { .. } => 1 + 8 + 4 * 5 + 12,
            WalOp::SetFlags { .. } => 1 + 8 + 4 + 12,
            WalOp::SetBlockCrcs { crcs, .. } => 1 + 8 + 8 + 4 + crcs.len() * 4,
        }
    }

    #[inline]
    fn encode_into(&self, dst: &mut [u8]) -> usize {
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
                w.write_u8(1);
                w.write_u64(ino);
                w.write_u32(mode);
                w.write_u32(uid);
                w.write_u32(gid);
                w.write_u32(nlink);
                w.write_u64(size);
                w.write_ts(mtime);
            }
            WalOp::DeleteInode { ino } => {
                w.write_u8(2);
                w.write_u64(ino);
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
                w.write_u8(3);
                w.write_u64(ino);
                w.write_u32(mode);
                w.write_u32(uid);
                w.write_u32(gid);
                w.write_u32(nlink);
                w.write_u64(size);
                w.write_ts(mtime);
            }
            WalOp::DirInsert {
                dir_ino,
                name,
                child_ino,
                mtime,
            } => {
                w.write_u8(4);
                w.write_u64(dir_ino);
                w.write_len_prefixed(name);
                w.write_u64(child_ino);
                w.write_ts(mtime);
            }
            WalOp::DirRemove {
                dir_ino,
                name,
                mtime,
            } => {
                w.write_u8(5);
                w.write_u64(dir_ino);
                w.write_len_prefixed(name);
                w.write_ts(mtime);
            }
            WalOp::SetInlineData {
                ino,
                data,
                size,
                mtime,
            } => {
                w.write_u8(6);
                w.write_u64(ino);
                w.write_len_prefixed(data);
                w.write_u64(size);
                w.write_ts(mtime);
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
                w.write_u8(7);
                w.write_u64(ino);
                w.write_u64(logical_offset);
                w.write_u64(logical_len);
                w.write_u64(phys_block);
                w.write_u64(phys_blocks);
                w.write_u64(size);
                w.write_ts(mtime);
            }
            WalOp::Truncate {
                ino,
                new_size,
                mtime,
            } => {
                w.write_u8(8);
                w.write_u64(ino);
                w.write_u64(new_size);
                w.write_ts(mtime);
            }
            WalOp::SetSymlink { ino, target } => {
                w.write_u8(9);
                w.write_u64(ino);
                w.write_len_prefixed(target);
            }
            WalOp::SetXattr { ino, name, value } => {
                w.write_u8(10);
                w.write_u64(ino);
                w.write_len_prefixed(name);
                w.write_len_prefixed(value);
            }
            WalOp::RemoveXattr { ino, name } => {
                w.write_u8(11);
                w.write_u64(ino);
                w.write_len_prefixed(name);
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
                w.write_u8(12);
                w.write_u64(ino);
                w.write_u32(mode);
                w.write_u32(uid);
                w.write_u32(gid);
                w.write_u32(nlink);
                w.write_u32(rdev);
                w.write_ts(mtime);
            }
            WalOp::SetFlags {
                ino,
                fs_flags,
                mtime,
            } => {
                w.write_u8(13);
                w.write_u64(ino);
                w.write_u32(fs_flags);
                w.write_ts(mtime);
            }
            WalOp::SetBlockCrcs {
                ino,
                start_blk,
                crcs,
            } => {
                w.write_u8(14);
                w.write_u64(ino);
                w.write_u64(start_blk);
                w.write_u32(crcs.len() as u32);
                for &c in crcs {
                    w.write_u32(c);
                }
            }
        }
        w.pos
    }
}

struct WalStaging {
    /// Pre-allocated DMA-ready frame buffer: `[0..32]` reserved for WAL frame header,
    /// `[32..active_len]` holds packed `(u32 len, record)` entries with ZERO heap allocations!
    active_buf: VmallocBuf,
    active_len: usize,
    next_seq: u64,
    cursor_block: u64,
    used_blocks: u64,
}

/// Zero-alloc Double-Buffered Group-Commit WAL manager:
/// - `append_lock` (spinlock): encodes WAL records directly into `active_buf` with ZERO kmalloc!
/// - `flush_mutex` (kernel mutex): O(1) swaps `active_buf` <-> `flush_buf` (ZERO vzalloc, ZERO memcpy!)
///   and coalesces concurrent `fsync` callers into ONE single `REQ_OP_WRITE | REQ_SYNC | REQ_FUA` bio!
pub struct KernelWal {
    bdev: *mut bindings::block_device,
    wal_start_block: u64,
    wal_block_count: u64,
    buf_cap: usize,
    append_lock: UnsafeCell<bindings::spinlock_t>,
    staging: UnsafeCell<WalStaging>,
    flush_mutex: UnsafeCell<bindings::mutex>,
    flush_buf: UnsafeCell<VmallocBuf>,
    zero_blk: VmallocBuf,
    synced_seq: AtomicU64,
    flush_gen: AtomicU64,
    flush_done: AtomicU64,
    pub commits: AtomicU64,
}

unsafe impl Send for KernelWal {}
unsafe impl Sync for KernelWal {}

impl KernelWal {
    pub fn new(
        bdev: *mut bindings::block_device,
        wal_start_block: u64,
        wal_block_count: u64,
        initial_seq: u64,
        initial_cursor: u64,
    ) -> Result<Self> {
        let wal_blocks = wal_block_count.max(16);
        // Double-buffer capacity: up to 16 MiB (half of 64 MiB WAL ring, 4K-aligned)
        let buf_blocks = (wal_blocks / 2).clamp(8, 4096) as usize;
        let buf_cap = buf_blocks * BLOCK_SIZE_USIZE;
        let active_buf = VmallocBuf::new_zeroed(buf_cap)?;
        let flush_buf = VmallocBuf::new_zeroed(buf_cap)?;
        let zero_blk = VmallocBuf::new_zeroed(BLOCK_SIZE_USIZE)?;

        let append_lock = UnsafeCell::new(unsafe { core::mem::zeroed() });
        let flush_mutex = UnsafeCell::new(unsafe { core::mem::zeroed() });
        Ok(Self {
            bdev,
            wal_start_block,
            wal_block_count: wal_blocks,
            buf_cap,
            append_lock,
            staging: UnsafeCell::new(WalStaging {
                active_buf,
                active_len: WAL_FRAME_HEADER_LEN,
                next_seq: initial_seq,
                cursor_block: initial_cursor % wal_blocks,
                used_blocks: 0,
            }),
            flush_mutex,
            flush_buf: UnsafeCell::new(flush_buf),
            zero_blk,
            synced_seq: AtomicU64::new(initial_seq),
            flush_gen: AtomicU64::new(0),
            flush_done: AtomicU64::new(0),
            commits: AtomicU64::new(0),
        })
    }

    /// Initialize kernel synchronization primitives in-place AFTER `KernelWal` is
    /// pinned at its final heap address (Linux `struct mutex` has self-referential `wait_list`).
    pub unsafe fn init_locks(&self) {
        unsafe {
            bindings::granfs_spin_init(self.append_lock.get());
            bindings::granfs_mutex_init(self.flush_mutex.get());
        }
    }

    #[inline]
    pub fn current_seq(&self) -> u64 {
        unsafe {
            bindings::granfs_spin_lock(self.append_lock.get());
            let seq = (*self.staging.get()).next_seq;
            bindings::granfs_spin_unlock(self.append_lock.get());
            seq
        }
    }

    #[inline]
    pub fn should_checkpoint(&self) -> bool {
        unsafe {
            bindings::granfs_spin_lock(self.append_lock.get());
            let used = (*self.staging.get()).used_blocks;
            bindings::granfs_spin_unlock(self.append_lock.get());
            used >= (self.wal_block_count * 60 / 100).max(32)
        }
    }

    #[inline]
    pub fn needs_urgent_checkpoint(&self) -> bool {
        unsafe {
            bindings::granfs_spin_lock(self.append_lock.get());
            let used = (*self.staging.get()).used_blocks;
            bindings::granfs_spin_unlock(self.append_lock.get());
            used >= (self.wal_block_count * 80 / 100).max(48)
        }
    }

    #[inline]
    pub fn has_dirty_wal(&self) -> bool {
        unsafe {
            bindings::granfs_spin_lock(self.append_lock.get());
            let st = &*self.staging.get();
            let dirty = st.used_blocks > 0 || st.active_len > WAL_FRAME_HEADER_LEN;
            bindings::granfs_spin_unlock(self.append_lock.get());
            dirty
        }
    }

    /// Append a WAL operation directly into the pre-allocated DMA-ready staging buffer
    /// with ZERO kmalloc, ZERO stack bounce buffer, and ZERO disk I/O until 16 MiB or fsync!
    pub fn append(&self, op: WalOp<'_>) -> Result<u64> {
        let op_len = op.encoded_len();
        let need = 4 + op_len;
        if WAL_FRAME_HEADER_LEN + need > self.buf_cap {
            return Err(ENOSPC);
        }

        loop {
            unsafe {
                bindings::granfs_spin_lock(self.append_lock.get());
                let st = &mut *self.staging.get();
                if st.active_len + need <= self.buf_cap {
                    let off = st.active_len;
                    let slice = st.active_buf.as_mut_slice();
                    slice[off..off + 4].copy_from_slice(&(op_len as u32).to_le_bytes());
                    let written = op.encode_into(&mut slice[off + 4..off + need]);
                    st.active_len = off + 4 + written;
                    st.next_seq += 1;
                    let seq = st.next_seq;
                    bindings::granfs_spin_unlock(self.append_lock.get());
                    return Ok(seq);
                }
                bindings::granfs_spin_unlock(self.append_lock.get());
            }
            // Active 16 MiB buffer full -> swap & flush to WAL ring, then retry!
            self.flush_internal(false)?;
        }
    }

    /// Group-commit `fsync` up to `target_seq`:
    /// Coalesces all concurrent `fsync` callers into ONE single `REQ_OP_WRITE | REQ_SYNC | REQ_FUA` bio!
    pub fn sync_to(&self, target_seq: u64) -> Result {
        if self.synced_seq.load(Ordering::Acquire) >= target_seq {
            return Ok(());
        }
        unsafe { bindings::granfs_mutex_lock(self.flush_mutex.get()) };
        let res = if self.synced_seq.load(Ordering::Acquire) >= target_seq {
            Ok(())
        } else {
            self.flush_locked(true)
        };
        unsafe { bindings::granfs_mutex_unlock(self.flush_mutex.get()) };
        res
    }

    /// Coalesced durable `fsync` for extent-backed files:
    /// Ensures both WAL metadata up to `target_seq` AND a real `blkdev_issue_flush`
    /// complete *after* the caller's dirty data pages were written to the block device.
    pub fn sync_extent_fsync(&self, target_seq: u64) -> Result {
        let my_gen = self.flush_gen.fetch_add(1, Ordering::AcqRel) + 1;
        unsafe { bindings::granfs_mutex_lock(self.flush_mutex.get()) };
        let res = (|| -> Result {
            if self.synced_seq.load(Ordering::Acquire) < target_seq {
                self.flush_locked(true)?;
            }
            if self.flush_done.load(Ordering::Acquire) < my_gen {
                let batch_gen = self.flush_gen.load(Ordering::Acquire);
                let rc = unsafe { bindings::granfs_bdev_flush(self.bdev) };
                if rc < 0 {
                    return Err(Error::from_errno(rc));
                }
                self.flush_done.store(batch_gen, Ordering::Release);
            }
            Ok(())
        })();
        unsafe { bindings::granfs_mutex_unlock(self.flush_mutex.get()) };
        res
    }

    pub fn flush_all(&self, sync_fua: bool) -> Result {
        self.flush_internal(sync_fua)
    }

    fn flush_internal(&self, sync_fua: bool) -> Result {
        unsafe { bindings::granfs_mutex_lock(self.flush_mutex.get()) };
        let res = self.flush_locked(sync_fua);
        unsafe { bindings::granfs_mutex_unlock(self.flush_mutex.get()) };
        res
    }

    /// Must be called with `flush_mutex` held. O(1) pointer swap — ZERO vzalloc, ZERO memcpy!
    fn flush_locked(&self, sync_fua: bool) -> Result {
        let fbuf = unsafe { &mut *self.flush_buf.get() };
        let (payload_len, batch_seq, mut cursor) = unsafe {
            bindings::granfs_spin_lock(self.append_lock.get());
            let st = &mut *self.staging.get();
            if st.active_len <= WAL_FRAME_HEADER_LEN {
                let seq = st.next_seq;
                bindings::granfs_spin_unlock(self.append_lock.get());
                if sync_fua && self.synced_seq.load(Ordering::Acquire) < seq {
                    let rc = bindings::granfs_bdev_flush(self.bdev);
                    if rc < 0 {
                        return Err(Error::from_errno(rc));
                    }
                    self.synced_seq.store(seq, Ordering::Release);
                }
                return Ok(());
            }
            let plen = st.active_len - WAL_FRAME_HEADER_LEN;
            core::mem::swap(&mut st.active_buf, fbuf);
            st.active_len = WAL_FRAME_HEADER_LEN;
            let seq = st.next_seq;
            let cur = st.cursor_block;
            bindings::granfs_spin_unlock(self.append_lock.get());
            (plen, seq, cur)
        };

        let total_len = WAL_FRAME_HEADER_LEN + payload_len;
        let aligned_len = align_up(total_len, BLOCK_SIZE_USIZE);
        let frame_blocks = (aligned_len / BLOCK_SIZE_USIZE) as u64;
        if frame_blocks > self.wal_block_count {
            return Err(ENOSPC);
        }

        if cursor + frame_blocks > self.wal_block_count {
            let rc = unsafe {
                bindings::granfs_bdev_write(
                    self.bdev,
                    (self.wal_start_block + cursor) * BLOCK_SIZE_U64,
                    self.zero_blk.as_ptr().cast(),
                    BLOCK_SIZE_USIZE,
                    false,
                )
            };
            if rc < 0 {
                return Err(Error::from_errno(rc));
            }
            cursor = 0;
        }

        let f = fbuf.as_mut_slice();
        if aligned_len > total_len {
            f[total_len..aligned_len].fill(0);
        }
        let payload_csum = hw_crc32c(&f[WAL_FRAME_HEADER_LEN..total_len]);
        f[0..4].copy_from_slice(&WAL_FRAME_MAGIC.to_le_bytes());
        f[4..8].copy_from_slice(&(frame_blocks as u32).to_le_bytes());
        f[8..16].copy_from_slice(&batch_seq.to_le_bytes());
        f[16..20].copy_from_slice(&(payload_len as u32).to_le_bytes());
        f[20..24].copy_from_slice(&payload_csum.to_le_bytes());
        let hdr_csum = hw_crc32c(&f[0..24]);
        f[24..28].copy_from_slice(&hdr_csum.to_le_bytes());
        f[28..32].copy_from_slice(b"KRNL");

        let disk_off = (self.wal_start_block + cursor) * BLOCK_SIZE_U64;
        let rc = unsafe {
            bindings::granfs_bdev_write(
                self.bdev,
                disk_off,
                fbuf.as_ptr().cast(),
                aligned_len,
                sync_fua,
            )
        };
        if rc < 0 {
            return Err(Error::from_errno(rc));
        }

        let new_cursor = (cursor + frame_blocks) % self.wal_block_count;
        unsafe {
            bindings::granfs_spin_lock(self.append_lock.get());
            let st = &mut *self.staging.get();
            st.cursor_block = new_cursor;
            st.used_blocks += frame_blocks;
            bindings::granfs_spin_unlock(self.append_lock.get());
        }
        if sync_fua {
            self.synced_seq.store(batch_seq, Ordering::Release);
        }
        self.commits.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn mark_checkpointed(&self) {
        unsafe {
            bindings::granfs_spin_lock(self.append_lock.get());
            (*self.staging.get()).used_blocks = 0;
            bindings::granfs_spin_unlock(self.append_lock.get());
        }
    }

    /// Scan valid WAL frames newer than `wal_head_seq` and invoke `apply` for each decoded record.
    pub fn replay<F>(
        bdev: *mut bindings::block_device,
        wal_start_block: u64,
        wal_block_count: u64,
        wal_head_seq: u64,
        mut apply: F,
    ) -> Result<(u64, u64, u64)>
    where
        F: FnMut(u8, &mut BinReader<'_>) -> Result,
    {
        let total_bytes = (wal_block_count as usize) * BLOCK_SIZE_USIZE;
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
        let mut frames: KVec<(u64, u64, usize, usize)> = KVec::new();
        let mut idx = 0usize;
        while idx < wal_block_count as usize {
            let off = idx * BLOCK_SIZE_USIZE;
            let hdr = &data[off..off + WAL_FRAME_HEADER_LEN];
            let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
            if magic != WAL_FRAME_MAGIC {
                idx += 1;
                continue;
            }
            let hdr_csum = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
            if hw_crc32c(&hdr[0..24]) != hdr_csum {
                idx += 1;
                continue;
            }
            let frame_blocks = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
            let batch_seq = u64::from_le_bytes([
                hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
            ]);
            let payload_len = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
            let payload_csum = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);

            if frame_blocks == 0
                || idx + frame_blocks > wal_block_count as usize
                || WAL_FRAME_HEADER_LEN + payload_len > frame_blocks * BLOCK_SIZE_USIZE
            {
                idx += 1;
                continue;
            }
            let p_start = off + WAL_FRAME_HEADER_LEN;
            if hw_crc32c(&data[p_start..p_start + payload_len]) != payload_csum {
                idx += 1;
                continue;
            }
            if batch_seq > wal_head_seq {
                let end_cur = ((idx + frame_blocks) as u64) % wal_block_count;
                let _ = frames.push((batch_seq, end_cur, p_start, payload_len), GFP_KERNEL);
            }
            idx += frame_blocks;
        }

        frames.sort_unstable_by_key(|f| f.0);

        let mut max_seq = wal_head_seq;
        let mut last_cursor = 0u64;
        let mut replayed = 0u64;

        for (seq, end_cur, p_start, p_len) in frames.iter().copied() {
            let mut r = BinReader::new(&data[p_start..p_start + p_len]);
            while r.remaining() > 0 {
                let rec_len = r.read_u32()? as usize;
                let rec_bytes = r.read_bytes(rec_len)?;
                let mut rr = BinReader::new(rec_bytes);
                let tag = rr.read_u8()?;
                apply(tag, &mut rr)?;
                replayed += 1;
            }
            max_seq = max_seq.max(seq);
            last_cursor = end_cur;
        }

        Ok((max_seq, last_cursor, replayed))
    }
}
