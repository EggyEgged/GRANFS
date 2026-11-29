use crate::error::{FsError, FsResult};
use crate::format::{BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, BinReader, BinWriter, SyncMode};
use crate::inode::{Extent, Inode, Snapshot, Timestamp};
use granfs_io::{BlockDevice, align_up};
use parking_lot::{Condvar, Mutex};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const WAL_FRAME_MAGIC: u32 = 0x4C41_5747; // "GWAL" LE
const WAL_FRAME_HEADER_LEN: usize = 32;

/// Idempotent metadata mutation records persisted sequentially in the GRANFS WAL.
#[derive(Clone, Debug)]
pub enum WalRecord {
    CreateInode {
        inode: Inode,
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
        atime: Timestamp,
        mtime: Timestamp,
        ctime: Timestamp,
    },
    DirInsert {
        dir_ino: u64,
        name: Vec<u8>,
        child_ino: u64,
        dir_mtime: Timestamp,
    },
    DirRemove {
        dir_ino: u64,
        name: Vec<u8>,
        dir_mtime: Timestamp,
    },
    SetInlineData {
        ino: u64,
        data: Vec<u8>,
        size: u64,
        mtime: Timestamp,
    },
    /// Replace logical range `[range_start .. range_end)` on `ino` with `new_extents`.
    ReplaceExtents {
        ino: u64,
        range_start: u64,
        range_end: u64,
        new_extents: Vec<Extent>,
        size: u64,
        mtime: Timestamp,
    },
    SetXattr {
        ino: u64,
        name: Vec<u8>,
        value: Vec<u8>,
        ctime: Timestamp,
    },
    RemoveXattr {
        ino: u64,
        name: Vec<u8>,
        ctime: Timestamp,
    },
    SaveSnapshot {
        snapshot: Snapshot,
    },
    DeleteSnapshot {
        name: String,
    },
    /// Lightweight 24-byte WAL record for exclusive-owner in-place block overwrites!
    UpdateBlockCrcs {
        ino: u64,
        logical_offset: u64,
        crcs: Vec<u32>,
        mtime: Timestamp,
    },
}

impl WalRecord {
    pub fn encode(&self, w: &mut BinWriter) {
        match self {
            WalRecord::CreateInode { inode } => {
                w.write_u8(1);
                inode.encode(w);
            }
            WalRecord::DeleteInode { ino } => {
                w.write_u8(2);
                w.write_u64(*ino);
            }
            WalRecord::UpdateAttr {
                ino,
                mode,
                uid,
                gid,
                nlink,
                size,
                atime,
                mtime,
                ctime,
            } => {
                w.write_u8(3);
                w.write_u64(*ino);
                w.write_u32(*mode);
                w.write_u32(*uid);
                w.write_u32(*gid);
                w.write_u32(*nlink);
                w.write_u64(*size);
                atime.encode(w);
                mtime.encode(w);
                ctime.encode(w);
            }
            WalRecord::DirInsert {
                dir_ino,
                name,
                child_ino,
                dir_mtime,
            } => {
                w.write_u8(4);
                w.write_u64(*dir_ino);
                w.write_len_prefixed(name);
                w.write_u64(*child_ino);
                dir_mtime.encode(w);
            }
            WalRecord::DirRemove {
                dir_ino,
                name,
                dir_mtime,
            } => {
                w.write_u8(5);
                w.write_u64(*dir_ino);
                w.write_len_prefixed(name);
                dir_mtime.encode(w);
            }
            WalRecord::SetInlineData {
                ino,
                data,
                size,
                mtime,
            } => {
                w.write_u8(6);
                w.write_u64(*ino);
                w.write_len_prefixed(data);
                w.write_u64(*size);
                mtime.encode(w);
            }
            WalRecord::ReplaceExtents {
                ino,
                range_start,
                range_end,
                new_extents,
                size,
                mtime,
            } => {
                w.write_u8(7);
                w.write_u64(*ino);
                w.write_u64(*range_start);
                w.write_u64(*range_end);
                w.write_u32(new_extents.len() as u32);
                for ext in new_extents {
                    ext.encode(w);
                }
                w.write_u64(*size);
                mtime.encode(w);
            }
            WalRecord::SetXattr {
                ino,
                name,
                value,
                ctime,
            } => {
                w.write_u8(8);
                w.write_u64(*ino);
                w.write_len_prefixed(name);
                w.write_len_prefixed(value);
                ctime.encode(w);
            }
            WalRecord::RemoveXattr { ino, name, ctime } => {
                w.write_u8(9);
                w.write_u64(*ino);
                w.write_len_prefixed(name);
                ctime.encode(w);
            }
            WalRecord::SaveSnapshot { snapshot } => {
                w.write_u8(10);
                snapshot.encode(w);
            }
            WalRecord::DeleteSnapshot { name } => {
                w.write_u8(11);
                w.write_len_prefixed(name.as_bytes());
            }
            WalRecord::UpdateBlockCrcs {
                ino,
                logical_offset,
                crcs,
                mtime,
            } => {
                w.write_u8(12);
                w.write_u64(*ino);
                w.write_u64(*logical_offset);
                w.write_u32(crcs.len() as u32);
                for &c in crcs {
                    w.write_u32(c);
                }
                mtime.encode(w);
            }
        }
    }

    pub fn decode(r: &mut BinReader<'_>) -> FsResult<Self> {
        let tag = r.read_u8()?;
        match tag {
            1 => Ok(WalRecord::CreateInode {
                inode: Inode::decode(r)?,
            }),
            2 => Ok(WalRecord::DeleteInode { ino: r.read_u64()? }),
            3 => Ok(WalRecord::UpdateAttr {
                ino: r.read_u64()?,
                mode: r.read_u32()?,
                uid: r.read_u32()?,
                gid: r.read_u32()?,
                nlink: r.read_u32()?,
                size: r.read_u64()?,
                atime: Timestamp::decode(r)?,
                mtime: Timestamp::decode(r)?,
                ctime: Timestamp::decode(r)?,
            }),
            4 => Ok(WalRecord::DirInsert {
                dir_ino: r.read_u64()?,
                name: r.read_len_prefixed()?.to_vec(),
                child_ino: r.read_u64()?,
                dir_mtime: Timestamp::decode(r)?,
            }),
            5 => Ok(WalRecord::DirRemove {
                dir_ino: r.read_u64()?,
                name: r.read_len_prefixed()?.to_vec(),
                dir_mtime: Timestamp::decode(r)?,
            }),
            6 => Ok(WalRecord::SetInlineData {
                ino: r.read_u64()?,
                data: r.read_len_prefixed()?.to_vec(),
                size: r.read_u64()?,
                mtime: Timestamp::decode(r)?,
            }),
            7 => {
                let ino = r.read_u64()?;
                let range_start = r.read_u64()?;
                let range_end = r.read_u64()?;
                let count = r.read_u32()? as usize;
                let mut new_extents = Vec::with_capacity(count);
                for _ in 0..count {
                    new_extents.push(Extent::decode(r)?);
                }
                let size = r.read_u64()?;
                let mtime = Timestamp::decode(r)?;
                Ok(WalRecord::ReplaceExtents {
                    ino,
                    range_start,
                    range_end,
                    new_extents,
                    size,
                    mtime,
                })
            }
            8 => Ok(WalRecord::SetXattr {
                ino: r.read_u64()?,
                name: r.read_len_prefixed()?.to_vec(),
                value: r.read_len_prefixed()?.to_vec(),
                ctime: Timestamp::decode(r)?,
            }),
            9 => Ok(WalRecord::RemoveXattr {
                ino: r.read_u64()?,
                name: r.read_len_prefixed()?.to_vec(),
                ctime: Timestamp::decode(r)?,
            }),
            10 => Ok(WalRecord::SaveSnapshot {
                snapshot: Snapshot::decode(r)?,
            }),
            11 => Ok(WalRecord::DeleteSnapshot {
                name: String::from_utf8_lossy(r.read_len_prefixed()?).into_owned(),
            }),
            12 => {
                let ino = r.read_u64()?;
                let logical_offset = r.read_u64()?;
                let n = r.read_u32()? as usize;
                let mut crcs = Vec::with_capacity(n);
                for _ in 0..n {
                    crcs.push(r.read_u32()?);
                }
                let mtime = Timestamp::decode(r)?;
                Ok(WalRecord::UpdateBlockCrcs {
                    ino,
                    logical_offset,
                    crcs,
                    mtime,
                })
            }
            _ => Err(FsError::Corrupt(format!("unknown WAL record tag {tag}"))),
        }
    }
}

struct WalState {
    pending: Vec<u8>,
    pending_count: u32,
    next_seq: u64,
    flushed_seq: u64,
    synced_seq: u64,
    /// Relative block offset inside WAL ring `[0 .. wal_block_count)`.
    cursor_block: u64,
    /// Number of WAL blocks consumed since last checkpoint.
    used_blocks: u64,
    /// Whether a leader thread is currently performing a group-commit flush/fsync.
    flushing: bool,
}

/// Sequential Group-Commit Write-Ahead Log manager.
pub struct WalManager {
    dev: Arc<BlockDevice>,
    wal_start_block: u64,
    wal_block_count: u64,
    sync_mode: SyncMode,
    state: Mutex<WalState>,
    commit_cv: Condvar,
    pub commits_count: AtomicU64,
}

impl WalManager {
    pub fn new(
        dev: Arc<BlockDevice>,
        wal_start_block: u64,
        wal_block_count: u64,
        initial_seq: u64,
        initial_cursor: u64,
        sync_mode: SyncMode,
    ) -> Self {
        Self {
            dev,
            wal_start_block,
            wal_block_count,
            sync_mode,
            state: Mutex::new(WalState {
                pending: Vec::with_capacity(64 * 1024),
                pending_count: 0,
                next_seq: initial_seq,
                flushed_seq: initial_seq,
                synced_seq: initial_seq,
                cursor_block: initial_cursor % wal_block_count.max(1),
                used_blocks: 0,
                flushing: false,
            }),
            commit_cv: Condvar::new(),
            commits_count: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn current_seq(&self) -> u64 {
        self.state.lock().next_seq
    }

    #[inline]
    pub fn should_checkpoint(&self) -> bool {
        let st = self.state.lock();
        st.used_blocks >= (self.wal_block_count * 60 / 100).max(64)
    }

    /// Zero-allocation fast path for logging `UpdateBlockCrcs` directly into `st.pending`.
    pub fn append_block_crcs_fast(
        &self,
        ino: u64,
        logical_offset: u64,
        crcs: &[u32],
        mtime: Timestamp,
    ) -> FsResult<u64> {
        // Record size: tag(1) + ino(8) + off(8) + len(4) + 4*n + sec(8) + nsec(4) = 33 + 4*n
        let rec_len = 33 + crcs.len() * 4;
        let (seq, should_flush) = {
            let mut st = self.state.lock();
            st.next_seq += 1;
            let seq = st.next_seq;
            st.pending.reserve(4 + rec_len);
            st.pending.extend_from_slice(&(rec_len as u32).to_le_bytes());
            st.pending.push(12u8);
            st.pending.extend_from_slice(&ino.to_le_bytes());
            st.pending.extend_from_slice(&logical_offset.to_le_bytes());
            st.pending.extend_from_slice(&(crcs.len() as u32).to_le_bytes());
            for &c in crcs {
                st.pending.extend_from_slice(&c.to_le_bytes());
            }
            st.pending.extend_from_slice(&mtime.sec.to_le_bytes());
            st.pending.extend_from_slice(&mtime.nsec.to_le_bytes());
            st.pending_count += 1;
            let should_flush = st.pending.len() >= 2 * 1024 * 1024 && !st.flushing;
            (seq, should_flush)
        };
        if should_flush {
            let _ = self.flush_batch(false);
        }
        Ok(seq)
    }

    /// Append a record to the in-memory staging buffer and return its monotonic sequence number.
    /// Automatically triggers a non-blocking flush if pending bytes exceed 256 KiB.
    pub fn append(&self, rec: &WalRecord) -> FsResult<u64> {
        let mut w = BinWriter::with_capacity(128);
        rec.encode(&mut w);
        let bytes = w.as_slice();

        let (seq, should_flush) = {
            let mut st = self.state.lock();
            st.next_seq += 1;
            let seq = st.next_seq;
            st.pending.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            st.pending.extend_from_slice(bytes);
            st.pending_count += 1;
            let should_flush = st.pending.len() >= 1024 * 1024 && !st.flushing;
            (seq, should_flush)
        };

        if should_flush {
            let _ = self.flush_batch(false);
        }
        Ok(seq)
    }

    /// Append multiple records atomically under a single lock acquisition.
    pub fn append_batch(&self, recs: &[WalRecord]) -> FsResult<u64> {
        if recs.is_empty() {
            return Ok(self.current_seq());
        }
        let mut encoded = Vec::with_capacity(recs.len() * 96);
        for rec in recs {
            let mut w = BinWriter::with_capacity(96);
            rec.encode(&mut w);
            let b = w.as_slice();
            encoded.extend_from_slice(&(b.len() as u32).to_le_bytes());
            encoded.extend_from_slice(b);
        }

        let (seq, should_flush) = {
            let mut st = self.state.lock();
            st.next_seq += recs.len() as u64;
            let seq = st.next_seq;
            st.pending.extend_from_slice(&encoded);
            st.pending_count += recs.len() as u32;
            let should_flush = st.pending.len() >= 1024 * 1024 && !st.flushing;
            (seq, should_flush)
        };

        if should_flush {
            let _ = self.flush_batch(false);
        }
        Ok(seq)
    }

    /// Group-commit flush + fsync up to at least `target_seq`.
    /// Concurrent callers coalesce into a SINGLE sequential WAL write + `fdatasync`!
    pub fn sync_to(&self, target_seq: u64) -> FsResult<()> {
        let mut st = self.state.lock();
        if st.synced_seq >= target_seq {
            return Ok(());
        }
        while st.flushing {
            self.commit_cv.wait(&mut st);
            if st.synced_seq >= target_seq {
                return Ok(());
            }
        }
        drop(st);
        self.flush_batch(true)
    }

    /// Flush all pending WAL records to disk, optionally performing `fdatasync`.
    pub fn flush_batch(&self, do_sync: bool) -> FsResult<()> {
        let (payload, batch_seq, start_cursor, need_sync_only) = {
            let mut st = self.state.lock();
            while st.flushing {
                self.commit_cv.wait(&mut st);
            }
            if st.pending.is_empty() {
                if !do_sync || st.synced_seq >= st.flushed_seq {
                    return Ok(());
                }
                st.flushing = true;
                (Vec::new(), st.flushed_seq, st.cursor_block, true)
            } else {
                st.flushing = true;
                let payload = std::mem::take(&mut st.pending);
                st.pending_count = 0;
                let batch_seq = st.next_seq;
                let start_cursor = st.cursor_block;
                (payload, batch_seq, start_cursor, false)
            }
        };

        let result = if !need_sync_only {
            self.write_frame(&payload, batch_seq, start_cursor)
        } else {
            Ok((start_cursor, 0))
        };

        let sync_res = match &result {
            Ok(_) if do_sync && self.sync_mode == SyncMode::Strict => {
                self.dev.fdatasync().map_err(FsError::Io)
            }
            _ => Ok(()),
        };

        {
            let mut st = self.state.lock();
            st.flushing = false;
            if let Ok((new_cursor, blocks_written)) = &result {
                st.cursor_block = *new_cursor;
                st.used_blocks += *blocks_written;
                st.flushed_seq = st.flushed_seq.max(batch_seq);
                if sync_res.is_ok() && (do_sync || self.sync_mode == SyncMode::Relaxed) {
                    st.synced_seq = st.synced_seq.max(batch_seq);
                }
                self.commits_count.fetch_add(1, Ordering::Relaxed);
            }
            self.commit_cv.notify_all();
        }

        result?;
        sync_res
    }

    fn write_frame(&self, payload: &[u8], batch_seq: u64, mut cursor: u64) -> FsResult<(u64, u64)> {
        let total_len = WAL_FRAME_HEADER_LEN + payload.len();
        let aligned_len = align_up(total_len, BLOCK_SIZE_USIZE);
        let frame_blocks = (aligned_len / BLOCK_SIZE_USIZE) as u64;

        if frame_blocks > self.wal_block_count {
            return Err(FsError::NoSpace);
        }

        // If frame doesn't fit at the end of the ring, wrap cleanly to block 0 (writing a small sentinel if needed).
        if cursor + frame_blocks > self.wal_block_count {
            // Zero the tail block at `cursor` so recovery knows wrap happened cleanly.
            let zero_blk = self.dev.alloc_buf(BLOCK_SIZE_USIZE);
            self.dev
                .write_aligned((self.wal_start_block + cursor) * BLOCK_SIZE_U64, &zero_blk)?;
            cursor = 0;
        }

        let mut buf = self.dev.alloc_buf(aligned_len);
        let csum = crc32c::crc32c(payload);
        // Header (32 bytes):
        // [0..4]   magic ("GWAL")
        // [4..8]   frame_blocks (u32)
        // [8..16]  batch_seq (u64)
        // [16..20] payload_len (u32)
        // [20..24] payload_crc32c (u32)
        // [24..28] header_crc32c (u32)
        // [28..32] reserved (0)
        buf[0..4].copy_from_slice(&WAL_FRAME_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&(frame_blocks as u32).to_le_bytes());
        buf[8..16].copy_from_slice(&batch_seq.to_le_bytes());
        buf[16..20].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&csum.to_le_bytes());
        let hdr_csum = crc32c::crc32c(&buf[0..24]);
        buf[24..28].copy_from_slice(&hdr_csum.to_le_bytes());
        buf[28..32].fill(0);
        buf[WAL_FRAME_HEADER_LEN..WAL_FRAME_HEADER_LEN + payload.len()].copy_from_slice(payload);
        buf.zero_tail(WAL_FRAME_HEADER_LEN + payload.len(), aligned_len);

        let disk_off = (self.wal_start_block + cursor) * BLOCK_SIZE_U64;
        self.dev.write_aligned(disk_off, &buf)?;

        let new_cursor = (cursor + frame_blocks) % self.wal_block_count;
        Ok((new_cursor, frame_blocks))
    }

    /// Reset WAL accounting after a checkpoint has been durably committed to disk.
    pub fn mark_checkpointed(&self) -> (u64, u64) {
        let mut st = self.state.lock();
        st.used_blocks = 0;
        (st.next_seq, st.cursor_block)
    }

    /// Scan and decode all valid WAL frames strictly newer than `wal_head_seq` for crash recovery.
    pub fn recover_records(
        dev: &BlockDevice,
        wal_start_block: u64,
        wal_block_count: u64,
        wal_head_seq: u64,
    ) -> FsResult<(Vec<WalRecord>, u64, u64)> {
        // Read WAL ring in 1 MiB chunks to minimize I/O during mount/fsck.
        let total_bytes = (wal_block_count as usize) * BLOCK_SIZE_USIZE;
        let mut raw = vec![0u8; total_bytes];
        let chunk_blocks = 256usize; // 1 MiB
        let mut blk = 0usize;
        while blk < wal_block_count as usize {
            let take = chunk_blocks.min(wal_block_count as usize - blk);
            let abuf = dev.read_blocks(wal_start_block + blk as u64, take)?;
            let byte_off = blk * BLOCK_SIZE_USIZE;
            raw[byte_off..byte_off + take * BLOCK_SIZE_USIZE].copy_from_slice(&abuf);
            blk += take;
        }

        // Collect all valid frames with batch_seq > wal_head_seq, then sort by batch_seq.
        let mut frames: Vec<(u64, u64, Vec<u8>)> = Vec::new();
        let mut idx = 0usize;
        while idx < wal_block_count as usize {
            let off = idx * BLOCK_SIZE_USIZE;
            let hdr = &raw[off..off + WAL_FRAME_HEADER_LEN];
            let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
            if magic != WAL_FRAME_MAGIC {
                idx += 1;
                continue;
            }
            let hdr_csum = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
            if crc32c::crc32c(&hdr[0..24]) != hdr_csum {
                idx += 1;
                continue;
            }
            let frame_blocks = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
            let batch_seq = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
            let payload_len = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
            let payload_csum = u32::from_le_bytes(hdr[20..24].try_into().unwrap());

            if frame_blocks == 0
                || idx + frame_blocks > wal_block_count as usize
                || WAL_FRAME_HEADER_LEN + payload_len > frame_blocks * BLOCK_SIZE_USIZE
            {
                idx += 1;
                continue;
            }

            let payload = &raw[off + WAL_FRAME_HEADER_LEN..off + WAL_FRAME_HEADER_LEN + payload_len];
            if crc32c::crc32c(payload) != payload_csum {
                idx += 1;
                continue;
            }

            if batch_seq > wal_head_seq {
                let end_cursor = ((idx + frame_blocks) as u64) % wal_block_count;
                frames.push((batch_seq, end_cursor, payload.to_vec()));
            }
            idx += frame_blocks;
        }

        frames.sort_by_key(|(seq, _, _)| *seq);

        let mut records = Vec::new();
        let mut max_seq = wal_head_seq;
        let mut last_cursor = 0u64;

        for (seq, end_cursor, payload) in frames {
            let mut r = BinReader::new(&payload);
            while r.remaining() > 0 {
                let rec_len = r.read_u32()? as usize;
                let rec_bytes = r.read_bytes(rec_len)?;
                let mut rr = BinReader::new(rec_bytes);
                records.push(WalRecord::decode(&mut rr)?);
            }
            max_seq = max_seq.max(seq);
            last_cursor = end_cursor;
        }

        Ok((records, max_seq, last_cursor))
    }
}
