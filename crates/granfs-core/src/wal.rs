use crate::error::{FsError, FsResult};
use crate::format::{BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, BinReader, BinWriter, SyncMode};
use crate::inode::{Extent, Inode, Snapshot, Timestamp};
use granfs_io::{BlockDevice, IoError, OrderedWriteError, align_up};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const WAL_FRAME_MAGIC: u32 = 0x4C41_5747; // "GWAL" LE
/// v2 frame header length (see `FrameHeader` for the layout).
pub const WAL_FRAME_HEADER_LEN: usize = 64;
const WAL_MAX_FRAME_BLOCKS: u64 = 256; // 1 MiB
const WAL_SINGLE_FRAME_FLUSH_BYTES: usize =
    (WAL_MAX_FRAME_BLOCKS as usize) * BLOCK_SIZE_USIZE - WAL_FRAME_HEADER_LEN - 4096;
const WAL_AUTO_FLUSH_BYTES: usize = 4 * 1024 * 1024;

pub const CKPT_NONE: u8 = 0;
pub const CKPT_PENDING: u8 = 1;
pub const CKPT_PERSISTING: u8 = 2;

/// Decoded WAL frame header (format v2).
///
/// ```text
/// [ 0.. 4] magic "GWAL"
/// [ 4.. 8] frame_blocks      (4 KiB blocks occupied by header + payload + padding)
/// [ 8..16] batch_seq         (sequence number of the LAST record in the frame)
/// [16..24] prev_seq          (batch_seq of the immediately preceding frame: the replay chain)
/// [24..32] ring_epoch        (bumped on every mount; stale ring contents can never chain to new frames)
/// [32..48] volume_uuid       (frames from any other volume / mkfs incarnation are ignored)
/// [48..52] payload_len
/// [52..56] payload_crc32c
/// [56..60] header_crc32c     (over bytes 0..56, i.e. including uuid, epoch and prev_seq)
/// [60..64] reserved (0)
/// ```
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

/// Parse and header-CRC-check a frame header at the start of `block` (needs >= 64 bytes).
/// Does NOT check the payload or the volume identity.
pub fn parse_frame_header(block: &[u8]) -> Option<FrameHeader> {
    if block.len() < WAL_FRAME_HEADER_LEN {
        return None;
    }
    if u32::from_le_bytes(block[0..4].try_into().unwrap()) != WAL_FRAME_MAGIC {
        return None;
    }
    let crc = u32::from_le_bytes(block[56..60].try_into().unwrap());
    if crc32c::crc32c(&block[0..56]) != crc {
        return None;
    }
    Some(FrameHeader {
        frame_blocks: u32::from_le_bytes(block[4..8].try_into().unwrap()),
        batch_seq: u64::from_le_bytes(block[8..16].try_into().unwrap()),
        prev_seq: u64::from_le_bytes(block[16..24].try_into().unwrap()),
        epoch: u64::from_le_bytes(block[24..32].try_into().unwrap()),
        uuid: block[32..48].try_into().unwrap(),
        payload_len: u32::from_le_bytes(block[48..52].try_into().unwrap()),
        payload_crc: u32::from_le_bytes(block[52..56].try_into().unwrap()),
    })
}

/// Serialize a complete, block-padded frame into `out` (`out.len()` must be a multiple of 4096 and
/// at least `WAL_FRAME_HEADER_LEN + payload.len()`).
fn fill_frame(
    out: &mut [u8],
    uuid: &[u8; 16],
    epoch: u64,
    prev_seq: u64,
    batch_seq: u64,
    payload: &[u8],
) {
    let frame_blocks = (out.len() / BLOCK_SIZE_USIZE) as u32;
    out[0..4].copy_from_slice(&WAL_FRAME_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&frame_blocks.to_le_bytes());
    out[8..16].copy_from_slice(&batch_seq.to_le_bytes());
    out[16..24].copy_from_slice(&prev_seq.to_le_bytes());
    out[24..32].copy_from_slice(&epoch.to_le_bytes());
    out[32..48].copy_from_slice(uuid);
    out[48..52].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    out[52..56].copy_from_slice(&crc32c::crc32c(payload).to_le_bytes());
    let hc = crc32c::crc32c(&out[0..56]);
    out[56..60].copy_from_slice(&hc.to_le_bytes());
    out[60..64].fill(0);
    out[WAL_FRAME_HEADER_LEN..WAL_FRAME_HEADER_LEN + payload.len()].copy_from_slice(payload);
    out[WAL_FRAME_HEADER_LEN + payload.len()..].fill(0);
}

/// Build a complete on-disk frame (block padded). `payload` is a sequence of `[u32 len][record]`.
/// Public so tools/tests can construct (or forge) frames in the exact on-disk format.
pub fn build_frame(
    uuid: &[u8; 16],
    epoch: u64,
    prev_seq: u64,
    batch_seq: u64,
    payload: &[u8],
) -> Vec<u8> {
    let total = align_up(WAL_FRAME_HEADER_LEN + payload.len(), BLOCK_SIZE_USIZE);
    let mut out = vec![0u8; total];
    fill_frame(&mut out, uuid, epoch, prev_seq, batch_seq, payload);
    out
}

/// A frame that is live (not yet covered by a durable checkpoint) in the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInfo {
    pub batch_seq: u64,
    pub start: u64,
    pub blocks: u64,
}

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
    /// Legacy record from the removed in-place overwrite fast path. Still decoded/replayed so old
    /// logs stay readable; no longer produced.
    UpdateBlockCrcs {
        ino: u64,
        logical_offset: u64,
        crcs: Vec<u32>,
        mtime: Timestamp,
    },
    /// Compact "snapshot the namespace as it is at this point of the log" record. On replay the
    /// snapshot is rebuilt from the replayed state, so the WAL no longer has to carry a copy of
    /// every inode.
    CreateSnapshot {
        id: u64,
        name: String,
        created_at: Timestamp,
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
            WalRecord::CreateSnapshot {
                id,
                name,
                created_at,
            } => {
                w.write_u8(13);
                w.write_u64(*id);
                w.write_len_prefixed(name.as_bytes());
                created_at.encode(w);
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
                let mut new_extents = Vec::with_capacity(r.bounded_capacity(count, 33));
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
                let mut crcs = Vec::with_capacity(r.bounded_capacity(n, 4));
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
            13 => Ok(WalRecord::CreateSnapshot {
                id: r.read_u64()?,
                name: String::from_utf8_lossy(r.read_len_prefixed()?).into_owned(),
                created_at: Timestamp::decode(r)?,
            }),
            _ => Err(FsError::Corrupt(format!("unknown WAL record tag {tag}"))),
        }
    }
}

struct WalState {
    pending: Vec<u8>,
    /// Number of records currently in `pending`. Pending records always carry the contiguous
    /// sequence numbers `next_seq - pending_count + 1 ..= next_seq`.
    pending_count: u64,
    next_seq: u64,
    /// Highest sequence number whose frame has been written to the ring.
    flushed_seq: u64,
    /// Highest sequence number known durable (frame written and `fdatasync` completed).
    synced_seq: u64,
    /// Next write position inside the ring (`0 .. wal_block_count`).
    cursor_block: u64,
    /// `batch_seq` of the most recently written frame: the next frame's `prev_seq`.
    last_frame_seq: u64,
    /// Frames not yet covered by a durable checkpoint, oldest first. The ring may never be
    /// overwritten past `live.front().start`.
    live: VecDeque<FrameInfo>,
    /// Whether a leader thread is currently performing a group-commit flush/fsync.
    flushing: bool,
    /// Checkpoint progress: `CKPT_NONE`, `CKPT_PENDING` (about to capture; takes the quiesce write
    /// lock) or `CKPT_PERSISTING` (writing to disk; needs no locks). Ring space is reclaimed when a
    /// checkpoint completes, so a writer that finds the ring full may wait for it instead of
    /// failing -- but never while it holds the quiesce lock the pending checkpoint needs.
    ckpt_phase: u8,
    /// Sticky errno after a failed `fdatasync`: after that, durability of earlier writes is
    /// unknowable (the kernel may have dropped dirty pages), so no later `fsync` may report success.
    sync_failed: Option<i32>,
}

#[inline]
fn errno_err(errno: i32) -> FsError {
    FsError::Io(IoError::Os(std::io::Error::from_raw_os_error(errno)))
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

/// Sequential Group-Commit Write-Ahead Log manager.
pub struct WalManager {
    dev: Arc<BlockDevice>,
    uuid: [u8; 16],
    epoch: u64,
    wal_start_block: u64,
    wal_block_count: u64,
    sync_mode: SyncMode,
    state: Mutex<WalState>,
    commit_cv: Condvar,
    /// Signalled whenever ring space is reclaimed or a checkpoint attempt ends.
    space_cv: Condvar,
    pub commits_count: AtomicU64,
}

impl WalManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: Arc<BlockDevice>,
        uuid: [u8; 16],
        epoch: u64,
        wal_start_block: u64,
        wal_block_count: u64,
        initial_seq: u64,
        initial_cursor: u64,
        live_frames: Vec<FrameInfo>,
        sync_mode: SyncMode,
    ) -> Self {
        let count = wal_block_count.max(1);
        Self {
            dev,
            uuid,
            epoch,
            wal_start_block,
            wal_block_count: count,
            sync_mode,
            state: Mutex::new(WalState {
                pending: Vec::with_capacity(64 * 1024),
                pending_count: 0,
                next_seq: initial_seq,
                flushed_seq: initial_seq,
                synced_seq: initial_seq,
                cursor_block: initial_cursor % count,
                last_frame_seq: initial_seq,
                live: live_frames.into(),
                flushing: false,
                ckpt_phase: CKPT_NONE,
                sync_failed: None,
            }),
            commit_cv: Condvar::new(),
            space_cv: Condvar::new(),
            commits_count: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn current_seq(&self) -> u64 {
        self.state.lock().next_seq
    }

    /// Highest sequence number known to be durable on the device.
    #[inline]
    pub fn durable_seq(&self) -> u64 {
        self.state.lock().synced_seq
    }

    /// Ring blocks between the oldest live (un-checkpointed) frame and the write cursor.
    pub fn live_blocks(&self) -> u64 {
        let st = self.state.lock();
        self.live_span(&st)
    }

    fn live_span(&self, st: &WalState) -> u64 {
        match st.live.front() {
            None => 0,
            Some(f) => {
                let d = (st.cursor_block + self.wal_block_count - f.start) % self.wal_block_count;
                if d == 0 { self.wal_block_count } else { d }
            }
        }
    }

    #[inline]
    pub fn should_checkpoint(&self) -> bool {
        let st = self.state.lock();
        self.live_span(&st)
            >= (self.wal_block_count * 60 / 100)
                .max(64)
                .min(self.wal_block_count)
    }

    /// Stage a record in memory and return its sequence number. Never fails and never does I/O;
    /// call `auto_flush()` afterwards to apply group-commit backpressure.
    pub fn buffer(&self, rec: &WalRecord) -> u64 {
        let mut w = BinWriter::with_capacity(128);
        rec.encode(&mut w);
        let bytes = w.as_slice();
        let mut st = self.state.lock();
        st.next_seq += 1;
        let seq = st.next_seq;
        st.pending
            .extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        st.pending.extend_from_slice(bytes);
        st.pending_count += 1;
        seq
    }

    /// Stage several records atomically (they land in the same frame whenever they fit).
    pub fn buffer_batch(&self, recs: &[WalRecord]) -> u64 {
        if recs.is_empty() {
            return self.current_seq();
        }
        std::thread_local! {
            static WAL_SCRATCH: std::cell::RefCell<BinWriter> =
                std::cell::RefCell::new(BinWriter::with_capacity(512));
        }
        WAL_SCRATCH.with(|cell| {
            let mut w = cell.borrow_mut();
            w.clear();
            for rec in recs {
                let len_off = w.len();
                w.write_u32(0);
                let payload_start = w.len();
                rec.encode(&mut w);
                let payload_len = (w.len() - payload_start) as u32;
                w.patch_u32(len_off, payload_len);
            }
            let bytes = w.as_slice();
            let mut st = self.state.lock();
            st.next_seq += recs.len() as u64;
            let seq = st.next_seq;
            st.pending.extend_from_slice(bytes);
            st.pending_count += recs.len() as u64;
            seq
        })
    }

    /// Flush (without `fdatasync`) when enough bytes are staged. Errors are returned to the caller,
    /// never swallowed; the staged records stay queued and are retried by the next flush.
    pub fn auto_flush(&self) -> FsResult<()> {
        let want = {
            let st = self.state.lock();
            // When un-synced data writes exist, batch up to 4 MiB to amortize M6 `fdatasync` barriers;
            // for pure metadata storms (`!data_dirty`), flush at ~1 MiB so every flush fits one frame.
            let target = if self.dev.data_dirty() {
                WAL_AUTO_FLUSH_BYTES
            } else {
                WAL_SINGLE_FRAME_FLUSH_BYTES
            };
            let limit = target.min((self.wal_block_count as usize) * BLOCK_SIZE_USIZE / 16);
            st.pending.len() >= limit && !st.flushing
        };
        if want {
            self.flush_batch(false)
        } else {
            Ok(())
        }
    }

    /// Group-commit flush + fsync up to at least `target_seq`.
    /// Concurrent callers coalesce into a SINGLE sequential WAL write + `fdatasync`.
    /// Returns `Ok` only if `target_seq` is genuinely durable.
    pub fn sync_to(&self, target_seq: u64) -> FsResult<()> {
        self.sync_to_with(target_seq, true)
    }

    /// `sync_to`, but with `may_wait_for_capture == false` the caller promises it holds the
    /// checkpoint quiesce lock, so it must not wait for a checkpoint that has not captured yet.
    pub fn sync_to_with(&self, target_seq: u64, may_wait_for_capture: bool) -> FsResult<()> {
        for _ in 0..8 {
            {
                let mut st = self.state.lock();
                loop {
                    if let Some(e) = st.sync_failed {
                        return Err(errno_err(e));
                    }
                    if st.synced_seq >= target_seq {
                        return Ok(());
                    }
                    if !st.flushing {
                        break;
                    }
                    self.commit_cv.wait(&mut st);
                }
            }
            self.flush_batch_with(true, may_wait_for_capture)?;
        }
        let st = self.state.lock();
        if st.synced_seq >= target_seq {
            Ok(())
        } else {
            Err(errno_err(libc::EIO))
        }
    }

    /// Flush all pending WAL records to disk, optionally performing `fdatasync`.
    ///
    /// Nothing is ever discarded: if a frame cannot be written (I/O error, ring full) the unwritten
    /// records are put back at the front of the staging buffer and the error is returned.
    pub fn flush_batch(&self, do_sync: bool) -> FsResult<()> {
        self.flush_batch_with(do_sync, true)
    }

    fn flush_batch_with(&self, do_sync: bool, may_wait_for_capture: bool) -> FsResult<()> {
        let (payload, base_seq, count) = {
            let mut st = self.state.lock();
            while st.flushing {
                self.commit_cv.wait(&mut st);
            }
            if do_sync {
                if let Some(e) = st.sync_failed {
                    return Err(errno_err(e));
                }
            }
            if st.pending.is_empty() {
                if !do_sync || st.synced_seq >= st.flushed_seq {
                    return Ok(());
                }
                st.flushing = true;
                (Vec::new(), 0, 0)
            } else {
                st.flushing = true;
                let payload = std::mem::take(&mut st.pending);
                let count = st.pending_count;
                st.pending_count = 0;
                let base = st.next_seq - count + 1;
                (payload, base, count)
            }
        };

        let (write_res, sync_res, new_sync_failed) =
            if !payload.is_empty() && payload.len() <= self.max_payload_per_frame() {
                let batch_seq = base_seq + count - 1;
                self.write_single_frame_ordered(
                    &payload,
                    count,
                    batch_seq,
                    do_sync,
                    may_wait_for_capture,
                )
            } else {
                let write_res = self.write_payload(&payload, base_seq, count, may_wait_for_capture);
                let mut sync_res: FsResult<()> = Ok(());
                let mut new_sync_failed = None;
                if write_res.is_ok() && do_sync && self.sync_mode == SyncMode::Strict {
                    if let Err(e) = self.dev.fdatasync() {
                        new_sync_failed = Some(match &e {
                            IoError::Os(os) => os.raw_os_error().unwrap_or(libc::EIO),
                            _ => libc::EIO,
                        });
                        sync_res = Err(e.into());
                    }
                }
                (write_res, sync_res, new_sync_failed)
            };

        {
            let mut st = self.state.lock();
            st.flushing = false;
            if let Some(e) = new_sync_failed {
                st.sync_failed = Some(e);
            }
            if write_res.is_ok()
                && sync_res.is_ok()
                && (do_sync || self.sync_mode == SyncMode::Relaxed)
            {
                st.synced_seq = st.synced_seq.max(st.flushed_seq);
            }
            self.commits_count.fetch_add(1, Ordering::Relaxed);
            self.commit_cv.notify_all();
        }

        write_res?;
        sync_res
    }

    #[inline]
    fn max_payload_per_frame(&self) -> usize {
        let blocks = (self.wal_block_count / 4).clamp(1, WAL_MAX_FRAME_BLOCKS) as usize;
        blocks * BLOCK_SIZE_USIZE - WAL_FRAME_HEADER_LEN
    }

    /// Put an unwritten tail of the batch back in front of whatever was staged meanwhile.
    fn restore_unwritten(&self, remainder: &[u8], records: u64) {
        let mut st = self.state.lock();
        let mut p = Vec::with_capacity(remainder.len() + st.pending.len());
        p.extend_from_slice(remainder);
        p.extend_from_slice(&st.pending);
        st.pending = p;
        st.pending_count += records;
    }

    /// Write `payload` (`count` records starting at `base_seq`) as one or more chained frames.
    /// On failure the records not yet in the ring are restored to the staging buffer.
    fn write_payload(
        &self,
        payload: &[u8],
        base_seq: u64,
        count: u64,
        may_wait_for_capture: bool,
    ) -> FsResult<()> {
        if payload.is_empty() {
            return Ok(());
        }
        // data=ordered: data blocks the records may reference must be durable before the frame.
        if self.sync_mode == SyncMode::Strict {
            if let Err(e) = self.dev.barrier_data() {
                self.restore_unwritten(payload, count);
                return Err(e.into());
            }
        }
        let max_payload = self.max_payload_per_frame();
        let mut pos = 0usize;
        let mut done = 0u64;
        while pos < payload.len() {
            let mut end = pos;
            let mut n = 0u64;
            while end < payload.len() {
                let rl = u32::from_le_bytes(payload[end..end + 4].try_into().unwrap()) as usize;
                let next = end + 4 + rl;
                if n > 0 && next - pos > max_payload {
                    break;
                }
                end = next;
                n += 1;
            }
            let batch_seq = base_seq + done + n - 1;
            if let Err(e) = self.write_frame(&payload[pos..end], batch_seq, may_wait_for_capture) {
                self.restore_unwritten(&payload[pos..], count - done);
                return Err(e);
            }
            pos = end;
            done += n;
        }
        Ok(())
    }

    fn reserve_frame_slot(
        &self,
        frame_blocks: u64,
        may_wait_for_capture: bool,
    ) -> FsResult<(u64, u64)> {
        let mut st = self.state.lock();
        loop {
            let front = st.live.front().map(|f| f.start);
            if let Some(start) =
                place_frame(self.wal_block_count, st.cursor_block, front, frame_blocks)
            {
                return Ok((start, st.last_frame_seq));
            }
            let can_wait = st.ckpt_phase == CKPT_PERSISTING
                || (st.ckpt_phase == CKPT_PENDING && may_wait_for_capture);
            if !can_wait {
                return Err(FsError::NoSpace);
            }
            if self
                .space_cv
                .wait_for(&mut st, std::time::Duration::from_secs(30))
                .timed_out()
            {
                return Err(FsError::NoSpace);
            }
        }
    }

    fn record_written_frame(&self, start: u64, frame_blocks: u64, batch_seq: u64) {
        let mut st = self.state.lock();
        st.cursor_block = (start + frame_blocks) % self.wal_block_count;
        st.last_frame_seq = batch_seq;
        st.flushed_seq = st.flushed_seq.max(batch_seq);
        st.live.push_back(FrameInfo {
            batch_seq,
            start,
            blocks: frame_blocks,
        });
    }

    fn write_single_frame_ordered(
        &self,
        payload: &[u8],
        count: u64,
        batch_seq: u64,
        do_sync: bool,
        may_wait_for_capture: bool,
    ) -> (FsResult<()>, FsResult<()>, Option<i32>) {
        let aligned_len = align_up(WAL_FRAME_HEADER_LEN + payload.len(), BLOCK_SIZE_USIZE);
        let frame_blocks = (aligned_len / BLOCK_SIZE_USIZE) as u64;

        let (start, prev_seq) = match self.reserve_frame_slot(frame_blocks, may_wait_for_capture) {
            Ok(v) => v,
            Err(e) => {
                self.restore_unwritten(payload, count);
                return (Err(e), Ok(()), None);
            }
        };

        let mut buf = self.dev.alloc_buf(aligned_len);
        fill_frame(
            &mut buf, &self.uuid, self.epoch, prev_seq, batch_seq, payload,
        );

        let pre_barrier = self.sync_mode == SyncMode::Strict && self.dev.data_dirty();
        let post_sync = do_sync && self.sync_mode == SyncMode::Strict;
        let offset = (self.wal_start_block + start) * BLOCK_SIZE_U64;

        match self
            .dev
            .write_ordered_with_barriers(offset, &buf, pre_barrier, post_sync)
        {
            Ok(()) => {
                self.record_written_frame(start, frame_blocks, batch_seq);
                (Ok(()), Ok(()), None)
            }
            Err(OrderedWriteError::PreBarrier(e)) | Err(OrderedWriteError::Write(e)) => {
                self.restore_unwritten(payload, count);
                (Err(e.into()), Ok(()), None)
            }
            Err(OrderedWriteError::PostSync(e)) => {
                self.record_written_frame(start, frame_blocks, batch_seq);
                let errno = match &e {
                    IoError::Os(os) => os.raw_os_error().unwrap_or(libc::EIO),
                    _ => libc::EIO,
                };
                (Ok(()), Err(e.into()), Some(errno))
            }
        }
    }

    fn write_frame(
        &self,
        payload: &[u8],
        batch_seq: u64,
        may_wait_for_capture: bool,
    ) -> FsResult<()> {
        let aligned_len = align_up(WAL_FRAME_HEADER_LEN + payload.len(), BLOCK_SIZE_USIZE);
        let frame_blocks = (aligned_len / BLOCK_SIZE_USIZE) as u64;

        let (start, prev_seq) = self.reserve_frame_slot(frame_blocks, may_wait_for_capture)?;

        let mut buf = self.dev.alloc_buf(aligned_len);
        fill_frame(
            &mut buf, &self.uuid, self.epoch, prev_seq, batch_seq, payload,
        );
        self.dev
            .write_aligned((self.wal_start_block + start) * BLOCK_SIZE_U64, &buf)?;

        self.record_written_frame(start, frame_blocks, batch_seq);
        Ok(())
    }

    /// A checkpoint covering every record up to and including `head_seq` is now durable: frames
    /// that lie entirely at or below it may be overwritten.
    pub fn mark_checkpointed(&self, head_seq: u64) {
        let mut st = self.state.lock();
        while let Some(f) = st.live.front() {
            if f.batch_seq <= head_seq {
                st.live.pop_front();
            } else {
                break;
            }
        }
        self.space_cv.notify_all();
    }

    /// Tell the WAL how far the current checkpoint has got (see `WalState::ckpt_phase`).
    pub fn set_checkpoint_phase(&self, phase: u8) {
        let mut st = self.state.lock();
        st.ckpt_phase = phase;
        if phase == CKPT_NONE {
            self.space_cv.notify_all();
        }
    }
}

/// Result of scanning the WAL ring at mount time.
pub struct Recovery {
    /// Records to replay, in order.
    pub records: Vec<WalRecord>,
    /// Sequence number of the last replayed frame (or `wal_head_seq` if none).
    pub max_seq: u64,
    /// The replayed frames (they stay live until the next checkpoint).
    pub frames: Vec<FrameInfo>,
    /// Ring position where the next frame should be written.
    pub next_cursor: u64,
    /// Highest epoch of any frame of this volume found anywhere in the ring (replayed or not).
    pub max_epoch: u64,
}

struct Candidate {
    hdr: FrameHeader,
    start: usize,
}

/// Scan the ring and return the longest *strict prefix* of frames following the active checkpoint.
///
/// A frame is only considered when its header CRC, payload CRC, `volume_uuid` and `ring_epoch >=
/// min_epoch` all check out. Replay then follows the `prev_seq` chain from the checkpoint:
/// the first frame must have `prev_seq <= wal_head_seq` (nothing between the checkpoint and it can
/// be missing), and every following frame must have `prev_seq ==` the previous frame's `batch_seq`
/// and a non-decreasing epoch. Replay stops at the first missing, torn or ambiguous link: later
/// frames are never applied across a gap.
pub fn recover_records(
    dev: &BlockDevice,
    uuid: &[u8; 16],
    wal_start_block: u64,
    wal_block_count: u64,
    wal_head_seq: u64,
    min_epoch: u64,
) -> FsResult<Recovery> {
    if wal_block_count == 0
        || wal_start_block
            .checked_add(wal_block_count)
            .is_none_or(|end| end > dev.total_blocks())
    {
        return Err(FsError::Corrupt("WAL region outside device".into()));
    }
    let total_blocks = wal_block_count as usize;
    let mut raw = vec![0u8; total_blocks * BLOCK_SIZE_USIZE];
    let chunk_blocks = 256usize;
    let mut blk = 0usize;
    while blk < total_blocks {
        let take = chunk_blocks.min(total_blocks - blk);
        let abuf = dev.read_blocks(wal_start_block + blk as u64, take)?;
        let byte_off = blk * BLOCK_SIZE_USIZE;
        raw[byte_off..byte_off + take * BLOCK_SIZE_USIZE].copy_from_slice(&abuf);
        blk += take;
    }

    // 1. Collect every self-consistent frame belonging to this volume.
    let mut all: Vec<Candidate> = Vec::new();
    let mut idx = 0usize;
    while idx < total_blocks {
        let off = idx * BLOCK_SIZE_USIZE;
        let Some(hdr) = parse_frame_header(&raw[off..off + WAL_FRAME_HEADER_LEN]) else {
            idx += 1;
            continue;
        };
        let fb = hdr.frame_blocks as usize;
        if hdr.uuid != *uuid
            || fb == 0
            || idx + fb > total_blocks
            || WAL_FRAME_HEADER_LEN + hdr.payload_len as usize > fb * BLOCK_SIZE_USIZE
        {
            idx += 1;
            continue;
        }
        let p = off + WAL_FRAME_HEADER_LEN;
        if crc32c::crc32c(&raw[p..p + hdr.payload_len as usize]) != hdr.payload_crc {
            idx += 1;
            continue;
        }
        all.push(Candidate { hdr, start: idx });
        idx += fb;
    }

    let max_epoch = all.iter().map(|c| c.hdr.epoch).max().unwrap_or(0);
    let newest_end = all
        .iter()
        .max_by_key(|c| c.hdr.batch_seq)
        .map(|c| ((c.start + c.hdr.frame_blocks as usize) as u64) % wal_block_count);

    // 2. Follow the chain from the checkpoint.
    let cands: Vec<&Candidate> = all
        .iter()
        .filter(|c| c.hdr.batch_seq > wal_head_seq && c.hdr.epoch >= min_epoch)
        .collect();
    let mut by_prev: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, c) in cands.iter().enumerate() {
        by_prev.entry(c.hdr.prev_seq).or_default().push(i);
    }
    let first = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| c.hdr.prev_seq <= wal_head_seq)
        .max_by(|(_, a), (_, b)| {
            a.hdr
                .epoch
                .cmp(&b.hdr.epoch)
                .then(b.hdr.batch_seq.cmp(&a.hdr.batch_seq))
        })
        .map(|(i, _)| i);

    let mut chain: Vec<usize> = Vec::new();
    if let Some(mut cur) = first {
        chain.push(cur);
        loop {
            let c = &cands[cur].hdr;
            let next: Vec<usize> = by_prev
                .get(&c.batch_seq)
                .map(|v| {
                    v.iter()
                        .copied()
                        .filter(|&j| {
                            cands[j].hdr.batch_seq > c.batch_seq && cands[j].hdr.epoch >= c.epoch
                        })
                        .collect()
                })
                .unwrap_or_default();
            if next.len() != 1 {
                break; // gap, or two frames claiming the same predecessor: stop at the last sure link
            }
            cur = next[0];
            chain.push(cur);
        }
    }

    // 3. Decode.
    let mut records = Vec::new();
    let mut frames = Vec::with_capacity(chain.len());
    let mut max_seq = wal_head_seq;
    for &ci in &chain {
        let c = cands[ci];
        let p = c.start * BLOCK_SIZE_USIZE + WAL_FRAME_HEADER_LEN;
        let mut r = BinReader::new(&raw[p..p + c.hdr.payload_len as usize]);
        while r.remaining() > 0 {
            let rec_len = r.read_u32()? as usize;
            let rec_bytes = r.read_bytes(rec_len)?;
            let mut rr = BinReader::new(rec_bytes);
            records.push(WalRecord::decode(&mut rr)?);
        }
        max_seq = max_seq.max(c.hdr.batch_seq);
        frames.push(FrameInfo {
            batch_seq: c.hdr.batch_seq,
            start: c.start as u64,
            blocks: c.hdr.frame_blocks as u64,
        });
    }
    let next_cursor = match chain.last() {
        Some(&ci) => {
            let c = cands[ci];
            ((c.start + c.hdr.frame_blocks as usize) as u64) % wal_block_count
        }
        None => newest_end.unwrap_or(0),
    };

    Ok(Recovery {
        records,
        max_seq,
        frames,
        next_cursor,
        max_epoch,
    })
}
