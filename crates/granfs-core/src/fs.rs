use crate::allocator::ExtentAllocator;
use crate::checkpoint::{
    CheckpointData, encode_checkpoint_payload, load_checkpoint, write_checkpoint,
};
use crate::checksum::{block_crc32c, compute_checksum, verify_checksum};
use crate::compress::{maybe_compress_extent, with_decompressed_extent};
use crate::error::{FsError, FsResult};
use crate::format::{
    BLOCK_SIZE, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, BinReader, ChecksumMode, CompressionMode,
    GRANFS_MAGIC, GRANFS_VERSION, INLINE_MAX_SIZE, MAX_COMPRESSED_CHUNK, MAX_RAW_EXTENT, ROOT_INO,
    Superblock, SyncMode, VIRTUAL_CONTROL_INO_BASE, VIRTUAL_CTL_INO, VIRTUAL_GRANFS_DIR_INO,
    VIRTUAL_SNAPSHOTS_DIR_INO, VIRTUAL_STATS_INO,
};
use crate::fsck_common::{
    FsckMode, FsckOptions, FsckReport, RepairNode, V2WalScan, inspect_superblock_pair,
    mode_to_dtype, repair_namespace_graph, scan_v2_wal_ring, write_ping_pong_and_flip,
};
use crate::inode::{Extent, FileAttr, FileContent, Inode, InodeKind, Snapshot, Timestamp};
use crate::wal::{
    CKPT_NONE, CKPT_PENDING, CKPT_PERSISTING, WAL_FRAME_HEADER_LEN, WalManager, WalRecord,
    recover_records,
};
use granfs_io::{AlignedBuf, BlockDevice, ReadSliceOp, WriteSliceOp, align_down, align_up};
use parking_lot::{Condvar, Mutex, RwLock};
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const INODE_SHARDS: usize = 64;
/// Striped per-inode write serialization (see `GranFs::write_lock`).
const WRITE_LOCK_STRIPES: usize = 1024;
/// Minimum delay between checkpoint retries while the checkpoint latch is set.
const CHECKPOINT_RETRY_INTERVAL: Duration = Duration::from_millis(250);
const MAX_NAME_LEN: usize = 255;

/// Snapshot virtual inode encoding: bit 61 set, bits [40..61) = snapshot id (21 bits),
/// bits [0..40) = original inode number. Virtual inode numbers are never stored on disk, so the
/// layout can change freely; real inode numbers are limited to `MAX_REAL_INO` so they always fit.
const SNAP_INO_BIT: u64 = 1u64 << 61;
const SNAP_ID_SHIFT: u32 = 40;
/// Largest snapshot id that can be encoded without colliding with another snapshot.
pub const MAX_SNAPSHOT_ID: u64 = (1u64 << 21) - 1;
/// Largest inode number a volume may use (so snapshot views can always encode it).
pub const MAX_REAL_INO: u64 = (1u64 << 40) - 1;

#[inline]
fn encode_snap_ino(snap_id: u64, orig_ino: u64) -> u64 {
    debug_assert!(snap_id <= MAX_SNAPSHOT_ID && orig_ino <= MAX_REAL_INO);
    SNAP_INO_BIT | (snap_id << SNAP_ID_SHIFT) | orig_ino
}

#[inline]
fn decode_snap_ino(ino: u64) -> Option<(u64, u64)> {
    if (ino & SNAP_INO_BIT) != 0 {
        let snap_id = (ino >> SNAP_ID_SHIFT) & MAX_SNAPSHOT_ID;
        let orig_ino = ino & MAX_REAL_INO;
        Some((snap_id, orig_ino))
    } else {
        None
    }
}

#[inline]
fn is_virtual_ino(ino: u64) -> bool {
    ino >= VIRTUAL_CONTROL_INO_BASE
}

#[derive(Clone, Debug)]
pub struct MkfsOptions {
    pub label: String,
    pub wal_mb: u64,
    pub compression: CompressionMode,
    pub checksum: ChecksumMode,
    pub alloc_groups: u32,
}

impl Default for MkfsOptions {
    fn default() -> Self {
        Self {
            label: "GRANFS".to_string(),
            wal_mb: 64,
            compression: CompressionMode::AdaptiveLz4,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 16,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MountOptions {
    pub compression_override: Option<CompressionMode>,
    pub sync_mode: SyncMode,
    pub relatime: bool,
    pub enable_discard: bool,
    /// Reclaim inodes with `nlink == 0` left behind by a crash (open-unlinked files, `tmpfile()`),
    /// making that durable. `fsck` turns this off so it never writes.
    pub reap_orphans: bool,
}

impl Default for MountOptions {
    fn default() -> Self {
        Self {
            compression_override: None,
            sync_mode: SyncMode::Strict,
            relatime: true,
            enable_discard: false,
            reap_orphans: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SetAttrReq {
    pub mode: Option<u32>,
    pub uid: Option<u32>,
    pub gid: Option<u32>,
    pub size: Option<u64>,
    pub atime: Option<Timestamp>,
    pub mtime: Option<Timestamp>,
    pub ctime: Option<Timestamp>,
}

#[derive(Clone, Debug)]
pub struct DirEntryInfo {
    pub ino: u64,
    pub offset: u64,
    pub d_type: u32,
    pub name: Vec<u8>,
    pub attr: Option<FileAttr>,
}

#[derive(Clone, Copy, Debug)]
pub struct StatFsInfo {
    pub blocks: u64,
    pub bfree: u64,
    pub bavail: u64,
    pub files: u64,
    pub ffree: u64,
    pub bsize: u32,
    pub namelen: u32,
    pub frsize: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PosixLock {
    pub owner: u64,
    pub start: u64,
    pub end: u64, // inclusive, u64::MAX for EOF
    pub typ: u32, // F_RDLCK, F_WRLCK, F_UNLCK
    pub pid: u32,
}

#[derive(Default)]
pub struct FsStats {
    pub reads: AtomicU64,
    pub writes: AtomicU64,
    pub bytes_read: AtomicU64,
    pub bytes_written: AtomicU64,
    pub inline_reads: AtomicU64,
    pub inline_writes: AtomicU64,
    pub extents_compressed: AtomicU64,
    pub bytes_saved_compression: AtomicU64,
    pub reflinks: AtomicU64,
    pub checkpoints: AtomicU64,
    pub wal_replayed_records: AtomicU64,
    pub orphans_reaped: AtomicU64,
}

pub struct GranFs {
    dev: Arc<BlockDevice>,
    sb: Mutex<Superblock>,
    shards: [RwLock<FxHashMap<u64, Arc<RwLock<Inode>>>>; INODE_SHARDS],
    allocator: Arc<ExtentAllocator>,
    wal: Arc<WalManager>,
    snapshots: RwLock<BTreeMap<String, Arc<Snapshot>>>,
    snapshots_by_id: RwLock<FxHashMap<u64, Arc<Snapshot>>>,
    locks: Mutex<FxHashMap<u64, Vec<PosixLock>>>,
    next_ino: AtomicU64,
    next_snap_id: AtomicU64,
    inode_count: AtomicU64,
    compression: CompressionMode,
    checksum: ChecksumMode,
    sync_mode: SyncMode,
    enable_discard: bool,
    checkpoint_lock: Mutex<()>,
    checkpoint_quiesce: RwLock<()>,
    /// Serializes extent-mutating operations on one inode (read-modify-write, truncate, punch,
    /// reflink destination). Striped by inode number; always taken *after* `checkpoint_quiesce`
    /// and *before* any inode lock.
    write_locks: Vec<Mutex<()>>,
    /// Non-zero errno once a checkpoint has failed (e.g. `ENOSPC` because the metadata no longer
    /// fits its slot). While set, new mutations are refused up front instead of piling more
    /// history into a WAL that cannot be checkpointed.
    cp_latch: AtomicI32,
    cp_last_attempt: Mutex<Option<Instant>>,
    /// FUSE lookup counts and open handles per inode (sharded like the inode table). An inode
    /// whose last name is removed stays alive until both drop to zero.
    pins: Vec<Mutex<FxHashMap<u64, Pin>>>,
    /// Parent directory of every directory except the root (in memory only; rebuilt at mount).
    /// Used to reject renames that would put a directory below itself.
    dir_parents: RwLock<FxHashMap<u64, u64>>,
    /// Serializes renames across directories (like Linux's `s_vfs_rename_mutex`): the ancestry
    /// check and the move must be atomic with respect to other moves.
    rename_mutex: Mutex<()>,
    unmounted: AtomicBool,
    ckpt_signal: Arc<CkptSignal>,
    ckpt_worker: Mutex<Option<JoinHandle<()>>>,
    pub stats: FsStats,
}

#[derive(Default)]
struct CkptSignalState {
    requested: bool,
    stop: bool,
}

#[derive(Default)]
struct CkptSignal {
    state: Mutex<CkptSignalState>,
    cv: Condvar,
}

/// References that keep an unlinked inode alive.
#[derive(Clone, Copy, Default, Debug)]
struct Pin {
    lookups: u64,
    opens: u64,
}

const INLINE_READ_SEGS: usize = 8;
const INLINE_READ_CRCS: usize = 258;

/// Stack-resident list of `Copy` items that spills to a heap `Vec` only if capacity `N` is exceeded.
struct InlineList<T: Copy, const N: usize> {
    inline: [std::mem::MaybeUninit<T>; N],
    inline_len: usize,
    spill: Option<Vec<T>>,
}

impl<T: Copy, const N: usize> InlineList<T, N> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [const { std::mem::MaybeUninit::uninit() }; N],
            inline_len: 0,
            spill: None,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.inline_len = 0;
        if let Some(v) = &mut self.spill {
            v.clear();
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match &self.spill {
            Some(v) => v.len(),
            None => self.inline_len,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match &self.spill {
            Some(v) => v.as_slice(),
            None => unsafe {
                std::slice::from_raw_parts(self.inline.as_ptr().cast::<T>(), self.inline_len)
            },
        }
    }

    #[inline]
    fn push(&mut self, val: T) {
        if let Some(v) = &mut self.spill {
            v.push(val);
            return;
        }
        if self.inline_len < N {
            self.inline[self.inline_len].write(val);
            self.inline_len += 1;
        } else {
            let mut v = Vec::with_capacity(N * 2);
            v.extend_from_slice(self.as_slice());
            v.push(val);
            self.spill = Some(v);
        }
    }

    #[inline]
    fn extend_from_slice(&mut self, src: &[T]) {
        if let Some(v) = &mut self.spill {
            v.extend_from_slice(src);
            return;
        }
        if self.inline_len + src.len() <= N {
            for (i, &item) in src.iter().enumerate() {
                self.inline[self.inline_len + i].write(item);
            }
            self.inline_len += src.len();
        } else {
            let mut v = Vec::with_capacity((self.inline_len + src.len()).max(N * 2));
            v.extend_from_slice(self.as_slice());
            v.extend_from_slice(src);
            self.spill = Some(v);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ReadSeg {
    logical_offset: u64,
    logical_len: u32,
    phys_block: u64,
    phys_blocks: u32,
    stored_len: u32,
    compressed: bool,
    extent_checksum: u64,
    ov_start: u64,
    ov_end: u64,
    crc_off: u32,
    crc_len: u32,
}

struct ReadPlan {
    extent_gen: u64,
    segs: InlineList<ReadSeg, INLINE_READ_SEGS>,
    crcs: InlineList<u32, INLINE_READ_CRCS>,
}

impl ReadPlan {
    #[inline]
    fn new() -> Self {
        Self {
            extent_gen: 0,
            segs: InlineList::new(),
            crcs: InlineList::new(),
        }
    }

    #[inline]
    fn clear(&mut self, extent_gen: u64) {
        self.extent_gen = extent_gen;
        self.segs.clear();
        self.crcs.clear();
    }

    #[inline]
    fn equals(&self, other: &Self) -> bool {
        self.segs.as_slice() == other.segs.as_slice()
            && self.crcs.as_slice() == other.crcs.as_slice()
    }
}

/// Structural validation of every extent of `inode` against the volume geometry. Run at mount on
/// all inodes (after WAL replay) and snapshots, before anything is registered with the allocator.
fn validate_inode_extents(sb: &Superblock, inode: &Inode) -> FsResult<()> {
    let bad = |m: String| Err(FsError::Corrupt(format!("inode {}: {m}", inode.ino)));
    if inode.ino == 0 || inode.ino > MAX_REAL_INO {
        return bad("inode number out of range".into());
    }
    let InodeKind::Regular(FileContent::Extents(exts)) = &inode.kind else {
        return Ok(());
    };
    let mut prev_end = 0u64;
    for (&key, e) in exts {
        if key != e.logical_offset || e.logical_offset < prev_end {
            return bad("extents overlap or are mis-keyed".into());
        }
        prev_end = match e.logical_offset.checked_add(e.logical_len as u64) {
            Some(v) => v,
            None => return bad("extent logical range overflows".into()),
        };
        if e.logical_len == 0 || e.phys_blocks == 0 {
            return bad("empty extent".into());
        }
        let phys_bytes = e.phys_blocks as u64 * BLOCK_SIZE_U64;
        match e.phys_block.checked_add(e.phys_blocks as u64) {
            Some(end) if e.phys_block >= sb.data_start_block && end <= sb.total_blocks => {}
            _ => {
                return bad(format!(
                    "extent at block {} (+{}) lies outside the data area",
                    e.phys_block, e.phys_blocks
                ));
            }
        }
        if e.compressed {
            if e.stored_len == 0
                || e.stored_len as u64 > phys_bytes
                || e.logical_len as usize > MAX_RAW_EXTENT
            {
                return bad("compressed extent sizes are inconsistent".into());
            }
        } else if e.logical_len as u64 > phys_bytes
            || e.block_crcs.len() as u64 > e.phys_blocks as u64
        {
            return bad("extent sizes are inconsistent".into());
        }
    }
    Ok(())
}

impl GranFs {
    /// Format a block device or disk image file with a fresh GRANFS v3 volume.
    pub fn mkfs_v3(dev: Arc<BlockDevice>, opts: MkfsOptions) -> FsResult<Superblock> {
        crate::fsck_v3::mkfs_v3_with_blocks(&dev, opts, None)
    }

    /// Format a block device or disk image file with GRANFS v3, optionally capping blocks.
    pub fn mkfs_v3_with_blocks(
        dev: Arc<BlockDevice>,
        opts: MkfsOptions,
        max_blocks: Option<u64>,
    ) -> FsResult<Superblock> {
        crate::fsck_v3::mkfs_v3_with_blocks(&dev, opts, max_blocks)
    }

    /// Format a block device or disk image file with a fresh GRANFS (Granola Filesystem).
    pub fn mkfs(dev: Arc<BlockDevice>, opts: MkfsOptions) -> FsResult<Superblock> {
        Self::mkfs_with_blocks(dev, opts, None)
    }

    /// Format a block device or disk image file, optionally capping the filesystem size to
    /// `max_blocks` (in 4 KiB blocks) so sized tests (`_scratch_mkfs_sized`) work on larger devices.
    pub fn mkfs_with_blocks(
        dev: Arc<BlockDevice>,
        opts: MkfsOptions,
        max_blocks: Option<u64>,
    ) -> FsResult<Superblock> {
        let dev_blocks = dev.total_blocks();
        let total_blocks = match max_blocks {
            Some(cap) => {
                if cap > dev_blocks {
                    return Err(FsError::InvalidArg(
                        "requested max_blocks exceeds device size",
                    ));
                }
                cap
            }
            None => dev_blocks,
        };
        if total_blocks < 1024 {
            return Err(FsError::InvalidArg(
                "device too small for GRANFS (min 4 MiB)",
            ));
        }

        // Layout:
        // Block 0: Superblock Primary
        // Block 1: Superblock Mirror
        // Region 1: WAL Ring (default 64 MiB, capped at 12.5% of device)
        // Region 2: Dual CoW Checkpoints A & B (each capped at 6% of device, min 256 blocks = 1 MiB)
        // Region 3: Data Allocation Groups (remaining ~75-95% of device)
        let max_wal_blocks = (total_blocks / 8).max(128);
        let requested_wal_blocks = (opts.wal_mb * 1024 * 1024) / BLOCK_SIZE_U64;
        // Never exceed the bound `mount` enforces (recovery scans the whole ring in memory).
        let wal_block_count = requested_wal_blocks
            .clamp(128, max_wal_blocks)
            .min(crate::format::MAX_WAL_BLOCKS);
        let wal_start_block = 2;

        let cp_max = (total_blocks / 16).clamp(256, 32768); // 1 MiB .. 128 MiB per slot
        let checkpoint_a_block = wal_start_block + wal_block_count;
        let checkpoint_b_block = checkpoint_a_block + cp_max;
        let data_start_block = checkpoint_b_block + cp_max;

        if data_start_block + 256 >= total_blocks {
            return Err(FsError::InvalidArg(
                "device too small after reserving WAL and checkpoint regions",
            ));
        }

        let mut uuid = [0u8; 16];
        let _ = getrandom::getrandom(&mut uuid);
        let mut label = [0u8; 64];
        let lb = opts.label.as_bytes();
        let copy_len = lb.len().min(63);
        label[..copy_len].copy_from_slice(&lb[..copy_len]);

        let mut sb = Superblock {
            magic: GRANFS_MAGIC,
            version: GRANFS_VERSION,
            block_size: BLOCK_SIZE,
            total_blocks,
            generation: 0,
            wal_start_block,
            wal_block_count,
            wal_head_seq: 0,
            checkpoint_a_block,
            checkpoint_b_block,
            checkpoint_max_blocks: cp_max,
            checkpoint_a_bytes: 0,
            checkpoint_b_bytes: 0,
            active_checkpoint: 1, // First checkpoint writes to slot 0 (A)
            compression_mode: opts.compression,
            checksum_mode: opts.checksum,
            flags: 0,
            data_start_block,
            num_alloc_groups: opts.alloc_groups.clamp(1, 64),
            root_ino: ROOT_INO,
            next_ino: ROOT_INO + 1,
            uuid,
            label,
            wal_epoch: 1,
            meta_root_block: 0,
            alloc_root_block: 0,
            snap_root_block: 0,
            meta_tree_height: 0,
            alloc_tree_height: 0,
            snap_tree_height: 0,
            node_size_shift: 0,
            active_snap_count: 0,
            live_inode_count: 0,
            free_blocks_hint: 0,
            last_snap_gen: 0,
            next_snap_id: 0,
            orphan_count: 0,
            ag_size_blocks: 0,
        };

        // Zero WAL ring head & tail blocks so no stale frames remain from previous formats.
        let zero_chunk = dev.alloc_buf(256 * BLOCK_SIZE_USIZE);
        let mut b = 0u64;
        while b < wal_block_count {
            let take = 256u64.min(wal_block_count - b);
            if take == 256 {
                dev.write_aligned((wal_start_block + b) * BLOCK_SIZE_U64, &zero_chunk)?;
            } else {
                let tail = dev.alloc_buf((take as usize) * BLOCK_SIZE_USIZE);
                dev.write_aligned((wal_start_block + b) * BLOCK_SIZE_U64, &tail)?;
            }
            b += take;
        }

        // Write initial checkpoint containing root directory (ino = 1).
        let root = Inode::new_dir(ROOT_INO, ROOT_INO, 0o755, 0, 0, 1);
        let cp = CheckpointData {
            next_ino: ROOT_INO + 1,
            inodes: vec![root],
            snapshots: Vec::new(),
        };
        let epoch0 = sb.wal_epoch;
        write_checkpoint(&dev, &mut sb, &cp, 0, epoch0)?;
        Ok(sb)
    }

    /// Read and validate Superblock Primary (block 0) with automatic fallback to Mirror (block 1).
    pub fn read_superblock(dev: &BlockDevice) -> FsResult<Superblock> {
        let b0 = dev.read_blocks(0, 1);
        let b1 = dev.read_blocks(1, 1);
        let sb0 = b0.ok().and_then(|buf| Superblock::decode(&buf).ok());
        let sb1 = b1.ok().and_then(|buf| Superblock::decode(&buf).ok());
        match (sb0, sb1) {
            (Some(a), Some(b)) => Ok(if a.generation >= b.generation { a } else { b }),
            (Some(a), None) => Ok(a),
            (None, Some(b)) => Ok(b),
            (None, None) => Err(FsError::Corrupt(
                "both primary and mirror GRANFS superblocks are invalid".into(),
            )),
        }
    }

    /// Mount an existing GRANFS filesystem from `dev`, loading the latest CoW checkpoint
    /// and replaying any uncheckpointed WAL frames for instant crash recovery.
    ///
    /// The image is treated as untrusted: the geometry is validated against the device before
    /// anything is read or allocated from it, every length/count is bounded, and every extent is
    /// checked to lie inside the data area before the allocator learns about it. A malformed image
    /// yields `Err(FsError::Corrupt)`, never a panic, hang or out-of-bounds write.
    pub fn mount(dev: Arc<BlockDevice>, opts: MountOptions) -> FsResult<Arc<Self>> {
        let sb = Self::read_superblock(&dev)?;
        if sb.version != GRANFS_VERSION {
            return Err(FsError::Corrupt(format!(
                "volume uses on-disk format v{} but this build needs v{GRANFS_VERSION} \
                 (WAL frame format changed); mount it with the older build, unmount cleanly, \
                 and re-create it",
                sb.version
            )));
        }
        sb.validate_geometry(dev.total_blocks())?;
        let cp = load_checkpoint(&dev, &sb)?;

        let allocator = Arc::new(ExtentAllocator::new(
            sb.data_start_block,
            sb.total_blocks,
            sb.num_alloc_groups,
        ));

        let compression = opts.compression_override.unwrap_or(sb.compression_mode);
        let checksum = sb.checksum_mode;

        let shards: [RwLock<FxHashMap<u64, Arc<RwLock<Inode>>>>; INODE_SHARDS] =
            std::array::from_fn(|_| RwLock::new(FxHashMap::default()));

        let mut max_ino = cp.next_ino.max(ROOT_INO + 1);
        for inode in cp.inodes {
            if inode.ino == 0 || inode.ino > MAX_REAL_INO {
                return Err(FsError::Corrupt(format!(
                    "inode number {} out of range",
                    inode.ino
                )));
            }
            max_ino = max_ino.max(inode.ino + 1);
            let shard = Self::shard_idx(inode.ino);
            shards[shard]
                .write()
                .insert(inode.ino, Arc::new(RwLock::new(inode)));
        }

        let mut snap_map = BTreeMap::new();
        let mut snap_by_id = FxHashMap::default();
        let mut max_snap_id = 1u64;
        for snap in cp.snapshots {
            if snap.id == 0 || snap.id > MAX_SNAPSHOT_ID || snap_by_id.contains_key(&snap.id) {
                return Err(FsError::Corrupt(format!(
                    "snapshot id {} invalid or duplicated",
                    snap.id
                )));
            }
            max_snap_id = max_snap_id.max(snap.id + 1);
            let arc = Arc::new(snap);
            snap_by_id.insert(arc.id, Arc::clone(&arc));
            snap_map.insert(arc.name.clone(), arc);
        }

        // Recover the strict prefix of WAL frames that follows the active checkpoint.
        let recovery = recover_records(
            &dev,
            &sb.uuid,
            sb.wal_start_block,
            sb.wal_block_count,
            sb.wal_head_seq,
            sb.wal_epoch,
        )?;
        let max_seq = recovery.max_seq;
        let wal_cursor = recovery.next_cursor;
        // Every mount starts a new ring epoch so nothing already in the ring can ever chain onto
        // frames written from now on.
        let epoch = recovery.max_epoch.max(sb.wal_epoch) + 1;
        let live_frames = recovery.frames;

        let replayed = recovery.records.len() as u64;
        for rec in recovery.records {
            Self::check_wal_record(&rec)?;
            Self::apply_wal_record_during_mount(
                &shards,
                &mut snap_map,
                &mut snap_by_id,
                &mut max_ino,
                &mut max_snap_id,
                rec,
            );
        }

        // Ensure root inode always exists.
        {
            let root_shard = &shards[Self::shard_idx(ROOT_INO)];
            if !root_shard.read().contains_key(&ROOT_INO) {
                root_shard.write().insert(
                    ROOT_INO,
                    Arc::new(RwLock::new(Inode::new_dir(
                        ROOT_INO, ROOT_INO, 0o755, 0, 0, 1,
                    ))),
                );
            }
        }

        // Orphans: inodes with no name left (crashed open-unlinked files, tmpfile()). They are
        // dropped *before* extent registration, so their blocks simply never become allocated.
        let mut orphans: Vec<u64> = Vec::new();
        if opts.reap_orphans {
            for shard in &shards {
                let mut map = shard.write();
                map.retain(|&ino, arc| {
                    let dead = ino != ROOT_INO && arc.read().nlink == 0;
                    if dead {
                        orphans.push(ino);
                    }
                    !dead
                });
            }
        }

        // Validate every extent, then rebuild exact allocator + CoW refcounts from all live
        // inodes and snapshots.
        for shard in &shards {
            for arc in shard.read().values() {
                validate_inode_extents(&sb, &arc.read())?;
            }
        }
        for snap in snap_map.values() {
            for (&key, inode) in snap.inodes.iter() {
                if key != inode.ino {
                    return Err(FsError::Corrupt("snapshot inode table is mis-keyed".into()));
                }
                validate_inode_extents(&sb, inode)?;
            }
        }
        let mut live_count = 0u64;
        for shard in &shards {
            let map = shard.read();
            live_count += map.len() as u64;
            for arc in map.values() {
                let guard = arc.read();
                if let InodeKind::Regular(FileContent::Extents(exts)) = &guard.kind {
                    for ext in exts.values() {
                        allocator
                            .register_existing_extent(ext.phys_block, ext.phys_blocks as u64)?;
                    }
                }
            }
        }
        for snap in snap_map.values() {
            for inode in snap.inodes.values() {
                if let InodeKind::Regular(FileContent::Extents(exts)) = &inode.kind {
                    for ext in exts.values() {
                        allocator
                            .register_existing_extent(ext.phys_block, ext.phys_blocks as u64)?;
                    }
                }
            }
        }
        let dir_parents = Self::compute_dir_parents(&shards);

        let wal = Arc::new(WalManager::new(
            Arc::clone(&dev),
            sb.uuid,
            epoch,
            sb.wal_start_block,
            sb.wal_block_count,
            max_seq,
            wal_cursor,
            live_frames,
            opts.sync_mode,
        ));

        let stats = FsStats::default();
        stats
            .wal_replayed_records
            .store(replayed, Ordering::Relaxed);

        let fs = Arc::new(Self {
            dev,
            sb: Mutex::new(sb),
            shards,
            allocator,
            wal,
            snapshots: RwLock::new(snap_map),
            snapshots_by_id: RwLock::new(snap_by_id),
            locks: Mutex::new(FxHashMap::default()),
            next_ino: AtomicU64::new(max_ino),
            next_snap_id: AtomicU64::new(max_snap_id),
            inode_count: AtomicU64::new(live_count),
            compression,
            checksum,
            sync_mode: opts.sync_mode,
            enable_discard: opts.enable_discard,
            checkpoint_lock: Mutex::new(()),
            checkpoint_quiesce: RwLock::new(()),
            write_locks: (0..WRITE_LOCK_STRIPES).map(|_| Mutex::new(())).collect(),
            cp_latch: AtomicI32::new(0),
            cp_last_attempt: Mutex::new(None),
            pins: (0..INODE_SHARDS)
                .map(|_| Mutex::new(FxHashMap::default()))
                .collect(),
            dir_parents: RwLock::new(dir_parents),
            rename_mutex: Mutex::new(()),
            unmounted: AtomicBool::new(false),
            ckpt_signal: Arc::new(CkptSignal::default()),
            ckpt_worker: Mutex::new(None),
            stats,
        });

        // Make the orphan cleanup durable: DeleteInode records are logged and synced, so the
        // reclaimed blocks cannot reappear as allocated (or leak) after another crash.
        if !orphans.is_empty() {
            let recs: Vec<WalRecord> = orphans
                .iter()
                .map(|&ino| WalRecord::DeleteInode { ino })
                .collect();
            fs.wal.buffer_batch(&recs);
            let seq = fs.wal.current_seq();
            fs.wal.sync_to(seq)?;
            fs.stats
                .orphans_reaped
                .fetch_add(orphans.len() as u64, Ordering::Relaxed);
        }

        if opts.reap_orphans {
            let weak = Arc::downgrade(&fs);
            let sig = Arc::clone(&fs.ckpt_signal);
            if let Ok(handle) = std::thread::Builder::new()
                .name("granfs-ckpt".to_string())
                .spawn(move || {
                    loop {
                        {
                            let mut st = sig.state.lock();
                            while !st.requested && !st.stop {
                                sig.cv.wait(&mut st);
                            }
                            if st.stop {
                                break;
                            }
                            st.requested = false;
                        }
                        let Some(fs_arc) = weak.upgrade() else {
                            break;
                        };
                        if fs_arc.unmounted.load(Ordering::Acquire) {
                            break;
                        }
                        let mut attempt = true;
                        if fs_arc.cp_latch.load(Ordering::Acquire) != 0 {
                            let mut last = fs_arc.cp_last_attempt.lock();
                            if matches!(*last, Some(t) if t.elapsed() < CHECKPOINT_RETRY_INTERVAL) {
                                attempt = false;
                            } else {
                                *last = Some(Instant::now());
                            }
                        }
                        if attempt && fs_arc.wal.should_checkpoint() {
                            let _ = fs_arc.checkpoint();
                        }
                        drop(fs_arc);
                    }
                })
            {
                *fs.ckpt_worker.lock() = Some(handle);
            }
        }
        Ok(fs)
    }

    /// Map every directory inode to the directory that contains it.
    fn compute_dir_parents(
        shards: &[RwLock<FxHashMap<u64, Arc<RwLock<Inode>>>>; INODE_SHARDS],
    ) -> FxHashMap<u64, u64> {
        let mut parents = FxHashMap::default();
        for shard in shards {
            for (&ino, arc) in shard.read().iter() {
                let g = arc.read();
                let InodeKind::Directory(d) = &g.kind else {
                    continue;
                };
                for (_, child) in d.iter() {
                    if child == ino {
                        continue; // corrupt self-entry; never recorded
                    }
                    let is_dir = shards[Self::shard_idx(child)]
                        .read()
                        .get(&child)
                        .map(|c| c.read().is_dir())
                        .unwrap_or(false);
                    if is_dir {
                        parents.insert(child, ino);
                    }
                }
            }
        }
        parents
    }

    /// Reject WAL records whose identifiers cannot be represented (so replay never overflows or
    /// installs an inode/snapshot id the rest of the code cannot handle).
    fn check_wal_record(rec: &WalRecord) -> FsResult<()> {
        let bad = |m: &str| Err(FsError::Corrupt(format!("WAL record rejected: {m}")));
        match rec {
            WalRecord::CreateInode { inode } if inode.ino == 0 || inode.ino > MAX_REAL_INO => {
                bad("inode number out of range")
            }
            WalRecord::SaveSnapshot { snapshot }
                if snapshot.id == 0
                    || snapshot.id > MAX_SNAPSHOT_ID
                    || snapshot.inodes.keys().any(|&i| i == 0 || i > MAX_REAL_INO) =>
            {
                bad("snapshot id or inode number out of range")
            }
            WalRecord::CreateSnapshot { id, .. } if *id == 0 || *id > MAX_SNAPSHOT_ID => {
                bad("snapshot id out of range")
            }
            _ => Ok(()),
        }
    }

    fn apply_wal_record_during_mount(
        shards: &[RwLock<FxHashMap<u64, Arc<RwLock<Inode>>>>; INODE_SHARDS],
        snap_map: &mut BTreeMap<String, Arc<Snapshot>>,
        snap_by_id: &mut FxHashMap<u64, Arc<Snapshot>>,
        max_ino: &mut u64,
        max_snap_id: &mut u64,
        rec: WalRecord,
    ) {
        match rec {
            WalRecord::CreateInode { inode } => {
                *max_ino = (*max_ino).max(inode.ino + 1);
                let s = Self::shard_idx(inode.ino);
                shards[s]
                    .write()
                    .insert(inode.ino, Arc::new(RwLock::new(inode)));
            }
            WalRecord::DeleteInode { ino } => {
                let s = Self::shard_idx(ino);
                shards[s].write().remove(&ino);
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
                let s = Self::shard_idx(ino);
                if let Some(arc) = shards[s].read().get(&ino).cloned() {
                    let mut g = arc.write();
                    g.mode = mode;
                    g.uid = uid;
                    g.gid = gid;
                    g.nlink = nlink;
                    g.size = size;
                    g.atime = atime;
                    g.mtime = mtime;
                    g.ctime = ctime;
                }
            }
            WalRecord::DirInsert {
                dir_ino,
                name,
                child_ino,
                dir_mtime,
            } => {
                let s = Self::shard_idx(dir_ino);
                if let Some(arc) = shards[s].read().get(&dir_ino).cloned() {
                    let mut g = arc.write();
                    if let InodeKind::Directory(dir) = &mut g.kind {
                        dir.insert(&name, child_ino);
                        g.mtime = dir_mtime;
                        g.ctime = dir_mtime;
                    }
                }
            }
            WalRecord::DirRemove {
                dir_ino,
                name,
                dir_mtime,
            } => {
                let s = Self::shard_idx(dir_ino);
                if let Some(arc) = shards[s].read().get(&dir_ino).cloned() {
                    let mut g = arc.write();
                    if let InodeKind::Directory(dir) = &mut g.kind {
                        dir.remove(&name);
                        g.mtime = dir_mtime;
                        g.ctime = dir_mtime;
                    }
                }
            }
            WalRecord::SetInlineData {
                ino,
                data,
                size,
                mtime,
            } => {
                let s = Self::shard_idx(ino);
                if let Some(arc) = shards[s].read().get(&ino).cloned() {
                    let mut g = arc.write();
                    g.kind = InodeKind::Regular(FileContent::Inline(data));
                    g.size = size;
                    g.mtime = mtime;
                    g.ctime = mtime;
                }
            }
            WalRecord::ReplaceExtents {
                ino,
                range_start,
                range_end,
                new_extents,
                size,
                mtime,
            } => {
                let s = Self::shard_idx(ino);
                if let Some(arc) = shards[s].read().get(&ino).cloned() {
                    let mut g = arc.write();
                    if !matches!(g.kind, InodeKind::Regular(FileContent::Extents(_))) {
                        g.kind = InodeKind::Regular(FileContent::Extents(BTreeMap::new()));
                    }
                    if let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind {
                        let _ =
                            Self::splice_extents_in_map(map, range_start, range_end, new_extents);
                    }
                    g.extent_gen = g.extent_gen.wrapping_add(1);
                    g.size = size;
                    g.mtime = mtime;
                    g.ctime = mtime;
                }
            }
            WalRecord::SetXattr {
                ino,
                name,
                value,
                ctime,
            } => {
                let s = Self::shard_idx(ino);
                if let Some(arc) = shards[s].read().get(&ino).cloned() {
                    let mut g = arc.write();
                    let map = g
                        .xattrs
                        .get_or_insert_with(|| Box::new(FxHashMap::default()));
                    map.insert(name.into_boxed_slice(), value.into_boxed_slice());
                    g.ctime = ctime;
                }
            }
            WalRecord::RemoveXattr { ino, name, ctime } => {
                let s = Self::shard_idx(ino);
                if let Some(arc) = shards[s].read().get(&ino).cloned() {
                    let mut g = arc.write();
                    if let Some(map) = &mut g.xattrs {
                        map.remove(name.as_slice());
                    }
                    g.ctime = ctime;
                }
            }
            WalRecord::SaveSnapshot { snapshot } => {
                *max_snap_id = (*max_snap_id).max(snapshot.id + 1);
                let arc = Arc::new(snapshot);
                snap_by_id.insert(arc.id, Arc::clone(&arc));
                snap_map.insert(arc.name.clone(), arc);
            }
            WalRecord::CreateSnapshot {
                id,
                name,
                created_at,
            } => {
                *max_snap_id = (*max_snap_id).max(id + 1);
                // The replayed namespace at this point of the log is exactly the namespace the
                // snapshot captured. If the checkpoint already contains it, this is a no-op.
                if !snap_by_id.contains_key(&id) && !snap_map.contains_key(&name) {
                    let mut inodes = FxHashMap::default();
                    for shard in shards.iter() {
                        for (&ino, arc) in shard.read().iter() {
                            inodes.insert(ino, arc.read().clone());
                        }
                    }
                    let arc = Arc::new(Snapshot {
                        id,
                        name: name.clone(),
                        created_at,
                        root_ino: ROOT_INO,
                        inodes,
                    });
                    snap_by_id.insert(id, Arc::clone(&arc));
                    snap_map.insert(name, arc);
                }
            }
            WalRecord::DeleteSnapshot { name } => {
                if let Some(old) = snap_map.remove(&name) {
                    snap_by_id.remove(&old.id);
                }
            }
            WalRecord::UpdateBlockCrcs {
                ino,
                logical_offset,
                crcs,
                mtime,
            } => {
                let s = Self::shard_idx(ino);
                if let Some(arc) = shards[s].read().get(&ino).cloned() {
                    let mut g = arc.write();
                    if let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind {
                        if let Some((_, ext)) = map.range_mut(..=logical_offset).next_back() {
                            if !ext.compressed
                                && logical_offset >= ext.logical_offset
                                && logical_offset < ext.logical_offset + ext.logical_len as u64
                            {
                                let start_blk = ((logical_offset - ext.logical_offset)
                                    / BLOCK_SIZE_U64)
                                    as usize;
                                for (i, &c) in crcs.iter().enumerate() {
                                    if let Some(slot) = ext.block_crcs.get_mut(start_blk + i) {
                                        *slot = c;
                                    }
                                }
                            }
                        }
                    }
                    g.extent_gen = g.extent_gen.wrapping_add(1);
                    g.mtime = mtime;
                    g.ctime = mtime;
                }
            }
        }
    }

    #[inline]
    fn shard_idx(ino: u64) -> usize {
        ((ino.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize & (INODE_SHARDS - 1)
    }

    #[inline]
    fn get_inode(&self, ino: u64) -> FsResult<Arc<RwLock<Inode>>> {
        let shard = self.shards[Self::shard_idx(ino)].read();
        shard.get(&ino).cloned().ok_or(FsError::NotFound)
    }

    #[inline]
    fn insert_inode(&self, inode: Inode) -> Arc<RwLock<Inode>> {
        let ino = inode.ino;
        let arc = Arc::new(RwLock::new(inode));
        self.shards[Self::shard_idx(ino)]
            .write()
            .insert(ino, Arc::clone(&arc));
        self.inode_count.fetch_add(1, Ordering::Relaxed);
        arc
    }

    /// Hand out the next inode number; fails (instead of wrapping) once the number space that
    /// snapshot views can encode is used up.
    fn alloc_ino(&self) -> FsResult<u64> {
        let ino = self.next_ino.fetch_add(1, Ordering::Relaxed);
        if ino > MAX_REAL_INO {
            self.next_ino.store(MAX_REAL_INO + 1, Ordering::Relaxed);
            return Err(FsError::NoSpace);
        }
        Ok(ino)
    }

    pub fn superblock(&self) -> Superblock {
        self.sb.lock().clone()
    }

    pub fn compression_mode(&self) -> CompressionMode {
        self.compression
    }

    pub fn checksum_mode(&self) -> ChecksumMode {
        self.checksum
    }

    /// Perform a consistent CoW checkpoint to disk and advance `wal_head_seq`.
    ///
    /// On failure (typically `ENOSPC`: the metadata no longer fits its checkpoint slot) the error
    /// is returned *and* latched: further mutations are refused until a checkpoint succeeds again,
    /// so history that can no longer be checkpointed cannot keep piling into the WAL.
    pub fn checkpoint(&self) -> FsResult<()> {
        let _cp_guard = self.checkpoint_lock.lock();

        // Brief quiesce only to capture an atomic in-memory snapshot of metadata + WAL seq.
        self.wal.set_checkpoint_phase(CKPT_PENDING);
        let (cp_data, wal_seq) = {
            let _q = self.checkpoint_quiesce.write();
            self.capture_checkpoint()
        };
        self.persist_checkpoint(cp_data, wal_seq)
    }

    /// Capture metadata + WAL sequence. Caller must hold `checkpoint_quiesce` for writing.
    fn capture_checkpoint(&self) -> (CheckpointData, u64) {
        let mut inodes = Vec::with_capacity(self.inode_count.load(Ordering::Relaxed) as usize);
        for shard in &self.shards {
            let map = shard.read();
            for arc in map.values() {
                inodes.push(arc.read().clone());
            }
        }
        let snapshots: Vec<Snapshot> = self
            .snapshots
            .read()
            .values()
            .map(|s| (**s).clone())
            .collect();
        let next_ino = self.next_ino.load(Ordering::Relaxed);
        let wal_seq = self.wal.current_seq();
        (
            CheckpointData {
                next_ino,
                inodes,
                snapshots,
            },
            wal_seq,
        )
    }

    /// Write a captured checkpoint; on success reclaim WAL frames and deferred block frees that
    /// it covers. Caller must hold `checkpoint_lock`.
    fn persist_checkpoint(&self, cp_data: CheckpointData, wal_seq: u64) -> FsResult<()> {
        self.wal.set_checkpoint_phase(CKPT_PERSISTING);
        let res = {
            let mut sb_guard = self.sb.lock();
            write_checkpoint(
                &self.dev,
                &mut sb_guard,
                &cp_data,
                wal_seq,
                self.wal.epoch(),
            )
        };
        self.wal.set_checkpoint_phase(CKPT_NONE);
        match res {
            Ok(()) => {
                self.wal.mark_checkpointed(wal_seq);
                self.reap_deferred(wal_seq);
                self.cp_latch.store(0, Ordering::Release);
                self.stats.checkpoints.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(e) => {
                self.cp_latch.store(Self::errno_of(&e), Ordering::Release);
                Err(e)
            }
        }
    }

    fn errno_of(e: &FsError) -> i32 {
        match e.to_errno() {
            0 => libc::EIO,
            n => n,
        }
    }

    fn latched_error(errno: i32) -> FsError {
        if errno == libc::ENOSPC {
            FsError::NoSpace
        } else {
            FsError::Io(granfs_io::IoError::Os(std::io::Error::from_raw_os_error(
                errno,
            )))
        }
    }

    /// Fail fast if a previous checkpoint failed and a (rate-limited) retry does not succeed.
    fn check_cp_latch(&self) -> FsResult<()> {
        let errno = self.cp_latch.load(Ordering::Acquire);
        if errno == 0 {
            return Ok(());
        }
        {
            let mut last = self.cp_last_attempt.lock();
            if let Some(t) = *last {
                if t.elapsed() < CHECKPOINT_RETRY_INTERVAL {
                    return Err(Self::latched_error(errno));
                }
            }
            *last = Some(Instant::now());
        }
        self.checkpoint()
    }

    /// Entry gate for every space-consuming mutation: refuses (without touching any state) when
    /// the checkpoint latch is set, otherwise returns the quiesce read guard.
    #[inline]
    fn begin_mutation(&self) -> FsResult<parking_lot::RwLockReadGuard<'_, ()>> {
        self.check_cp_latch()?;
        Ok(self.checkpoint_quiesce.read())
    }

    /// Per-inode serialization of extent-mutating operations.
    #[inline]
    fn write_lock(&self, ino: u64) -> parking_lot::MutexGuard<'_, ()> {
        self.write_locks
            [(ino.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize % WRITE_LOCK_STRIPES]
            .lock()
    }

    /// Release the checkpoint quiesce read-guard by value BEFORE checking whether to checkpoint.
    /// Consuming `q_guard` makes read-to-write lock-upgrade deadlocks impossible at compile time!
    ///
    /// A failed automatic checkpoint is latched (see `checkpoint`) and surfaces to the *next*
    /// mutation as `ENOSPC`/`EIO` rather than being logged and forgotten.
    ///
    /// Group-commit backpressure (`auto_flush`) also runs here, *after* the quiesce guard is
    /// released, so a writer waiting for ring space can never block the checkpoint that would free it.
    /// A flush failure is returned to the caller; the records stay queued for the next flush.
    #[inline]
    fn finish_mutation(&self, q_guard: parking_lot::RwLockReadGuard<'_, ()>) -> FsResult<()> {
        drop(q_guard);
        self.reap_deferred(self.wal.durable_seq());
        let mut flushed = self.wal.auto_flush();
        // The ring is full of frames no checkpoint covers yet: checkpoint now (we hold no locks)
        // to reclaim it, then flush again. Other writers may refill the ring in between, so retry a
        // few times; a checkpoint that cannot be written ends the loop and the error is reported.
        for _ in 0..8 {
            if !matches!(flushed, Err(FsError::NoSpace)) || self.checkpoint().is_err() {
                break;
            }
            flushed = self.wal.auto_flush();
        }
        if self.wal.should_checkpoint() {
            if self.ckpt_worker.lock().is_some() {
                let mut st = self.ckpt_signal.state.lock();
                if !st.requested && !st.stop {
                    st.requested = true;
                    self.ckpt_signal.cv.notify_one();
                }
            } else {
                let mut attempt = true;
                if self.cp_latch.load(Ordering::Acquire) != 0 {
                    let mut last = self.cp_last_attempt.lock();
                    if matches!(*last, Some(t) if t.elapsed() < CHECKPOINT_RETRY_INTERVAL) {
                        attempt = false;
                    } else {
                        *last = Some(Instant::now());
                    }
                }
                if attempt {
                    if let Some(_guard) = self.checkpoint_lock.try_lock() {
                        drop(_guard);
                        let _ = self.checkpoint(); // failure is latched inside
                    }
                }
            }
        }
        flushed
    }

    /// Stage WAL records and hand blocks freed by the operation to the deferred-free queue (they
    /// only become reusable once these records are durable). Pure bookkeeping, no I/O: the actual
    /// group-commit flush happens in `finish_mutation`, outside the quiesce lock.
    fn log(&self, recs: &[WalRecord], to_free: Vec<(u64, u64)>) -> FsResult<()> {
        let seq = self.wal.buffer_batch(recs);
        self.free_physical_ranges(to_free, seq);
        Ok(())
    }

    /// Allocate contiguous blocks; if space is only tied up in not-yet-durable frees, make them
    /// durable and retry once.
    fn alloc_blocks(&self, hint: u64, count: u64) -> FsResult<u64> {
        match self.allocator.alloc_contiguous(hint, count) {
            Err(FsError::NoSpace) if self.allocator.deferred_blocks() > 0 => {
                // We hold the quiesce lock here, so we must not wait for a checkpoint to capture.
                let seq = self.wal.current_seq();
                self.wal.sync_to_with(seq, false)?;
                self.reap_deferred(self.wal.durable_seq());
                self.allocator.alloc_contiguous(hint, count)
            }
            r => r,
        }
    }

    /// Return every deferred free covered by `durable_seq` to the allocator.
    fn reap_deferred(&self, durable_seq: u64) {
        if self.allocator.deferred_blocks() == 0 {
            return;
        }
        let released = self.allocator.release_deferred(durable_seq);
        if self.enable_discard {
            for (fb, fc) in released {
                self.dev.discard(fb, fc);
            }
        }
    }

    fn stop_checkpoint_worker(&self) {
        {
            let mut st = self.ckpt_signal.state.lock();
            st.stop = true;
            self.ckpt_signal.cv.notify_all();
        }
        if let Some(handle) = self.ckpt_worker.lock().take() {
            // Guard against self-join if Drop runs on the background checkpointer thread itself
            // right after dropping its upgraded Arc<GranFs>.
            if std::thread::current().id() != handle.thread().id() {
                let _ = handle.join();
            }
        }
    }

    /// Flush WAL, write a clean final checkpoint, and flush storage before unmounting.
    pub fn unmount(&self) -> FsResult<()> {
        if self.unmounted.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        self.stop_checkpoint_worker();
        let res = (|| -> FsResult<()> {
            self.reclaim_all_orphans()?;
            self.wal.flush_batch(true)?;
            self.checkpoint()?;
            self.dev.fdatasync()?;
            Ok(())
        })();
        if res.is_err() {
            // A failed unmount must not turn a retry into a silent success.
            self.unmounted.store(false, Ordering::SeqCst);
        }
        res
    }

    fn format_stats_text(&self) -> Vec<u8> {
        let sb = self.sb.lock();
        let free = self.allocator.free_blocks();
        let total = self.allocator.total_data_blocks();
        let used = total.saturating_sub(free);
        let text = format!(
            "GRANFS (Granola Filesystem) v{}\n\
             Label: {}\n\
             Generation: {}\n\
             Compression: {:?}\n\
             Checksum: {:?}\n\
             SyncMode: {:?}\n\
             DirectIO: {}\n\
             DataBlocks: {} used / {} total ({} free)\n\
             LiveInodes: {}\n\
             Snapshots: {}\n\
             Reads: {} ({} bytes, {} inline)\n\
             Writes: {} ({} bytes, {} inline)\n\
             CompressedExtents: {} ({} bytes saved)\n\
             Reflinks: {}\n\
             WalCommits: {}\n\
             Checkpoints: {}\n\
             WalReplayedOnMount: {}\n",
            sb.version,
            sb.label_str(),
            sb.generation,
            self.compression,
            self.checksum,
            self.sync_mode,
            self.dev.is_direct_io(),
            used,
            total,
            free,
            self.inode_count.load(Ordering::Relaxed),
            self.snapshots.read().len(),
            self.stats.reads.load(Ordering::Relaxed),
            self.stats.bytes_read.load(Ordering::Relaxed),
            self.stats.inline_reads.load(Ordering::Relaxed),
            self.stats.writes.load(Ordering::Relaxed),
            self.stats.bytes_written.load(Ordering::Relaxed),
            self.stats.inline_writes.load(Ordering::Relaxed),
            self.stats.extents_compressed.load(Ordering::Relaxed),
            self.stats.bytes_saved_compression.load(Ordering::Relaxed),
            self.stats.reflinks.load(Ordering::Relaxed),
            self.wal.commits_count.load(Ordering::Relaxed),
            self.stats.checkpoints.load(Ordering::Relaxed),
            self.stats.wal_replayed_records.load(Ordering::Relaxed),
        );
        text.into_bytes()
    }

    fn virtual_attr(&self, ino: u64) -> FsResult<FileAttr> {
        let now = Timestamp::now();
        match ino {
            VIRTUAL_GRANFS_DIR_INO | VIRTUAL_SNAPSHOTS_DIR_INO => Ok(FileAttr {
                ino,
                generation: 1,
                size: 0,
                blocks: 0,
                atime: now,
                mtime: now,
                ctime: now,
                btime: now,
                mode: libc::S_IFDIR | 0o555,
                nlink: 2,
                uid: 0,
                gid: 0,
                rdev: 0,
                blksize: BLOCK_SIZE,
            }),
            VIRTUAL_STATS_INO => {
                let len = self.format_stats_text().len() as u64;
                Ok(FileAttr {
                    ino,
                    generation: 1,
                    size: len,
                    blocks: len.div_ceil(512),
                    atime: now,
                    mtime: now,
                    ctime: now,
                    btime: now,
                    mode: libc::S_IFREG | 0o444,
                    nlink: 1,
                    uid: 0,
                    gid: 0,
                    rdev: 0,
                    blksize: BLOCK_SIZE,
                })
            }
            VIRTUAL_CTL_INO => Ok(FileAttr {
                ino,
                generation: 1,
                size: 0,
                blocks: 0,
                atime: now,
                mtime: now,
                ctime: now,
                btime: now,
                mode: libc::S_IFREG | 0o600,
                nlink: 1,
                uid: 0,
                gid: 0,
                rdev: 0,
                blksize: BLOCK_SIZE,
            }),
            _ => {
                if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
                    let snap = self
                        .snapshots_by_id
                        .read()
                        .get(&snap_id)
                        .cloned()
                        .ok_or(FsError::NotFound)?;
                    let inode = snap.inodes.get(&orig_ino).ok_or(FsError::NotFound)?;
                    let mut attr = FileAttr::from_inode(inode);
                    attr.ino = ino;
                    // Strip write bits on read-only snapshots.
                    attr.mode &= !0o222;
                    return Ok(attr);
                }
                Err(FsError::NotFound)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Core POSIX Metadata Operations
    // -------------------------------------------------------------------------

    pub fn lookup(&self, parent: u64, name: &[u8]) -> FsResult<FileAttr> {
        if name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        // Handle virtual `.granfs` control hierarchy.
        if parent == ROOT_INO && name == b".granfs" {
            return self.virtual_attr(VIRTUAL_GRANFS_DIR_INO);
        }
        if parent == VIRTUAL_GRANFS_DIR_INO {
            return match name {
                b"stats" => self.virtual_attr(VIRTUAL_STATS_INO),
                b"snapshots" => self.virtual_attr(VIRTUAL_SNAPSHOTS_DIR_INO),
                b"ctl" => self.virtual_attr(VIRTUAL_CTL_INO),
                _ => Err(FsError::NotFound),
            };
        }
        if parent == VIRTUAL_SNAPSHOTS_DIR_INO {
            let sname = std::str::from_utf8(name).map_err(|_| FsError::NotFound)?;
            let snap = self
                .snapshots
                .read()
                .get(sname)
                .cloned()
                .ok_or(FsError::NotFound)?;
            return self.virtual_attr(encode_snap_ino(snap.id, snap.root_ino));
        }
        if let Some((snap_id, orig_parent)) = decode_snap_ino(parent) {
            let snap = self
                .snapshots_by_id
                .read()
                .get(&snap_id)
                .cloned()
                .ok_or(FsError::NotFound)?;
            let dir_inode = snap.inodes.get(&orig_parent).ok_or(FsError::NotFound)?;
            let InodeKind::Directory(dir) = &dir_inode.kind else {
                return Err(FsError::NotDir);
            };
            let child_orig = dir.get(name).ok_or(FsError::NotFound)?;
            return self.virtual_attr(encode_snap_ino(snap_id, child_orig));
        }

        let parent_arc = self.get_inode(parent)?;
        let child_ino = {
            let pg = parent_arc.read();
            let InodeKind::Directory(dir) = &pg.kind else {
                return Err(FsError::NotDir);
            };
            dir.get(name).ok_or(FsError::NotFound)?
        };
        let child_arc = self.get_inode(child_ino)?;
        let cg = child_arc.read();
        Ok(FileAttr::from_inode(&cg))
    }

    pub fn getattr(&self, ino: u64) -> FsResult<FileAttr> {
        if is_virtual_ino(ino) {
            return self.virtual_attr(ino);
        }
        let arc = self.get_inode(ino)?;
        let g = arc.read();
        Ok(FileAttr::from_inode(&g))
    }

    pub fn setattr(&self, ino: u64, req: SetAttrReq) -> FsResult<FileAttr> {
        if ino == VIRTUAL_CTL_INO {
            return self.virtual_attr(VIRTUAL_CTL_INO);
        }
        if is_virtual_ino(ino) {
            return Err(FsError::ReadOnly);
        }
        let q = self.begin_mutation()?;
        let arc = self.get_inode(ino)?;
        let _wl = req.size.map(|_| self.write_lock(ino));
        let now = Timestamp::now();
        let mut to_free = Vec::new();
        let mut wal_recs = Vec::with_capacity(2);

        let attr = {
            let mut g = arc.write();
            if g.reclaimed {
                return Err(FsError::NotFound);
            }
            // Resize first: it is the only step that can fail (ENOSPC/EIO), and it leaves the inode
            // completely untouched when it does. Nothing below can fail.
            if let Some(new_size) = req.size {
                if !g.is_reg() {
                    return Err(FsError::IsDir);
                }
                if new_size != g.size {
                    self.truncate_locked(&mut g, new_size, now, &mut to_free, &mut wal_recs)?;
                }
            }
            if let Some(m) = req.mode {
                g.mode = (g.mode & libc::S_IFMT) | (m & 0o7777);
            }
            if let Some(u) = req.uid {
                g.uid = u;
            }
            if let Some(gid) = req.gid {
                g.gid = gid;
            }
            if let Some(at) = req.atime {
                g.atime = at;
            }
            if let Some(mt) = req.mtime {
                g.mtime = mt;
            }
            g.ctime = req.ctime.unwrap_or(now);

            wal_recs.push(WalRecord::UpdateAttr {
                ino: g.ino,
                mode: g.mode,
                uid: g.uid,
                gid: g.gid,
                nlink: g.nlink,
                size: g.size,
                atime: g.atime,
                mtime: g.mtime,
                ctime: g.ctime,
            });
            FileAttr::from_inode(&g)
        };

        self.log(&wal_recs, to_free)?;
        drop(_wl);
        self.finish_mutation(q)?;
        Ok(attr)
    }

    /// Release extents that were allocated for an operation that then failed. They were never
    /// referenced by any metadata, so they go straight back to the allocator.
    fn discard_extents(&self, exts: &[Extent]) {
        for e in exts {
            // Blocks we allocated ourselves are always in range; there is nothing to do on error.
            let _ = self.allocator.dec_ref(e.phys_block, e.phys_blocks as u64);
        }
    }

    /// Widen `[start, end)` so that it never cuts through an LZ4-compressed extent.
    fn widen_for_compressed(
        map: &BTreeMap<u64, Extent>,
        mut start: u64,
        mut end: u64,
    ) -> (u64, u64) {
        if let Some(e) = Self::find_extent_covering(map, start) {
            if e.compressed && e.logical_offset < start {
                start = e.logical_offset;
            }
        }
        if end > start {
            if let Some(e) = Self::find_extent_covering(map, end - 1) {
                let ee = e.logical_offset + e.logical_len as u64;
                if e.compressed && ee > end {
                    end = ee;
                }
            }
        }
        (start, end)
    }

    /// Read `[start, end)` out of `map` (holes read as zeros).
    fn read_range_from_map(
        &self,
        map: &BTreeMap<u64, Extent>,
        start: u64,
        end: u64,
    ) -> FsResult<Vec<u8>> {
        let mut buf = vec![0u8; (end - start) as usize];
        let mut exts: Vec<&Extent> = Vec::new();
        if let Some(e) = Self::find_extent_covering(map, start) {
            exts.push(e);
        }
        for (_, e) in map.range((start + 1)..end) {
            exts.push(e);
        }
        for e in exts {
            let s = start.max(e.logical_offset);
            let t = end.min(e.logical_offset + e.logical_len as u64);
            if s < t {
                self.read_from_extent(e, s, &mut buf[(s - start) as usize..(t - start) as usize])?;
            }
        }
        Ok(buf)
    }

    /// After widening a splice range around compressed extents, re-emit the bytes that lie inside
    /// the widened range but outside the original one as fresh extents (appended to `out`).
    /// Without this, the surviving prefix/suffix of a compressed extent would be freed with it.
    fn reemit_surviving(
        &self,
        ino: u64,
        map: &BTreeMap<u64, Extent>,
        orig: (u64, u64),
        wide: (u64, u64),
        out: &mut Vec<Extent>,
    ) -> FsResult<()> {
        for (a, b) in [(wide.0, orig.0), (orig.1, wide.1)] {
            if a < b {
                let data = self.read_range_from_map(map, a, b)?;
                self.write_chunked_extents_into(ino, a, &data, out)?;
            }
        }
        Ok(())
    }

    /// Resize a regular file. All fallible work (allocation, I/O) happens before the inode is
    /// modified; on error every newly allocated block is released and `inode` is unchanged.
    fn truncate_locked(
        &self,
        inode: &mut Inode,
        new_size: u64,
        now: Timestamp,
        to_free: &mut Vec<(u64, u64)>,
        wal_recs: &mut Vec<WalRecord>,
    ) -> FsResult<()> {
        let old_size = inode.size;
        let ino = inode.ino;

        match &mut inode.kind {
            InodeKind::Regular(FileContent::Inline(data)) => {
                if new_size as usize <= INLINE_MAX_SIZE {
                    data.resize(new_size as usize, 0);
                    wal_recs.push(WalRecord::SetInlineData {
                        ino,
                        data: data.clone(),
                        size: new_size,
                        mtime: now,
                    });
                } else {
                    // Sparse extension beyond inline size: promote current inline bytes if non-empty.
                    let mut map = BTreeMap::new();
                    let mut new_exts = Vec::new();
                    if !data.is_empty() {
                        let ext = self.write_new_extent(ino, 0, data)?;
                        new_exts.push(ext.clone());
                        map.insert(0, ext);
                    }
                    inode.kind = InodeKind::Regular(FileContent::Extents(map));
                    wal_recs.push(WalRecord::ReplaceExtents {
                        ino,
                        range_start: 0,
                        range_end: u64::MAX,
                        new_extents: new_exts,
                        size: new_size,
                        mtime: now,
                    });
                }
            }
            InodeKind::Regular(FileContent::Extents(map)) => {
                if new_size < old_size {
                    let cut_block = align_up(new_size as usize, BLOCK_SIZE_USIZE) as u64;
                    let tail_rem = (new_size % BLOCK_SIZE_U64) as usize;
                    let blk_off = align_down(new_size, BLOCK_SIZE_U64);
                    let mut replacement: Vec<Extent> = Vec::new();

                    let built: FsResult<(u64, u64)> = (|| {
                        // If `new_size` falls strictly inside a block, rewrite that block with its tail zeroed.
                        let mut replace_from = cut_block;
                        if tail_rem != 0 {
                            if let Some(ext) = Self::find_extent_covering(map, blk_off) {
                                let mut blk_data = vec![0u8; BLOCK_SIZE_USIZE];
                                self.read_from_extent(ext, blk_off, &mut blk_data)?;
                                blk_data[tail_rem..].fill(0);
                                replacement.push(self.write_new_extent(ino, blk_off, &blk_data)?);
                                replace_from = blk_off;
                            }
                        }
                        // Never cut through an LZ4 extent: keep what survives of it.
                        let (wide_start, _) =
                            Self::widen_for_compressed(map, replace_from, u64::MAX);
                        if wide_start < replace_from {
                            self.reemit_surviving(
                                ino,
                                map,
                                (replace_from, u64::MAX),
                                (wide_start, u64::MAX),
                                &mut replacement,
                            )?;
                        }
                        Ok((wide_start, u64::MAX))
                    })();
                    let (range_start, range_end) = match built {
                        Ok(r) => r,
                        Err(e) => {
                            self.discard_extents(&replacement);
                            return Err(e);
                        }
                    };

                    let freed = Self::splice_extents_in_map(
                        map,
                        range_start,
                        range_end,
                        replacement.clone(),
                    );
                    to_free.extend(freed);
                    wal_recs.push(WalRecord::ReplaceExtents {
                        ino,
                        range_start,
                        range_end,
                        new_extents: replacement,
                        size: new_size,
                        mtime: now,
                    });
                }
            }
            _ => {}
        }
        inode.extent_gen = inode.extent_gen.wrapping_add(1);
        inode.size = new_size;
        inode.mtime = now;
        inode.ctime = now;
        Ok(())
    }

    pub fn create_file(
        &self,
        parent: u64,
        name: &[u8],
        mode: u32,
        uid: u32,
        gid: u32,
    ) -> FsResult<FileAttr> {
        if is_virtual_ino(parent) {
            return Err(FsError::ReadOnly);
        }
        if name.is_empty() || name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let q = self.begin_mutation()?;
        let parent_arc = self.get_inode(parent)?;
        let ino = self.alloc_ino()?;
        let inode = Inode::new_regular(ino, mode, uid, gid, 1);
        let attr = FileAttr::from_inode(&inode);
        let now = inode.mtime;

        {
            let mut pg = parent_arc.write();
            let InodeKind::Directory(dir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if dir.get(name).is_some() {
                return Err(FsError::AlreadyExists);
            }
            self.insert_inode(inode.clone());
            dir.insert(name, ino);
            pg.mtime = now;
            pg.ctime = now;
        }

        self.log(
            &[
                WalRecord::CreateInode { inode },
                WalRecord::DirInsert {
                    dir_ino: parent,
                    name: name.to_vec(),
                    child_ino: ino,
                    dir_mtime: now,
                },
            ],
            Vec::new(),
        )?;
        self.finish_mutation(q)?;
        Ok(attr)
    }

    pub fn mknod(
        &self,
        parent: u64,
        name: &[u8],
        mode: u32,
        rdev: u32,
        uid: u32,
        gid: u32,
    ) -> FsResult<FileAttr> {
        if (mode & libc::S_IFMT) == libc::S_IFREG || (mode & libc::S_IFMT) == 0 {
            return self.create_file(parent, name, mode, uid, gid);
        }
        if is_virtual_ino(parent) {
            return Err(FsError::ReadOnly);
        }
        if name.is_empty() || name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let q = self.begin_mutation()?;
        let parent_arc = self.get_inode(parent)?;
        let ino = self.alloc_ino()?;
        let inode = Inode::new_special(ino, mode, rdev, uid, gid, 1);
        let attr = FileAttr::from_inode(&inode);
        let now = inode.mtime;

        {
            let mut pg = parent_arc.write();
            let InodeKind::Directory(dir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if dir.get(name).is_some() {
                return Err(FsError::AlreadyExists);
            }
            self.insert_inode(inode.clone());
            dir.insert(name, ino);
            pg.mtime = now;
            pg.ctime = now;
        }

        self.log(
            &[
                WalRecord::CreateInode { inode },
                WalRecord::DirInsert {
                    dir_ino: parent,
                    name: name.to_vec(),
                    child_ino: ino,
                    dir_mtime: now,
                },
            ],
            Vec::new(),
        )?;
        self.finish_mutation(q)?;
        Ok(attr)
    }

    pub fn tmpfile(&self, mode: u32, uid: u32, gid: u32) -> FsResult<FileAttr> {
        let q = self.begin_mutation()?;
        let ino = self.alloc_ino()?;
        let mut inode = Inode::new_regular(ino, mode, uid, gid, 1);
        inode.nlink = 0;
        let attr = FileAttr::from_inode(&inode);
        self.insert_inode(inode.clone());
        self.log(&[WalRecord::CreateInode { inode }], Vec::new())?;
        self.finish_mutation(q)?;
        Ok(attr)
    }

    pub fn mkdir(
        &self,
        parent: u64,
        name: &[u8],
        mode: u32,
        uid: u32,
        gid: u32,
    ) -> FsResult<FileAttr> {
        if is_virtual_ino(parent) {
            return Err(FsError::ReadOnly);
        }
        if name.is_empty() || name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let q = self.begin_mutation()?;
        let parent_arc = self.get_inode(parent)?;
        let ino = self.alloc_ino()?;
        let inode = Inode::new_dir(ino, parent, mode, uid, gid, 1);
        let attr = FileAttr::from_inode(&inode);
        let now = inode.mtime;

        let parent_attr_rec = {
            let mut pg = parent_arc.write();
            let InodeKind::Directory(dir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if dir.get(name).is_some() {
                return Err(FsError::AlreadyExists);
            }
            self.insert_inode(inode.clone());
            dir.insert(name, ino);
            self.dir_parents.write().insert(ino, parent);
            pg.nlink += 1;
            pg.mtime = now;
            pg.ctime = now;
            WalRecord::UpdateAttr {
                ino: pg.ino,
                mode: pg.mode,
                uid: pg.uid,
                gid: pg.gid,
                nlink: pg.nlink,
                size: pg.size,
                atime: pg.atime,
                mtime: pg.mtime,
                ctime: pg.ctime,
            }
        };

        self.log(
            &[
                WalRecord::CreateInode { inode },
                WalRecord::DirInsert {
                    dir_ino: parent,
                    name: name.to_vec(),
                    child_ino: ino,
                    dir_mtime: now,
                },
                parent_attr_rec,
            ],
            Vec::new(),
        )?;
        self.finish_mutation(q)?;
        Ok(attr)
    }

    pub fn symlink(
        &self,
        parent: u64,
        name: &[u8],
        target: &[u8],
        uid: u32,
        gid: u32,
    ) -> FsResult<FileAttr> {
        if is_virtual_ino(parent) {
            return Err(FsError::ReadOnly);
        }
        if name.is_empty() || name.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let q = self.begin_mutation()?;
        let parent_arc = self.get_inode(parent)?;
        let ino = self.alloc_ino()?;
        let inode = Inode::new_symlink(ino, target.to_vec(), uid, gid, 1);
        let attr = FileAttr::from_inode(&inode);
        let now = inode.mtime;

        {
            let mut pg = parent_arc.write();
            let InodeKind::Directory(dir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if dir.get(name).is_some() {
                return Err(FsError::AlreadyExists);
            }
            self.insert_inode(inode.clone());
            dir.insert(name, ino);
            pg.mtime = now;
            pg.ctime = now;
        }

        self.log(
            &[
                WalRecord::CreateInode { inode },
                WalRecord::DirInsert {
                    dir_ino: parent,
                    name: name.to_vec(),
                    child_ino: ino,
                    dir_mtime: now,
                },
            ],
            Vec::new(),
        )?;
        self.finish_mutation(q)?;
        Ok(attr)
    }

    pub fn readlink(&self, ino: u64) -> FsResult<Vec<u8>> {
        if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
            let snap = self
                .snapshots_by_id
                .read()
                .get(&snap_id)
                .cloned()
                .ok_or(FsError::NotFound)?;
            let inode = snap.inodes.get(&orig_ino).ok_or(FsError::NotFound)?;
            return match &inode.kind {
                InodeKind::Symlink(t) => Ok(t.clone()),
                _ => Err(FsError::InvalidArg("not a symlink")),
            };
        }
        let arc = self.get_inode(ino)?;
        let g = arc.read();
        match &g.kind {
            InodeKind::Symlink(t) => Ok(t.clone()),
            _ => Err(FsError::InvalidArg("not a symlink")),
        }
    }

    // -------------------------------------------------------------------------
    // Multi-inode locking, link/unlink/rmdir/rename, open-unlinked lifetime
    //
    // Lock order (outermost first), used by every path in this file:
    //   checkpoint_quiesce (read) -> rename_mutex -> write_lock stripe
    //     -> inode locks, always taken together in ASCENDING INODE NUMBER order
    //     -> shard table locks -> pin-table mutex.
    // Operations that need several inodes (link, unlink, rmdir, rename) look the participants up
    // first, lock them all in one ordered batch, then re-validate under the locks and retry if the
    // directory changed in between. That single global order is what rules out ABBA deadlocks.
    // -------------------------------------------------------------------------

    /// How often a multi-inode operation re-looks-up its participants before giving up.
    const LOCK_RETRIES: usize = 64;

    fn dir_child(&self, dir_ino: u64, name: &[u8]) -> FsResult<Option<u64>> {
        let arc = self.get_inode(dir_ino)?;
        let g = arc.read();
        match &g.kind {
            InodeKind::Directory(d) => Ok(d.get(name)),
            _ => Err(FsError::NotDir),
        }
    }

    /// Resolve `inos` (deduplicated, ascending) to their inode objects.
    fn collect_arcs(&self, inos: &[u64]) -> FsResult<Vec<(u64, Arc<RwLock<Inode>>)>> {
        let mut v = inos.to_vec();
        v.sort_unstable();
        v.dedup();
        v.into_iter().map(|i| Ok((i, self.get_inode(i)?))).collect()
    }

    /// Write-lock every inode, in the (ascending) order of `arcs`.
    fn lock_sorted(
        arcs: &[(u64, Arc<RwLock<Inode>>)],
    ) -> Vec<parking_lot::RwLockWriteGuard<'_, Inode>> {
        arcs.iter().map(|(_, a)| a.write()).collect()
    }

    #[inline]
    fn slot(arcs: &[(u64, Arc<RwLock<Inode>>)], ino: u64) -> usize {
        arcs.binary_search_by_key(&ino, |(i, _)| *i)
            .expect("inode is part of the locked set")
    }

    fn attr_rec(g: &Inode) -> WalRecord {
        WalRecord::UpdateAttr {
            ino: g.ino,
            mode: g.mode,
            uid: g.uid,
            gid: g.gid,
            nlink: g.nlink,
            size: g.size,
            atime: g.atime,
            mtime: g.mtime,
            ctime: g.ctime,
        }
    }

    /// True if `node` is `ancestor` or lies below it (walks the in-memory parent map).
    fn is_ancestor_or_self(&self, ancestor: u64, mut node: u64) -> bool {
        let parents = self.dir_parents.read();
        // A well-formed tree is at most a few thousand deep; the cap only guards against a
        // corrupted (cyclic) map.
        for _ in 0..(1 << 20) {
            if node == ancestor {
                return true;
            }
            match parents.get(&node) {
                Some(&p) => node = p,
                None => return false,
            }
        }
        true
    }

    fn eagain() -> FsError {
        Self::latched_error(libc::EAGAIN)
    }

    // ---- pins: lookup counts + open handles ----------------------------------------------------

    #[inline]
    fn pin_shard(&self, ino: u64) -> &Mutex<FxHashMap<u64, Pin>> {
        &self.pins[Self::shard_idx(ino)]
    }

    fn is_pinned(&self, ino: u64) -> bool {
        self.pin_shard(ino)
            .lock()
            .get(&ino)
            .is_some_and(|p| p.lookups > 0 || p.opens > 0)
    }

    fn pin_add(&self, ino: u64, lookups: u64, opens: u64) -> FsResult<()> {
        if is_virtual_ino(ino) {
            return Ok(());
        }
        let arc = self.get_inode(ino)?;
        let g = arc.read(); // inode lock before pin mutex: same order as reclaim
        if g.reclaimed {
            return Err(FsError::NotFound);
        }
        let mut m = self.pin_shard(ino).lock();
        let p = m.entry(ino).or_default();
        p.lookups = p.lookups.saturating_add(lookups);
        p.opens = p.opens.saturating_add(opens);
        Ok(())
    }

    fn pin_sub(&self, ino: u64, lookups: u64, opens: u64) -> FsResult<()> {
        if is_virtual_ino(ino) {
            return Ok(());
        }
        {
            let mut m = self.pin_shard(ino).lock();
            if let Some(p) = m.get_mut(&ino) {
                p.lookups = p.lookups.saturating_sub(lookups); // underflow-safe
                p.opens = p.opens.saturating_sub(opens);
                if p.lookups == 0 && p.opens == 0 {
                    m.remove(&ino);
                }
            }
        }
        self.reclaim_if_unreferenced(ino, false)
    }

    /// The FUSE kernel now holds `n` more references to `ino` (LOOKUP, CREATE, MKDIR, READDIRPLUS
    /// entry, ...). Unknown or already-destroyed inodes are ignored.
    pub fn pin_lookup(&self, ino: u64, n: u64) {
        let _ = self.pin_add(ino, n, 0);
    }

    /// `FUSE_FORGET`: the kernel dropped `n` references. Safe against underflow (extra forgets are
    /// ignored); destroys the inode if that was the last reference to an unlinked file.
    pub fn forget(&self, ino: u64, n: u64) -> FsResult<()> {
        self.pin_sub(ino, n, 0)
    }

    /// A handle to `ino` was opened (`FUSE_OPEN`/`CREATE` or an API caller).
    pub fn open_inode(&self, ino: u64) -> FsResult<()> {
        self.pin_add(ino, 0, 1)
    }

    /// The matching close (`FUSE_RELEASE`).
    pub fn release_inode(&self, ino: u64) -> FsResult<()> {
        self.pin_sub(ino, 0, 1)
    }

    /// Hand an unlinked inode's extents back (deferred, see H1) and mark it destroyed. The inode
    /// lock must be held; `nlink` must be 0 and nothing may pin it.
    fn reclaim_locked(
        &self,
        cg: &mut Inode,
        wal_recs: &mut Vec<WalRecord>,
        to_free: &mut Vec<(u64, u64)>,
    ) {
        if let InodeKind::Regular(FileContent::Extents(map)) = &mut cg.kind {
            for ext in map.values() {
                to_free.push((ext.phys_block, ext.phys_blocks as u64));
            }
            map.clear();
        }
        cg.reclaimed = true;
        cg.extent_gen = cg.extent_gen.wrapping_add(1);
        wal_recs.push(WalRecord::DeleteInode { ino: cg.ino });
    }

    /// After a name was removed: destroy the inode now if nothing references it, otherwise keep it
    /// alive (persisting `nlink == 0`) until the last lookup/handle goes away.
    fn settle_unlinked_locked(
        &self,
        cg: &mut Inode,
        wal_recs: &mut Vec<WalRecord>,
        to_free: &mut Vec<(u64, u64)>,
        reclaimed: &mut Vec<u64>,
    ) {
        if cg.nlink == 0 && !self.is_pinned(cg.ino) {
            self.reclaim_locked(cg, wal_recs, to_free);
            reclaimed.push(cg.ino);
        } else {
            wal_recs.push(Self::attr_rec(cg));
        }
    }

    fn drop_link_locked(
        &self,
        cg: &mut Inode,
        now: Timestamp,
        wal_recs: &mut Vec<WalRecord>,
        to_free: &mut Vec<(u64, u64)>,
        reclaimed: &mut Vec<u64>,
    ) {
        cg.nlink = cg.nlink.saturating_sub(1);
        cg.ctime = now;
        self.settle_unlinked_locked(cg, wal_recs, to_free, reclaimed);
    }

    /// Remove destroyed inodes from the tables (after their locks were released).
    fn forget_reclaimed(&self, reclaimed: &[u64]) {
        for &ino in reclaimed {
            self.shards[Self::shard_idx(ino)].write().remove(&ino);
            self.inode_count.fetch_sub(1, Ordering::Relaxed);
            self.dir_parents.write().remove(&ino);
        }
    }

    /// Destroy `ino` if it has no name and (unless `force`) no references.
    fn reclaim_if_unreferenced(&self, ino: u64, force: bool) -> FsResult<()> {
        if ino == ROOT_INO || is_virtual_ino(ino) {
            return Ok(());
        }
        let q = self.checkpoint_quiesce.read();
        let Ok(arc) = self.get_inode(ino) else {
            return Ok(());
        };
        let mut recs = Vec::new();
        let mut to_free = Vec::new();
        {
            let mut g = arc.write();
            if g.reclaimed || g.nlink != 0 || (!force && self.is_pinned(ino)) {
                return Ok(());
            }
            self.reclaim_locked(&mut g, &mut recs, &mut to_free);
        }
        self.forget_reclaimed(&[ino]);
        self.log(&recs, to_free)?;
        self.finish_mutation(q)
    }

    /// Destroy every inode that has no name (called on unmount; nothing can reference them any more).
    fn reclaim_all_orphans(&self) -> FsResult<()> {
        let mut orphans = Vec::new();
        for shard in &self.shards {
            for (&ino, arc) in shard.read().iter() {
                if ino != ROOT_INO && arc.read().nlink == 0 {
                    orphans.push(ino);
                }
            }
        }
        for ino in orphans {
            self.reclaim_if_unreferenced(ino, true)?;
        }
        for p in &self.pins {
            p.lock().clear();
        }
        Ok(())
    }

    pub fn link(&self, ino: u64, newparent: u64, newname: &[u8]) -> FsResult<FileAttr> {
        if is_virtual_ino(ino) || is_virtual_ino(newparent) {
            return Err(FsError::ReadOnly);
        }
        if newname.is_empty() || newname.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        if ino == newparent {
            return Err(FsError::InvalidArg("cannot hardlink directory"));
        }
        let q = self.begin_mutation()?;
        let now = Timestamp::now();
        let arcs = self.collect_arcs(&[ino, newparent])?;
        let (attr, attr_rec) = {
            let mut g = Self::lock_sorted(&arcs);
            let (it, ip) = (Self::slot(&arcs, ino), Self::slot(&arcs, newparent));
            if g[it].reclaimed {
                return Err(FsError::NotFound);
            }
            if g[it].is_dir() {
                return Err(FsError::PermissionDenied);
            }
            let nlink = g[it]
                .nlink
                .checked_add(1)
                .ok_or(FsError::InvalidArg("too many links"))?;
            {
                let InodeKind::Directory(dir) = &mut g[ip].kind else {
                    return Err(FsError::NotDir);
                };
                if dir.get(newname).is_some() {
                    return Err(FsError::AlreadyExists);
                }
                dir.insert(newname, ino);
            }
            g[ip].mtime = now;
            g[ip].ctime = now;
            g[it].nlink = nlink;
            g[it].ctime = now;
            (FileAttr::from_inode(&g[it]), Self::attr_rec(&g[it]))
        };

        self.log(
            &[
                WalRecord::DirInsert {
                    dir_ino: newparent,
                    name: newname.to_vec(),
                    child_ino: ino,
                    dir_mtime: now,
                },
                attr_rec,
            ],
            Vec::new(),
        )?;
        self.finish_mutation(q)?;
        Ok(attr)
    }

    pub fn unlink(&self, parent: u64, name: &[u8]) -> FsResult<()> {
        if is_virtual_ino(parent) {
            return Err(FsError::ReadOnly);
        }
        let q = self.checkpoint_quiesce.read();
        let now = Timestamp::now();
        let mut wal_recs = Vec::with_capacity(3);
        let mut to_free = Vec::new();
        let mut reclaimed = Vec::new();

        let mut done = false;
        for _ in 0..Self::LOCK_RETRIES {
            let child_ino = self.dir_child(parent, name)?.ok_or(FsError::NotFound)?;
            let arcs = match self.collect_arcs(&[parent, child_ino]) {
                Ok(a) => a,
                Err(FsError::NotFound) => continue,
                Err(e) => return Err(e),
            };
            let mut g = Self::lock_sorted(&arcs);
            let (ip, ic) = (Self::slot(&arcs, parent), Self::slot(&arcs, child_ino));
            match &g[ip].kind {
                InodeKind::Directory(d) if d.get(name) == Some(child_ino) => {}
                InodeKind::Directory(_) => continue, // changed under us: look again
                _ => return Err(FsError::NotDir),
            }
            if g[ic].is_dir() {
                return Err(FsError::IsDir);
            }
            if let InodeKind::Directory(dir) = &mut g[ip].kind {
                dir.remove(name);
            }
            g[ip].mtime = now;
            g[ip].ctime = now;
            self.drop_link_locked(&mut g[ic], now, &mut wal_recs, &mut to_free, &mut reclaimed);
            done = true;
            break;
        }
        if !done {
            return Err(Self::eagain());
        }

        self.forget_reclaimed(&reclaimed);
        wal_recs.insert(
            0,
            WalRecord::DirRemove {
                dir_ino: parent,
                name: name.to_vec(),
                dir_mtime: now,
            },
        );
        self.log(&wal_recs, to_free)?;
        self.finish_mutation(q)
    }

    pub fn rmdir(&self, parent: u64, name: &[u8]) -> FsResult<()> {
        if is_virtual_ino(parent) {
            return Err(FsError::ReadOnly);
        }
        let q = self.checkpoint_quiesce.read();
        let now = Timestamp::now();
        let mut wal_recs = Vec::with_capacity(3);
        let mut to_free = Vec::new();
        let mut reclaimed = Vec::new();

        let mut child_ino = 0;
        let mut parent_rec = None;
        for _ in 0..Self::LOCK_RETRIES {
            child_ino = self.dir_child(parent, name)?.ok_or(FsError::NotFound)?;
            if child_ino == ROOT_INO {
                return Err(FsError::PermissionDenied);
            }
            let arcs = match self.collect_arcs(&[parent, child_ino]) {
                Ok(a) => a,
                Err(FsError::NotFound) => continue,
                Err(e) => return Err(e),
            };
            let mut g = Self::lock_sorted(&arcs);
            let (ip, ic) = (Self::slot(&arcs, parent), Self::slot(&arcs, child_ino));
            match &g[ip].kind {
                InodeKind::Directory(d) if d.get(name) == Some(child_ino) => {}
                InodeKind::Directory(_) => continue,
                _ => return Err(FsError::NotDir),
            }
            match &g[ic].kind {
                InodeKind::Directory(cd) if cd.is_empty() => {}
                InodeKind::Directory(_) => return Err(FsError::NotEmpty),
                _ => return Err(FsError::NotDir),
            }
            if let InodeKind::Directory(dir) = &mut g[ip].kind {
                dir.remove(name);
            }
            g[ip].nlink = g[ip].nlink.saturating_sub(1);
            g[ip].mtime = now;
            g[ip].ctime = now;
            parent_rec = Some(Self::attr_rec(&g[ip]));
            g[ic].nlink = 0;
            g[ic].ctime = now;
            self.settle_unlinked_locked(&mut g[ic], &mut wal_recs, &mut to_free, &mut reclaimed);
            break;
        }
        let Some(parent_rec) = parent_rec else {
            return Err(Self::eagain());
        };

        self.dir_parents.write().remove(&child_ino);
        self.forget_reclaimed(&reclaimed);
        wal_recs.insert(
            0,
            WalRecord::DirRemove {
                dir_ino: parent,
                name: name.to_vec(),
                dir_mtime: now,
            },
        );
        wal_recs.push(parent_rec);
        self.log(&wal_recs, to_free)?;
        self.finish_mutation(q)
    }

    pub fn rename(
        &self,
        parent: u64,
        name: &[u8],
        newparent: u64,
        newname: &[u8],
        flags: u32,
    ) -> FsResult<()> {
        if is_virtual_ino(parent) || is_virtual_ino(newparent) {
            return Err(FsError::ReadOnly);
        }
        if newname.is_empty() || newname.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        const RENAME_NOREPLACE: u32 = 1 << 0;
        const RENAME_EXCHANGE: u32 = 1 << 1;

        if (flags & !(RENAME_NOREPLACE | RENAME_EXCHANGE)) != 0 {
            return Err(FsError::InvalidArg("unsupported rename2 flag"));
        }
        if (flags & RENAME_NOREPLACE) != 0 && (flags & RENAME_EXCHANGE) != 0 {
            return Err(FsError::InvalidArg(
                "RENAME_NOREPLACE and RENAME_EXCHANGE are mutually exclusive",
            ));
        }
        if parent == newparent && name == newname {
            return Ok(());
        }
        let exchange = (flags & RENAME_EXCHANGE) != 0;
        let noreplace = (flags & RENAME_NOREPLACE) != 0;
        let cross = parent != newparent;

        let q = self.begin_mutation()?;
        // Cross-directory moves are globally serialized so the ancestry check below and the move
        // itself are one atomic step with respect to every other move.
        let rename_guard = cross.then(|| self.rename_mutex.lock());
        let now = Timestamp::now();
        let mut wal_recs = Vec::with_capacity(8);
        let mut to_free = Vec::new();
        let mut reclaimed = Vec::new();
        let into_itself = || FsError::InvalidArg("cannot move a directory into itself");

        let mut done = false;
        for _ in 0..Self::LOCK_RETRIES {
            let src_ino = self.dir_child(parent, name)?.ok_or(FsError::NotFound)?;
            let dst_ino = self.dir_child(newparent, newname)?;
            let mut want = vec![parent, newparent, src_ino];
            want.extend(dst_ino);
            let arcs = match self.collect_arcs(&want) {
                Ok(a) => a,
                Err(FsError::NotFound) => continue,
                Err(e) => return Err(e),
            };
            let mut g = Self::lock_sorted(&arcs);
            let (ip, iq, is) = (
                Self::slot(&arcs, parent),
                Self::slot(&arcs, newparent),
                Self::slot(&arcs, src_ino),
            );
            let id = dst_ino.map(|d| Self::slot(&arcs, d));

            // Re-validate under the locks.
            let cur_src = match &g[ip].kind {
                InodeKind::Directory(d) => d.get(name),
                _ => return Err(FsError::NotDir),
            };
            let cur_dst = match &g[iq].kind {
                InodeKind::Directory(d) => d.get(newname),
                _ => return Err(FsError::NotDir),
            };
            if cur_src != Some(src_ino) || cur_dst != dst_ino {
                continue;
            }
            let src_is_dir = g[is].is_dir();

            if exchange {
                let (Some(dst), Some(did)) = (dst_ino, id) else {
                    return Err(FsError::NotFound);
                };
                if dst == src_ino {
                    return Ok(());
                }
                let dst_is_dir = g[did].is_dir();
                if cross
                    && ((src_is_dir && self.is_ancestor_or_self(src_ino, newparent))
                        || (dst_is_dir && self.is_ancestor_or_self(dst, parent)))
                {
                    return Err(into_itself());
                }
                if let InodeKind::Directory(d) = &mut g[ip].kind {
                    d.insert(name, dst);
                }
                if let InodeKind::Directory(d) = &mut g[iq].kind {
                    d.insert(newname, src_ino);
                }
                g[ip].mtime = now;
                g[ip].ctime = now;
                g[iq].mtime = now;
                g[iq].ctime = now;
                wal_recs.push(WalRecord::DirInsert {
                    dir_ino: parent,
                    name: name.to_vec(),
                    child_ino: dst,
                    dir_mtime: now,
                });
                wal_recs.push(WalRecord::DirInsert {
                    dir_ino: newparent,
                    name: newname.to_vec(),
                    child_ino: src_ino,
                    dir_mtime: now,
                });
                if cross {
                    let mut dp = self.dir_parents.write();
                    if src_is_dir {
                        dp.insert(src_ino, newparent);
                    }
                    if dst_is_dir {
                        dp.insert(dst, parent);
                    }
                    drop(dp);
                    if src_is_dir && !dst_is_dir {
                        g[ip].nlink = g[ip].nlink.saturating_sub(1);
                        g[iq].nlink += 1;
                    } else if !src_is_dir && dst_is_dir {
                        g[ip].nlink += 1;
                        g[iq].nlink = g[iq].nlink.saturating_sub(1);
                    }
                    if src_is_dir != dst_is_dir {
                        wal_recs.push(Self::attr_rec(&g[ip]));
                        wal_recs.push(Self::attr_rec(&g[iq]));
                    }
                }
            } else {
                let mut dst_was_dir = false;
                if let (Some(dst), Some(did)) = (dst_ino, id) {
                    if noreplace {
                        return Err(FsError::AlreadyExists);
                    }
                    if dst == src_ino {
                        return Ok(());
                    }
                    dst_was_dir = g[did].is_dir();
                    if dst_was_dir {
                        if !src_is_dir {
                            return Err(FsError::IsDir);
                        }
                        if let InodeKind::Directory(dd) = &g[did].kind {
                            if !dd.is_empty() {
                                return Err(FsError::NotEmpty);
                            }
                        }
                    } else if src_is_dir {
                        return Err(FsError::NotDir);
                    }
                }
                // Moving a directory below itself would detach the whole subtree (a cycle).
                if src_is_dir && cross && self.is_ancestor_or_self(src_ino, newparent) {
                    return Err(into_itself());
                }

                if let (Some(dst), Some(did)) = (dst_ino, id) {
                    if dst_was_dir {
                        g[iq].nlink = g[iq].nlink.saturating_sub(1);
                        g[did].nlink = 0;
                        g[did].ctime = now;
                        self.settle_unlinked_locked(
                            &mut g[did],
                            &mut wal_recs,
                            &mut to_free,
                            &mut reclaimed,
                        );
                        self.dir_parents.write().remove(&dst);
                    } else {
                        self.drop_link_locked(
                            &mut g[did],
                            now,
                            &mut wal_recs,
                            &mut to_free,
                            &mut reclaimed,
                        );
                    }
                }
                if let InodeKind::Directory(d) = &mut g[ip].kind {
                    d.remove(name);
                }
                if let InodeKind::Directory(d) = &mut g[iq].kind {
                    d.insert(newname, src_ino);
                }
                let moved_dir_across = src_is_dir && cross;
                if moved_dir_across {
                    g[ip].nlink = g[ip].nlink.saturating_sub(1);
                    g[iq].nlink += 1;
                    self.dir_parents.write().insert(src_ino, newparent);
                }
                g[ip].mtime = now;
                g[ip].ctime = now;
                g[iq].mtime = now;
                g[iq].ctime = now;
                wal_recs.push(WalRecord::DirRemove {
                    dir_ino: parent,
                    name: name.to_vec(),
                    dir_mtime: now,
                });
                wal_recs.push(WalRecord::DirInsert {
                    dir_ino: newparent,
                    name: newname.to_vec(),
                    child_ino: src_ino,
                    dir_mtime: now,
                });
                if moved_dir_across || (dst_was_dir && cross) {
                    wal_recs.push(Self::attr_rec(&g[ip]));
                    wal_recs.push(Self::attr_rec(&g[iq]));
                } else if dst_was_dir {
                    wal_recs.push(Self::attr_rec(&g[iq]));
                }
            }
            done = true;
            break;
        }
        if !done {
            return Err(Self::eagain());
        }

        self.forget_reclaimed(&reclaimed);
        self.log(&wal_recs, to_free)?;
        drop(rename_guard);
        self.finish_mutation(q)
    }

    pub fn readdir(
        &self,
        ino: u64,
        offset: u64,
        plus: bool,
        max_entries: usize,
    ) -> FsResult<Vec<DirEntryInfo>> {
        let mut out = Vec::with_capacity(max_entries.min(128));

        // Virtual `.granfs` directory
        if ino == VIRTUAL_GRANFS_DIR_INO {
            let items: &[(u64, u32, &[u8])] = &[
                (VIRTUAL_GRANFS_DIR_INO, libc::DT_DIR as u32, b"."),
                (ROOT_INO, libc::DT_DIR as u32, b".."),
                (VIRTUAL_STATS_INO, libc::DT_REG as u32, b"stats"),
                (VIRTUAL_SNAPSHOTS_DIR_INO, libc::DT_DIR as u32, b"snapshots"),
                (VIRTUAL_CTL_INO, libc::DT_REG as u32, b"ctl"),
            ];
            for (idx, &(cino, dtype, name)) in items.iter().enumerate() {
                if (idx as u64) < offset {
                    continue;
                }
                let attr = if plus && idx >= 2 {
                    self.virtual_attr(cino).ok()
                } else {
                    None
                };
                out.push(DirEntryInfo {
                    ino: cino,
                    offset: (idx + 1) as u64,
                    d_type: dtype,
                    name: name.to_vec(),
                    attr,
                });
            }
            return Ok(out);
        }

        if ino == VIRTUAL_SNAPSHOTS_DIR_INO {
            let snaps: Vec<(String, u64, u64)> = self
                .snapshots
                .read()
                .values()
                .map(|s| (s.name.clone(), s.id, s.root_ino))
                .collect();
            if offset == 0 {
                out.push(DirEntryInfo {
                    ino: VIRTUAL_SNAPSHOTS_DIR_INO,
                    offset: 1,
                    d_type: libc::DT_DIR as u32,
                    name: b".".to_vec(),
                    attr: None,
                });
            }
            if offset <= 1 {
                out.push(DirEntryInfo {
                    ino: VIRTUAL_GRANFS_DIR_INO,
                    offset: 2,
                    d_type: libc::DT_DIR as u32,
                    name: b"..".to_vec(),
                    attr: None,
                });
            }
            let start = offset.saturating_sub(2) as usize;
            for (i, (name, snap_id, root_ino)) in snaps.iter().enumerate().skip(start) {
                if out.len() >= max_entries {
                    break;
                }
                let cino = encode_snap_ino(*snap_id, *root_ino);
                let attr = if plus {
                    self.virtual_attr(cino).ok()
                } else {
                    None
                };
                out.push(DirEntryInfo {
                    ino: cino,
                    offset: (i + 3) as u64,
                    d_type: libc::DT_DIR as u32,
                    name: name.as_bytes().to_vec(),
                    attr,
                });
            }
            return Ok(out);
        }

        if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
            let snap = self
                .snapshots_by_id
                .read()
                .get(&snap_id)
                .cloned()
                .ok_or(FsError::NotFound)?;
            let dir_inode = snap.inodes.get(&orig_ino).ok_or(FsError::NotFound)?;
            let InodeKind::Directory(dir) = &dir_inode.kind else {
                return Err(FsError::NotDir);
            };
            if offset == 0 {
                out.push(DirEntryInfo {
                    ino,
                    offset: 1,
                    d_type: libc::DT_DIR as u32,
                    name: b".".to_vec(),
                    attr: None,
                });
            }
            if offset <= 1 {
                out.push(DirEntryInfo {
                    ino: VIRTUAL_SNAPSHOTS_DIR_INO,
                    offset: 2,
                    d_type: libc::DT_DIR as u32,
                    name: b"..".to_vec(),
                    attr: None,
                });
            }
            let slot_off = offset.saturating_sub(2) as usize;
            for (next_off, name, child_orig) in dir.iter_from(slot_off) {
                if out.len() >= max_entries {
                    break;
                }
                let cino = encode_snap_ino(snap_id, child_orig);
                let (dtype, attr) = if let Some(child) = snap.inodes.get(&child_orig) {
                    let a = if plus {
                        let mut fa = FileAttr::from_inode(child);
                        fa.ino = cino;
                        fa.mode &= !0o222;
                        Some(fa)
                    } else {
                        None
                    };
                    (child.dirent_type(), a)
                } else {
                    (libc::DT_UNKNOWN as u32, None)
                };
                out.push(DirEntryInfo {
                    ino: cino,
                    offset: next_off,
                    d_type: dtype,
                    name: name.to_vec(),
                    attr,
                });
            }
            return Ok(out);
        }

        // Live directory
        let arc = self.get_inode(ino)?;
        let raw_entries: Vec<(u64, Vec<u8>, u64)> = {
            let g = arc.read();
            let InodeKind::Directory(dir) = &g.kind else {
                return Err(FsError::NotDir);
            };
            let mut list = Vec::new();
            if offset == 0 {
                list.push((1, b".".to_vec(), ino));
            }
            if offset <= 1 {
                list.push((2, b"..".to_vec(), ino));
            }
            let slot_off = offset.saturating_sub(2) as usize;
            for (next_off, name, child_ino) in dir.iter_from(slot_off) {
                if list.len() >= max_entries {
                    break;
                }
                list.push((next_off, name.to_vec(), child_ino));
            }
            list
        };

        for (next_off, name, child_ino) in raw_entries {
            if name == b"." || name == b".." {
                out.push(DirEntryInfo {
                    ino: child_ino,
                    offset: next_off,
                    d_type: libc::DT_DIR as u32,
                    name,
                    attr: None,
                });
                continue;
            }
            if let Ok(carc) = self.get_inode(child_ino) {
                let cg = carc.read();
                let dtype = cg.dirent_type();
                let attr = if plus {
                    Some(FileAttr::from_inode(&cg))
                } else {
                    None
                };
                out.push(DirEntryInfo {
                    ino: child_ino,
                    offset: next_off,
                    d_type: dtype,
                    name,
                    attr,
                });
            }
        }
        Ok(out)
    }

    // -------------------------------------------------------------------------
    // High-Speed Data Read / Write / CoW Extent Operations
    // -------------------------------------------------------------------------

    /// Fill `dst` (which covers `[offset, req_end)`) from `plan`, zeroing sparse gaps.
    /// Multi-extent reads are submitted as a single batched `io_uring` submission when possible.
    fn read_extents_into(
        &self,
        plan: &ReadPlan,
        offset: u64,
        req_end: u64,
        dst: &mut [u8],
    ) -> FsResult<()> {
        let segs = plan.segs.as_slice();
        let crcs = plan.crcs.as_slice();

        if segs.len() > 1 {
            // Fast batch path 1: all segments are uncompressed and 4 KiB-aligned directly into `dst`.
            let all_direct_aligned = segs.iter().all(|seg| {
                if seg.compressed || seg.ov_start >= seg.ov_end || seg.ov_start < seg.logical_offset
                {
                    return false;
                }
                let rel = (seg.ov_start - seg.logical_offset) as usize;
                let dst_len = (seg.ov_end - seg.ov_start) as usize;
                let phys_bytes = seg.phys_blocks as usize * BLOCK_SIZE_USIZE;
                if rel + dst_len > phys_bytes || (rel & (BLOCK_SIZE_USIZE - 1)) != 0 {
                    return false;
                }
                let num_blks = dst_len.div_ceil(BLOCK_SIZE_USIZE);
                let dst_off = (seg.ov_start - offset) as usize;
                let ptr_addr = unsafe { dst.as_ptr().add(dst_off) as usize };
                dst_len == num_blks * BLOCK_SIZE_USIZE && (ptr_addr & (BLOCK_SIZE_USIZE - 1)) == 0
            });

            if all_direct_aligned {
                let mut ops: Vec<ReadSliceOp<'_>> = Vec::with_capacity(segs.len());
                let mut rem = &mut dst[..];
                let mut cursor = offset;
                for seg in segs {
                    let gap = (seg.ov_start - cursor) as usize;
                    let (gap_slice, rest) = rem.split_at_mut(gap);
                    if !gap_slice.is_empty() {
                        gap_slice.fill(0);
                    }
                    let seg_len = (seg.ov_end - seg.ov_start) as usize;
                    let (seg_dst, rest2) = rest.split_at_mut(seg_len);
                    rem = rest2;
                    cursor = seg.ov_end;

                    let rel = (seg.ov_start - seg.logical_offset) as usize;
                    let start_blk = rel / BLOCK_SIZE_USIZE;
                    let phys_off = (seg.phys_block + start_blk as u64) * BLOCK_SIZE_U64;
                    ops.push(ReadSliceOp {
                        offset: phys_off,
                        dst: seg_dst,
                    });
                }
                if !rem.is_empty() {
                    rem.fill(0);
                }

                self.dev.read_batch_slices(&mut ops)?;

                for seg in segs {
                    let dst_off = (seg.ov_start - offset) as usize;
                    let dst_len = (seg.ov_end - seg.ov_start) as usize;
                    let start_blk = (seg.ov_start - seg.logical_offset) as usize / BLOCK_SIZE_USIZE;
                    let num_blks = dst_len / BLOCK_SIZE_USIZE;
                    let seg_dst = &dst[dst_off..dst_off + dst_len];
                    let crc_slice =
                        &crcs[seg.crc_off as usize..(seg.crc_off + seg.crc_len) as usize];
                    for (b, &expected_crc) in crc_slice.iter().enumerate().take(num_blks) {
                        let slice = &seg_dst[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                        let actual = block_crc32c(slice);
                        if actual != expected_crc {
                            return Err(FsError::Corrupt(format!(
                                "data block CRC32C mismatch at phys_block {} (expected {expected_crc:#x}, got {actual:#x})",
                                seg.phys_block + (start_blk + b) as u64
                            )));
                        }
                    }
                }
                return Ok(());
            }

            // Fast batch path 2: all segments are compressed extents -> batch-read raw blocks in one syscall.
            let all_compressed = segs.iter().all(|seg| {
                if !seg.compressed
                    || seg.ov_start >= seg.ov_end
                    || seg.ov_start < seg.logical_offset
                {
                    return false;
                }
                let phys_bytes = seg.phys_blocks as usize * BLOCK_SIZE_USIZE;
                seg.stored_len > 0
                    && (seg.stored_len as usize) <= phys_bytes
                    && (seg.logical_len as usize) <= MAX_RAW_EXTENT
                    && (seg.ov_end - seg.logical_offset) as usize <= seg.logical_len as usize
            });

            if all_compressed {
                let mut raw_bufs: Vec<AlignedBuf> = Vec::with_capacity(segs.len());
                for seg in segs {
                    let bytes = (seg.phys_blocks as usize)
                        .checked_mul(BLOCK_SIZE_USIZE)
                        .ok_or_else(|| {
                            FsError::Corrupt("compressed extent size overflow".into())
                        })?;
                    let buf = self.dev.pool().try_acquire(bytes).ok_or_else(|| {
                        FsError::Io(granfs_io::IoError::Os(std::io::Error::from_raw_os_error(
                            libc::ENOMEM,
                        )))
                    })?;
                    raw_bufs.push(buf);
                }

                {
                    let mut batch_ops: Vec<(u64, &mut AlignedBuf)> = segs
                        .iter()
                        .zip(raw_bufs.iter_mut())
                        .map(|(seg, buf)| (seg.phys_block * BLOCK_SIZE_U64, buf))
                        .collect();
                    self.dev.read_batch_aligned(&mut batch_ops)?;
                }

                let mut cursor = offset;
                for (seg, raw_buf) in segs.iter().zip(raw_bufs.iter()) {
                    if seg.ov_start > cursor {
                        let gap_s = (cursor - offset) as usize;
                        let gap_e = (seg.ov_start - offset) as usize;
                        dst[gap_s..gap_e].fill(0);
                    }
                    let stored = &raw_buf[..seg.stored_len as usize];
                    if !verify_checksum(self.checksum, stored, seg.extent_checksum) {
                        return Err(FsError::Corrupt(format!(
                            "compressed extent checksum mismatch at phys_block {}",
                            seg.phys_block
                        )));
                    }
                    let rel = (seg.ov_start - seg.logical_offset) as usize;
                    let dst_off = (seg.ov_start - offset) as usize;
                    let dst_len = (seg.ov_end - seg.ov_start) as usize;
                    with_decompressed_extent(stored, seg.logical_len as usize, |decompressed| {
                        dst[dst_off..dst_off + dst_len]
                            .copy_from_slice(&decompressed[rel..rel + dst_len]);
                        Ok(())
                    })?;
                    cursor = seg.ov_end;
                }
                if cursor < req_end {
                    let gap_s = (cursor - offset) as usize;
                    dst[gap_s..].fill(0);
                }
                return Ok(());
            }
        }

        // Single-extent or mixed fallback path (zero heap allocation).
        let mut cursor = offset;
        for seg in segs {
            if seg.ov_start < seg.ov_end {
                if seg.ov_start > cursor {
                    let gap_s = (cursor - offset) as usize;
                    let gap_e = (seg.ov_start - offset) as usize;
                    dst[gap_s..gap_e].fill(0);
                }
                let dst_off = (seg.ov_start - offset) as usize;
                let dst_len = (seg.ov_end - seg.ov_start) as usize;
                let crc_s = seg.crc_off as usize;
                let crc_e = crc_s + seg.crc_len as usize;
                self.read_segment_slice(
                    seg,
                    &crcs[crc_s..crc_e],
                    seg.ov_start,
                    &mut dst[dst_off..dst_off + dst_len],
                )?;
                cursor = seg.ov_end;
            }
        }
        if cursor < req_end {
            let gap_s = (cursor - offset) as usize;
            dst[gap_s..].fill(0);
        }
        Ok(())
    }

    /// Populate a stack-resident `ReadPlan` while holding `arc.read()`.
    /// Performs zero heap allocations for steady-state reads spanning <= 8 extents and <= 258 blocks.
    fn build_read_plan(
        map: &BTreeMap<u64, Extent>,
        extent_gen: u64,
        offset: u64,
        req_end: u64,
        plan: &mut ReadPlan,
    ) {
        plan.clear(extent_gen);
        let push_ext = |ext: &Extent, plan: &mut ReadPlan| {
            let ext_start = ext.logical_offset;
            let ext_end = ext_start + ext.logical_len as u64;
            let ov_start = offset.max(ext_start);
            let ov_end = req_end.min(ext_end);
            if ov_start >= ov_end {
                return;
            }
            let (crc_off, crc_len) = if !ext.compressed && !ext.block_crcs.is_empty() {
                let rel_start = (ov_start - ext_start) as usize;
                let rel_end = (ov_end - ext_start) as usize;
                let start_blk = rel_start / BLOCK_SIZE_USIZE;
                let end_blk = rel_end.div_ceil(BLOCK_SIZE_USIZE);
                if start_blk < ext.block_crcs.len() {
                    let crc_end = end_blk.min(ext.block_crcs.len());
                    let off = plan.crcs.len() as u32;
                    let slice = &ext.block_crcs[start_blk..crc_end];
                    plan.crcs.extend_from_slice(slice);
                    (off, slice.len() as u32)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            plan.segs.push(ReadSeg {
                logical_offset: ext.logical_offset,
                logical_len: ext.logical_len,
                phys_block: ext.phys_block,
                phys_blocks: ext.phys_blocks,
                stored_len: ext.stored_len,
                compressed: ext.compressed,
                extent_checksum: ext.extent_checksum,
                ov_start,
                ov_end,
                crc_off,
                crc_len,
            });
        };

        if let Some((_, ext)) = map.range(..=offset).next_back() {
            if ext.logical_offset + (ext.logical_len as u64) > offset {
                push_ext(ext, plan);
            }
        }
        for (_, ext) in map.range((offset + 1)..req_end) {
            push_ext(ext, plan);
        }
    }

    /// Zero-copy read directly into caller's buffer (e.g., 4 KiB-aligned FUSE io_uring payload buffer!).
    /// Eliminates intermediate `Vec<u8>` allocations and extra memcpy passes!
    pub fn read_into(&self, ino: u64, offset: u64, dst: &mut [u8]) -> FsResult<usize> {
        let size = dst.len();
        if size == 0 {
            return Ok(0);
        }
        if ino == VIRTUAL_STATS_INO {
            let text = self.format_stats_text();
            let off = (offset as usize).min(text.len());
            let end = (off + size).min(text.len());
            let n = end - off;
            dst[..n].copy_from_slice(&text[off..end]);
            return Ok(n);
        }
        if let Some((snap_id, orig_ino)) = decode_snap_ino(ino) {
            let snap = self
                .snapshots_by_id
                .read()
                .get(&snap_id)
                .cloned()
                .ok_or(FsError::NotFound)?;
            let inode = snap.inodes.get(&orig_ino).ok_or(FsError::NotFound)?;
            let data = self.read_inode_unlocked(inode, offset, size)?;
            dst[..data.len()].copy_from_slice(&data);
            return Ok(data.len());
        }

        let arc = self.get_inode(ino)?;
        let mut plan = ReadPlan::new();
        let read_len = {
            let g = arc.read();
            let file_size = g.size;
            if offset >= file_size {
                return Ok(0);
            }
            let read_len = size.min((file_size - offset) as usize);
            match &g.kind {
                InodeKind::Regular(FileContent::Inline(data)) => {
                    let off = (offset as usize).min(data.len());
                    let end = (off + read_len).min(data.len());
                    let copied = end.saturating_sub(off);
                    if copied > 0 {
                        dst[..copied].copy_from_slice(&data[off..end]);
                    }
                    if read_len > copied {
                        dst[copied..read_len].fill(0);
                    }
                    self.stats.reads.fetch_add(1, Ordering::Relaxed);
                    self.stats.inline_reads.fetch_add(1, Ordering::Relaxed);
                    self.stats
                        .bytes_read
                        .fetch_add(read_len as u64, Ordering::Relaxed);
                    return Ok(read_len);
                }
                InodeKind::Regular(FileContent::Extents(map)) => {
                    let req_end = offset + read_len as u64;
                    Self::build_read_plan(map, g.extent_gen, offset, req_end, &mut plan);
                    read_len
                }
                InodeKind::Directory(_) => return Err(FsError::IsDir),
                _ => return Err(FsError::InvalidArg("cannot read non-regular file")),
            }
        };

        let req_end = offset + read_len as u64;
        let mut attempt = 0;
        loop {
            match self.read_extents_into(&plan, offset, req_end, &mut dst[..read_len]) {
                Ok(()) => break,
                Err(e) => {
                    // A concurrent overwrite/truncate can retire the extents we looked up while
                    // we were reading them (their blocks may already be reused). If the file's
                    // extent map has changed, the failure is an artifact of that race: retry
                    // against the current map instead of reporting EIO.
                    attempt += 1;
                    if attempt >= 4 || !matches!(e, FsError::Corrupt(_) | FsError::Io(_)) {
                        return Err(e);
                    }
                    let mut fresh = ReadPlan::new();
                    {
                        let g = arc.read();
                        if g.extent_gen == plan.extent_gen {
                            return Err(e); // extent map untouched: genuine corruption / I/O error
                        }
                        match &g.kind {
                            InodeKind::Regular(FileContent::Extents(map)) => {
                                Self::build_read_plan(
                                    map,
                                    g.extent_gen,
                                    offset,
                                    req_end,
                                    &mut fresh,
                                );
                            }
                            _ => return Err(e),
                        }
                    }
                    if fresh.equals(&plan) {
                        return Err(e); // unrelated offset changed: genuine corruption / I/O error
                    }
                    plan = fresh;
                }
            }
        }

        self.stats.reads.fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes_read
            .fetch_add(read_len as u64, Ordering::Relaxed);
        Ok(read_len)
    }

    pub fn read(&self, ino: u64, offset: u64, size: usize) -> FsResult<Vec<u8>> {
        if size == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; size];
        let n = self.read_into(ino, offset, &mut out)?;
        out.truncate(n);
        Ok(out)
    }

    fn read_inode_unlocked(&self, inode: &Inode, offset: u64, size: usize) -> FsResult<Vec<u8>> {
        if offset >= inode.size {
            return Ok(Vec::new());
        }
        let read_len = size.min((inode.size - offset) as usize);
        let mut out = vec![0u8; read_len];
        match &inode.kind {
            InodeKind::Regular(FileContent::Inline(data)) => {
                let off = (offset as usize).min(data.len());
                let end = (off + read_len).min(data.len());
                if end > off {
                    out[..end - off].copy_from_slice(&data[off..end]);
                }
            }
            InodeKind::Regular(FileContent::Extents(map)) => {
                let req_end = offset + read_len as u64;
                if let Some((_, ext)) = map.range(..=offset).next_back() {
                    if ext.logical_offset + (ext.logical_len as u64) > offset {
                        let ov_start = offset.max(ext.logical_offset);
                        let ov_end = req_end.min(ext.logical_offset + ext.logical_len as u64);
                        if ov_start < ov_end {
                            let d = (ov_start - offset) as usize;
                            let l = (ov_end - ov_start) as usize;
                            self.read_from_extent(ext, ov_start, &mut out[d..d + l])?;
                        }
                    }
                }
                for (_, ext) in map.range((offset + 1)..req_end) {
                    let ov_start = offset.max(ext.logical_offset);
                    let ov_end = req_end.min(ext.logical_offset + ext.logical_len as u64);
                    if ov_start < ov_end {
                        let d = (ov_start - offset) as usize;
                        let l = (ov_end - ov_start) as usize;
                        self.read_from_extent(ext, ov_start, &mut out[d..d + l])?;
                    }
                }
            }
            _ => return Err(FsError::IsDir),
        }
        Ok(out)
    }

    /// Read `[logical_pos .. logical_pos + dst.len())` from a single `Extent`, validating checksums!
    fn read_from_extent(&self, ext: &Extent, logical_pos: u64, dst: &mut [u8]) -> FsResult<()> {
        let seg = ReadSeg {
            logical_offset: ext.logical_offset,
            logical_len: ext.logical_len,
            phys_block: ext.phys_block,
            phys_blocks: ext.phys_blocks,
            stored_len: ext.stored_len,
            compressed: ext.compressed,
            extent_checksum: ext.extent_checksum,
            ov_start: logical_pos,
            ov_end: logical_pos + dst.len() as u64,
            crc_off: 0,
            crc_len: 0,
        };
        let crc_slice =
            if !ext.compressed && !ext.block_crcs.is_empty() && logical_pos >= ext.logical_offset {
                let rel = (logical_pos - ext.logical_offset) as usize;
                let start_blk = rel / BLOCK_SIZE_USIZE;
                let end_blk = (rel + dst.len()).div_ceil(BLOCK_SIZE_USIZE);
                if start_blk < ext.block_crcs.len() {
                    &ext.block_crcs[start_blk..end_blk.min(ext.block_crcs.len())]
                } else {
                    &[]
                }
            } else {
                &[]
            };
        self.read_segment_slice(&seg, crc_slice, logical_pos, dst)
    }

    /// Read `[logical_pos .. logical_pos + dst.len())` described by `seg` + `crc_slice`,
    /// validating bounds and checksums with zero heap allocations on steady-state uncompressed reads.
    fn read_segment_slice(
        &self,
        seg: &ReadSeg,
        crc_slice: &[u32],
        logical_pos: u64,
        dst: &mut [u8],
    ) -> FsResult<()> {
        // Extents are validated at mount and built by this code, but a read must never trust
        // them blindly: all slicing below is checked against the extent's own geometry.
        let corrupt = |m: &str| {
            Err(FsError::Corrupt(format!(
                "extent at block {}: {m}",
                seg.phys_block
            )))
        };
        let phys_bytes = seg.phys_blocks as usize * BLOCK_SIZE_USIZE;
        if logical_pos < seg.logical_offset
            || (logical_pos - seg.logical_offset) as usize + dst.len() > seg.logical_len as usize
        {
            return corrupt("read range outside the extent");
        }
        let rel = (logical_pos - seg.logical_offset) as usize;
        if seg.compressed {
            if seg.stored_len == 0
                || seg.stored_len as usize > phys_bytes
                || seg.logical_len as usize > MAX_RAW_EXTENT
            {
                return corrupt("compressed extent sizes are inconsistent");
            }
            let raw_buf = self
                .dev
                .read_blocks(seg.phys_block, seg.phys_blocks as usize)?;
            let stored = &raw_buf[..seg.stored_len as usize];
            if !verify_checksum(self.checksum, stored, seg.extent_checksum) {
                return Err(FsError::Corrupt(format!(
                    "compressed extent checksum mismatch at phys_block {}",
                    seg.phys_block
                )));
            }
            with_decompressed_extent(stored, seg.logical_len as usize, |decompressed| {
                dst.copy_from_slice(&decompressed[rel..rel + dst.len()]);
                Ok(())
            })
        } else {
            if rel + dst.len() > phys_bytes {
                return corrupt("read range beyond the physical blocks");
            }
            // Uncompressed extent: ZERO-COPY direct DMA into `dst` when 4 KiB-aligned!
            let start_blk = rel / BLOCK_SIZE_USIZE;
            let end_blk = (rel + dst.len()).div_ceil(BLOCK_SIZE_USIZE);
            let num_blks = end_blk - start_blk;
            let inner_off = rel - start_blk * BLOCK_SIZE_USIZE;

            if inner_off == 0
                && dst.len() == num_blks * BLOCK_SIZE_USIZE
                && ((dst.as_ptr() as usize) & (BLOCK_SIZE_USIZE - 1) == 0)
            {
                let phys_off = (seg.phys_block + start_blk as u64) * BLOCK_SIZE_U64;
                self.dev.read_aligned_slice(phys_off, dst)?;
                for (b, &expected_crc) in crc_slice.iter().enumerate().take(num_blks) {
                    let slice = &dst[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                    let actual = block_crc32c(slice);
                    if actual != expected_crc {
                        return Err(FsError::Corrupt(format!(
                            "data block CRC32C mismatch at phys_block {} (expected {expected_crc:#x}, got {actual:#x})",
                            seg.phys_block + (start_blk + b) as u64
                        )));
                    }
                }
                return Ok(());
            }

            let raw_buf = self
                .dev
                .read_blocks(seg.phys_block + start_blk as u64, num_blks)?;

            for (b, &expected_crc) in crc_slice.iter().enumerate().take(num_blks) {
                let slice = &raw_buf[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                let actual = block_crc32c(slice);
                if actual != expected_crc {
                    return Err(FsError::Corrupt(format!(
                        "data block CRC32C mismatch at phys_block {} (expected {expected_crc:#x}, got {actual:#x})",
                        seg.phys_block + (start_blk + b) as u64
                    )));
                }
            }

            dst.copy_from_slice(&raw_buf[inner_off..inner_off + dst.len()]);
            Ok(())
        }
    }

    pub fn write(&self, ino: u64, offset: u64, data: &[u8]) -> FsResult<usize> {
        if ino == VIRTUAL_CTL_INO {
            let cmd = std::str::from_utf8(data)
                .map_err(|_| FsError::InvalidArg("non-UTF8 control command"))?
                .trim();
            let parts: Vec<&str> = cmd.split_whitespace().collect();
            match parts.as_slice() {
                ["snapshot", "create", name] => {
                    self.create_snapshot(name)?;
                }
                ["snapshot", "delete", name] => {
                    self.delete_snapshot(name)?;
                }
                ["snapshot", "restore", name] => {
                    self.restore_snapshot(name)?;
                }
                ["checkpoint"] => {
                    self.checkpoint()?;
                }
                _ => return Err(FsError::InvalidArg("unknown .granfs/ctl command")),
            }
            return Ok(data.len());
        }
        if is_virtual_ino(ino) {
            return Err(FsError::ReadOnly);
        }
        if data.is_empty() {
            return Ok(0);
        }
        let q = self.begin_mutation()?;
        let write_end = offset
            .checked_add(data.len() as u64)
            .ok_or(FsError::InvalidArg("write offset overflow"))?;

        // PARALLEL CoW FAST PATH: when overwriting or extending an already-extent-backed file on
        // 4 KiB boundaries (not touching a partial compressed extent), allocate new CoW blocks,
        // compute per-block CRC32Cs, and issue O_DIRECT device writes concurrently across worker
        // threads BEFORE taking `write_lock(ino)`. `write_lock(ino)` is held only for the tiny
        // metadata splice + WAL buffer step (~2 us), preserving 100% H2 CoW crash-safety while
        // eliminating per-inode serialization across storage I/O.
        if (offset & (BLOCK_SIZE_U64 - 1)) == 0 && (data.len() & (BLOCK_SIZE_USIZE - 1)) == 0 {
            if let Some(n) = self.try_parallel_aligned_cow_write(ino, offset, write_end, data)? {
                self.finish_mutation(q)?;
                return Ok(n);
            }
        }

        let (n, to_free, wal_seq) = {
            // One writer at a time per inode: RMW / inline promotion must not interleave with
            // another writer (or truncate/punch/reflink) of the same file.
            let _wl = self.write_lock(ino);
            self.write_locked(ino, offset, data)?
        };
        self.free_physical_ranges(to_free, wal_seq);
        self.finish_mutation(q)?;
        Ok(n)
    }

    #[inline]
    fn has_partial_compressed_overlap(
        map: &BTreeMap<u64, Extent>,
        aligned_start: u64,
        aligned_end: u64,
    ) -> bool {
        if let Some(ext) = Self::find_extent_covering(map, aligned_start) {
            if ext.compressed && ext.logical_offset < aligned_start {
                return true;
            }
        }
        let last_blk_off = aligned_end.saturating_sub(BLOCK_SIZE_U64);
        if let Some(ext) = Self::find_extent_covering(map, last_blk_off) {
            let ext_end = ext.logical_offset + ext.logical_len as u64;
            if ext.compressed && ext_end > aligned_end {
                return true;
            }
        }
        false
    }

    fn commit_extent_write_under_wl(
        &self,
        arc: &Arc<RwLock<Inode>>,
        ino: u64,
        range_start: u64,
        range_end: u64,
        write_end: u64,
        data_len: usize,
        fresh: Vec<Extent>,
        now: Timestamp,
        reject_partial_compressed: bool,
    ) -> FsResult<Result<(Vec<(u64, u64)>, u64), Vec<Extent>>> {
        let mut g = arc.write();
        if g.reclaimed {
            drop(g);
            return Ok(Err(fresh));
        }
        let InodeKind::Regular(ref mut content) = g.kind else {
            drop(g);
            return Err(FsError::IsDir);
        };
        let to_free = match content {
            FileContent::Extents(map) => {
                if reject_partial_compressed
                    && Self::has_partial_compressed_overlap(map, range_start, range_end)
                {
                    drop(g);
                    return Ok(Err(fresh));
                }
                Self::splice_extents_in_map(map, range_start, range_end, fresh.clone())
            }
            FileContent::Inline(_) => {
                if reject_partial_compressed {
                    drop(g);
                    return Ok(Err(fresh));
                }
                g.kind = InodeKind::Regular(FileContent::Extents(BTreeMap::new()));
                if let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind {
                    Self::splice_extents_in_map(map, range_start, range_end, fresh.clone())
                } else {
                    Vec::new()
                }
            }
        };
        g.extent_gen = g.extent_gen.wrapping_add(1);
        g.size = g.size.max(write_end);
        g.mtime = now;
        g.ctime = now;
        let wal_rec = WalRecord::ReplaceExtents {
            ino,
            range_start,
            range_end,
            new_extents: fresh,
            size: g.size,
            mtime: now,
        };
        drop(g);

        let wal_seq = self.wal.buffer_batch(&[wal_rec]);
        self.stats.writes.fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes_written
            .fetch_add(data_len as u64, Ordering::Relaxed);
        Ok(Ok((to_free, wal_seq)))
    }

    fn try_parallel_aligned_cow_write(
        &self,
        ino: u64,
        offset: u64,
        write_end: u64,
        data: &[u8],
    ) -> FsResult<Option<usize>> {
        let arc = self.get_inode(ino)?;
        {
            let g = arc.read();
            if g.reclaimed {
                return Err(FsError::NotFound);
            }
            if !g.is_reg() {
                return Err(FsError::IsDir);
            }
            let InodeKind::Regular(FileContent::Extents(map)) = &g.kind else {
                return Ok(None);
            };
            if Self::has_partial_compressed_overlap(map, offset, write_end) {
                return Ok(None);
            }
        }

        let mut fresh = Vec::new();
        let ag_hint = ino ^ (offset >> 22);
        if let Err(e) = self.write_chunked_extents_into(ag_hint, offset, data, &mut fresh) {
            self.discard_extents(&fresh);
            return Err(e);
        }

        let now = Timestamp::now();
        let (to_free, wal_seq) = {
            let _wl = self.write_lock(ino);
            match self.commit_extent_write_under_wl(
                &arc,
                ino,
                offset,
                write_end,
                write_end,
                data.len(),
                fresh,
                now,
                true,
            ) {
                Ok(Ok(committed)) => committed,
                Ok(Err(unused_fresh)) => {
                    // Concurrent truncate-to-inline, reclaim, or compressed overlap arrived
                    // while we wrote blocks off-lock: discard unused blocks and retry under `_wl`.
                    let is_reclaimed = arc.read().reclaimed;
                    self.discard_extents(&unused_fresh);
                    if is_reclaimed {
                        return Err(FsError::NotFound);
                    }
                    let (n, to_free, wal_seq) = self.write_locked(ino, offset, data)?;
                    drop(_wl);
                    self.free_physical_ranges(to_free, wal_seq);
                    return Ok(Some(n));
                }
                Err(e) => return Err(e),
            }
        };
        self.free_physical_ranges(to_free, wal_seq);
        Ok(Some(data.len()))
    }

    /// Body of `write`. Caller holds the quiesce read guard and this inode's `write_lock`.
    ///
    /// All new extents are allocated and written *before* the inode is modified; any failure
    /// releases them again, so a failed write (ENOSPC, EIO) neither leaks blocks nor alters the
    /// file. Data is never overwritten in place: every overwrite is copy-on-write, so a crash or a
    /// concurrent reader only ever sees the complete old or the complete new version of a block.
    fn write_locked(
        &self,
        ino: u64,
        offset: u64,
        data: &[u8],
    ) -> FsResult<(usize, Vec<(u64, u64)>, u64)> {
        let arc = self.get_inode(ino)?;
        let write_end = offset
            .checked_add(data.len() as u64)
            .ok_or(FsError::InvalidArg("write offset overflow"))?;
        let now = Timestamp::now();

        // FAST PATH 1: Inline small files (<= 3,584 bytes) — ZERO data block allocation & ZERO data I/O!
        {
            let mut g_guard = arc.write();
            let g = &mut *g_guard;
            if g.reclaimed {
                return Err(FsError::NotFound);
            }
            if !g.is_reg() {
                return Err(FsError::IsDir);
            }
            if let InodeKind::Regular(FileContent::Inline(buf)) = &mut g.kind {
                if (write_end as usize) <= INLINE_MAX_SIZE {
                    let end = write_end as usize;
                    if buf.len() < end {
                        buf.resize(end, 0);
                    }
                    buf[offset as usize..end].copy_from_slice(data);
                    g.extent_gen = g.extent_gen.wrapping_add(1);
                    g.size = g.size.max(write_end);
                    g.mtime = now;
                    g.ctime = now;
                    let wal_rec = WalRecord::SetInlineData {
                        ino,
                        data: buf.clone(),
                        size: g.size,
                        mtime: now,
                    };
                    drop(g_guard);
                    let wal_seq = self.wal.buffer_batch(&[wal_rec]);
                    self.stats.writes.fetch_add(1, Ordering::Relaxed);
                    self.stats.inline_writes.fetch_add(1, Ordering::Relaxed);
                    self.stats
                        .bytes_written
                        .fetch_add(data.len() as u64, Ordering::Relaxed);
                    return Ok((data.len(), Vec::new(), wal_seq));
                }
            }
        }

        // EXTENT WRITE PATH (supports inline->extent promotion, aligned zero-amplification CoW, and unaligned boundary RMW).
        let mut aligned_start = align_down(offset, BLOCK_SIZE_U64);
        let mut aligned_end = align_up(write_end as usize, BLOCK_SIZE_USIZE) as u64;

        // Snapshot inline promotion or any boundary/compressed extents requiring preservation.
        let (promoted_inline, preserved_exts): (Option<Vec<u8>>, Vec<Extent>) = {
            let g = arc.read();
            match &g.kind {
                InodeKind::Regular(FileContent::Inline(inline_bytes)) => {
                    (Some(inline_bytes.clone()), Vec::new())
                }
                InodeKind::Regular(FileContent::Extents(map)) => {
                    let mut pres = Vec::new();
                    // Check if any compressed extent is partially overlapped; if so, expand range to cover it cleanly.
                    if let Some(ext) = Self::find_extent_covering(map, aligned_start) {
                        if ext.compressed && ext.logical_offset < aligned_start {
                            aligned_start = ext.logical_offset;
                        }
                    }
                    let last_blk_off = aligned_end.saturating_sub(BLOCK_SIZE_U64);
                    if let Some(ext) = Self::find_extent_covering(map, last_blk_off) {
                        let ext_end = ext.logical_offset + ext.logical_len as u64;
                        if ext.compressed && ext_end > aligned_end {
                            aligned_end = ext_end;
                        }
                    }

                    let need_head = offset > aligned_start;
                    let need_tail = write_end < aligned_end;
                    if need_head || need_tail {
                        // Collect overlapping extents touching preserved head or tail regions.
                        if let Some(ext) = Self::find_extent_covering(map, aligned_start) {
                            pres.push(ext.clone());
                        }
                        for (_, ext) in map.range((aligned_start + 1)..aligned_end) {
                            if ext.logical_offset < offset
                                || ext.logical_offset + ext.logical_len as u64 > write_end
                            {
                                pres.push(ext.clone());
                            }
                        }
                    }
                    (None, pres)
                }
                _ => return Err(FsError::IsDir),
            }
        };

        let head_pad = (offset - aligned_start) as usize;
        let tail_pad = (aligned_end - write_end) as usize;

        // Every extent allocated below is pushed to `fresh`; if anything fails they are all freed.
        let mut fresh: Vec<Extent> = Vec::new();
        let built: FsResult<(u64, u64)> = (|| {
            // If promoting from Inline, preserve existing inline bytes without materializing sparse holes!
            if let Some(inline_bytes) = &promoted_inline {
                if inline_bytes.is_empty() {
                    // Empty inline file promoted at arbitrary offset: keep [0..aligned_start) as a true sparse hole!
                    let total_aligned = (aligned_end - aligned_start) as usize;
                    let mut buf = vec![0u8; total_aligned];
                    buf[head_pad..head_pad + data.len()].copy_from_slice(data);
                    self.write_chunked_extents_into(ino, aligned_start, &buf, &mut fresh)?;
                    Ok((aligned_start, aligned_end))
                } else {
                    let inline_aligned = align_up(inline_bytes.len(), BLOCK_SIZE_USIZE) as u64;
                    if aligned_start >= inline_aligned {
                        // Disjoint: write inline data at block 0 and new data at aligned_start, leaving middle sparse!
                        fresh.push(self.write_new_extent(ino, 0, inline_bytes)?);
                        let total_aligned = (aligned_end - aligned_start) as usize;
                        let mut buf = vec![0u8; total_aligned];
                        buf[head_pad..head_pad + data.len()].copy_from_slice(data);
                        self.write_chunked_extents_into(ino, aligned_start, &buf, &mut fresh)?;
                        Ok((0u64, aligned_end))
                    } else {
                        let merged_len = align_up(
                            (write_end as usize).max(inline_bytes.len()),
                            BLOCK_SIZE_USIZE,
                        );
                        let mut merged = vec![0u8; merged_len];
                        merged[..inline_bytes.len()].copy_from_slice(inline_bytes);
                        merged[offset as usize..write_end as usize].copy_from_slice(data);
                        self.write_chunked_extents_into(ino, 0, &merged, &mut fresh)?;
                        Ok((0u64, merged_len as u64))
                    }
                }
            } else if head_pad == 0 && tail_pad == 0 {
                // FAST PATH 2: Perfectly 4 KiB-aligned write (e.g., kernel writeback cache 4 KiB..1 MiB writes & O_DIRECT!).
                // ZERO read amplification!
                self.write_chunked_extents_into(ino, aligned_start, data, &mut fresh)?;
                Ok((aligned_start, aligned_end))
            } else {
                // Unaligned write or partial compressed extent overwrite: preserve untouched prefix/suffix bytes!
                let total_aligned = (aligned_end - aligned_start) as usize;
                let mut buf = vec![0u8; total_aligned];
                for ext in &preserved_exts {
                    let es = ext.logical_offset;
                    let ee = es + ext.logical_len as u64;
                    // Copy prefix portion `[aligned_start .. offset)` if overlapped
                    if head_pad > 0 {
                        let ps = aligned_start.max(es);
                        let pe = offset.min(ee);
                        if ps < pe {
                            let d = (ps - aligned_start) as usize;
                            let l = (pe - ps) as usize;
                            self.read_from_extent(ext, ps, &mut buf[d..d + l])?;
                        }
                    }
                    // Copy suffix portion `[write_end .. aligned_end)` if overlapped
                    if tail_pad > 0 {
                        let ss = write_end.max(es);
                        let se = aligned_end.min(ee);
                        if ss < se {
                            let d = (ss - aligned_start) as usize;
                            let l = (se - ss) as usize;
                            self.read_from_extent(ext, ss, &mut buf[d..d + l])?;
                        }
                    }
                }
                buf[head_pad..head_pad + data.len()].copy_from_slice(data);
                self.write_chunked_extents_into(ino, aligned_start, &buf, &mut fresh)?;
                Ok((aligned_start, aligned_end))
            }
        })();
        let (final_range_start, final_range_end) = match built {
            Ok(r) => r,
            Err(e) => {
                self.discard_extents(&fresh);
                return Err(e);
            }
        };

        // Commit extents to inode under brief write lock and splice out overwritten ranges (1.0x write amplification!).
        match self.commit_extent_write_under_wl(
            &arc,
            ino,
            final_range_start,
            final_range_end,
            write_end,
            data.len(),
            fresh,
            now,
            false,
        ) {
            Ok(Ok((to_free, wal_seq))) => Ok((data.len(), to_free, wal_seq)),
            Ok(Err(unused_fresh)) => {
                self.discard_extents(&unused_fresh);
                Err(FsError::NotFound)
            }
            Err(e) => Err(e),
        }
    }

    /// Write a 4 KiB-aligned byte slice as one or more contiguous CoW extents, batching multi-chunk
    /// device writes into a single `io_uring` submission and rolling back all allocations on error.
    fn write_chunked_extents_into(
        &self,
        hint_ino: u64,
        base_logical_offset: u64,
        aligned_data: &[u8],
        out: &mut Vec<Extent>,
    ) -> FsResult<()> {
        let chunk_limit = match self.compression {
            CompressionMode::Off => MAX_RAW_EXTENT,
            CompressionMode::AdaptiveLz4 | CompressionMode::AlwaysLz4 => MAX_COMPRESSED_CHUNK,
        };
        if aligned_data.len() <= chunk_limit {
            out.push(self.write_new_extent(hint_ino, base_logical_offset, aligned_data)?);
            return Ok(());
        }

        enum WriteSrc<'a> {
            Borrowed(&'a [u8]),
            Pooled(AlignedBuf),
        }
        struct PreparedChunk<'a> {
            ext: Extent,
            src: WriteSrc<'a>,
            saved_bytes: u64,
        }

        let num_chunks = aligned_data.len().div_ceil(chunk_limit);
        let mut prepared: Vec<PreparedChunk<'_>> = Vec::with_capacity(num_chunks);
        let rollback = |chunks: &[PreparedChunk<'_>]| {
            for c in chunks {
                let _ = self
                    .allocator
                    .dec_ref(c.ext.phys_block, c.ext.phys_blocks as u64);
            }
        };

        let mut pos = 0usize;
        while pos < aligned_data.len() {
            let take = chunk_limit.min(aligned_data.len() - pos);
            let slice = &aligned_data[pos..pos + take];
            let logical_offset = base_logical_offset + pos as u64;
            let logical_aligned_len = align_up(slice.len(), BLOCK_SIZE_USIZE);

            if let Some(compressed) = maybe_compress_extent(self.compression, slice) {
                let phys_aligned_len = align_up(compressed.len(), BLOCK_SIZE_USIZE);
                let phys_blocks = (phys_aligned_len / BLOCK_SIZE_USIZE) as u32;
                let phys_block = match self.alloc_blocks(hint_ino, phys_blocks as u64) {
                    Ok(b) => b,
                    Err(e) => {
                        rollback(&prepared);
                        return Err(e);
                    }
                };
                let checksum = compute_checksum(self.checksum, &compressed);
                let Some(mut abuf) = self.dev.pool().try_acquire(phys_aligned_len) else {
                    let _ = self.allocator.dec_ref(phys_block, phys_blocks as u64);
                    rollback(&prepared);
                    return Err(FsError::Io(granfs_io::IoError::Os(
                        std::io::Error::from_raw_os_error(libc::ENOMEM),
                    )));
                };
                abuf[..compressed.len()].copy_from_slice(&compressed);
                abuf.zero_tail(compressed.len(), phys_aligned_len);
                let saved = logical_aligned_len.saturating_sub(phys_aligned_len) as u64;
                prepared.push(PreparedChunk {
                    ext: Extent {
                        logical_offset,
                        logical_len: slice.len() as u32,
                        phys_block,
                        phys_blocks,
                        stored_len: compressed.len() as u32,
                        compressed: true,
                        extent_checksum: checksum,
                        block_crcs: Vec::new(),
                    },
                    src: WriteSrc::Pooled(abuf),
                    saved_bytes: saved,
                });
            } else {
                let phys_blocks = (logical_aligned_len / BLOCK_SIZE_USIZE) as u32;
                let phys_block = match self.alloc_blocks(hint_ino, phys_blocks as u64) {
                    Ok(b) => b,
                    Err(e) => {
                        rollback(&prepared);
                        return Err(e);
                    }
                };
                let mut block_crcs = Vec::with_capacity(phys_blocks as usize);
                let zero_copy_ready = slice.len() == logical_aligned_len
                    && ((slice.as_ptr() as usize) & (BLOCK_SIZE_USIZE - 1) == 0);
                let src = if zero_copy_ready {
                    for b in 0..phys_blocks as usize {
                        let blk = &slice[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                        block_crcs.push(block_crc32c(blk));
                    }
                    WriteSrc::Borrowed(slice)
                } else {
                    let Some(mut abuf) = self.dev.pool().try_acquire(logical_aligned_len) else {
                        let _ = self.allocator.dec_ref(phys_block, phys_blocks as u64);
                        rollback(&prepared);
                        return Err(FsError::Io(granfs_io::IoError::Os(
                            std::io::Error::from_raw_os_error(libc::ENOMEM),
                        )));
                    };
                    abuf[..slice.len()].copy_from_slice(slice);
                    abuf.zero_tail(slice.len(), logical_aligned_len);
                    for b in 0..phys_blocks as usize {
                        let blk = &abuf[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                        block_crcs.push(block_crc32c(blk));
                    }
                    WriteSrc::Pooled(abuf)
                };
                prepared.push(PreparedChunk {
                    ext: Extent {
                        logical_offset,
                        logical_len: logical_aligned_len as u32,
                        phys_block,
                        phys_blocks,
                        stored_len: logical_aligned_len as u32,
                        compressed: false,
                        extent_checksum: 0,
                        block_crcs,
                    },
                    src,
                    saved_bytes: 0,
                });
            }
            pos += take;
        }

        let write_ops: Vec<WriteSliceOp<'_>> = prepared
            .iter()
            .map(|c| {
                let bytes = match &c.src {
                    WriteSrc::Borrowed(s) => *s,
                    WriteSrc::Pooled(b) => &b[..],
                };
                WriteSliceOp {
                    offset: c.ext.phys_block * BLOCK_SIZE_U64,
                    src: bytes,
                }
            })
            .collect();

        if let Err(e) = self.dev.write_batch_slices(&write_ops) {
            rollback(&prepared);
            return Err(e.into());
        }
        self.dev.note_data_write();

        for c in prepared {
            if c.ext.compressed {
                self.stats
                    .extents_compressed
                    .fetch_add(1, Ordering::Relaxed);
                self.stats
                    .bytes_saved_compression
                    .fetch_add(c.saved_bytes, Ordering::Relaxed);
            }
            out.push(c.ext);
        }
        Ok(())
    }

    /// Compress (if beneficial), checksum, allocate contiguous physical blocks, and write directly via `BlockDevice`.
    fn write_new_extent(
        &self,
        hint_ino: u64,
        logical_offset: u64,
        raw_aligned: &[u8],
    ) -> FsResult<Extent> {
        let logical_aligned_len = align_up(raw_aligned.len(), BLOCK_SIZE_USIZE);

        if let Some(compressed) = maybe_compress_extent(self.compression, raw_aligned) {
            let phys_aligned_len = align_up(compressed.len(), BLOCK_SIZE_USIZE);
            let phys_blocks = (phys_aligned_len / BLOCK_SIZE_USIZE) as u32;
            let phys_block = self.alloc_blocks(hint_ino, phys_blocks as u64)?;

            let checksum = compute_checksum(self.checksum, &compressed);
            let mut abuf = self.dev.alloc_buf(phys_aligned_len);
            abuf[..compressed.len()].copy_from_slice(&compressed);
            abuf.zero_tail(compressed.len(), phys_aligned_len);

            if let Err(e) = self.dev.write_aligned(phys_block * BLOCK_SIZE_U64, &abuf) {
                let _ = self.allocator.dec_ref(phys_block, phys_blocks as u64);
                return Err(e.into());
            }
            self.dev.note_data_write();

            let saved = logical_aligned_len.saturating_sub(phys_aligned_len) as u64;
            self.stats
                .extents_compressed
                .fetch_add(1, Ordering::Relaxed);
            self.stats
                .bytes_saved_compression
                .fetch_add(saved, Ordering::Relaxed);

            return Ok(Extent {
                logical_offset,
                logical_len: raw_aligned.len() as u32,
                phys_block,
                phys_blocks,
                stored_len: compressed.len() as u32,
                compressed: true,
                extent_checksum: checksum,
                block_crcs: Vec::new(),
            });
        }

        // Uncompressed extent with per-4 KiB-block SSE4.2 CRC32C checksums (ZERO-COPY when aligned!)
        let phys_blocks = (logical_aligned_len / BLOCK_SIZE_USIZE) as u32;
        let phys_block = self.alloc_blocks(hint_ino, phys_blocks as u64)?;

        let mut block_crcs = Vec::with_capacity(phys_blocks as usize);
        let zero_copy_ready = raw_aligned.len() == logical_aligned_len
            && ((raw_aligned.as_ptr() as usize) & (BLOCK_SIZE_USIZE - 1) == 0);

        if zero_copy_ready {
            for b in 0..phys_blocks as usize {
                let blk = &raw_aligned[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                block_crcs.push(block_crc32c(blk));
            }
            if let Err(e) = self
                .dev
                .write_aligned_slice(phys_block * BLOCK_SIZE_U64, raw_aligned)
            {
                let _ = self.allocator.dec_ref(phys_block, phys_blocks as u64);
                return Err(e.into());
            }
        } else {
            let mut abuf = self.dev.alloc_buf(logical_aligned_len);
            abuf[..raw_aligned.len()].copy_from_slice(raw_aligned);
            abuf.zero_tail(raw_aligned.len(), logical_aligned_len);

            for b in 0..phys_blocks as usize {
                let blk = &abuf[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                block_crcs.push(block_crc32c(blk));
            }

            if let Err(e) = self.dev.write_aligned(phys_block * BLOCK_SIZE_U64, &abuf) {
                let _ = self.allocator.dec_ref(phys_block, phys_blocks as u64);
                return Err(e.into());
            }
        }
        self.dev.note_data_write();

        Ok(Extent {
            logical_offset,
            logical_len: logical_aligned_len as u32,
            phys_block,
            phys_blocks,
            stored_len: logical_aligned_len as u32,
            compressed: false,
            extent_checksum: 0,
            block_crcs,
        })
    }

    #[inline]
    fn find_extent_covering(map: &BTreeMap<u64, Extent>, offset: u64) -> Option<&Extent> {
        let (_, ext) = map.range(..=offset).next_back()?;
        if ext.logical_offset + ext.logical_len as u64 > offset {
            Some(ext)
        } else {
            None
        }
    }

    /// Splice `[range_start .. range_end)` out of `map` and insert `new_extents`.
    /// Uncompressed extents partially overlapping the range are split in O(1) so ONLY overwritten
    /// physical blocks are returned in `to_free`!
    fn splice_extents_in_map(
        map: &mut BTreeMap<u64, Extent>,
        range_start: u64,
        range_end: u64,
        new_extents: Vec<Extent>,
    ) -> Vec<(u64, u64)> {
        let mut to_free = Vec::new();
        let mut stack_keys = [0u64; 8];
        let mut stack_len = 0usize;
        let mut overflow_keys: Option<Vec<u64>> = None;

        let mut push_key = |k: u64| {
            if let Some(ref mut v) = overflow_keys {
                v.push(k);
            } else if stack_len < stack_keys.len() {
                stack_keys[stack_len] = k;
                stack_len += 1;
            } else {
                let mut v = Vec::with_capacity(16);
                v.extend_from_slice(&stack_keys);
                v.push(k);
                overflow_keys = Some(v);
            }
        };

        if let Some((&k, ext)) = map.range(..=range_start).next_back() {
            if ext.logical_offset + ext.logical_len as u64 > range_start {
                push_key(k);
            }
        }
        for (&k, _) in map.range((range_start.saturating_add(1))..range_end) {
            push_key(k);
        }

        let keys_len = overflow_keys.as_ref().map_or(stack_len, Vec::len);
        for idx in 0..keys_len {
            let k = overflow_keys
                .as_ref()
                .map_or_else(|| stack_keys[idx], |v| v[idx]);
            let Some(ext) = map.remove(&k) else {
                continue;
            };
            let ext_start = ext.logical_offset;
            let ext_end = ext_start + ext.logical_len as u64;

            if !ext.compressed {
                // Left surviving prefix `[ext_start .. range_start)`
                let left_end = range_start.min(ext_end);
                if left_end > ext_start {
                    let left_blks = ((left_end - ext_start) / BLOCK_SIZE_U64) as usize;
                    if left_blks > 0 {
                        let left_ext = Extent {
                            logical_offset: ext_start,
                            logical_len: (left_blks * BLOCK_SIZE_USIZE) as u32,
                            phys_block: ext.phys_block,
                            phys_blocks: left_blks as u32,
                            stored_len: (left_blks * BLOCK_SIZE_USIZE) as u32,
                            compressed: false,
                            extent_checksum: 0,
                            block_crcs: ext.block_crcs[..left_blks.min(ext.block_crcs.len())]
                                .to_vec(),
                        };
                        map.insert(left_ext.logical_offset, left_ext);
                    }
                }

                // Right surviving suffix `[range_end .. ext_end)`
                let right_start = range_end.max(ext_start);
                if right_start < ext_end {
                    let skip_blks = ((right_start - ext_start) / BLOCK_SIZE_U64) as usize;
                    let right_blks = (ext.phys_blocks as usize).saturating_sub(skip_blks);
                    if right_blks > 0 {
                        let right_ext = Extent {
                            logical_offset: right_start,
                            logical_len: (right_blks * BLOCK_SIZE_USIZE) as u32,
                            phys_block: ext.phys_block + skip_blks as u64,
                            phys_blocks: right_blks as u32,
                            stored_len: (right_blks * BLOCK_SIZE_USIZE) as u32,
                            compressed: false,
                            extent_checksum: 0,
                            block_crcs: if skip_blks < ext.block_crcs.len() {
                                ext.block_crcs[skip_blks..].to_vec()
                            } else {
                                Vec::new()
                            },
                        };
                        map.insert(right_ext.logical_offset, right_ext);
                    }
                }

                // Exact overwritten middle physical blocks `[ov_start .. ov_end)` -> free!
                let ov_start = range_start.max(ext_start);
                let ov_end = range_end.min(ext_end);
                if ov_end > ov_start {
                    let skip_blks = (ov_start - ext_start) / BLOCK_SIZE_U64;
                    let ov_blks = (ov_end - ov_start).div_ceil(BLOCK_SIZE_U64);
                    let clamped_blks =
                        ov_blks.min((ext.phys_blocks as u64).saturating_sub(skip_blks));
                    if clamped_blks > 0 {
                        to_free.push((ext.phys_block + skip_blks, clamped_blks));
                    }
                }
            } else {
                // Compressed extent overlapped: free whole old compressed physical blocks.
                // Note: partial overwrites on compressed extents are rare and handled safely by
                // preserving untouched head/tail via boundary read if needed (handled below for fallocate/write).
                to_free.push((ext.phys_block, ext.phys_blocks as u64));
            }
        }

        for ext in new_extents {
            map.insert(ext.logical_offset, ext);
        }
        to_free
    }

    /// Drop one reference from each range. Blocks whose last reference goes away are quarantined
    /// until WAL sequence `seq` is durable (see `ExtentAllocator::dec_ref_deferred`).
    fn free_physical_ranges(&self, ranges: Vec<(u64, u64)>, seq: u64) {
        for (phys_block, count) in ranges {
            // Ranges come from validated extents; an out-of-range one is simply ignored.
            let _ = self.allocator.dec_ref_deferred(phys_block, count, seq);
        }
    }

    // -------------------------------------------------------------------------
    // Advanced Features: O(1) CoW Reflinks, Fallocate, Lseek, Xattrs, Snapshots
    // -------------------------------------------------------------------------

    /// `copy_file_range` / `FICLONE`: O(1) zero-copy CoW reflink for the block-aligned middle of
    /// the range; any partial leading/trailing block is copied byte-for-byte, so destination bytes
    /// outside `[off_out, off_out + len)` are never touched.
    pub fn copy_file_range(
        &self,
        ino_in: u64,
        off_in: u64,
        ino_out: u64,
        off_out: u64,
        len: u64,
    ) -> FsResult<u64> {
        if is_virtual_ino(ino_out) {
            return Err(FsError::ReadOnly);
        }
        if len == 0 {
            return Ok(0);
        }

        let mut copied = 0u64;
        if !is_virtual_ino(ino_in)
            && ino_in != ino_out
            && (off_in % BLOCK_SIZE_U64 == 0)
            && (off_out % BLOCK_SIZE_U64 == 0)
        {
            copied = self.try_reflink(ino_in, off_in, ino_out, off_out, len)?;
        }

        // Byte-copy whatever the reflink did not cover (everything, if it was not possible).
        while copied < len {
            let chunk = ((len - copied) as usize).min(MAX_RAW_EXTENT);
            let data = self.read(ino_in, off_in + copied, chunk)?;
            if data.is_empty() {
                break;
            }
            let n = self.write(ino_out, off_out + copied, &data)?;
            copied += n as u64;
            if data.len() < chunk {
                break;
            }
        }
        Ok(copied)
    }

    /// Reflink the whole blocks of `[off_in, off_in + len)` (clamped to the source size) onto
    /// `off_out`. Returns the number of bytes covered (0 if reflinking is not possible).
    fn try_reflink(
        &self,
        ino_in: u64,
        off_in: u64,
        ino_out: u64,
        off_out: u64,
        len: u64,
    ) -> FsResult<u64> {
        let q = self.begin_mutation()?;
        let _wl = self.write_lock(ino_out);
        let src_arc = self.get_inode(ino_in)?;
        let dst_arc = self.get_inode(ino_out)?;

        // Clone the source extents and take the CoW references while the source is still locked,
        // so they cannot be released underneath us.
        let (rl, cloned) = {
            let sg = src_arc.read();
            if off_in >= sg.size {
                return Ok(0);
            }
            let rl = align_down(len.min(sg.size - off_in), BLOCK_SIZE_U64);
            if rl == 0 {
                return Ok(0);
            }
            let InodeKind::Regular(FileContent::Extents(map)) = &sg.kind else {
                return Ok(0);
            };
            let copy_end = off_in + rl;
            let mut cloned = Vec::new();
            for (_, ext) in map.range(..copy_end) {
                let es = ext.logical_offset;
                let ee = es + ext.logical_len as u64;
                if ee <= off_in {
                    continue;
                }
                if es >= off_in && ee <= copy_end {
                    let mut c = ext.clone();
                    c.logical_offset = off_out + (es - off_in);
                    cloned.push(c);
                } else if !ext.compressed {
                    // Slice an uncompressed extent on block boundaries (all bounds are aligned).
                    let ov_s = off_in.max(es);
                    let ov_e = copy_end.min(ee);
                    let skip = ((ov_s - es) / BLOCK_SIZE_U64) as usize;
                    let blks = ((ov_e - ov_s) / BLOCK_SIZE_U64) as usize;
                    cloned.push(Extent {
                        logical_offset: off_out + (ov_s - off_in),
                        logical_len: (blks * BLOCK_SIZE_USIZE) as u32,
                        phys_block: ext.phys_block + skip as u64,
                        phys_blocks: blks as u32,
                        stored_len: (blks * BLOCK_SIZE_USIZE) as u32,
                        compressed: false,
                        extent_checksum: 0,
                        block_crcs: ext.block_crcs[skip.min(ext.block_crcs.len())
                            ..(skip + blks).min(ext.block_crcs.len())]
                            .to_vec(),
                    });
                } else {
                    // A compressed extent straddles the edge: cannot be shared partially.
                    return Ok(0);
                }
            }
            for ext in &cloned {
                self.allocator
                    .inc_ref(ext.phys_block, ext.phys_blocks as u64)?;
            }
            (rl, cloned)
        };
        let drop_clone_refs = |cloned: &[Extent]| {
            let seq = self.wal.current_seq();
            for ext in cloned {
                let _ =
                    self.allocator
                        .dec_ref_deferred(ext.phys_block, ext.phys_blocks as u64, seq);
            }
        };

        let now = Timestamp::now();
        let dst_end = off_out + rl;
        let mut dg = dst_arc.write();
        if dg.reclaimed || !dg.is_reg() {
            let err = if dg.reclaimed {
                FsError::NotFound
            } else {
                FsError::IsDir
            };
            drop(dg);
            drop_clone_refs(&cloned);
            return Err(err);
        }

        // Everything fallible first (promoting inline bytes, re-emitting what survives of a
        // compressed destination extent we would otherwise cut through).
        let mut fresh: Vec<Extent> = Vec::new();
        let prep: FsResult<(u64, u64)> = (|| match &dg.kind {
            InodeKind::Regular(FileContent::Inline(v)) => {
                let mut rs = off_out;
                if !v.is_empty() && off_out > 0 {
                    fresh.push(self.write_new_extent(ino_out, 0, v)?);
                    rs = 0;
                }
                Ok((rs, dst_end))
            }
            InodeKind::Regular(FileContent::Extents(map)) => {
                let wide = Self::widen_for_compressed(map, off_out, dst_end);
                if wide != (off_out, dst_end) {
                    self.reemit_surviving(ino_out, map, (off_out, dst_end), wide, &mut fresh)?;
                }
                Ok(wide)
            }
            _ => Err(FsError::IsDir),
        })();
        let (range_start, range_end) = match prep {
            Ok(r) => r,
            Err(e) => {
                self.discard_extents(&fresh);
                drop(dg);
                drop_clone_refs(&cloned);
                return Err(e);
            }
        };

        if !matches!(dg.kind, InodeKind::Regular(FileContent::Extents(_))) {
            dg.kind = InodeKind::Regular(FileContent::Extents(BTreeMap::new()));
        }
        let mut new_extents = fresh;
        new_extents.extend(cloned);
        let to_free = if let InodeKind::Regular(FileContent::Extents(map)) = &mut dg.kind {
            Self::splice_extents_in_map(map, range_start, range_end, new_extents.clone())
        } else {
            Vec::new()
        };
        dg.extent_gen = dg.extent_gen.wrapping_add(1);
        dg.size = dg.size.max(dst_end);
        dg.mtime = now;
        dg.ctime = now;
        let rec = WalRecord::ReplaceExtents {
            ino: ino_out,
            range_start,
            range_end,
            new_extents,
            size: dg.size,
            mtime: now,
        };
        drop(dg);

        self.log(&[rec], to_free)?;
        self.stats.reflinks.fetch_add(1, Ordering::Relaxed);
        drop(_wl);
        self.finish_mutation(q)?;
        Ok(rl)
    }

    pub fn fallocate(&self, ino: u64, mode: i32, offset: u64, length: u64) -> FsResult<()> {
        if is_virtual_ino(ino) {
            return Err(FsError::ReadOnly);
        }
        if length == 0 {
            return Ok(());
        }
        let keep_size = (mode & libc::FALLOC_FL_KEEP_SIZE) != 0;
        let punch_hole = (mode & libc::FALLOC_FL_PUNCH_HOLE) != 0;
        let zero_range = (mode & libc::FALLOC_FL_ZERO_RANGE) != 0;
        let known_flags =
            libc::FALLOC_FL_KEEP_SIZE | libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_ZERO_RANGE;
        if (mode & !known_flags) != 0 {
            return Err(FsError::NotSupported);
        }

        if punch_hole || zero_range {
            let arc = self.get_inode(ino)?;
            let end = offset
                .checked_add(length)
                .ok_or(FsError::InvalidArg("overflow"))?;
            let q = self.begin_mutation()?;
            {
                let _wl = self.write_lock(ino);
                self.punch_or_zero_locked(
                    &arc,
                    ino,
                    offset,
                    end,
                    zero_range && !keep_size && !punch_hole,
                )?;
            }
            self.finish_mutation(q)?;
            return Ok(());
        }

        // Standard preallocate (mode == 0 or FALLOC_FL_KEEP_SIZE): extend logical size if needed.
        if !keep_size {
            let arc = self.get_inode(ino)?;
            let end = offset
                .checked_add(length)
                .ok_or(FsError::InvalidArg("overflow"))?;
            let current_size = arc.read().size;
            if end > current_size {
                self.setattr(
                    ino,
                    SetAttrReq {
                        size: Some(end),
                        ..Default::default()
                    },
                )?;
            }
        }
        Ok(())
    }

    /// `FALLOC_FL_PUNCH_HOLE` / `FALLOC_FL_ZERO_RANGE`. Caller holds the quiesce read guard and the
    /// inode's `write_lock`.
    ///
    /// The zeroed range is clamped to the current file size: punching (which always implies
    /// `KEEP_SIZE`) or zeroing never grows a file as a side effect; only `ZERO_RANGE` without
    /// `KEEP_SIZE` (`extend_ok`) may extend it, by an explicit size update after the zeroing.
    fn punch_or_zero_locked(
        &self,
        arc: &Arc<RwLock<Inode>>,
        ino: u64,
        offset: u64,
        end: u64,
        extend_ok: bool,
    ) -> FsResult<()> {
        let now = Timestamp::now();
        let size = {
            let g = arc.read();
            if !g.is_reg() {
                return Err(FsError::IsDir);
            }
            g.size
        };
        let eff_end = end.min(size);

        if offset < eff_end {
            // Inline files: zero in place.
            let inline_rec = {
                let mut g_guard = arc.write();
                let g = &mut *g_guard;
                if let InodeKind::Regular(FileContent::Inline(buf)) = &mut g.kind {
                    let s = (offset as usize).min(buf.len());
                    let e = (eff_end as usize).min(buf.len());
                    buf[s..e].fill(0);
                    g.extent_gen = g.extent_gen.wrapping_add(1);
                    g.mtime = now;
                    g.ctime = now;
                    Some(WalRecord::SetInlineData {
                        ino,
                        data: buf.clone(),
                        size: g.size,
                        mtime: now,
                    })
                } else {
                    None
                }
            };
            if let Some(rec) = inline_rec {
                self.log(&[rec], Vec::new())?;
            } else {
                // Extent files: free the whole blocks inside the range, zero the partial edges.
                let mid_start = align_up(offset as usize, BLOCK_SIZE_USIZE) as u64;
                let mid_end = align_down(eff_end, BLOCK_SIZE_U64);

                if mid_end > mid_start {
                    let mut fresh: Vec<Extent> = Vec::new();
                    let (to_free, rec) = {
                        let mut g = arc.write();
                        if g.reclaimed {
                            return Err(FsError::NotFound);
                        }
                        let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind else {
                            return Err(FsError::IsDir);
                        };
                        // Never cut through an LZ4 extent: keep what survives of it.
                        let wide = Self::widen_for_compressed(map, mid_start, mid_end);
                        if wide != (mid_start, mid_end) {
                            if let Err(e) = self.reemit_surviving(
                                ino,
                                map,
                                (mid_start, mid_end),
                                wide,
                                &mut fresh,
                            ) {
                                self.discard_extents(&fresh);
                                return Err(e);
                            }
                        }
                        let to_free =
                            Self::splice_extents_in_map(map, wide.0, wide.1, fresh.clone());
                        g.extent_gen = g.extent_gen.wrapping_add(1);
                        g.mtime = now;
                        g.ctime = now;
                        let rec = WalRecord::ReplaceExtents {
                            ino,
                            range_start: wide.0,
                            range_end: wide.1,
                            new_extents: fresh,
                            size: g.size,
                            mtime: now,
                        };
                        (to_free, rec)
                    };
                    self.log(&[rec], to_free)?;
                }

                // Zero partial unaligned head/tail, but only where file data actually exists.
                let has_data = |off: u64| -> bool {
                    let g = arc.read();
                    match &g.kind {
                        InodeKind::Regular(FileContent::Extents(map)) => {
                            Self::find_extent_covering(map, align_down(off, BLOCK_SIZE_U64))
                                .is_some()
                        }
                        _ => true,
                    }
                };
                if offset < mid_start.min(eff_end) && has_data(offset) {
                    let zeros = vec![0u8; (mid_start.min(eff_end) - offset) as usize];
                    let (_, to_free, wal_seq) = self.write_locked(ino, offset, &zeros)?;
                    self.free_physical_ranges(to_free, wal_seq);
                }
                if mid_end < eff_end && mid_end >= mid_start && has_data(mid_end) {
                    let zeros = vec![0u8; (eff_end - mid_end) as usize];
                    let (_, to_free, wal_seq) = self.write_locked(ino, mid_end, &zeros)?;
                    self.free_physical_ranges(to_free, wal_seq);
                }
            }
        }

        // ZERO_RANGE without KEEP_SIZE may extend the file (the extension is all zeros/hole).
        if extend_ok && end > size {
            let mut g = arc.write();
            if end > g.size {
                let mut recs = Vec::new();
                let mut to_free = Vec::new();
                self.truncate_locked(&mut g, end, now, &mut to_free, &mut recs)?;
                recs.push(WalRecord::UpdateAttr {
                    ino,
                    mode: g.mode,
                    uid: g.uid,
                    gid: g.gid,
                    nlink: g.nlink,
                    size: g.size,
                    atime: g.atime,
                    mtime: g.mtime,
                    ctime: g.ctime,
                });
                drop(g);
                self.log(&recs, to_free)?;
            }
        }
        Ok(())
    }

    pub fn lseek(&self, ino: u64, offset: u64, whence: u32) -> FsResult<u64> {
        let arc = self.get_inode(ino)?;
        let g = arc.read();
        if offset >= g.size {
            return Err(FsError::NoSuchDeviceOrAddr);
        }
        const SEEK_DATA: u32 = 3;
        const SEEK_HOLE: u32 = 4;

        match &g.kind {
            InodeKind::Regular(FileContent::Inline(_)) => match whence {
                SEEK_DATA => Ok(offset),
                SEEK_HOLE => Ok(g.size),
                _ => Err(FsError::InvalidArg("unsupported lseek whence")),
            },
            InodeKind::Regular(FileContent::Extents(map)) => match whence {
                SEEK_DATA => {
                    if let Some((_, ext)) = map.range(..=offset).next_back() {
                        if ext.logical_offset + ext.logical_len as u64 > offset {
                            return Ok(offset);
                        }
                    }
                    if let Some((&next_off, _)) = map.range(offset..).next() {
                        if next_off < g.size {
                            return Ok(next_off);
                        }
                    }
                    Err(FsError::NoSuchDeviceOrAddr)
                }
                SEEK_HOLE => {
                    let mut cur = offset;
                    if let Some((_, ext)) = map.range(..=cur).next_back() {
                        let ee = ext.logical_offset + ext.logical_len as u64;
                        if ee > cur {
                            cur = ee.min(g.size);
                        } else {
                            return Ok(cur);
                        }
                    } else {
                        return Ok(cur);
                    }
                    for (&es, ext) in map.range(cur..) {
                        if es > cur {
                            return Ok(cur);
                        }
                        cur = (es + ext.logical_len as u64).min(g.size);
                        if cur >= g.size {
                            break;
                        }
                    }
                    Ok(cur.min(g.size))
                }
                _ => Err(FsError::InvalidArg("unsupported lseek whence")),
            },
            _ => Err(FsError::InvalidArg("lseek on non-regular file")),
        }
    }

    // -------------------------------------------------------------------------
    // Extended Attributes (xattr)
    // -------------------------------------------------------------------------

    pub fn setxattr(&self, ino: u64, name: &[u8], value: &[u8], flags: u32) -> FsResult<()> {
        if is_virtual_ino(ino) {
            return Err(FsError::ReadOnly);
        }
        let q = self.begin_mutation()?;
        let arc = self.get_inode(ino)?;
        let now = Timestamp::now();
        {
            let mut g = arc.write();
            let map = g
                .xattrs
                .get_or_insert_with(|| Box::new(FxHashMap::default()));
            let exists = map.contains_key(name);
            if (flags & libc::XATTR_CREATE as u32) != 0 && exists {
                return Err(FsError::AlreadyExists);
            }
            if (flags & libc::XATTR_REPLACE as u32) != 0 && !exists {
                return Err(FsError::NoData);
            }
            map.insert(name.into(), value.into());
            g.ctime = now;
        }
        self.log(
            &[WalRecord::SetXattr {
                ino,
                name: name.to_vec(),
                value: value.to_vec(),
                ctime: now,
            }],
            Vec::new(),
        )?;
        self.finish_mutation(q)?;
        Ok(())
    }

    pub fn getxattr(&self, ino: u64, name: &[u8]) -> FsResult<Vec<u8>> {
        if is_virtual_ino(ino) {
            return Err(FsError::NoData);
        }
        let arc = self.get_inode(ino)?;
        let g = arc.read();
        g.xattrs
            .as_ref()
            .and_then(|m| m.get(name))
            .map(|v| v.to_vec())
            .ok_or(FsError::NoData)
    }

    pub fn listxattr(&self, ino: u64) -> FsResult<Vec<u8>> {
        if is_virtual_ino(ino) {
            return Ok(Vec::new());
        }
        let arc = self.get_inode(ino)?;
        let g = arc.read();
        let mut out = Vec::new();
        if let Some(map) = &g.xattrs {
            for k in map.keys() {
                out.extend_from_slice(k);
                out.push(0);
            }
        }
        Ok(out)
    }

    pub fn removexattr(&self, ino: u64, name: &[u8]) -> FsResult<()> {
        if is_virtual_ino(ino) {
            return Err(FsError::ReadOnly);
        }
        let q = self.begin_mutation()?;
        let arc = self.get_inode(ino)?;
        let now = Timestamp::now();
        {
            let mut g = arc.write();
            let removed = g.xattrs.as_mut().and_then(|m| m.remove(name));
            if removed.is_none() {
                return Err(FsError::NoData);
            }
            g.ctime = now;
        }
        self.log(
            &[WalRecord::RemoveXattr {
                ino,
                name: name.to_vec(),
                ctime: now,
            }],
            Vec::new(),
        )?;
        self.finish_mutation(q)?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Durability, Statfs, POSIX Locks, and Instant O(1) CoW Snapshots
    // -------------------------------------------------------------------------

    pub fn fsync(&self, _ino: u64) -> FsResult<()> {
        let seq = self.wal.current_seq();
        let mut res = self.wal.sync_to(seq);
        for _ in 0..8 {
            if !matches!(res, Err(FsError::NoSpace)) {
                break;
            }
            // WAL ring full: a checkpoint reclaims it (if that fails the error is reported).
            self.checkpoint()?;
            res = self.wal.sync_to(seq);
        }
        res?;
        self.reap_deferred(self.wal.durable_seq());
        Ok(())
    }

    pub fn syncfs(&self) -> FsResult<()> {
        let seq = self.wal.current_seq();
        self.wal.sync_to(seq)?;
        self.checkpoint()
    }

    pub fn statfs(&self) -> StatFsInfo {
        let total = self.allocator.total_data_blocks();
        let free = self.allocator.free_blocks();
        let files = self.inode_count.load(Ordering::Relaxed);
        StatFsInfo {
            blocks: total,
            bfree: free,
            bavail: free,
            files,
            ffree: u64::MAX / 2,
            bsize: BLOCK_SIZE,
            namelen: MAX_NAME_LEN as u32,
            frsize: BLOCK_SIZE,
        }
    }

    pub fn getlk(&self, ino: u64, req: PosixLock) -> PosixLock {
        let map = self.locks.lock();
        if let Some(list) = map.get(&ino) {
            for l in list {
                if l.owner == req.owner {
                    continue;
                }
                let overlaps = l.start <= req.end && req.start <= l.end;
                let conflicts =
                    overlaps && (l.typ == libc::F_WRLCK as u32 || req.typ == libc::F_WRLCK as u32);
                if conflicts {
                    return *l;
                }
            }
        }
        PosixLock {
            typ: libc::F_UNLCK as u32,
            ..req
        }
    }

    pub fn setlk(&self, ino: u64, req: PosixLock) -> FsResult<()> {
        let mut map = self.locks.lock();
        let list = map.entry(ino).or_default();
        if req.typ == libc::F_UNLCK as u32 {
            list.retain(|l| !(l.owner == req.owner && l.start <= req.end && req.start <= l.end));
            return Ok(());
        }
        for l in list.iter() {
            if l.owner == req.owner {
                continue;
            }
            let overlaps = l.start <= req.end && req.start <= l.end;
            let conflicts =
                overlaps && (l.typ == libc::F_WRLCK as u32 || req.typ == libc::F_WRLCK as u32);
            if conflicts {
                return Err(FsError::Io(granfs_io::IoError::Os(
                    std::io::Error::from_raw_os_error(libc::EAGAIN),
                )));
            }
        }
        list.retain(|l| !(l.owner == req.owner && l.start == req.start && l.end == req.end));
        list.push(req);
        Ok(())
    }

    /// Create a named instant CoW snapshot in O(1) data I/O (increments extent refcounts).
    ///
    /// The WAL only carries a compact `CreateSnapshot` record; replay rebuilds the snapshot from
    /// the replayed namespace, so an arbitrarily large filesystem can be snapshotted without ever
    /// producing a WAL record larger than the ring.
    pub fn create_snapshot(&self, name: &str) -> FsResult<u64> {
        if name.is_empty() || name.contains('/') || name.len() > MAX_NAME_LEN {
            return Err(FsError::InvalidArg("invalid snapshot name"));
        }
        self.check_cp_latch()?;
        let _q = self.checkpoint_quiesce.write();
        if self.snapshots.read().contains_key(name) {
            return Err(FsError::AlreadyExists);
        }
        // Snapshot ids are encoded into virtual inode numbers; never hand out one that would not
        // fit (it would alias an older snapshot) -- refuse instead.
        if self.next_snap_id.load(Ordering::Relaxed) > MAX_SNAPSHOT_ID {
            return Err(FsError::NoSpace);
        }

        let mut inodes = FxHashMap::default();
        for shard in &self.shards {
            let map = shard.read();
            for (&ino, arc) in map.iter() {
                let cloned = arc.read().clone();
                if let InodeKind::Regular(FileContent::Extents(exts)) = &cloned.kind {
                    for ext in exts.values() {
                        self.allocator
                            .inc_ref(ext.phys_block, ext.phys_blocks as u64)?;
                    }
                }
                inodes.insert(ino, cloned);
            }
        }

        let id = self.next_snap_id.fetch_add(1, Ordering::Relaxed);
        let created_at = Timestamp::now();
        let snap = Arc::new(Snapshot {
            id,
            name: name.to_string(),
            created_at,
            root_ino: ROOT_INO,
            inodes,
        });

        self.snapshots
            .write()
            .insert(name.to_string(), Arc::clone(&snap));
        self.snapshots_by_id.write().insert(id, Arc::clone(&snap));

        self.log(
            &[WalRecord::CreateSnapshot {
                id,
                name: name.to_string(),
                created_at,
            }],
            Vec::new(),
        )?;
        Ok(id)
    }

    /// Test hook: set the id the next snapshot will receive (to exercise the id-space limit
    /// without creating two million snapshots).
    #[doc(hidden)]
    pub fn debug_set_next_snapshot_id(&self, id: u64) {
        self.next_snap_id.store(id, Ordering::Relaxed);
    }

    /// Test hook: set the next inode number to hand out.
    #[doc(hidden)]
    pub fn debug_set_next_inode(&self, ino: u64) {
        self.next_ino.store(ino, Ordering::Relaxed);
    }

    pub fn list_snapshots(&self) -> Vec<(String, u64, Timestamp, usize)> {
        self.snapshots
            .read()
            .values()
            .map(|s| (s.name.clone(), s.id, s.created_at, s.inodes.len()))
            .collect()
    }

    pub fn delete_snapshot(&self, name: &str) -> FsResult<()> {
        let _q = self.checkpoint_quiesce.write();
        let snap = self
            .snapshots
            .write()
            .remove(name)
            .ok_or(FsError::NotFound)?;
        self.snapshots_by_id.write().remove(&snap.id);

        let mut to_free = Vec::new();
        for inode in snap.inodes.values() {
            if let InodeKind::Regular(FileContent::Extents(exts)) = &inode.kind {
                for ext in exts.values() {
                    to_free.push((ext.phys_block, ext.phys_blocks as u64));
                }
            }
        }
        self.log(
            &[WalRecord::DeleteSnapshot {
                name: name.to_string(),
            }],
            to_free,
        )
    }

    /// Replace the live namespace with the contents of snapshot `name`.
    ///
    /// The restored state is made durable by a synchronous checkpoint taken while the filesystem
    /// is quiesced. If that checkpoint cannot be written (e.g. `ENOSPC`), the in-memory state is
    /// rolled back to exactly what it was before the call and the error is returned.
    pub fn restore_snapshot(&self, name: &str) -> FsResult<()> {
        let _cp = self.checkpoint_lock.lock();
        let _q = self.checkpoint_quiesce.write();
        let snap = self
            .snapshots
            .read()
            .get(name)
            .cloned()
            .ok_or(FsError::NotFound)?;

        // Everything the restore will reference must be valid before anything is swapped.
        for inode in snap.inodes.values() {
            if let InodeKind::Regular(FileContent::Extents(exts)) = &inode.kind {
                for ext in exts.values() {
                    self.allocator
                        .check_range(ext.phys_block, ext.phys_blocks as u64)?;
                }
            }
        }

        // Swap the live inode table out (kept intact for rollback) and install the snapshot's.
        let mut old_inodes: Vec<FxHashMap<u64, Arc<RwLock<Inode>>>> =
            Vec::with_capacity(INODE_SHARDS);
        let mut old_extents = Vec::new();
        for shard in &self.shards {
            let mut map = shard.write();
            for arc in map.values() {
                let g = arc.read();
                if let InodeKind::Regular(FileContent::Extents(exts)) = &g.kind {
                    for ext in exts.values() {
                        old_extents.push((ext.phys_block, ext.phys_blocks as u64));
                    }
                }
            }
            old_inodes.push(std::mem::take(&mut *map));
        }
        let old_count = self.inode_count.load(Ordering::Relaxed);

        let mut new_extents = Vec::new();
        let mut count = 0u64;
        for (&ino, inode) in &snap.inodes {
            let cloned = inode.clone();
            if let InodeKind::Regular(FileContent::Extents(exts)) = &cloned.kind {
                for ext in exts.values() {
                    // Cannot fail: the range was validated above.
                    let _ = self
                        .allocator
                        .inc_ref(ext.phys_block, ext.phys_blocks as u64);
                    new_extents.push((ext.phys_block, ext.phys_blocks as u64));
                }
            }
            self.shards[Self::shard_idx(ino)]
                .write()
                .insert(ino, Arc::new(RwLock::new(cloned)));
            count += 1;
        }
        self.inode_count.store(count, Ordering::Relaxed);
        let old_parents = std::mem::replace(
            &mut *self.dir_parents.write(),
            Self::compute_dir_parents(&self.shards),
        );

        let (cp_data, wal_seq) = self.capture_checkpoint();
        match self.persist_checkpoint(cp_data, wal_seq) {
            Ok(()) => {
                // Durable: the old tree's blocks may now be released (once nothing else shares them).
                self.free_physical_ranges(old_extents, wal_seq);
                self.reap_deferred(wal_seq);
                Ok(())
            }
            Err(e) => {
                for shard in &self.shards {
                    shard.write().clear();
                }
                for (shard, saved) in self.shards.iter().zip(old_inodes) {
                    *shard.write() = saved;
                }
                self.inode_count.store(old_count, Ordering::Relaxed);
                *self.dir_parents.write() = old_parents;
                for (b, n) in new_extents {
                    let _ = self.allocator.dec_ref(b, n);
                }
                Err(e)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Offline Consistency Checker, Scrubber & Crash-Safe Repair (`fsck.granfs`)
    // -------------------------------------------------------------------------

    pub fn fsck(dev: Arc<BlockDevice>, scrub_data: bool) -> FsResult<FsckReport> {
        Self::fsck_with_options(
            dev,
            FsckOptions {
                mode: FsckMode::CheckOnly,
                scrub_data,
                zero_corrupt_data: false,
            },
        )
    }

    pub fn fsck_with_options(dev: Arc<BlockDevice>, opts: FsckOptions) -> FsResult<FsckReport> {
        let sb_pair = inspect_superblock_pair(&dev)?;
        if sb_pair.sb.version >= crate::format::GRANFS_VERSION_V3 {
            return crate::fsck_v3::fsck_v3_volume(&dev, sb_pair, opts);
        }
        if crate::kernel_fsck::is_kernel_volume(&dev, &sb_pair.sb)? {
            return crate::kernel_fsck::fsck_kernel_volume_with_options(&dev, sb_pair, opts);
        }
        Self::fsck_userspace_volume(dev, sb_pair, opts)
    }

    fn fsck_userspace_volume(
        dev: Arc<BlockDevice>,
        sb_pair: crate::fsck_common::SuperblockPair,
        opts: FsckOptions,
    ) -> FsResult<FsckReport> {
        let apply_fixes = opts.mode != FsckMode::CheckOnly;
        let mut sb = sb_pair.sb;
        let mut issues = sb_pair.issues;
        let mut uncorrected_errors = Vec::new();
        let mut needs_commit = sb_pair.sb_needs_rewrite;

        if sb.version != GRANFS_VERSION {
            uncorrected_errors.push(format!(
                "unsupported userspace superblock version {}",
                sb.version
            ));
            return Ok(FsckReport {
                superblock_gen: sb.generation,
                wal_records_replayed: 0,
                live_inodes: 0,
                snapshots: 0,
                total_extents: 0,
                extents_scrubbed: 0,
                repairs: Vec::new(),
                errors: uncorrected_errors,
            });
        }

        // Pass 2: Load active checkpoint (with fallback to alternate superblock copy if corrupt)
        let cp = match load_checkpoint(&dev, &sb) {
            Ok(c) => c,
            Err(primary_err) => {
                if let Some(alt_sb) = sb_pair.alt {
                    match load_checkpoint(&dev, &alt_sb) {
                        Ok(c) => {
                            issues.push(format!(
                                "primary checkpoint invalid ({primary_err}); fell back to alternate SB gen {}",
                                alt_sb.generation
                            ));
                            sb = alt_sb;
                            needs_commit = true;
                            c
                        }
                        Err(alt_err) => {
                            return Err(FsError::Corrupt(format!(
                                "{primary_err}; fallback failed: {alt_err}"
                            )));
                        }
                    }
                } else {
                    return Err(primary_err);
                }
            }
        };

        let mut inodes: BTreeMap<u64, Inode> = BTreeMap::new();
        let mut next_ino = cp.next_ino.max(ROOT_INO + 1);
        for inode in cp.inodes {
            if inode.ino == 0 || inode.ino > MAX_REAL_INO {
                issues.push(format!("checkpoint inode {} out of range", inode.ino));
                if apply_fixes {
                    needs_commit = true;
                }
                continue;
            }
            next_ino = next_ino.max(inode.ino.saturating_add(1));
            if inodes.insert(inode.ino, inode).is_some() {
                issues.push("duplicate checkpoint inode entry".into());
                if apply_fixes {
                    needs_commit = true;
                }
            }
        }

        let mut snap_map: BTreeMap<String, Snapshot> = BTreeMap::new();
        let mut snap_ids: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut max_snap_id = 1u64;
        for snap in cp.snapshots {
            if snap.id == 0 || snap.id > MAX_SNAPSHOT_ID || !snap_ids.insert(snap.id) {
                issues.push(format!("snapshot id {} invalid or duplicated", snap.id));
                if apply_fixes {
                    needs_commit = true;
                }
                continue;
            }
            max_snap_id = max_snap_id.max(snap.id.saturating_add(1));
            snap_map.insert(snap.name.clone(), snap);
        }

        // Ensure root exists before WAL replay
        inodes
            .entry(ROOT_INO)
            .or_insert_with(|| Inode::new_dir(ROOT_INO, ROOT_INO, 0o755, 0, 0, 1));

        // Scan and replay strict WAL prefix
        let V2WalScan {
            raw: wal_raw,
            chain,
            mut corrupt_header_blocks,
            max_epoch_seen,
            max_seq_seen,
            issues: wal_issues,
            needs_truncation,
        } = scan_v2_wal_ring(&dev, &sb)?;

        if !wal_issues.is_empty() {
            issues.extend(wal_issues);
        }
        if needs_truncation {
            needs_commit = true;
        }
        let new_wal_epoch = max_epoch_seen.saturating_add(1);
        let mut new_wal_head_seq = max_seq_seen;
        let mut wal_records_replayed = 0usize;

        for (ci_pos, c) in chain.iter().enumerate() {
            let p_start = c.start * BLOCK_SIZE_USIZE + WAL_FRAME_HEADER_LEN;
            let p_len = c.hdr.payload_len as usize;
            let mut r = BinReader::new(&wal_raw[p_start..p_start + p_len]);
            let mut decoded: Vec<WalRecord> = Vec::new();
            let mut frame_bad = false;
            while r.remaining() > 0 {
                let Ok(rec_len) = r.read_u32() else {
                    frame_bad = true;
                    break;
                };
                let Ok(rec_bytes) = r.read_bytes(rec_len as usize) else {
                    frame_bad = true;
                    break;
                };
                let mut rr = BinReader::new(rec_bytes);
                match WalRecord::decode(&mut rr).and_then(|rec| {
                    Self::check_wal_record(&rec)?;
                    Ok(rec)
                }) {
                    Ok(rec) => decoded.push(rec),
                    Err(_) => {
                        frame_bad = true;
                        break;
                    }
                }
            }
            if frame_bad {
                issues.push(format!(
                    "WAL frame at wal_block {} contains malformed record; truncating tail",
                    c.start
                ));
                needs_commit = true;
                for tail in &chain[ci_pos..] {
                    corrupt_header_blocks.push(tail.start as u64);
                }
                break;
            }
            for rec in decoded {
                Self::apply_wal_record_to_maps(
                    &mut inodes,
                    &mut snap_map,
                    &mut snap_ids,
                    &mut next_ino,
                    &mut max_snap_id,
                    rec,
                );
                wal_records_replayed += 1;
            }
            new_wal_head_seq = new_wal_head_seq.max(c.hdr.batch_seq);
        }

        // Pass 3: Sanitize inode extents (bounds, overlaps, CoW-aware physical collisions)
        let ino_keys: Vec<u64> = inodes.keys().copied().collect();
        for ino in ino_keys {
            if let Some(inode) = inodes.get_mut(&ino) {
                sanitize_userspace_inode_extents(
                    &sb,
                    inode,
                    &mut issues,
                    &mut needs_commit,
                    apply_fixes,
                );
            }
        }
        for snap in snap_map.values_mut() {
            snap.inodes.retain(|&k, v| {
                let keep = k == v.ino && v.ino != 0 && v.ino <= MAX_REAL_INO;
                if !keep {
                    issues.push(format!("snapshot {} mis-keyed inode {k}", snap.id));
                    if apply_fixes {
                        needs_commit = true;
                    }
                }
                keep
            });
            for inode in snap.inodes.values_mut() {
                sanitize_userspace_inode_extents(
                    &sb,
                    inode,
                    &mut issues,
                    &mut needs_commit,
                    apply_fixes,
                );
            }
        }

        check_userspace_cow_collisions(
            &dev,
            sb.checksum_mode,
            &mut inodes,
            opts.mode,
            &mut issues,
            &mut uncorrected_errors,
            &mut needs_commit,
        )?;

        // Pass 4: Directory graph, cycle/multi-parent break, orphan reap, /lost+found, nlink recount
        let graph_res = repair_namespace_graph(&mut inodes, &mut next_ino, apply_fixes);
        issues.extend(graph_res.issues);
        if apply_fixes {
            for o in &graph_res.reaped_orphans {
                issues.push(format!("reaped orphan inode {o} (nlink=0)"));
            }
            if graph_res.mutated {
                needs_commit = true;
            }
        }

        // Optional `--scrub` verification (and opt-in `--zero-corrupt`)
        let mut total_extents = 0usize;
        let mut extents_scrubbed = 0usize;
        let scrub_inos: Vec<u64> = inodes.keys().copied().collect();
        for ino in scrub_inos {
            let Some(inode) = inodes.get_mut(&ino) else {
                continue;
            };
            let InodeKind::Regular(FileContent::Extents(exts)) = &mut inode.kind else {
                continue;
            };
            let keys: Vec<u64> = exts.keys().copied().collect();
            for loff in keys {
                let Some(ext) = exts.get(&loff).cloned() else {
                    continue;
                };
                total_extents += 1;
                if ext.phys_block < sb.data_start_block
                    || ext
                        .phys_block
                        .checked_add(ext.phys_blocks as u64)
                        .is_none_or(|e| e > sb.total_blocks)
                {
                    continue;
                }
                if opts.scrub_data {
                    match scrub_userspace_extent(&dev, sb.checksum_mode, &ext) {
                        Ok(()) => extents_scrubbed += 1,
                        Err(e) => {
                            if opts.zero_corrupt_data && opts.mode == FsckMode::YesRepair {
                                exts.remove(&loff);
                                issues.push(format!(
                                    "dropped corrupt extent at logical {loff} in inode {ino}: {e}"
                                ));
                                needs_commit = true;
                            } else {
                                uncorrected_errors.push(format!(
                                    "inode {ino} extent at logical {loff} failed scrub: {e}"
                                ));
                            }
                        }
                    }
                }
            }
        }

        // Pass 5: Atomic ping-pong GCKP checkpoint + primary/mirror SB rewrite
        let mut repairs = Vec::new();
        let mut final_gen = sb.generation;
        if apply_fixes && needs_commit {
            let cp_data = CheckpointData {
                next_ino,
                inodes: inodes.into_values().collect(),
                snapshots: snap_map.into_values().collect(),
            };
            let live_inodes = cp_data.inodes.len();
            let snap_count = cp_data.snapshots.len();
            let raw_cp = encode_checkpoint_payload(&cp_data);
            let new_sb = write_ping_pong_and_flip(
                &dev,
                &sb,
                *b"GCKP",
                &raw_cp,
                new_wal_head_seq,
                new_wal_epoch,
                next_ino,
                &corrupt_header_blocks,
            )?;
            final_gen = new_sb.generation;
            repairs = issues;
            return Ok(FsckReport {
                superblock_gen: final_gen,
                wal_records_replayed,
                live_inodes,
                snapshots: snap_count,
                total_extents,
                extents_scrubbed,
                repairs,
                errors: uncorrected_errors,
            });
        } else {
            uncorrected_errors.extend(issues);
        }

        Ok(FsckReport {
            superblock_gen: final_gen,
            wal_records_replayed,
            live_inodes: inodes.len(),
            snapshots: snap_map.len(),
            total_extents,
            extents_scrubbed,
            repairs,
            errors: uncorrected_errors,
        })
    }

    fn apply_wal_record_to_maps(
        inodes: &mut BTreeMap<u64, Inode>,
        snap_map: &mut BTreeMap<String, Snapshot>,
        snap_ids: &mut std::collections::HashSet<u64>,
        max_ino: &mut u64,
        max_snap_id: &mut u64,
        rec: WalRecord,
    ) {
        match rec {
            WalRecord::CreateInode { inode } => {
                *max_ino = (*max_ino).max(inode.ino.saturating_add(1));
                inodes.insert(inode.ino, inode);
            }
            WalRecord::DeleteInode { ino } => {
                inodes.remove(&ino);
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
                if let Some(g) = inodes.get_mut(&ino) {
                    g.mode = mode;
                    g.uid = uid;
                    g.gid = gid;
                    g.nlink = nlink;
                    g.size = size;
                    g.atime = atime;
                    g.mtime = mtime;
                    g.ctime = ctime;
                }
            }
            WalRecord::DirInsert {
                dir_ino,
                name,
                child_ino,
                dir_mtime,
            } => {
                if let Some(g) = inodes.get_mut(&dir_ino) {
                    if let InodeKind::Directory(dir) = &mut g.kind {
                        dir.insert(&name, child_ino);
                        g.mtime = dir_mtime;
                        g.ctime = dir_mtime;
                    }
                }
            }
            WalRecord::DirRemove {
                dir_ino,
                name,
                dir_mtime,
            } => {
                if let Some(g) = inodes.get_mut(&dir_ino) {
                    if let InodeKind::Directory(dir) = &mut g.kind {
                        dir.remove(&name);
                        g.mtime = dir_mtime;
                        g.ctime = dir_mtime;
                    }
                }
            }
            WalRecord::SetInlineData {
                ino,
                data,
                size,
                mtime,
            } => {
                if let Some(g) = inodes.get_mut(&ino) {
                    g.kind = InodeKind::Regular(FileContent::Inline(data));
                    g.size = size;
                    g.mtime = mtime;
                    g.ctime = mtime;
                }
            }
            WalRecord::ReplaceExtents {
                ino,
                range_start,
                range_end,
                new_extents,
                size,
                mtime,
            } => {
                if let Some(g) = inodes.get_mut(&ino) {
                    if !matches!(g.kind, InodeKind::Regular(FileContent::Extents(_))) {
                        g.kind = InodeKind::Regular(FileContent::Extents(BTreeMap::new()));
                    }
                    if let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind {
                        let _ =
                            Self::splice_extents_in_map(map, range_start, range_end, new_extents);
                    }
                    g.size = size;
                    g.mtime = mtime;
                    g.ctime = mtime;
                }
            }
            WalRecord::SetXattr {
                ino,
                name,
                value,
                ctime,
            } => {
                if let Some(g) = inodes.get_mut(&ino) {
                    let map = g
                        .xattrs
                        .get_or_insert_with(|| Box::new(FxHashMap::default()));
                    map.insert(name.into_boxed_slice(), value.into_boxed_slice());
                    g.ctime = ctime;
                }
            }
            WalRecord::RemoveXattr { ino, name, ctime } => {
                if let Some(g) = inodes.get_mut(&ino) {
                    if let Some(map) = &mut g.xattrs {
                        map.remove(name.as_slice());
                    }
                    g.ctime = ctime;
                }
            }
            WalRecord::SaveSnapshot { snapshot } => {
                *max_snap_id = (*max_snap_id).max(snapshot.id.saturating_add(1));
                snap_ids.insert(snapshot.id);
                snap_map.insert(snapshot.name.clone(), snapshot);
            }
            WalRecord::CreateSnapshot {
                id,
                name,
                created_at,
            } => {
                *max_snap_id = (*max_snap_id).max(id.saturating_add(1));
                if !snap_ids.contains(&id) && !snap_map.contains_key(&name) {
                    let mut snap_inodes = FxHashMap::default();
                    for (&ino, node) in inodes.iter() {
                        snap_inodes.insert(ino, node.clone());
                    }
                    snap_ids.insert(id);
                    snap_map.insert(
                        name.clone(),
                        Snapshot {
                            id,
                            name,
                            created_at,
                            root_ino: ROOT_INO,
                            inodes: snap_inodes,
                        },
                    );
                }
            }
            WalRecord::DeleteSnapshot { name } => {
                if let Some(old) = snap_map.remove(&name) {
                    snap_ids.remove(&old.id);
                }
            }
            WalRecord::UpdateBlockCrcs {
                ino,
                logical_offset,
                crcs,
                mtime,
            } => {
                if let Some(g) = inodes.get_mut(&ino) {
                    if let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind {
                        if let Some((_, ext)) = map.range_mut(..=logical_offset).next_back() {
                            if !ext.compressed
                                && logical_offset >= ext.logical_offset
                                && logical_offset < ext.logical_offset + ext.logical_len as u64
                            {
                                let start_blk = ((logical_offset - ext.logical_offset)
                                    / BLOCK_SIZE_U64)
                                    as usize;
                                for (i, &c) in crcs.iter().enumerate() {
                                    if let Some(slot) = ext.block_crcs.get_mut(start_blk + i) {
                                        *slot = c;
                                    }
                                }
                            }
                        }
                    }
                    g.mtime = mtime;
                    g.ctime = mtime;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Offline Filesystem Grow (`granfs resize <device>`)
    // -------------------------------------------------------------------------

    /// Crash-safely grow an unmounted v2 GRANFS volume (`GCKP` or `GKC2`) up to `target_blocks`
    /// (or the full backing device capacity when `target_blocks` is `None`).
    ///
    /// Copies the active checkpoint to the inactive ping-pong slot at `generation + 1` with
    /// updated header generation & recomputed CRC32C, `fdatasync`s it, and then atomically
    /// writes primary & mirror superblocks while preserving `wal_head_seq` & `wal_epoch`.
    pub fn resize_offline(
        dev: Arc<BlockDevice>,
        target_blocks: Option<u64>,
    ) -> FsResult<Superblock> {
        let sb_pair = inspect_superblock_pair(&dev)?;
        if sb_pair.sb.version >= crate::format::GRANFS_VERSION_V3 {
            return crate::fsck_v3::resize_offline_v3(&dev, sb_pair, target_blocks);
        }
        let sb = sb_pair.sb;
        if sb.version < GRANFS_VERSION {
            return Err(FsError::InvalidArg(
                "offline resize requires GRANFS v2 format",
            ));
        }

        let dev_blocks = dev.total_blocks();
        let target = target_blocks.unwrap_or(dev_blocks);
        if target < sb.total_blocks {
            return Err(FsError::InvalidArg(
                "shrinking a GRANFS volume is not supported",
            ));
        }
        if target > dev_blocks || target <= sb.data_start_block {
            return Err(FsError::InvalidArg(
                "target size exceeds backing device or is smaller than metadata region",
            ));
        }
        if target == sb.total_blocks && !sb_pair.sb_needs_rewrite {
            return Ok(sb);
        }

        let old_data = sb.total_blocks.saturating_sub(sb.data_start_block);
        let old_groups = (sb.num_alloc_groups as usize).clamp(1, 64);
        let ag_size = (old_data / old_groups as u64).max(1);
        let mut cur = sb.total_blocks;
        let mut new_groups = old_groups;
        while new_groups < 64 {
            let rem = target.saturating_sub(cur);
            if rem < ag_size {
                break;
            }
            let is_last = new_groups + 1 == 64;
            let len = if is_last || rem < ag_size.saturating_mul(2) {
                rem
            } else {
                ag_size
            };
            cur = cur.saturating_add(len);
            new_groups += 1;
        }

        const CKPT_HDR_LEN: usize = 32;
        let (cp_blk, cp_bytes) = sb.active_checkpoint_location();
        if cp_bytes < CKPT_HDR_LEN as u64
            || cp_bytes > sb.checkpoint_max_blocks.saturating_mul(BLOCK_SIZE_U64)
        {
            return Err(FsError::Corrupt(
                "active checkpoint length out of range for offline resize".into(),
            ));
        }
        let nblks = align_up(cp_bytes as usize, BLOCK_SIZE_USIZE) / BLOCK_SIZE_USIZE;
        let old_cp = dev.read_blocks(cp_blk, nblks)?;
        let magic = &old_cp[0..4];
        if magic != b"GCKP" && magic != b"GKC2" {
            return Err(FsError::Corrupt(
                "unsupported checkpoint magic for offline resize".into(),
            ));
        }
        let expected_csum = u32::from_le_bytes(old_cp[4..8].try_into().unwrap());
        let cp_gen = u64::from_le_bytes(old_cp[8..16].try_into().unwrap());
        let comp_len = u64::from_le_bytes(old_cp[24..32].try_into().unwrap()) as usize;
        if cp_gen != sb.generation {
            return Err(FsError::Corrupt(format!(
                "checkpoint generation {cp_gen} != superblock generation {}",
                sb.generation
            )));
        }
        if CKPT_HDR_LEN
            .checked_add(comp_len)
            .is_none_or(|end| end > cp_bytes as usize || end > old_cp.len())
        {
            return Err(FsError::Corrupt("checkpoint payload truncated".into()));
        }
        let comp_slice = &old_cp[CKPT_HDR_LEN..CKPT_HDR_LEN + comp_len];
        if crc32c::crc32c(comp_slice) != expected_csum {
            return Err(FsError::Corrupt(
                "active checkpoint CRC32C mismatch before resize".into(),
            ));
        }

        let new_gen = sb
            .generation
            .checked_add(1)
            .ok_or_else(|| FsError::Corrupt("superblock generation overflow".into()))?;
        let new_csum = crc32c::crc32c(comp_slice);

        let aligned_len = align_up(cp_bytes as usize, BLOCK_SIZE_USIZE);
        let mut new_cp_buf = dev.alloc_buf(aligned_len);
        new_cp_buf[..cp_bytes as usize].copy_from_slice(&old_cp[..cp_bytes as usize]);
        new_cp_buf[4..8].copy_from_slice(&new_csum.to_le_bytes());
        new_cp_buf[8..16].copy_from_slice(&new_gen.to_le_bytes());
        new_cp_buf.zero_tail(cp_bytes as usize, aligned_len);

        let target_cp_blk = sb.inactive_checkpoint_block();
        dev.write_aligned(target_cp_blk * BLOCK_SIZE_U64, &new_cp_buf)?;
        dev.fdatasync()?;

        let mut new_sb = sb.clone();
        new_sb.generation = new_gen;
        new_sb.total_blocks = target;
        new_sb.num_alloc_groups = new_groups as u32;
        if new_sb.active_checkpoint == 0 {
            new_sb.active_checkpoint = 1;
            new_sb.checkpoint_b_bytes = cp_bytes;
        } else {
            new_sb.active_checkpoint = 0;
            new_sb.checkpoint_a_bytes = cp_bytes;
        }

        let sb_bytes = new_sb.encode();
        let mut sb_buf = dev.alloc_buf(BLOCK_SIZE_USIZE);
        sb_buf[..BLOCK_SIZE_USIZE].copy_from_slice(&sb_bytes);
        dev.write_batch_slices(&[
            WriteSliceOp {
                offset: 0,
                src: &sb_buf[..],
            },
            WriteSliceOp {
                offset: BLOCK_SIZE_U64,
                src: &sb_buf[..],
            },
        ])?;
        dev.fdatasync()?;

        Ok(new_sb)
    }
}

impl RepairNode for Inode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn mode(&self) -> u32 {
        self.mode
    }
    fn set_mode(&mut self, mode: u32) {
        self.mode = mode;
        if (mode & libc::S_IFMT) == libc::S_IFDIR && !matches!(self.kind, InodeKind::Directory(_)) {
            self.kind = InodeKind::Directory(crate::inode::FastDir::new());
        }
    }
    fn nlink(&self) -> u32 {
        self.nlink
    }
    fn set_nlink(&mut self, nlink: u32) {
        self.nlink = nlink;
    }
    fn is_dir(&self) -> bool {
        matches!(self.kind, InodeKind::Directory(_))
    }
    fn dir_entries(&self) -> Vec<(Vec<u8>, u64, u8)> {
        match &self.kind {
            InodeKind::Directory(d) => d
                .iter()
                .map(|(n, ino)| (n.to_vec(), ino, libc::DT_UNKNOWN as u8))
                .collect(),
            _ => Vec::new(),
        }
    }
    fn remove_dir_entry(&mut self, name: &[u8]) -> bool {
        match &mut self.kind {
            InodeKind::Directory(d) => d.remove(name).is_some(),
            _ => false,
        }
    }
    fn insert_dir_entry(&mut self, name: &[u8], child_ino: u64, _d_type: u8) {
        if let InodeKind::Directory(d) = &mut self.kind {
            d.insert(name, child_ino);
        }
    }
    fn set_dir_entry_dtype(&mut self, _name: &[u8], _d_type: u8) -> bool {
        false
    }
    fn clear_dir_entries(&mut self) {
        if let InodeKind::Directory(d) = &mut self.kind {
            *d = crate::inode::FastDir::new();
        }
    }
    fn new_dir(ino: u64, mode: u32) -> Self {
        let mut d = Inode::new_dir(ino, ROOT_INO, mode & 0o7777, 0, 0, 1);
        d.mode = mode;
        d
    }
}

fn sanitize_userspace_inode_extents(
    sb: &Superblock,
    inode: &mut Inode,
    issues: &mut Vec<String>,
    needs_commit: &mut bool,
    apply_fixes: bool,
) {
    let InodeKind::Regular(FileContent::Extents(map)) = &mut inode.kind else {
        return;
    };
    let mut dirty = false;
    let mut valid_exts: Vec<Extent> = Vec::with_capacity(map.len());
    for (&key, e) in map.iter() {
        let phys_bytes = e.phys_blocks as u64 * BLOCK_SIZE_U64;
        let bad_bounds = e.logical_len == 0
            || e.phys_blocks == 0
            || e.logical_offset.checked_add(e.logical_len as u64).is_none()
            || e.phys_block < sb.data_start_block
            || e.phys_block
                .checked_add(e.phys_blocks as u64)
                .is_none_or(|end| end > sb.total_blocks);
        let bad_sizes = if e.compressed {
            e.stored_len == 0
                || e.stored_len as u64 > phys_bytes
                || e.logical_len as usize > MAX_RAW_EXTENT
        } else {
            e.logical_len as u64 > phys_bytes || e.block_crcs.len() as u64 > e.phys_blocks as u64
        };
        if key != e.logical_offset {
            issues.push(format!(
                "inode {} mis-keyed extent ({key} != {})",
                inode.ino, e.logical_offset
            ));
            dirty = true;
        }
        if bad_bounds || bad_sizes {
            issues.push(format!(
                "inode {} invalid/out-of-bounds extent: phys_block={} len={}",
                inode.ino, e.phys_block, e.phys_blocks
            ));
            dirty = true;
            continue;
        }
        valid_exts.push(e.clone());
    }
    valid_exts.sort_unstable_by_key(|e| (e.logical_offset, e.phys_block));

    let mut clean_map: BTreeMap<u64, Extent> = BTreeMap::new();
    let mut prev_end = 0u64;
    for e in valid_exts {
        if e.logical_offset < prev_end {
            issues.push(format!(
                "inode {} overlapping extent at logical_offset {}",
                inode.ino, e.logical_offset
            ));
            dirty = true;
            continue;
        }
        prev_end = e.logical_offset + e.logical_len as u64;
        clean_map.insert(e.logical_offset, e);
    }

    if apply_fixes && dirty {
        *map = clean_map;
        *needs_commit = true;
    }
}

fn check_userspace_cow_collisions(
    dev: &BlockDevice,
    checksum_mode: ChecksumMode,
    inodes: &mut BTreeMap<u64, Inode>,
    mode: FsckMode,
    issues: &mut Vec<String>,
    uncorrected_errors: &mut Vec<String>,
    needs_commit: &mut bool,
) -> FsResult<()> {
    let apply_fixes = mode != FsckMode::CheckOnly;
    let mut owners: HashMap<u64, (u64, u64, u32, bool, u64)> = HashMap::new();
    let mut drop_extents: Vec<(u64, u64)> = Vec::new();

    let ino_list: Vec<u64> = inodes.keys().copied().collect();
    for ino in ino_list {
        let Some(inode) = inodes.get(&ino) else {
            continue;
        };
        let InodeKind::Regular(FileContent::Extents(exts)) = &inode.kind else {
            continue;
        };
        for (&loff, ext) in exts {
            for b in 0..ext.phys_blocks as usize {
                let pblk = ext.phys_block + b as u64;
                let crc = if !ext.compressed {
                    ext.block_crcs.get(b).copied().unwrap_or(0)
                } else {
                    0
                };
                if let Some(&(o_ino, o_loff, o_crc, o_comp, o_csum)) = owners.get(&pblk) {
                    if o_ino == ino && o_loff == loff {
                        continue;
                    }
                    if ext.compressed || o_comp {
                        if !(ext.compressed && o_comp && ext.extent_checksum == o_csum) {
                            issues.push(format!(
                                "phys_block {pblk} compressed/uncompressed collision between inode {o_ino} and {ino}"
                            ));
                            if apply_fixes {
                                if let Some(o_ext) =
                                    inodes.get(&o_ino).and_then(|n| match &n.kind {
                                        InodeKind::Regular(FileContent::Extents(m)) => {
                                            m.get(&o_loff)
                                        }
                                        _ => None,
                                    })
                                {
                                    let o_ok =
                                        scrub_userspace_extent(dev, checksum_mode, o_ext).is_ok();
                                    let c_ok =
                                        scrub_userspace_extent(dev, checksum_mode, ext).is_ok();
                                    if o_ok && !c_ok {
                                        drop_extents.push((ino, loff));
                                    } else if c_ok && !o_ok {
                                        drop_extents.push((o_ino, o_loff));
                                        owners.insert(
                                            pblk,
                                            (ino, loff, crc, ext.compressed, ext.extent_checksum),
                                        );
                                    } else if mode == FsckMode::YesRepair {
                                        drop_extents.push((ino, loff));
                                    } else {
                                        uncorrected_errors.push(format!(
                                            "ambiguous collision on phys_block {pblk} (pass -y to resolve)"
                                        ));
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if crc != 0 && o_crc != 0 && crc != o_crc {
                        let raw = dev.read_blocks(pblk, 1)?;
                        let actual = block_crc32c(&raw);
                        if o_crc == actual && crc != actual {
                            issues.push(format!(
                                "phys_block {pblk} claimed by inodes {o_ino} and {ino}; dropping mismatching extent on inode {ino}"
                            ));
                            drop_extents.push((ino, loff));
                        } else if crc == actual && o_crc != actual {
                            issues.push(format!(
                                "phys_block {pblk} claimed by inodes {o_ino} and {ino}; dropping mismatching extent on inode {o_ino}"
                            ));
                            drop_extents.push((o_ino, o_loff));
                            owners.insert(pblk, (ino, loff, crc, false, 0));
                        } else if mode == FsckMode::YesRepair {
                            issues.push(format!(
                                "phys_block {pblk} CRC-conflicted across inodes {o_ino} and {ino}; dropping extent on inode {ino}"
                            ));
                            drop_extents.push((ino, loff));
                        } else {
                            let msg = format!(
                                "phys_block {pblk} CRC-conflicted across inodes {o_ino} and {ino} (pass -y to resolve)"
                            );
                            if apply_fixes {
                                uncorrected_errors.push(msg);
                            } else {
                                issues.push(msg);
                            }
                        }
                    }
                } else {
                    owners.insert(pblk, (ino, loff, crc, ext.compressed, ext.extent_checksum));
                }
            }
        }
    }

    if apply_fixes && !drop_extents.is_empty() {
        for (ino, loff) in drop_extents {
            if let Some(inode) = inodes.get_mut(&ino) {
                if let InodeKind::Regular(FileContent::Extents(exts)) = &mut inode.kind {
                    if exts.remove(&loff).is_some() {
                        *needs_commit = true;
                    }
                }
            }
        }
    }
    let _ = mode_to_dtype(0);
    Ok(())
}

fn scrub_userspace_extent(
    dev: &BlockDevice,
    checksum_mode: ChecksumMode,
    ext: &Extent,
) -> FsResult<()> {
    let phys_bytes = ext.phys_blocks as usize * BLOCK_SIZE_USIZE;
    let raw_buf = dev.read_blocks(ext.phys_block, ext.phys_blocks as usize)?;
    if ext.compressed {
        if ext.stored_len == 0
            || ext.stored_len as usize > phys_bytes
            || ext.logical_len as usize > MAX_RAW_EXTENT
        {
            return Err(FsError::Corrupt(
                "compressed extent sizes inconsistent".into(),
            ));
        }
        let stored = &raw_buf[..ext.stored_len as usize];
        if !verify_checksum(checksum_mode, stored, ext.extent_checksum) {
            return Err(FsError::Corrupt(format!(
                "compressed extent checksum mismatch at phys_block {}",
                ext.phys_block
            )));
        }
        with_decompressed_extent(stored, ext.logical_len as usize, |_| Ok(()))?;
    } else {
        for (b, &expected_crc) in ext
            .block_crcs
            .iter()
            .enumerate()
            .take(ext.phys_blocks as usize)
        {
            let slice = &raw_buf[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
            let actual = block_crc32c(slice);
            if actual != expected_crc {
                return Err(FsError::Corrupt(format!(
                    "data block CRC32C mismatch at phys_block {} (expected {expected_crc:#x}, got {actual:#x})",
                    ext.phys_block + b as u64
                )));
            }
        }
    }
    Ok(())
}

impl Drop for GranFs {
    fn drop(&mut self) {
        self.stop_checkpoint_worker();
    }
}
