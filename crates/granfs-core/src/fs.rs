use crate::allocator::ExtentAllocator;
use crate::checksum::{block_crc32c, compute_checksum, verify_checksum};
use crate::checkpoint::{CheckpointData, load_checkpoint, write_checkpoint};
use crate::compress::{decompress_extent, maybe_compress_extent};
use crate::error::{FsError, FsResult};
use crate::format::{
    BLOCK_SIZE, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, ChecksumMode, CompressionMode, GRANFS_MAGIC,
    GRANFS_VERSION, INLINE_MAX_SIZE, MAX_COMPRESSED_CHUNK, MAX_RAW_EXTENT, ROOT_INO, Superblock,
    SyncMode, VIRTUAL_CONTROL_INO_BASE, VIRTUAL_CTL_INO, VIRTUAL_GRANFS_DIR_INO,
    VIRTUAL_SNAPSHOTS_DIR_INO, VIRTUAL_STATS_INO,
};
use crate::inode::{Extent, FileAttr, FileContent, Inode, InodeKind, Snapshot, Timestamp};
use crate::wal::{WalManager, WalRecord};
use granfs_io::{BlockDevice, align_down, align_up};
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const INODE_SHARDS: usize = 64;
const MAX_NAME_LEN: usize = 255;

/// Snapshot virtual inode encoding: bit 61 set, bits [48..61) = snap_id, bits [0..48) = orig_ino.
const SNAP_INO_BIT: u64 = 1u64 << 61;
const SNAP_ID_SHIFT: u32 = 48;
const SNAP_INO_MASK: u64 = (1u64 << 48) - 1;

#[inline]
fn encode_snap_ino(snap_id: u64, orig_ino: u64) -> u64 {
    SNAP_INO_BIT | ((snap_id & 0x1FFF) << SNAP_ID_SHIFT) | (orig_ino & SNAP_INO_MASK)
}

#[inline]
fn decode_snap_ino(ino: u64) -> Option<(u64, u64)> {
    if (ino & SNAP_INO_BIT) != 0 {
        let snap_id = (ino >> SNAP_ID_SHIFT) & 0x1FFF;
        let orig_ino = ino & SNAP_INO_MASK;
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
}

impl Default for MountOptions {
    fn default() -> Self {
        Self {
            compression_override: None,
            sync_mode: SyncMode::Strict,
            relatime: true,
            enable_discard: false,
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
}

#[derive(Clone, Debug)]
pub struct FsckReport {
    pub superblock_gen: u64,
    pub wal_records_replayed: usize,
    pub live_inodes: usize,
    pub snapshots: usize,
    pub total_extents: usize,
    pub extents_scrubbed: usize,
    pub errors: Vec<String>,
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
    unmounted: AtomicBool,
    pub stats: FsStats,
}

impl GranFs {
    /// Format a block device or disk image file with a fresh GRANFS (Granola Filesystem).
    pub fn mkfs(dev: Arc<BlockDevice>, opts: MkfsOptions) -> FsResult<Superblock> {
        let total_blocks = dev.total_blocks();
        if total_blocks < 1024 {
            return Err(FsError::InvalidArg("device too small for GRANFS (min 4 MiB)"));
        }

        // Layout:
        // Block 0: Superblock Primary
        // Block 1: Superblock Mirror
        // Region 1: WAL Ring (default 64 MiB, capped at 12.5% of device)
        // Region 2: Dual CoW Checkpoints A & B (each capped at 6% of device, min 256 blocks = 1 MiB)
        // Region 3: Data Allocation Groups (remaining ~75-95% of device)
        let max_wal_blocks = (total_blocks / 8).max(128);
        let requested_wal_blocks = (opts.wal_mb * 1024 * 1024) / BLOCK_SIZE_U64;
        let wal_block_count = requested_wal_blocks.clamp(128, max_wal_blocks);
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
        write_checkpoint(&dev, &mut sb, &cp, 0)?;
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
    pub fn mount(dev: Arc<BlockDevice>, opts: MountOptions) -> FsResult<Arc<Self>> {
        let sb = Self::read_superblock(&dev)?;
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
            max_snap_id = max_snap_id.max(snap.id + 1);
            let arc = Arc::new(snap);
            snap_by_id.insert(arc.id, Arc::clone(&arc));
            snap_map.insert(arc.name.clone(), arc);
        }

        // Recover WAL frames newer than `sb.wal_head_seq`.
        let (wal_records, max_seq, wal_cursor) = WalManager::recover_records(
            &dev,
            sb.wal_start_block,
            sb.wal_block_count,
            sb.wal_head_seq,
        )?;

        let replayed = wal_records.len() as u64;
        for rec in wal_records {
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

        // Rebuild exact allocator + CoW refcounts from all live inodes and snapshots!
        let mut live_count = 0u64;
        for shard in &shards {
            let map = shard.read();
            live_count += map.len() as u64;
            for arc in map.values() {
                let guard = arc.read();
                if let InodeKind::Regular(FileContent::Extents(exts)) = &guard.kind {
                    for ext in exts.values() {
                        allocator.register_existing_extent(ext.phys_block, ext.phys_blocks as u64);
                    }
                }
            }
        }
        for snap in snap_map.values() {
            for inode in snap.inodes.values() {
                if let InodeKind::Regular(FileContent::Extents(exts)) = &inode.kind {
                    for ext in exts.values() {
                        allocator.register_existing_extent(ext.phys_block, ext.phys_blocks as u64);
                    }
                }
            }
        }

        let wal = Arc::new(WalManager::new(
            Arc::clone(&dev),
            sb.wal_start_block,
            sb.wal_block_count,
            max_seq,
            wal_cursor,
            opts.sync_mode,
        ));

        let stats = FsStats::default();
        stats
            .wal_replayed_records
            .store(replayed, Ordering::Relaxed);

        Ok(Arc::new(Self {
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
            unmounted: AtomicBool::new(false),
            stats,
        }))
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
                        let _ = Self::splice_extents_in_map(map, range_start, range_end, new_extents);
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
                let s = Self::shard_idx(ino);
                if let Some(arc) = shards[s].read().get(&ino).cloned() {
                    let mut g = arc.write();
                    let map = g.xattrs.get_or_insert_with(|| Box::new(FxHashMap::default()));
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
                                let start_blk =
                                    ((logical_offset - ext.logical_offset) / BLOCK_SIZE_U64) as usize;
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

    fn alloc_ino(&self) -> u64 {
        self.next_ino.fetch_add(1, Ordering::Relaxed)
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
    pub fn checkpoint(&self) -> FsResult<()> {
        let _cp_guard = self.checkpoint_lock.lock();

        // Brief quiesce only to capture an atomic in-memory snapshot of metadata + WAL seq.
        let (cp_data, wal_seq) = {
            let _q = self.checkpoint_quiesce.write();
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
        };

        let mut sb_guard = self.sb.lock();
        write_checkpoint(&self.dev, &mut sb_guard, &cp_data, wal_seq)?;
        self.wal.mark_checkpointed();
        self.stats.checkpoints.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Release the checkpoint quiesce read-guard by value BEFORE checking whether to checkpoint.
    /// Consuming `q_guard` makes read-to-write lock-upgrade deadlocks impossible at compile time!
    #[inline]
    fn finish_mutation(&self, q_guard: parking_lot::RwLockReadGuard<'_, ()>) {
        drop(q_guard);
        if self.wal.should_checkpoint() {
            if let Some(_guard) = self.checkpoint_lock.try_lock() {
                drop(_guard);
                if let Err(e) = self.checkpoint() {
                    eprintln!("[GRANFS] auto-checkpoint error: {e}");
                }
            }
        }
    }

    /// Flush WAL, write a clean final checkpoint, and flush storage before unmounting.
    pub fn unmount(&self) -> FsResult<()> {
        if self.unmounted.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        self.wal.flush_batch(true)?;
        self.checkpoint()?;
        self.dev.fdatasync()?;
        Ok(())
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
        let q = self.checkpoint_quiesce.read();
        let arc = self.get_inode(ino)?;
        let now = Timestamp::now();
        let mut to_free = Vec::new();
        let mut wal_recs = Vec::with_capacity(2);

        let attr = {
            let mut g = arc.write();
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

            if let Some(new_size) = req.size {
                if !g.is_reg() {
                    return Err(FsError::IsDir);
                }
                if new_size != g.size {
                    self.truncate_locked(&mut g, new_size, now, &mut to_free, &mut wal_recs)?;
                }
            }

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

        self.wal.append_batch(&wal_recs)?;
        self.free_physical_ranges(to_free);
        self.finish_mutation(q);
        Ok(attr)
    }

    fn truncate_locked(
        &self,
        inode: &mut Inode,
        new_size: u64,
        now: Timestamp,
        to_free: &mut Vec<(u64, u64)>,
        wal_recs: &mut Vec<WalRecord>,
    ) -> FsResult<()> {
        let old_size = inode.size;
        inode.size = new_size;
        inode.mtime = now;
        inode.ctime = now;

        match &mut inode.kind {
            InodeKind::Regular(FileContent::Inline(data)) => {
                if new_size as usize <= INLINE_MAX_SIZE {
                    data.resize(new_size as usize, 0);
                    wal_recs.push(WalRecord::SetInlineData {
                        ino: inode.ino,
                        data: data.clone(),
                        size: new_size,
                        mtime: now,
                    });
                } else {
                    // Sparse extension beyond inline size: promote current inline bytes if non-empty.
                    let existing = std::mem::take(data);
                    let mut map = BTreeMap::new();
                    let mut new_exts = Vec::new();
                    if !existing.is_empty() {
                        let ext = self.write_new_extent(inode.ino, 0, &existing)?;
                        new_exts.push(ext.clone());
                        map.insert(0, ext);
                    }
                    inode.kind = InodeKind::Regular(FileContent::Extents(map));
                    wal_recs.push(WalRecord::ReplaceExtents {
                        ino: inode.ino,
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
                    let mut replacement = Vec::new();

                    // If `new_size` falls strictly inside a block, zero out the tail of that partial block via CoW.
                    let tail_rem = (new_size % BLOCK_SIZE_U64) as usize;
                    let mut replace_from = new_size;
                    if tail_rem != 0 {
                        let blk_off = align_down(new_size, BLOCK_SIZE_U64);
                        if let Some((&ext_off, ext)) = map.range(..=blk_off).next_back() {
                            if ext_off + (ext.logical_len as u64) > blk_off {
                                let mut blk_data = vec![0u8; BLOCK_SIZE_USIZE];
                                self.read_from_extent(ext, blk_off, &mut blk_data)?;
                                blk_data[tail_rem..].fill(0);
                                let new_ext = self.write_new_extent(inode.ino, blk_off, &blk_data)?;
                                replacement.push(new_ext);
                                replace_from = blk_off;
                            }
                        }
                    } else {
                        replace_from = cut_block;
                    }

                    let freed =
                        Self::splice_extents_in_map(map, replace_from, u64::MAX, replacement.clone());
                    to_free.extend(freed);

                    wal_recs.push(WalRecord::ReplaceExtents {
                        ino: inode.ino,
                        range_start: replace_from,
                        range_end: u64::MAX,
                        new_extents: replacement,
                        size: new_size,
                        mtime: now,
                    });
                }
            }
            _ => {}
        }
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
        let q = self.checkpoint_quiesce.read();
        let parent_arc = self.get_inode(parent)?;
        let ino = self.alloc_ino();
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

        self.wal.append_batch(&[
            WalRecord::CreateInode { inode },
            WalRecord::DirInsert {
                dir_ino: parent,
                name: name.to_vec(),
                child_ino: ino,
                dir_mtime: now,
            },
        ])?;
        self.finish_mutation(q);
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
        let q = self.checkpoint_quiesce.read();
        let parent_arc = self.get_inode(parent)?;
        let ino = self.alloc_ino();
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

        self.wal.append_batch(&[
            WalRecord::CreateInode { inode },
            WalRecord::DirInsert {
                dir_ino: parent,
                name: name.to_vec(),
                child_ino: ino,
                dir_mtime: now,
            },
        ])?;
        self.finish_mutation(q);
        Ok(attr)
    }

    pub fn tmpfile(&self, mode: u32, uid: u32, gid: u32) -> FsResult<FileAttr> {
        let _q = self.checkpoint_quiesce.read();
        let ino = self.alloc_ino();
        let mut inode = Inode::new_regular(ino, mode, uid, gid, 1);
        inode.nlink = 0;
        let attr = FileAttr::from_inode(&inode);
        self.insert_inode(inode.clone());
        self.wal.append(&WalRecord::CreateInode { inode })?;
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
        let q = self.checkpoint_quiesce.read();
        let parent_arc = self.get_inode(parent)?;
        let ino = self.alloc_ino();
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

        self.wal.append_batch(&[
            WalRecord::CreateInode { inode },
            WalRecord::DirInsert {
                dir_ino: parent,
                name: name.to_vec(),
                child_ino: ino,
                dir_mtime: now,
            },
            parent_attr_rec,
        ])?;
        self.finish_mutation(q);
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
        let q = self.checkpoint_quiesce.read();
        let parent_arc = self.get_inode(parent)?;
        let ino = self.alloc_ino();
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

        self.wal.append_batch(&[
            WalRecord::CreateInode { inode },
            WalRecord::DirInsert {
                dir_ino: parent,
                name: name.to_vec(),
                child_ino: ino,
                dir_mtime: now,
            },
        ])?;
        self.finish_mutation(q);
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

    pub fn link(&self, ino: u64, newparent: u64, newname: &[u8]) -> FsResult<FileAttr> {
        if is_virtual_ino(ino) || is_virtual_ino(newparent) {
            return Err(FsError::ReadOnly);
        }
        if newname.is_empty() || newname.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let q = self.checkpoint_quiesce.read();
        let target_arc = self.get_inode(ino)?;
        let parent_arc = self.get_inode(newparent)?;
        let now = Timestamp::now();

        let (attr, attr_rec) = if ino == newparent {
            return Err(FsError::InvalidArg("cannot hardlink directory"));
        } else if ino < newparent {
            let mut tg = target_arc.write();
            if tg.is_dir() {
                return Err(FsError::PermissionDenied);
            }
            let mut pg = parent_arc.write();
            let InodeKind::Directory(dir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if dir.get(newname).is_some() {
                return Err(FsError::AlreadyExists);
            }
            dir.insert(newname, ino);
            pg.mtime = now;
            pg.ctime = now;
            tg.nlink += 1;
            tg.ctime = now;
            (
                FileAttr::from_inode(&tg),
                WalRecord::UpdateAttr {
                    ino: tg.ino,
                    mode: tg.mode,
                    uid: tg.uid,
                    gid: tg.gid,
                    nlink: tg.nlink,
                    size: tg.size,
                    atime: tg.atime,
                    mtime: tg.mtime,
                    ctime: tg.ctime,
                },
            )
        } else {
            let mut pg = parent_arc.write();
            let InodeKind::Directory(dir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if dir.get(newname).is_some() {
                return Err(FsError::AlreadyExists);
            }
            let mut tg = target_arc.write();
            if tg.is_dir() {
                return Err(FsError::PermissionDenied);
            }
            dir.insert(newname, ino);
            pg.mtime = now;
            pg.ctime = now;
            tg.nlink += 1;
            tg.ctime = now;
            (
                FileAttr::from_inode(&tg),
                WalRecord::UpdateAttr {
                    ino: tg.ino,
                    mode: tg.mode,
                    uid: tg.uid,
                    gid: tg.gid,
                    nlink: tg.nlink,
                    size: tg.size,
                    atime: tg.atime,
                    mtime: tg.mtime,
                    ctime: tg.ctime,
                },
            )
        };

        self.wal.append_batch(&[
            WalRecord::DirInsert {
                dir_ino: newparent,
                name: newname.to_vec(),
                child_ino: ino,
                dir_mtime: now,
            },
            attr_rec,
        ])?;
        self.finish_mutation(q);
        Ok(attr)
    }

    pub fn unlink(&self, parent: u64, name: &[u8]) -> FsResult<()> {
        if is_virtual_ino(parent) {
            return Err(FsError::ReadOnly);
        }
        let q = self.checkpoint_quiesce.read();
        let parent_arc = self.get_inode(parent)?;
        let now = Timestamp::now();

        let child_ino = {
            let pg = parent_arc.read();
            let InodeKind::Directory(dir) = &pg.kind else {
                return Err(FsError::NotDir);
            };
            dir.get(name).ok_or(FsError::NotFound)?
        };
        let child_arc = self.get_inode(child_ino)?;

        let mut wal_recs = Vec::with_capacity(2);
        let mut to_free = Vec::new();
        let mut removed_ino = None;

        // Lock in ascending ino order to prevent deadlocks.
        if parent < child_ino {
            let mut pg = parent_arc.write();
            let mut cg = child_arc.write();
            if cg.is_dir() {
                return Err(FsError::IsDir);
            }
            let InodeKind::Directory(dir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if dir.get(name) != Some(child_ino) {
                return Err(FsError::NotFound);
            }
            dir.remove(name);
            pg.mtime = now;
            pg.ctime = now;
            Self::decrement_nlink_locked(&mut cg, now, &mut wal_recs, &mut to_free, &mut removed_ino);
        } else {
            let mut cg = child_arc.write();
            let mut pg = parent_arc.write();
            if cg.is_dir() {
                return Err(FsError::IsDir);
            }
            let InodeKind::Directory(dir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if dir.get(name) != Some(child_ino) {
                return Err(FsError::NotFound);
            }
            dir.remove(name);
            pg.mtime = now;
            pg.ctime = now;
            Self::decrement_nlink_locked(&mut cg, now, &mut wal_recs, &mut to_free, &mut removed_ino);
        }

        if let Some(dead_ino) = removed_ino {
            self.shards[Self::shard_idx(dead_ino)]
                .write()
                .remove(&dead_ino);
            self.inode_count.fetch_sub(1, Ordering::Relaxed);
        }

        wal_recs.insert(
            0,
            WalRecord::DirRemove {
                dir_ino: parent,
                name: name.to_vec(),
                dir_mtime: now,
            },
        );
        self.wal.append_batch(&wal_recs)?;
        self.free_physical_ranges(to_free);
        self.finish_mutation(q);
        Ok(())
    }

    fn decrement_nlink_locked(
        cg: &mut Inode,
        now: Timestamp,
        wal_recs: &mut Vec<WalRecord>,
        to_free: &mut Vec<(u64, u64)>,
        removed_ino: &mut Option<u64>,
    ) {
        cg.nlink = cg.nlink.saturating_sub(1);
        cg.ctime = now;
        if cg.nlink == 0 {
            if let InodeKind::Regular(FileContent::Extents(map)) = &mut cg.kind {
                for ext in map.values() {
                    to_free.push((ext.phys_block, ext.phys_blocks as u64));
                }
                map.clear();
            }
            *removed_ino = Some(cg.ino);
            wal_recs.push(WalRecord::DeleteInode { ino: cg.ino });
        } else {
            wal_recs.push(WalRecord::UpdateAttr {
                ino: cg.ino,
                mode: cg.mode,
                uid: cg.uid,
                gid: cg.gid,
                nlink: cg.nlink,
                size: cg.size,
                atime: cg.atime,
                mtime: cg.mtime,
                ctime: cg.ctime,
            });
        }
    }

    pub fn rmdir(&self, parent: u64, name: &[u8]) -> FsResult<()> {
        if is_virtual_ino(parent) {
            return Err(FsError::ReadOnly);
        }
        let q = self.checkpoint_quiesce.read();
        let parent_arc = self.get_inode(parent)?;
        let now = Timestamp::now();

        let child_ino = {
            let pg = parent_arc.read();
            let InodeKind::Directory(dir) = &pg.kind else {
                return Err(FsError::NotDir);
            };
            dir.get(name).ok_or(FsError::NotFound)?
        };
        if child_ino == ROOT_INO {
            return Err(FsError::PermissionDenied);
        }
        let child_arc = self.get_inode(child_ino)?;

        let parent_attr_rec = if parent < child_ino {
            let mut pg = parent_arc.write();
            let mut cg = child_arc.write();
            let InodeKind::Directory(cdir) = &cg.kind else {
                return Err(FsError::NotDir);
            };
            if !cdir.is_empty() {
                return Err(FsError::NotEmpty);
            }
            let InodeKind::Directory(pdir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if pdir.get(name) != Some(child_ino) {
                return Err(FsError::NotFound);
            }
            pdir.remove(name);
            pg.nlink = pg.nlink.saturating_sub(1);
            pg.mtime = now;
            pg.ctime = now;
            cg.nlink = 0;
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
        } else {
            let mut cg = child_arc.write();
            let mut pg = parent_arc.write();
            let InodeKind::Directory(cdir) = &cg.kind else {
                return Err(FsError::NotDir);
            };
            if !cdir.is_empty() {
                return Err(FsError::NotEmpty);
            }
            let InodeKind::Directory(pdir) = &mut pg.kind else {
                return Err(FsError::NotDir);
            };
            if pdir.get(name) != Some(child_ino) {
                return Err(FsError::NotFound);
            }
            pdir.remove(name);
            pg.nlink = pg.nlink.saturating_sub(1);
            pg.mtime = now;
            pg.ctime = now;
            cg.nlink = 0;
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

        self.shards[Self::shard_idx(child_ino)]
            .write()
            .remove(&child_ino);
        self.inode_count.fetch_sub(1, Ordering::Relaxed);

        self.wal.append_batch(&[
            WalRecord::DirRemove {
                dir_ino: parent,
                name: name.to_vec(),
                dir_mtime: now,
            },
            WalRecord::DeleteInode { ino: child_ino },
            parent_attr_rec,
        ])?;
        self.finish_mutation(q);
        Ok(())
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
            return Err(FsError::InvalidArg("RENAME_NOREPLACE and RENAME_EXCHANGE are mutually exclusive"));
        }

        let q = self.checkpoint_quiesce.read();
        let now = Timestamp::now();
        let mut wal_recs = Vec::with_capacity(6);
        let mut to_free = Vec::new();
        let mut dead_ino = None;

        if parent == newparent {
            if name == newname {
                return Ok(());
            }
            let dir_arc = self.get_inode(parent)?;
            let mut dg_guard = dir_arc.write();
            let dg = &mut *dg_guard;
            let InodeKind::Directory(dir) = &mut dg.kind else {
                return Err(FsError::NotDir);
            };
            let src_ino = dir.get(name).ok_or(FsError::NotFound)?;
            let dst_ino = dir.get(newname);

            if (flags & RENAME_EXCHANGE) != 0 {
                let dst = dst_ino.ok_or(FsError::NotFound)?;
                dir.insert(name, dst);
                dir.insert(newname, src_ino);
                dg.mtime = now;
                dg.ctime = now;
                wal_recs.push(WalRecord::DirInsert {
                    dir_ino: parent,
                    name: name.to_vec(),
                    child_ino: dst,
                    dir_mtime: now,
                });
                wal_recs.push(WalRecord::DirInsert {
                    dir_ino: parent,
                    name: newname.to_vec(),
                    child_ino: src_ino,
                    dir_mtime: now,
                });
            } else {
                if let Some(dst) = dst_ino {
                    if (flags & RENAME_NOREPLACE) != 0 {
                        return Err(FsError::AlreadyExists);
                    }
                    if dst == src_ino {
                        return Ok(());
                    }
                    let src_arc = self.get_inode(src_ino)?;
                    let dst_arc = self.get_inode(dst)?;
                    let src_is_dir = src_arc.read().is_dir();
                    let mut dst_g = dst_arc.write();
                    if dst_g.is_dir() {
                        if !src_is_dir {
                            return Err(FsError::IsDir);
                        }
                        if let InodeKind::Directory(dd) = &dst_g.kind {
                            if !dd.is_empty() {
                                return Err(FsError::NotEmpty);
                            }
                        }
                        dg.nlink = dg.nlink.saturating_sub(1);
                        dst_g.nlink = 0;
                        dead_ino = Some(dst);
                        wal_recs.push(WalRecord::DeleteInode { ino: dst });
                    } else {
                        if src_is_dir {
                            return Err(FsError::NotDir);
                        }
                        Self::decrement_nlink_locked(
                            &mut dst_g,
                            now,
                            &mut wal_recs,
                            &mut to_free,
                            &mut dead_ino,
                        );
                    }
                }
                dir.remove(name);
                dir.insert(newname, src_ino);
                dg.mtime = now;
                dg.ctime = now;
                wal_recs.push(WalRecord::DirRemove {
                    dir_ino: parent,
                    name: name.to_vec(),
                    dir_mtime: now,
                });
                wal_recs.push(WalRecord::DirInsert {
                    dir_ino: parent,
                    name: newname.to_vec(),
                    child_ino: src_ino,
                    dir_mtime: now,
                });
            }
        } else {
            // Different directories: lock in ascending `ino` order!
            let p_arc = self.get_inode(parent)?;
            let np_arc = self.get_inode(newparent)?;
            let (mut g1, mut g2) = if parent < newparent {
                (p_arc.write(), np_arc.write())
            } else {
                (np_arc.write(), p_arc.write())
            };
            let (src_dir_inode, dst_dir_inode) = if parent < newparent {
                (&mut *g1, &mut *g2)
            } else {
                (&mut *g2, &mut *g1)
            };

            let InodeKind::Directory(src_dir) = &mut src_dir_inode.kind else {
                return Err(FsError::NotDir);
            };
            let InodeKind::Directory(dst_dir) = &mut dst_dir_inode.kind else {
                return Err(FsError::NotDir);
            };

            let src_ino = src_dir.get(name).ok_or(FsError::NotFound)?;
            let dst_ino = dst_dir.get(newname);

            if (flags & RENAME_EXCHANGE) != 0 {
                let dst = dst_ino.ok_or(FsError::NotFound)?;
                let src_is_dir = self.get_inode(src_ino)?.read().is_dir();
                let dst_is_dir = self.get_inode(dst)?.read().is_dir();
                src_dir.insert(name, dst);
                dst_dir.insert(newname, src_ino);
                if src_is_dir && !dst_is_dir {
                    src_dir_inode.nlink = src_dir_inode.nlink.saturating_sub(1);
                    dst_dir_inode.nlink += 1;
                } else if !src_is_dir && dst_is_dir {
                    src_dir_inode.nlink += 1;
                    dst_dir_inode.nlink = dst_dir_inode.nlink.saturating_sub(1);
                }
                src_dir_inode.mtime = now;
                dst_dir_inode.mtime = now;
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
            } else {
                let src_is_dir = self.get_inode(src_ino)?.read().is_dir();
                if let Some(dst) = dst_ino {
                    if (flags & RENAME_NOREPLACE) != 0 {
                        return Err(FsError::AlreadyExists);
                    }
                    let dst_arc = self.get_inode(dst)?;
                    let mut dst_g = dst_arc.write();
                    if dst_g.is_dir() {
                        if !src_is_dir {
                            return Err(FsError::IsDir);
                        }
                        if let InodeKind::Directory(dd) = &dst_g.kind {
                            if !dd.is_empty() {
                                return Err(FsError::NotEmpty);
                            }
                        }
                        dst_dir_inode.nlink = dst_dir_inode.nlink.saturating_sub(1);
                        dst_g.nlink = 0;
                        dead_ino = Some(dst);
                        wal_recs.push(WalRecord::DeleteInode { ino: dst });
                    } else {
                        if src_is_dir {
                            return Err(FsError::NotDir);
                        }
                        Self::decrement_nlink_locked(
                            &mut dst_g,
                            now,
                            &mut wal_recs,
                            &mut to_free,
                            &mut dead_ino,
                        );
                    }
                }
                src_dir.remove(name);
                dst_dir.insert(newname, src_ino);
                if src_is_dir {
                    src_dir_inode.nlink = src_dir_inode.nlink.saturating_sub(1);
                    dst_dir_inode.nlink += 1;
                }
                src_dir_inode.mtime = now;
                src_dir_inode.ctime = now;
                dst_dir_inode.mtime = now;
                dst_dir_inode.ctime = now;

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
            }
        }

        if let Some(dead) = dead_ino {
            self.shards[Self::shard_idx(dead)].write().remove(&dead);
            self.inode_count.fetch_sub(1, Ordering::Relaxed);
        }

        self.wal.append_batch(&wal_recs)?;
        self.free_physical_ranges(to_free);
        self.finish_mutation(q);
        Ok(())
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
        let (file_size, overlapping): (u64, Vec<Extent>) = {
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
                    let mut exts = Vec::with_capacity(4);
                    if let Some((_, ext)) = map.range(..=offset).next_back() {
                        if ext.logical_offset + (ext.logical_len as u64) > offset {
                            exts.push(ext.clone());
                        }
                    }
                    for (_, ext) in map.range((offset + 1)..req_end) {
                        exts.push(ext.clone());
                    }
                    (file_size, exts)
                }
                InodeKind::Directory(_) => return Err(FsError::IsDir),
                _ => return Err(FsError::InvalidArg("cannot read non-regular file")),
            }
        };

        let read_len = size.min((file_size - offset) as usize);
        // Zero only sparse gaps instead of blindly zeroing the whole 1 MiB buffer!
        let mut cursor = offset;
        let req_end = offset + read_len as u64;

        for ext in &overlapping {
            let ext_start = ext.logical_offset;
            let ext_end = ext_start + ext.logical_len as u64;
            let ov_start = offset.max(ext_start);
            let ov_end = req_end.min(ext_end);
            if ov_start < ov_end {
                if ov_start > cursor {
                    let gap_s = (cursor - offset) as usize;
                    let gap_e = (ov_start - offset) as usize;
                    dst[gap_s..gap_e].fill(0);
                }
                let dst_off = (ov_start - offset) as usize;
                let dst_len = (ov_end - ov_start) as usize;
                self.read_from_extent(ext, ov_start, &mut dst[dst_off..dst_off + dst_len])?;
                cursor = ov_end;
            }
        }
        if cursor < req_end {
            let gap_s = (cursor - offset) as usize;
            dst[gap_s..read_len].fill(0);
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
        let rel = (logical_pos - ext.logical_offset) as usize;
        if ext.compressed {
            let raw_buf = self
                .dev
                .read_blocks(ext.phys_block, ext.phys_blocks as usize)?;
            let stored = &raw_buf[..ext.stored_len as usize];
            if !verify_checksum(self.checksum, stored, ext.extent_checksum) {
                return Err(FsError::Corrupt(format!(
                    "compressed extent checksum mismatch at phys_block {}",
                    ext.phys_block
                )));
            }
            let decompressed = decompress_extent(stored, ext.logical_len as usize)?;
            dst.copy_from_slice(&decompressed[rel..rel + dst.len()]);
            Ok(())
        } else {
            // Uncompressed extent: ZERO-COPY direct DMA into `dst` when 4 KiB-aligned!
            let start_blk = rel / BLOCK_SIZE_USIZE;
            let end_blk = (rel + dst.len()).div_ceil(BLOCK_SIZE_USIZE);
            let num_blks = end_blk - start_blk;
            let inner_off = rel - start_blk * BLOCK_SIZE_USIZE;

            if inner_off == 0
                && dst.len() == num_blks * BLOCK_SIZE_USIZE
                && ((dst.as_ptr() as usize) & (BLOCK_SIZE_USIZE - 1) == 0)
            {
                let phys_off = (ext.phys_block + start_blk as u64) * BLOCK_SIZE_U64;
                self.dev.read_aligned_slice(phys_off, dst)?;
                for b in 0..num_blks {
                    let blk_idx = start_blk + b;
                    let slice = &dst[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                    if let Some(&expected_crc) = ext.block_crcs.get(blk_idx) {
                        let actual = block_crc32c(slice);
                        if actual != expected_crc {
                            return Err(FsError::Corrupt(format!(
                                "data block CRC32C mismatch at phys_block {} (expected {expected_crc:#x}, got {actual:#x})",
                                ext.phys_block + blk_idx as u64
                            )));
                        }
                    }
                }
                return Ok(());
            }

            let raw_buf = self
                .dev
                .read_blocks(ext.phys_block + start_blk as u64, num_blks)?;

            for b in 0..num_blks {
                let blk_idx = start_blk + b;
                let slice = &raw_buf[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                if let Some(&expected_crc) = ext.block_crcs.get(blk_idx) {
                    let actual = block_crc32c(slice);
                    if actual != expected_crc {
                        return Err(FsError::Corrupt(format!(
                            "data block CRC32C mismatch at phys_block {} (expected {expected_crc:#x}, got {actual:#x})",
                            ext.phys_block + blk_idx as u64
                        )));
                    }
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
        let q = self.checkpoint_quiesce.read();
        let arc = self.get_inode(ino)?;
        let write_end = offset
            .checked_add(data.len() as u64)
            .ok_or(FsError::InvalidArg("write offset overflow"))?;
        let now = Timestamp::now();

        // FAST PATH 1: Inline small files (<= 3,584 bytes) — ZERO data block allocation & ZERO data I/O!
        {
            let mut g_guard = arc.write();
            let g = &mut *g_guard;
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
                    self.wal.append(&wal_rec)?;
                    self.stats.writes.fetch_add(1, Ordering::Relaxed);
                    self.stats.inline_writes.fetch_add(1, Ordering::Relaxed);
                    self.stats
                        .bytes_written
                        .fetch_add(data.len() as u64, Ordering::Relaxed);
                    self.finish_mutation(q);
                    return Ok(data.len());
                }
            }
        }

        // FAST PATH 1B: Exclusive-owner (`refcount == 1`) aligned in-place overwrite!
        // Eliminates BTreeMap fragmentation, allocator contention, and checkpoint bloat on random 4K writes,
        // while remaining 100% CoW whenever a snapshot or reflink shares the extent (`refcount > 1`)!
        if (offset & (BLOCK_SIZE_U64 - 1)) == 0 && (data.len() & (BLOCK_SIZE_USIZE - 1)) == 0 {
            let num_blks = (data.len() / BLOCK_SIZE_USIZE) as u64;
            let inplace_target: Option<(u64, u64, usize)> = {
                let g = arc.read();
                if let InodeKind::Regular(FileContent::Extents(map)) = &g.kind {
                    if let Some(ext) = Self::find_extent_covering(map, offset) {
                        if !ext.compressed
                            && offset >= ext.logical_offset
                            && write_end <= ext.logical_offset + ext.logical_len as u64
                        {
                            let rel_blk = ((offset - ext.logical_offset) / BLOCK_SIZE_U64) as usize;
                            let phys_start = ext.phys_block + rel_blk as u64;
                            if self.allocator.is_exclusive(phys_start, num_blks) {
                                Some((ext.logical_offset, phys_start, rel_blk))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some((ext_key, phys_start, rel_blk)) = inplace_target {
                // Compute SSE4.2 CRC32C for each 4 KiB block + zero-copy O_DIRECT write straight to NVMe!
                let mut new_crcs = Vec::with_capacity(num_blks as usize);
                for b in 0..num_blks as usize {
                    let blk = &data[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                    new_crcs.push(block_crc32c(blk));
                }
                self.dev
                    .write_aligned_slice(phys_start * BLOCK_SIZE_U64, data)?;

                // Update per-block CRC32C under brief write lock (verifying extent wasn't concurrently replaced).
                let updated = {
                    let mut g = arc.write();
                    let mut ok = false;
                    if let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind {
                        if let Some(ext) = map.get_mut(&ext_key) {
                            if !ext.compressed
                                && ext.phys_block + rel_blk as u64 == phys_start
                                && rel_blk + new_crcs.len() <= ext.block_crcs.len()
                            {
                                ext.block_crcs[rel_blk..rel_blk + new_crcs.len()]
                                    .copy_from_slice(&new_crcs);
                                ok = true;
                            }
                        }
                    }
                    if ok {
                        g.size = g.size.max(write_end);
                        g.mtime = now;
                        g.ctime = now;
                    }
                    ok
                };

                if updated {
                    self.wal
                        .append_block_crcs_fast(ino, offset, &new_crcs, now)?;
                    self.stats.writes.fetch_add(1, Ordering::Relaxed);
                    self.stats
                        .bytes_written
                        .fetch_add(data.len() as u64, Ordering::Relaxed);
                    self.finish_mutation(q);
                    return Ok(data.len());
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
                            if ext.logical_offset < offset || ext.logical_offset + ext.logical_len as u64 > write_end {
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

        // If promoting from Inline, preserve existing inline bytes without materializing sparse holes!
        let (final_range_start, final_range_end, new_extents) =
            if let Some(inline_bytes) = promoted_inline {
                if inline_bytes.is_empty() {
                    // Empty inline file promoted at arbitrary offset: keep [0..aligned_start) as a true sparse hole!
                    let total_aligned = (aligned_end - aligned_start) as usize;
                    let mut buf = vec![0u8; total_aligned];
                    buf[head_pad..head_pad + data.len()].copy_from_slice(data);
                    let exts = self.write_chunked_extents(ino, aligned_start, &buf)?;
                    (aligned_start, aligned_end, exts)
                } else {
                    let inline_aligned = align_up(inline_bytes.len(), BLOCK_SIZE_USIZE) as u64;
                    if aligned_start >= inline_aligned {
                        // Disjoint: write inline data at block 0 and new data at aligned_start, leaving middle sparse!
                        let mut exts = Vec::new();
                        exts.push(self.write_new_extent(ino, 0, &inline_bytes)?);
                        let total_aligned = (aligned_end - aligned_start) as usize;
                        let mut buf = vec![0u8; total_aligned];
                        buf[head_pad..head_pad + data.len()].copy_from_slice(data);
                        exts.extend(self.write_chunked_extents(ino, aligned_start, &buf)?);
                        (0u64, aligned_end, exts)
                    } else {
                        let merged_len = align_up(
                            (write_end as usize).max(inline_bytes.len()),
                            BLOCK_SIZE_USIZE,
                        );
                        let mut merged = vec![0u8; merged_len];
                        merged[..inline_bytes.len()].copy_from_slice(&inline_bytes);
                        merged[offset as usize..write_end as usize].copy_from_slice(data);
                        let exts = self.write_chunked_extents(ino, 0, &merged)?;
                        (0u64, merged_len as u64, exts)
                    }
                }
            } else if head_pad == 0 && tail_pad == 0 {
                // FAST PATH 2: Perfectly 4 KiB-aligned write (e.g., kernel writeback cache 4 KiB..1 MiB writes & O_DIRECT!).
                // ZERO read amplification!
                let exts = self.write_chunked_extents(ino, aligned_start, data)?;
                (aligned_start, aligned_end, exts)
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
                let exts = self.write_chunked_extents(ino, aligned_start, &buf)?;
                (aligned_start, aligned_end, exts)
            };

        // Commit extents to inode under brief write lock and splice out overwritten ranges (1.0x write amplification!).
        let (to_free, wal_rec) = {
            let mut g = arc.write();
            if !matches!(g.kind, InodeKind::Regular(FileContent::Extents(_))) {
                g.kind = InodeKind::Regular(FileContent::Extents(BTreeMap::new()));
            }
            let to_free = if let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind {
                Self::splice_extents_in_map(
                    map,
                    final_range_start,
                    final_range_end,
                    new_extents.clone(),
                )
            } else {
                Vec::new()
            };
            g.size = g.size.max(write_end);
            g.mtime = now;
            g.ctime = now;
            let rec = WalRecord::ReplaceExtents {
                ino,
                range_start: final_range_start,
                range_end: final_range_end,
                new_extents,
                size: g.size,
                mtime: now,
            };
            (to_free, rec)
        };

        self.wal.append(&wal_rec)?;
        self.free_physical_ranges(to_free);
        self.stats.writes.fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes_written
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        self.finish_mutation(q);
        Ok(data.len())
    }

    /// Write a 4 KiB-aligned byte slice as one or more contiguous CoW extents.
    fn write_chunked_extents(
        &self,
        hint_ino: u64,
        base_logical_offset: u64,
        aligned_data: &[u8],
    ) -> FsResult<Vec<Extent>> {
        let chunk_limit = match self.compression {
            CompressionMode::Off => MAX_RAW_EXTENT,
            CompressionMode::AdaptiveLz4 | CompressionMode::AlwaysLz4 => MAX_COMPRESSED_CHUNK,
        };
        let mut out = Vec::with_capacity(aligned_data.len().div_ceil(chunk_limit));
        let mut pos = 0usize;
        while pos < aligned_data.len() {
            let take = chunk_limit.min(aligned_data.len() - pos);
            let slice = &aligned_data[pos..pos + take];
            let ext = self.write_new_extent(hint_ino, base_logical_offset + pos as u64, slice)?;
            out.push(ext);
            pos += take;
        }
        Ok(out)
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
            let phys_block = self
                .allocator
                .alloc_contiguous(hint_ino, phys_blocks as u64)?;

            let checksum = compute_checksum(self.checksum, &compressed);
            let mut abuf = self.dev.alloc_buf(phys_aligned_len);
            abuf[..compressed.len()].copy_from_slice(&compressed);
            abuf.zero_tail(compressed.len(), phys_aligned_len);

            if let Err(e) = self
                .dev
                .write_aligned(phys_block * BLOCK_SIZE_U64, &abuf)
            {
                self.allocator.dec_ref(phys_block, phys_blocks as u64);
                return Err(e.into());
            }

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
        let phys_block = self
            .allocator
            .alloc_contiguous(hint_ino, phys_blocks as u64)?;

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
                self.allocator.dec_ref(phys_block, phys_blocks as u64);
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

            if let Err(e) = self
                .dev
                .write_aligned(phys_block * BLOCK_SIZE_U64, &abuf)
            {
                self.allocator.dec_ref(phys_block, phys_blocks as u64);
                return Err(e.into());
            }
        }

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
        let mut overlapping_keys = Vec::new();

        if let Some((&k, ext)) = map.range(..=range_start).next_back() {
            if ext.logical_offset + ext.logical_len as u64 > range_start {
                overlapping_keys.push(k);
            }
        }
        for (&k, _) in map.range((range_start.saturating_add(1))..range_end) {
            overlapping_keys.push(k);
        }

        for k in overlapping_keys {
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
                    let clamped_blks = ov_blks.min((ext.phys_blocks as u64).saturating_sub(skip_blks));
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

    fn free_physical_ranges(&self, ranges: Vec<(u64, u64)>) {
        for (phys_block, count) in ranges {
            let freed = self.allocator.dec_ref(phys_block, count);
            if self.enable_discard {
                for (fb, fc) in freed {
                    self.dev.discard(fb, fc);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Advanced Features: O(1) CoW Reflinks, Fallocate, Lseek, Xattrs, Snapshots
    // -------------------------------------------------------------------------

    /// `copy_file_range` / `FICLONE` — O(1) zero-copy CoW reflink for aligned ranges!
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

        // Check if we can perform O(1) CoW reflink!
        if !is_virtual_ino(ino_in)
            && ino_in != ino_out
            && (off_in % BLOCK_SIZE_U64 == 0)
            && (off_out % BLOCK_SIZE_U64 == 0)
        {
            let src_arc = self.get_inode(ino_in)?;
            let src_snapshot = {
                let sg = src_arc.read();
                if off_in >= sg.size {
                    return Ok(0);
                }
                let actual_len = len.min(sg.size - off_in);
                match &sg.kind {
                    InodeKind::Regular(FileContent::Extents(map))
                        if actual_len >= BLOCK_SIZE_U64 =>
                    {
                        // Clone only complete aligned extents inside `[off_in .. off_in + aligned_len)`.
                        let copy_end = off_in + actual_len;
                        let mut cloned = Vec::new();
                        let mut can_reflink = true;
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
                                // Slice uncompressed extent cleanly on block boundaries!
                                let ov_s = align_down(off_in.max(es), BLOCK_SIZE_U64);
                                let ov_e = align_up(copy_end.min(ee) as usize, BLOCK_SIZE_USIZE) as u64;
                                let ov_e = ov_e.min(ee);
                                if ov_e > ov_s {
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
                                        block_crcs: ext.block_crcs
                                            [skip..(skip + blks).min(ext.block_crcs.len())]
                                            .to_vec(),
                                    });
                                }
                            } else {
                                can_reflink = false;
                                break;
                            }
                        }
                        if can_reflink {
                            Some((actual_len, cloned))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };

            if let Some((actual_len, cloned_exts)) = src_snapshot {
                let q = self.checkpoint_quiesce.read();
                let dst_arc = self.get_inode(ino_out)?;
                let now = Timestamp::now();

                // Increment CoW refcounts BEFORE exposing extents in destination inode!
                for ext in &cloned_exts {
                    self.allocator
                        .inc_ref(ext.phys_block, ext.phys_blocks as u64);
                }

                let dst_end_aligned =
                    align_up((off_out + actual_len) as usize, BLOCK_SIZE_USIZE) as u64;
                let (to_free, wal_rec) = {
                    let mut dg = dst_arc.write();
                    if !matches!(dg.kind, InodeKind::Regular(FileContent::Extents(_))) {
                        // Promote existing inline dst if needed.
                        let old_inline = match &mut dg.kind {
                            InodeKind::Regular(FileContent::Inline(v)) => std::mem::take(v),
                            _ => Vec::new(),
                        };
                        let mut map = BTreeMap::new();
                        if !old_inline.is_empty() && off_out > 0 {
                            let ext = self.write_new_extent(ino_out, 0, &old_inline)?;
                            map.insert(0, ext);
                        }
                        dg.kind = InodeKind::Regular(FileContent::Extents(map));
                    }
                    let to_free = if let InodeKind::Regular(FileContent::Extents(map)) = &mut dg.kind
                    {
                        Self::splice_extents_in_map(
                            map,
                            off_out,
                            dst_end_aligned,
                            cloned_exts.clone(),
                        )
                    } else {
                        Vec::new()
                    };
                    dg.size = dg.size.max(off_out + actual_len);
                    dg.mtime = now;
                    dg.ctime = now;
                    let rec = WalRecord::ReplaceExtents {
                        ino: ino_out,
                        range_start: off_out,
                        range_end: dst_end_aligned,
                        new_extents: cloned_exts,
                        size: dg.size,
                        mtime: now,
                    };
                    (to_free, rec)
                };

                self.wal.append(&wal_rec)?;
                self.free_physical_ranges(to_free);
                self.stats.reflinks.fetch_add(1, Ordering::Relaxed);
                self.finish_mutation(q);
                return Ok(actual_len);
            }
        }

        // General fallback (inline files or unaligned offsets): stream in 1 MiB chunks.
        let mut copied = 0u64;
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
            let now = Timestamp::now();
            let end = offset.checked_add(length).ok_or(FsError::InvalidArg("overflow"))?;

            // Fast inline handling
            {
                let q = self.checkpoint_quiesce.read();
                let mut g_guard = arc.write();
                let g = &mut *g_guard;
                if let InodeKind::Regular(FileContent::Inline(buf)) = &mut g.kind {
                    if punch_hole {
                        let s = (offset as usize).min(buf.len());
                        let e = (end as usize).min(buf.len());
                        buf[s..e].fill(0);
                    } else {
                        if !keep_size && end > g.size {
                            if (end as usize) <= INLINE_MAX_SIZE {
                                buf.resize(end as usize, 0);
                                g.size = end;
                            }
                        }
                        let s = (offset as usize).min(buf.len());
                        let e = (end as usize).min(buf.len());
                        buf[s..e].fill(0);
                    }
                    g.mtime = now;
                    g.ctime = now;
                    let rec = WalRecord::SetInlineData {
                        ino,
                        data: buf.clone(),
                        size: g.size,
                        mtime: now,
                    };
                    drop(g_guard);
                    self.wal.append(&rec)?;
                    self.finish_mutation(q);
                    return Ok(());
                }
            }

            // Extent hole punching: punch aligned middle blocks (freeing physical space!), zero partial edges.
            let mid_start = align_up(offset as usize, BLOCK_SIZE_USIZE) as u64;
            let mid_end = align_down(end, BLOCK_SIZE_U64);

            if mid_end > mid_start {
                let q = self.checkpoint_quiesce.read();
                let (to_free, wal_rec) = {
                    let mut g = arc.write();
                    let to_free = if let InodeKind::Regular(FileContent::Extents(map)) = &mut g.kind
                    {
                        Self::splice_extents_in_map(map, mid_start, mid_end, Vec::new())
                    } else {
                        Vec::new()
                    };
                    if zero_range && !keep_size && end > g.size {
                        g.size = end;
                    }
                    g.mtime = now;
                    g.ctime = now;
                    let rec = WalRecord::ReplaceExtents {
                        ino,
                        range_start: mid_start,
                        range_end: mid_end,
                        new_extents: Vec::new(),
                        size: g.size,
                        mtime: now,
                    };
                    (to_free, rec)
                };
                self.wal.append(&wal_rec)?;
                self.free_physical_ranges(to_free);
                self.finish_mutation(q);
            }

            // Zero partial unaligned head/tail if any.
            if offset < mid_start.min(end) {
                let zeros = vec![0u8; (mid_start.min(end) - offset) as usize];
                self.write(ino, offset, &zeros)?;
            }
            if mid_end < end && mid_end >= mid_start {
                let zeros = vec![0u8; (end - mid_end) as usize];
                self.write(ino, mid_end, &zeros)?;
            }
            return Ok(());
        }

        // Standard preallocate (mode == 0 or FALLOC_FL_KEEP_SIZE): extend logical size if needed.
        if !keep_size {
            let arc = self.get_inode(ino)?;
            let end = offset.checked_add(length).ok_or(FsError::InvalidArg("overflow"))?;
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
        let q = self.checkpoint_quiesce.read();
        let arc = self.get_inode(ino)?;
        let now = Timestamp::now();
        {
            let mut g = arc.write();
            let map = g.xattrs.get_or_insert_with(|| Box::new(FxHashMap::default()));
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
        self.wal.append(&WalRecord::SetXattr {
            ino,
            name: name.to_vec(),
            value: value.to_vec(),
            ctime: now,
        })?;
        self.finish_mutation(q);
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
        let q = self.checkpoint_quiesce.read();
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
        self.wal.append(&WalRecord::RemoveXattr {
            ino,
            name: name.to_vec(),
            ctime: now,
        })?;
        self.finish_mutation(q);
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Durability, Statfs, POSIX Locks, and Instant O(1) CoW Snapshots
    // -------------------------------------------------------------------------

    pub fn fsync(&self, _ino: u64) -> FsResult<()> {
        let seq = self.wal.current_seq();
        self.wal.sync_to(seq)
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
                let conflicts = overlaps
                    && (l.typ == libc::F_WRLCK as u32 || req.typ == libc::F_WRLCK as u32);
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
    pub fn create_snapshot(&self, name: &str) -> FsResult<u64> {
        if name.is_empty() || name.contains('/') || name.len() > MAX_NAME_LEN {
            return Err(FsError::InvalidArg("invalid snapshot name"));
        }
        let _q = self.checkpoint_quiesce.write();
        if self.snapshots.read().contains_key(name) {
            return Err(FsError::AlreadyExists);
        }

        let mut inodes = FxHashMap::default();
        for shard in &self.shards {
            let map = shard.read();
            for (&ino, arc) in map.iter() {
                let cloned = arc.read().clone();
                if let InodeKind::Regular(FileContent::Extents(exts)) = &cloned.kind {
                    for ext in exts.values() {
                        self.allocator
                            .inc_ref(ext.phys_block, ext.phys_blocks as u64);
                    }
                }
                inodes.insert(ino, cloned);
            }
        }

        let id = self.next_snap_id.fetch_add(1, Ordering::Relaxed);
        let snap = Arc::new(Snapshot {
            id,
            name: name.to_string(),
            created_at: Timestamp::now(),
            root_ino: ROOT_INO,
            inodes,
        });

        self.snapshots
            .write()
            .insert(name.to_string(), Arc::clone(&snap));
        self.snapshots_by_id.write().insert(id, Arc::clone(&snap));

        self.wal.append(&WalRecord::SaveSnapshot {
            snapshot: (*snap).clone(),
        })?;
        Ok(id)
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
        self.wal.append(&WalRecord::DeleteSnapshot {
            name: name.to_string(),
        })?;
        self.free_physical_ranges(to_free);
        Ok(())
    }

    pub fn restore_snapshot(&self, name: &str) -> FsResult<()> {
        let _q = self.checkpoint_quiesce.write();
        let snap = self
            .snapshots
            .read()
            .get(name)
            .cloned()
            .ok_or(FsError::NotFound)?;

        // Decrement refcounts on all current live extents, increment on restored snapshot extents.
        let mut old_to_free = Vec::new();
        for shard in &self.shards {
            let mut map = shard.write();
            for arc in map.values() {
                let g = arc.read();
                if let InodeKind::Regular(FileContent::Extents(exts)) = &g.kind {
                    for ext in exts.values() {
                        old_to_free.push((ext.phys_block, ext.phys_blocks as u64));
                    }
                }
            }
            map.clear();
        }

        let mut count = 0u64;
        for (&ino, inode) in &snap.inodes {
            let cloned = inode.clone();
            if let InodeKind::Regular(FileContent::Extents(exts)) = &cloned.kind {
                for ext in exts.values() {
                    self.allocator
                        .inc_ref(ext.phys_block, ext.phys_blocks as u64);
                }
            }
            self.shards[Self::shard_idx(ino)]
                .write()
                .insert(ino, Arc::new(RwLock::new(cloned)));
            count += 1;
        }
        self.inode_count.store(count, Ordering::Relaxed);
        self.free_physical_ranges(old_to_free);
        drop(_q);

        // Immediately persist restored state via CoW checkpoint!
        self.checkpoint()
    }

    // -------------------------------------------------------------------------
    // Offline Consistency Checker & Data Checksum Scrubber (`fsck.granfs`)
    // -------------------------------------------------------------------------

    pub fn fsck(dev: Arc<BlockDevice>, scrub_data: bool) -> FsResult<FsckReport> {
        let sb_probe = Self::read_superblock(&dev)?;
        if crate::kernel_fsck::is_kernel_volume(&dev, &sb_probe)? {
            return crate::kernel_fsck::fsck_kernel_volume(&dev, &sb_probe, scrub_data);
        }

        let fs = Self::mount(
            dev,
            MountOptions {
                compression_override: None,
                sync_mode: SyncMode::Strict,
                relatime: true,
                enable_discard: false,
            },
        )?;

        let sb = fs.superblock();
        let mut errors = Vec::new();
        let mut total_extents = 0usize;
        let mut extents_scrubbed = 0usize;

        for shard in &fs.shards {
            let map = shard.read();
            for (&ino, arc) in map.iter() {
                let g = arc.read();
                if g.ino != ino {
                    errors.push(format!("inode key mismatch: map key {ino} vs inode.ino {}", g.ino));
                }
                match &g.kind {
                    InodeKind::Directory(dir) => {
                        for (name, child_ino) in dir.iter() {
                            if fs.get_inode(child_ino).is_err() {
                                errors.push(format!(
                                    "dangling dirent {:?} in dir {} -> missing ino {}",
                                    String::from_utf8_lossy(name),
                                    ino,
                                    child_ino
                                ));
                            }
                        }
                    }
                    InodeKind::Regular(FileContent::Extents(exts)) => {
                        for ext in exts.values() {
                            total_extents += 1;
                            if ext.phys_block < sb.data_start_block
                                || ext.phys_block + ext.phys_blocks as u64 > sb.total_blocks
                            {
                                errors.push(format!(
                                    "inode {ino} extent out of bounds: phys_block={} len={}",
                                    ext.phys_block, ext.phys_blocks
                                ));
                                continue;
                            }
                            if scrub_data {
                                let mut tmp = vec![0u8; ext.logical_len as usize];
                                match fs.read_from_extent(ext, ext.logical_offset, &mut tmp) {
                                    Ok(()) => extents_scrubbed += 1,
                                    Err(e) => errors.push(format!(
                                        "inode {ino} extent at logical {} failed scrub: {e}",
                                        ext.logical_offset
                                    )),
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let report = FsckReport {
            superblock_gen: sb.generation,
            wal_records_replayed: fs.stats.wal_replayed_records.load(Ordering::Relaxed) as usize,
            live_inodes: fs.inode_count.load(Ordering::Relaxed) as usize,
            snapshots: fs.snapshots.read().len(),
            total_extents,
            extents_scrubbed,
            errors,
        };
        Ok(report)
    }
}
