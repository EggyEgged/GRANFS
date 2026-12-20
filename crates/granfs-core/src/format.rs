use crate::error::{FsError, FsResult};

pub const GRANFS_MAGIC: [u8; 8] = *b"GRANFS01";
/// On-disk format version written by this code.
///
/// * v1: original format (32-byte WAL frame header, no `wal_epoch`). Also what the in-kernel module
///   currently writes. Still *decodable* so `fsck-granfs` can inspect kernel volumes.
/// * v2: authenticated/chained WAL frames (`volume_uuid`, `ring_epoch`, `prev_seq` in a 64-byte
///   header) and `Superblock::wal_epoch`. Userspace `mount` requires v2.
pub const GRANFS_VERSION: u32 = 2;
/// v3 on-disk format: paged CoW B+trees (`MetaTree`, `AllocTree`, `SnapTree`) + incremental checkpoints.
pub const GRANFS_VERSION_V3: u32 = 3;
/// Oldest superblock version `Superblock::decode` accepts.
pub const GRANFS_MIN_DECODE_VERSION: u32 = 1;
/// Newest superblock version `Superblock::decode` accepts.
pub const GRANFS_MAX_DECODE_VERSION: u32 = GRANFS_VERSION_V3;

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
pub const BLOCK_SIZE: u32 = 4096;
pub const BLOCK_SIZE_U64: u64 = 4096;
pub const BLOCK_SIZE_USIZE: usize = 4096;

/// Files <= 3.5 KiB are stored inline directly inside metadata/WAL with zero data block allocation!
pub const INLINE_MAX_SIZE: usize = 3584;

/// Maximum compressed extent chunk size (128 KiB) for optimal LZ4 speed & low random-read amplification.
pub const MAX_COMPRESSED_CHUNK: usize = 128 * 1024;

/// Maximum uncompressed extent size (1 MiB) for contiguous high-throughput sequential I/O.
pub const MAX_RAW_EXTENT: usize = 1024 * 1024;

/// Hard upper bound for the WAL ring (1 GiB). Recovery scans the whole ring in memory.
pub const MAX_WAL_BLOCKS: u64 = 262_144;
/// Hard upper bound for one checkpoint slot (128 MiB; what `mkfs` never exceeds).
pub const MAX_CHECKPOINT_BLOCKS: u64 = 32_768;
/// Hard cap on a checkpoint's uncompressed size (1 GiB).
pub const MAX_CHECKPOINT_RAW_BYTES: u64 = 1 << 30;
/// Smallest possible encoding of one `Inode` (used to bound allocations from on-disk counts).
pub const MIN_ENCODED_INODE_BYTES: usize = 90;

pub const ROOT_INO: u64 = 1;
/// Internal `fs_flags` bit (bit 24) persisted on top-level `granfs.ephemeral` directories.
pub const INODE_F_EPHEMERAL: u32 = 1 << 24;
/// Linux `FS_VERITY_FL` (bit 20) persisted on verity-sealed regular files.
pub const INODE_F_VERITY: u32 = 0x0010_0000;
pub const VIRTUAL_CONTROL_INO_BASE: u64 = 1u64 << 60;
pub const VIRTUAL_GRANFS_DIR_INO: u64 = VIRTUAL_CONTROL_INO_BASE;
pub const VIRTUAL_STATS_INO: u64 = VIRTUAL_CONTROL_INO_BASE + 1;
pub const VIRTUAL_SNAPSHOTS_DIR_INO: u64 = VIRTUAL_CONTROL_INO_BASE + 2;
pub const VIRTUAL_CTL_INO: u64 = VIRTUAL_CONTROL_INO_BASE + 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CompressionMode {
    Off = 0,
    AdaptiveLz4 = 1,
    AlwaysLz4 = 2,
}

impl CompressionMode {
    pub fn from_u8(v: u8) -> FsResult<Self> {
        match v {
            0 => Ok(Self::Off),
            1 => Ok(Self::AdaptiveLz4),
            2 => Ok(Self::AlwaysLz4),
            _ => Err(FsError::Corrupt(format!("unknown compression mode {v}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ChecksumMode {
    Crc32c = 0,
    Blake3 = 1,
}

impl ChecksumMode {
    pub fn from_u8(v: u8) -> FsResult<Self> {
        match v {
            0 => Ok(Self::Crc32c),
            1 => Ok(Self::Blake3),
            _ => Err(FsError::Corrupt(format!("unknown checksum mode {v}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncMode {
    /// Strict durability: `fsync`/`fdatasync` flushes WAL + data to disk via `fdatasync`.
    Strict,
    /// Relaxed durability: WAL writes are submitted via O_DIRECT, `fsync` skips barrier flush (for raw speed testing).
    Relaxed,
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
    pub active_checkpoint: u8, // 0 = A, 1 = B
    pub compression_mode: CompressionMode,
    pub checksum_mode: ChecksumMode,
    pub flags: u8,
    pub data_start_block: u64,
    pub num_alloc_groups: u32,
    pub root_ino: u64,
    pub next_ino: u64,
    pub uuid: [u8; 16],
    pub label: [u8; 64],
    /// Ring epoch in force when the active checkpoint was written (v2+; 0 for v1 images).
    /// WAL frames with a smaller epoch are never replayed.
    pub wal_epoch: u64,
    // ---- v3 Paged On-Disk CoW B+Tree Fields (bytes 216..312, zero for v1/v2) ----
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
    pub fn encode(&self) -> [u8; BLOCK_SIZE_USIZE] {
        let mut buf = [0u8; BLOCK_SIZE_USIZE];
        let mut w = BinWriter::with_capacity(320);
        w.write_bytes(&self.magic);
        w.write_u32(self.version);
        w.write_u32(self.block_size);
        w.write_u64(self.total_blocks);
        w.write_u64(self.generation);
        w.write_u64(self.wal_start_block);
        w.write_u64(self.wal_block_count);
        w.write_u64(self.wal_head_seq);
        w.write_u64(self.checkpoint_a_block);
        w.write_u64(self.checkpoint_b_block);
        w.write_u64(self.checkpoint_max_blocks);
        w.write_u64(self.checkpoint_a_bytes);
        w.write_u64(self.checkpoint_b_bytes);
        w.write_u8(self.active_checkpoint);
        w.write_u8(self.compression_mode as u8);
        w.write_u8(self.checksum_mode as u8);
        w.write_u8(self.flags);
        w.write_u64(self.data_start_block);
        w.write_u32(self.num_alloc_groups);
        w.write_u64(self.root_ino);
        w.write_u64(self.next_ino);
        w.write_bytes(&self.uuid);
        w.write_bytes(&self.label);
        if self.version >= 2 {
            w.write_u64(self.wal_epoch);
        }
        if self.version >= 3 {
            w.write_u64(self.meta_root_block);
            w.write_u64(self.alloc_root_block);
            w.write_u64(self.snap_root_block);
            w.write_u8(self.meta_tree_height);
            w.write_u8(self.alloc_tree_height);
            w.write_u8(self.snap_tree_height);
            w.write_u8(self.node_size_shift);
            w.write_u32(self.active_snap_count);
            w.write_u64(self.live_inode_count);
            w.write_u64(self.free_blocks_hint);
            w.write_u64(self.last_snap_gen);
            w.write_u64(self.next_snap_id);
            w.write_u64(self.orphan_count);
            w.write_u64(self.ag_size_blocks);
            w.write_bytes(&[0u8; 16]);
        }

        let body = w.into_vec();
        let csum = crc32c::crc32c(&body);
        buf[..body.len()].copy_from_slice(&body);
        buf[BLOCK_SIZE_USIZE - 4..].copy_from_slice(&csum.to_le_bytes());
        buf
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() < BLOCK_SIZE_USIZE {
            return Err(FsError::Corrupt(
                "superblock shorter than 4096 bytes".into(),
            ));
        }
        let mut r = BinReader::new(raw);
        let magic = r.read_fixed::<8>()?;
        if magic != GRANFS_MAGIC {
            return Err(FsError::Corrupt("invalid GRANFS superblock magic".into()));
        }
        let version = r.read_u32()?;
        if !(GRANFS_MIN_DECODE_VERSION..=GRANFS_MAX_DECODE_VERSION).contains(&version) {
            return Err(FsError::Corrupt(format!(
                "unsupported GRANFS version {version}"
            )));
        }
        let block_size = r.read_u32()?;
        if block_size != BLOCK_SIZE {
            return Err(FsError::Corrupt(format!(
                "unsupported block size {block_size}"
            )));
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
        let compression_mode = CompressionMode::from_u8(r.read_u8()?)?;
        let checksum_mode = ChecksumMode::from_u8(r.read_u8()?)?;
        let flags = r.read_u8()?;
        let data_start_block = r.read_u64()?;
        let num_alloc_groups = r.read_u32()?;
        let root_ino = r.read_u64()?;
        let next_ino = r.read_u64()?;
        let uuid = r.read_fixed::<16>()?;
        let label = r.read_fixed::<64>()?;
        let wal_epoch = if version >= 2 { r.read_u64()? } else { 0 };
        let (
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
        ) = if version >= 3 {
            let mrb = r.read_u64()?;
            let arb = r.read_u64()?;
            let srb = r.read_u64()?;
            let mth = r.read_u8()?;
            let ath = r.read_u8()?;
            let sth = r.read_u8()?;
            let nss = r.read_u8()?;
            let asc = r.read_u32()?;
            let lic = r.read_u64()?;
            let fbh = r.read_u64()?;
            let lsg = r.read_u64()?;
            let nsi = r.read_u64()?;
            let oc = r.read_u64()?;
            let ags = r.read_u64()?;
            let _reserved = r.read_fixed::<16>()?;
            (
                mrb, arb, srb, mth, ath, sth, nss, asc, lic, fbh, lsg, nsi, oc, ags,
            )
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        };

        let body_len = r.pos();
        let expected_csum = u32::from_le_bytes(
            raw[BLOCK_SIZE_USIZE - 4..BLOCK_SIZE_USIZE]
                .try_into()
                .unwrap(),
        );
        let actual_csum = crc32c::crc32c(&raw[..body_len]);
        if actual_csum != expected_csum {
            return Err(FsError::Corrupt(format!(
                "superblock CRC32C mismatch: expected {expected_csum:#x}, got {actual_csum:#x}"
            )));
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

    pub fn validate_geometry(&self, device_blocks: u64) -> FsResult<()> {
        if self.version >= 3 {
            return self.validate_geometry_v3(device_blocks);
        }
        let bad = |what: &str| {
            Err(FsError::Corrupt(format!(
                "invalid superblock geometry: {what}"
            )))
        };
        if self.total_blocks < 16 || self.total_blocks > device_blocks {
            return bad("total_blocks does not fit the device");
        }
        if self.wal_block_count == 0 || self.wal_block_count > MAX_WAL_BLOCKS {
            return bad("wal_block_count out of range");
        }
        if self.checkpoint_max_blocks == 0 || self.checkpoint_max_blocks > MAX_CHECKPOINT_BLOCKS {
            return bad("checkpoint_max_blocks out of range");
        }
        if self.active_checkpoint > 1 {
            return bad("active_checkpoint must be 0 or 1");
        }
        if !(1..=64).contains(&self.num_alloc_groups) {
            return bad("num_alloc_groups out of range");
        }
        let slot_bytes = self.checkpoint_max_blocks * BLOCK_SIZE_U64;
        if self.checkpoint_a_bytes > slot_bytes || self.checkpoint_b_bytes > slot_bytes {
            return bad("checkpoint byte length exceeds its slot");
        }
        let regions = [
            (self.wal_start_block, self.wal_block_count),
            (self.checkpoint_a_block, self.checkpoint_max_blocks),
            (self.checkpoint_b_block, self.checkpoint_max_blocks),
        ];
        let mut sorted = regions;
        sorted.sort_unstable();
        let mut next_free = 2u64; // blocks 0 and 1 are the superblocks
        for (start, len) in sorted {
            if start < next_free {
                return bad("regions overlap or intrude on the superblocks");
            }
            next_free = match start.checked_add(len) {
                Some(end) => end,
                None => return bad("region end overflows"),
            };
        }
        if self.data_start_block < next_free || self.data_start_block >= self.total_blocks {
            return bad("data area overlaps metadata or is empty");
        }
        Ok(())
    }

    pub fn validate_geometry_v3(&self, device_blocks: u64) -> FsResult<()> {
        let bad = |what: &str| {
            Err(FsError::Corrupt(format!(
                "invalid v3 superblock geometry: {what}"
            )))
        };
        if self.total_blocks < 64 || self.total_blocks > device_blocks {
            return bad("total_blocks does not fit the device");
        }
        if self.root_ino != ROOT_INO || self.next_ino <= ROOT_INO {
            return bad("invalid root_ino or next_ino");
        }
        if !(1..=64).contains(&self.num_alloc_groups) {
            return bad("num_alloc_groups out of range");
        }
        if self.wal_start_block < 2
            || self.wal_block_count < 16
            || self.wal_block_count > MAX_WAL_BLOCKS
        {
            return bad("wal region out of range");
        }
        let Some(wal_end) = self.wal_start_block.checked_add(self.wal_block_count) else {
            return bad("wal end overflows");
        };
        if self.data_start_block < wal_end || self.data_start_block >= self.total_blocks {
            return bad("data_start_block overlaps WAL or is empty");
        }
        if self.node_size_shift != 12 {
            return bad("unsupported node_size_shift (expected 12)");
        }
        if !(1..=MAX_BTREE_HEIGHT).contains(&self.meta_tree_height)
            || self.meta_root_block < self.data_start_block
            || self.meta_root_block >= self.total_blocks
        {
            return bad("invalid MetaTree root or height");
        }
        if !(1..=MAX_BTREE_HEIGHT).contains(&self.alloc_tree_height)
            || self.alloc_root_block < self.data_start_block
            || self.alloc_root_block >= self.total_blocks
            || self.alloc_root_block == self.meta_root_block
        {
            return bad("invalid AllocTree root or height");
        }
        if self.active_snap_count > 256 {
            return bad("active_snap_count exceeds MAX_SNAPSHOTS");
        }
        if self.snap_root_block == 0 {
            if self.snap_tree_height != 0 || self.active_snap_count != 0 {
                return bad("missing SnapTree root with non-zero height or snap count");
            }
        } else if !(1..=MAX_BTREE_HEIGHT).contains(&self.snap_tree_height)
            || self.snap_root_block < self.data_start_block
            || self.snap_root_block >= self.total_blocks
            || self.snap_root_block == self.meta_root_block
            || self.snap_root_block == self.alloc_root_block
        {
            return bad("invalid SnapTree root or height");
        }
        if self.ag_size_blocks == 0 {
            return bad("ag_size_blocks must be non-zero");
        }
        Ok(())
    }

    pub fn label_str(&self) -> String {
        let end = self
            .label
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.label.len());
        String::from_utf8_lossy(&self.label[..end]).into_owned()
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
}

/// Compact little-endian binary writer.
pub struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    #[inline]
    pub fn write_len_prefixed(&mut self, b: &[u8]) {
        self.write_u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    #[inline]
    pub fn patch_u32(&mut self, offset: usize, v: u32) {
        self.buf[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }
}

/// Bounds-checked little-endian binary reader.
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

    /// Capacity that is safe to pre-allocate for `count` untrusted on-disk items that each occupy
    /// at least `min_item_bytes` encoded bytes: never more than the buffer could possibly hold.
    #[inline]
    pub fn bounded_capacity(&self, count: usize, min_item_bytes: usize) -> usize {
        count.min(self.remaining() / min_item_bytes.max(1))
    }

    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> FsResult<&'a [u8]> {
        if self.remaining() < len {
            return Err(FsError::Corrupt("unexpected EOF in binary stream".into()));
        }
        let s = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(s)
    }

    #[inline]
    pub fn read_fixed<const N: usize>(&mut self) -> FsResult<[u8; N]> {
        let s = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }

    #[inline]
    pub fn read_u8(&mut self) -> FsResult<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    pub fn read_u16(&mut self) -> FsResult<u16> {
        Ok(u16::from_le_bytes(self.read_fixed::<2>()?))
    }

    #[inline]
    pub fn read_u32(&mut self) -> FsResult<u32> {
        Ok(u32::from_le_bytes(self.read_fixed::<4>()?))
    }

    #[inline]
    pub fn read_i64(&mut self) -> FsResult<i64> {
        Ok(i64::from_le_bytes(self.read_fixed::<8>()?))
    }

    #[inline]
    pub fn read_u64(&mut self) -> FsResult<u64> {
        Ok(u64::from_le_bytes(self.read_fixed::<8>()?))
    }

    #[inline]
    pub fn read_len_prefixed(&mut self) -> FsResult<&'a [u8]> {
        let len = self.read_u32()? as usize;
        self.read_bytes(len)
    }
}
