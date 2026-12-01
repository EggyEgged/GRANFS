use crate::error::{FsError, FsResult};

pub const GRANFS_MAGIC: [u8; 8] = *b"GRANFS01";
/// On-disk format version written by this code.
///
/// * v1: original format (32-byte WAL frame header, no `wal_epoch`). Also what the in-kernel module
///   currently writes. Still *decodable* so `fsck-granfs` can inspect kernel volumes.
/// * v2: authenticated/chained WAL frames (`volume_uuid`, `ring_epoch`, `prev_seq` in a 64-byte
///   header) and `Superblock::wal_epoch`. Userspace `mount` requires v2.
pub const GRANFS_VERSION: u32 = 2;
/// Oldest superblock version `Superblock::decode` accepts.
pub const GRANFS_MIN_DECODE_VERSION: u32 = 1;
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
}

impl Superblock {
    pub fn encode(&self) -> [u8; BLOCK_SIZE_USIZE] {
        let mut buf = [0u8; BLOCK_SIZE_USIZE];
        let mut w = BinWriter::with_capacity(256);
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

        let body = w.into_vec();
        let csum = crc32c::crc32c(&body);
        buf[..body.len()].copy_from_slice(&body);
        buf[BLOCK_SIZE_USIZE - 4..].copy_from_slice(&csum.to_le_bytes());
        buf
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() < BLOCK_SIZE_USIZE {
            return Err(FsError::Corrupt("superblock shorter than 4096 bytes".into()));
        }
        let mut r = BinReader::new(raw);
        let magic = r.read_fixed::<8>()?;
        if magic != GRANFS_MAGIC {
            return Err(FsError::Corrupt("invalid GRANFS superblock magic".into()));
        }
        let version = r.read_u32()?;
        if !(GRANFS_MIN_DECODE_VERSION..=GRANFS_VERSION).contains(&version) {
            return Err(FsError::Corrupt(format!("unsupported GRANFS version {version}")));
        }
        let block_size = r.read_u32()?;
        if block_size != BLOCK_SIZE {
            return Err(FsError::Corrupt(format!("unsupported block size {block_size}")));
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
        })
    }

    /// Validate the region layout against the real device before anything is allocated or read
    /// based on it. Every region must lie inside the device, regions must be ordered and
    /// non-overlapping, and every size must be within its hard upper bound.
    ///
    /// Layout (all in 4 KiB blocks): `[0,2)` superblocks, then WAL ring, checkpoint slot A,
    /// checkpoint slot B (in any order but disjoint), then the data area up to `total_blocks`.
    pub fn validate_geometry(&self, device_blocks: u64) -> FsResult<()> {
        let bad = |what: &str| Err(FsError::Corrupt(format!("invalid superblock geometry: {what}")));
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
