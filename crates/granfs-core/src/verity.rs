//! Pure-Rust BLAKE3-256 4 KiB Merkle tree builder, descriptor codec, and verifier
//! bit-for-bit aligned with `kernel/fs-granfs/blake3.rs`.

use crate::error::{FsError, FsResult};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const VERITY_VERSION: u8 = 1;
pub const VERITY_HASH_ALG_BLAKE3: u8 = 1;
pub const VERITY_LOG_BLOCK_SIZE: u8 = 12;
pub const VERITY_BLOCK_SIZE: usize = 4096;
pub const VERITY_BLOCK_SIZE_U64: u64 = 4096;
pub const VERITY_HASH_SIZE: usize = 32;
pub const VERITY_FANOUT: u64 = 128;
pub const VERITY_MAX_LEVELS: usize = 6;
pub const VERITY_ROOT_DESC_LEN: usize = 56;
pub const VERITY_ROOT_ENCODED_LEN: usize = 88;

/// Domain-separation keys (32 bytes each), matching kernel `blake3.rs` verbatim.
pub const VERITY_KEY_LEAF: [u8; 32] = *b"GRANFS-V1-VERITY-LEAF-4K-BLOCK!!";
pub const VERITY_KEY_NODE: [u8; 32] = *b"GRANFS-V1-VERITY-NODE-4K-BLOCK!!";
pub const VERITY_KEY_DESC: [u8; 32] = *b"GRANFS-V1-VERITY-ROOT-DESCRIPT!!";

#[inline]
pub fn blake3_keyed(key: &[u8; 32], data: &[u8]) -> [u8; 32] {
    *blake3::Hasher::new_keyed(key)
        .update(data)
        .finalize()
        .as_bytes()
}

#[inline]
pub fn zero_data_leaf_hash() -> [u8; 32] {
    blake3_keyed(&VERITY_KEY_LEAF, &[0u8; VERITY_BLOCK_SIZE])
}

#[inline]
pub fn compute_verity_root_hash(header_56: &[u8; VERITY_ROOT_DESC_LEN]) -> [u8; 32] {
    blake3_keyed(&VERITY_KEY_DESC, header_56)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MerkleGeometry {
    pub levels: u8,
    pub total_hash_blocks: u64,
    pub level_counts: [u64; VERITY_MAX_LEVELS],
    pub level_offsets: [u64; VERITY_MAX_LEVELS],
}

impl MerkleGeometry {
    pub fn compute(data_size: u64) -> Option<Self> {
        if data_size <= VERITY_BLOCK_SIZE_U64 {
            return Some(Self {
                levels: 0,
                total_hash_blocks: 0,
                level_counts: [0; VERITY_MAX_LEVELS],
                level_offsets: [0; VERITY_MAX_LEVELS],
            });
        }
        let mut nodes = data_size.div_ceil(VERITY_BLOCK_SIZE_U64);
        let mut levels = 0usize;
        let mut total = 0u64;
        let mut level_counts = [0u64; VERITY_MAX_LEVELS];
        let mut level_offsets = [0u64; VERITY_MAX_LEVELS];

        while nodes > 1 {
            if levels >= VERITY_MAX_LEVELS {
                return None;
            }
            let level_blks = nodes.div_ceil(VERITY_FANOUT);
            level_counts[levels] = level_blks;
            level_offsets[levels] = total;
            total = total.checked_add(level_blks)?;
            nodes = level_blks;
            levels += 1;
        }

        Some(Self {
            levels: levels as u8,
            total_hash_blocks: total,
            level_counts,
            level_offsets,
        })
    }

    pub fn block_and_slot_for_level(&self, data_blk_idx: u64, level: u8) -> Option<(u64, usize)> {
        let lvl = level as usize;
        if lvl >= self.levels as usize {
            return None;
        }
        let mut pos = data_blk_idx;
        for _ in 0..lvl {
            pos /= VERITY_FANOUT;
        }
        let slot = (pos % VERITY_FANOUT) as usize;
        let idx_in_level = pos / VERITY_FANOUT;
        if idx_in_level >= self.level_counts[lvl] {
            return None;
        }
        Some((self.level_offsets[lvl].checked_add(idx_in_level)?, slot))
    }
}

/// 88-byte self-authenticating `META_ITEM_VERITY_ROOT` (`item_type = 10`, `item_key = 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaVerityRootItem {
    pub version: u8,
    pub hash_alg: u8,
    pub log_block_size: u8,
    pub levels: u8,
    pub flags: u32,
    pub data_size: u64,
    pub hash_block_count: u64,
    pub merkle_root_hash: [u8; 32],
    pub root_hash: [u8; 32],
}

impl MetaVerityRootItem {
    pub const ENCODED_LEN: usize = VERITY_ROOT_ENCODED_LEN;

    pub fn new(
        data_size: u64,
        levels: u8,
        hash_block_count: u64,
        merkle_root_hash: [u8; 32],
    ) -> Self {
        let mut hdr = [0u8; VERITY_ROOT_DESC_LEN];
        hdr[0] = VERITY_VERSION;
        hdr[1] = VERITY_HASH_ALG_BLAKE3;
        hdr[2] = VERITY_LOG_BLOCK_SIZE;
        hdr[3] = levels;
        hdr[4..8].copy_from_slice(&0u32.to_le_bytes());
        hdr[8..16].copy_from_slice(&data_size.to_le_bytes());
        hdr[16..24].copy_from_slice(&hash_block_count.to_le_bytes());
        hdr[24..56].copy_from_slice(&merkle_root_hash);
        let root_hash = compute_verity_root_hash(&hdr);
        Self {
            version: VERITY_VERSION,
            hash_alg: VERITY_HASH_ALG_BLAKE3,
            log_block_size: VERITY_LOG_BLOCK_SIZE,
            levels,
            flags: 0,
            data_size,
            hash_block_count,
            merkle_root_hash,
            root_hash,
        }
    }

    pub fn encode(&self) -> [u8; Self::ENCODED_LEN] {
        let mut out = [0u8; Self::ENCODED_LEN];
        out[0] = self.version;
        out[1] = self.hash_alg;
        out[2] = self.log_block_size;
        out[3] = self.levels;
        out[4..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..16].copy_from_slice(&self.data_size.to_le_bytes());
        out[16..24].copy_from_slice(&self.hash_block_count.to_le_bytes());
        out[24..56].copy_from_slice(&self.merkle_root_hash);
        out[56..88].copy_from_slice(&self.root_hash);
        out
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(FsError::Corrupt(format!(
                "invalid MetaVerityRootItem length {} (expected 88)",
                raw.len()
            )));
        }
        let version = raw[0];
        let hash_alg = raw[1];
        let log_block_size = raw[2];
        let levels = raw[3];
        let flags = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let data_size = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let hash_block_count = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let merkle_root_hash: [u8; 32] = raw[24..56].try_into().unwrap();
        let root_hash: [u8; 32] = raw[56..88].try_into().unwrap();

        if version != VERITY_VERSION
            || hash_alg != VERITY_HASH_ALG_BLAKE3
            || log_block_size != VERITY_LOG_BLOCK_SIZE
            || flags != 0
            || levels as usize > VERITY_MAX_LEVELS
        {
            return Err(FsError::Corrupt(
                "invalid MetaVerityRootItem header fields".into(),
            ));
        }
        let geom = MerkleGeometry::compute(data_size).ok_or_else(|| {
            FsError::Corrupt("MetaVerityRootItem data_size overflows Merkle levels".into())
        })?;
        if geom.levels != levels || geom.total_hash_blocks != hash_block_count {
            return Err(FsError::Corrupt(format!(
                "MetaVerityRootItem geometry mismatch: got (levels={levels}, blocks={hash_block_count}), expected (levels={}, blocks={})",
                geom.levels, geom.total_hash_blocks
            )));
        }
        if data_size == 0 && merkle_root_hash != [0u8; 32] {
            return Err(FsError::Corrupt(
                "MetaVerityRootItem empty file must have zero merkle_root_hash".into(),
            ));
        }
        let hdr_56: [u8; VERITY_ROOT_DESC_LEN] = raw[0..56].try_into().unwrap();
        let expected_root = compute_verity_root_hash(&hdr_56);
        if expected_root != root_hash {
            return Err(FsError::Corrupt(
                "MetaVerityRootItem root_hash self-digest mismatch".into(),
            ));
        }
        Ok(Self {
            version,
            hash_alg,
            log_block_size,
            levels,
            flags,
            data_size,
            hash_block_count,
            merkle_root_hash,
            root_hash,
        })
    }
}

/// Build the full bottom-up 4 KiB Merkle hash blocks and `MetaVerityRootItem` from `data_size`
/// and a per-4 KiB-block reader callback (`read_block(blk_idx, &mut [u8; 4096]) -> Ok(is_hole)`).
pub fn build_merkle_tree<F>(
    data_size: u64,
    mut read_block: F,
) -> FsResult<(MetaVerityRootItem, Vec<[u8; VERITY_BLOCK_SIZE]>)>
where
    F: FnMut(u64, &mut [u8; VERITY_BLOCK_SIZE]) -> FsResult<bool>,
{
    let geom = MerkleGeometry::compute(data_size)
        .ok_or(FsError::InvalidArg("file too large for verity Merkle tree"))?;

    if data_size == 0 {
        return Ok((MetaVerityRootItem::new(0, 0, 0, [0u8; 32]), Vec::new()));
    }
    if geom.levels == 0 {
        let mut blk = [0u8; VERITY_BLOCK_SIZE];
        let is_hole = read_block(0, &mut blk)?;
        let h = if is_hole {
            zero_data_leaf_hash()
        } else {
            blake3_keyed(&VERITY_KEY_LEAF, &blk)
        };
        return Ok((MetaVerityRootItem::new(data_size, 0, 0, h), Vec::new()));
    }

    let zero_leaf = zero_data_leaf_hash();
    let num_data_blocks = data_size.div_ceil(VERITY_BLOCK_SIZE_U64);
    let mut hash_blocks = Vec::with_capacity(geom.total_hash_blocks as usize);

    // Level 0: pack 128 leaf hashes per 4 KiB block.
    let mut cur_blk = [0u8; VERITY_BLOCK_SIZE];
    let mut slot = 0usize;
    let mut data_blk = [0u8; VERITY_BLOCK_SIZE];
    for bi in 0..num_data_blocks {
        let is_hole = read_block(bi, &mut data_blk)?;
        let h = if is_hole {
            zero_leaf
        } else {
            blake3_keyed(&VERITY_KEY_LEAF, &data_blk)
        };
        cur_blk[slot * VERITY_HASH_SIZE..(slot + 1) * VERITY_HASH_SIZE].copy_from_slice(&h);
        slot += 1;
        if slot == VERITY_FANOUT as usize {
            hash_blocks.push(cur_blk);
            cur_blk = [0u8; VERITY_BLOCK_SIZE];
            slot = 0;
        }
    }
    if slot > 0 {
        hash_blocks.push(cur_blk);
    }

    // Levels 1 .. geom.levels.
    for lvl in 1..geom.levels as usize {
        let prev_off = geom.level_offsets[lvl - 1] as usize;
        let prev_cnt = geom.level_counts[lvl - 1] as usize;
        let mut node_blk = [0u8; VERITY_BLOCK_SIZE];
        let mut nslot = 0usize;
        for pi in 0..prev_cnt {
            let h = blake3_keyed(&VERITY_KEY_NODE, &hash_blocks[prev_off + pi]);
            node_blk[nslot * VERITY_HASH_SIZE..(nslot + 1) * VERITY_HASH_SIZE].copy_from_slice(&h);
            nslot += 1;
            if nslot == VERITY_FANOUT as usize {
                hash_blocks.push(node_blk);
                node_blk = [0u8; VERITY_BLOCK_SIZE];
                nslot = 0;
            }
        }
        if nslot > 0 {
            hash_blocks.push(node_blk);
        }
    }

    let top = hash_blocks
        .last()
        .ok_or_else(|| FsError::Corrupt("empty Merkle tree for multi-block file".into()))?;
    let merkle_root_hash = blake3_keyed(&VERITY_KEY_NODE, top);
    let root = MetaVerityRootItem::new(
        data_size,
        geom.levels,
        geom.total_hash_blocks,
        merkle_root_hash,
    );
    Ok((root, hash_blocks))
}

/// Compute `MetaVerityRootItem` directly from an arbitrary reader (e.g. non-GRANFS `granfs recv`).
pub fn compute_verity_root_from_reader<R: Read + Seek>(
    reader: &mut R,
    data_size: u64,
) -> FsResult<MetaVerityRootItem> {
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| FsError::Io(granfs_io::IoError::Os(e)))?;
    let (root, _) = build_merkle_tree(data_size, |blk_idx, buf| {
        buf.fill(0);
        let off = blk_idx * VERITY_BLOCK_SIZE_U64;
        if off >= data_size {
            return Ok(true);
        }
        let want = (data_size - off).min(VERITY_BLOCK_SIZE_U64) as usize;
        let mut got = 0usize;
        while got < want {
            let n = reader
                .read(&mut buf[got..want])
                .map_err(|e| FsError::Io(granfs_io::IoError::Os(e)))?;
            if n == 0 {
                break;
            }
            got += n;
        }
        Ok(false)
    })?;
    Ok(root)
}

/// Compute `MetaVerityRootItem` for a regular file at `path`.
pub fn compute_verity_root_for_file(path: &Path) -> FsResult<MetaVerityRootItem> {
    let mut f = std::fs::File::open(path).map_err(|e| FsError::Io(granfs_io::IoError::Os(e)))?;
    let len = f
        .metadata()
        .map_err(|e| FsError::Io(granfs_io::IoError::Os(e)))?
        .len();
    compute_verity_root_from_reader(&mut f, len)
}
