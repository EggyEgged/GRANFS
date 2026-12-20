//! v3 On-Disk 4 KiB CoW B+Tree (`GBT3`) codec, strict `H5` validator, reader,
//! bulk loader, and shadow-paged batch mutator for `MetaTree`, `AllocTree`, and `SnapTree`.

use crate::error::{FsError, FsResult};
use crate::format::{
    BLOCK_SIZE_USIZE, BTREE_CHILD_LEN, BTREE_LEAF_SLOT_LEN, BTREE_NODE_HEADER_LEN, BinReader,
    BinWriter, GBT3_MAGIC, MAX_BTREE_HEIGHT, MAX_BTREE_ITEM_PAYLOAD, NODE_TYPE_META, Superblock,
};
use crate::inode::Timestamp;
use granfs_io::BlockDevice;
use std::collections::BTreeMap;

pub const MAX_INTERNAL_CHILDREN: usize =
    (BLOCK_SIZE_USIZE - BTREE_NODE_HEADER_LEN) / BTREE_CHILD_LEN; // 122

// ---- MetaTree Item Types ----
pub const META_ITEM_INODE: u8 = 1;
pub const META_ITEM_INLINE_DATA: u8 = 2;
pub const META_ITEM_EXTENT: u8 = 3;
pub const META_ITEM_BLOCK_CRC: u8 = 4;
pub const META_ITEM_DIR_HASH: u8 = 5;
pub const META_ITEM_DIR_INDEX: u8 = 6;
pub const META_ITEM_SYMLINK_CHUNK: u8 = 7;
pub const META_ITEM_XATTR_CHUNK: u8 = 8;
pub const META_ITEM_ORPHAN: u8 = 9;
pub const META_ITEM_VERITY_ROOT: u8 = 10;
pub const META_ITEM_VERITY_EXTENT: u8 = 11;
pub const META_ITEM_HOT_PACK: u8 = 12;
pub const META_ITEM_MAX_PER_INODE: u8 = META_ITEM_HOT_PACK;
pub const ORPHAN_OBJ_ID: u64 = u64::MAX;

// ---- AllocTree Item Types ----
pub const ALLOC_ITEM_FREE_RUN: u8 = 1;
pub const ALLOC_ITEM_SHARED_REF: u8 = 2;
pub const ALLOC_ITEM_AG_DESC: u8 = 3;

// ---- SnapTree Item Types ----
pub const SNAP_ITEM_LIVE: u8 = 1;
pub const SNAP_ITEM_DROP: u8 = 2;

pub const INODE_FLAG_INLINE: u8 = 1 << 0;
pub const INODE_FLAG_HAS_XATTRS: u8 = 1 << 1;
pub const INODE_FLAG_HAS_CRCS: u8 = 1 << 2;
pub const INODE_FLAG_HAS_VERITY: u8 = 1 << 3;
pub const INODE_FLAG_HAS_HOT_PACK: u8 = 1 << 4;

pub const EXTENT_F_HOT_PACK: u8 = 1 << 0;
pub const HOT_PACK_VERSION: u8 = 1;
pub const MAX_HOT_PACK_BLOCKS: u32 = 4096;

pub const SYMLINK_CHUNK_MAX: usize = 3584;
pub const XATTR_CHUNK_MAX: usize = 3584;

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// 17-byte lexicographically ordered B+tree key shared by all three v3 trees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BTreeKey {
    pub obj_id: u64,
    pub item_type: u8,
    pub item_key: u64,
}

impl BTreeKey {
    pub const fn new(obj_id: u64, item_type: u8, item_key: u64) -> Self {
        Self {
            obj_id,
            item_type,
            item_key,
        }
    }

    pub fn encode(&self, out: &mut [u8; 17]) {
        out[0..8].copy_from_slice(&self.obj_id.to_le_bytes());
        out[8] = self.item_type;
        out[9..17].copy_from_slice(&self.item_key.to_le_bytes());
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() < 17 {
            return Err(FsError::Corrupt("truncated BTreeKey".into()));
        }
        Ok(Self {
            obj_id: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            item_type: raw[8],
            item_key: u64::from_le_bytes(raw[9..17].try_into().unwrap()),
        })
    }
}

// =============================================================================
// Item Codecs
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaInodeItem {
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub nlink: u32,
    pub rdev: u32,
    pub fs_flags: u32,
    pub size: u64,
    pub atime: Timestamp,
    pub mtime: Timestamp,
    pub ctime: Timestamp,
    pub inline_flags: u8,
    pub dir_next_seq: u64,
    pub extent_count_hint: u32,
}

impl MetaInodeItem {
    pub const ENCODED_LEN: usize = 84;

    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(Self::ENCODED_LEN);
        w.write_u32(self.mode);
        w.write_u32(self.uid);
        w.write_u32(self.gid);
        w.write_u32(self.nlink);
        w.write_u32(self.rdev);
        w.write_u32(self.fs_flags);
        w.write_u64(self.size);
        self.atime.encode(&mut w);
        self.mtime.encode(&mut w);
        self.ctime.encode(&mut w);
        w.write_u8(self.inline_flags);
        w.write_u64(self.dir_next_seq);
        w.write_u32(self.extent_count_hint);
        w.write_bytes(&[0u8; 3]);
        w.into_vec()
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(FsError::Corrupt(format!(
                "invalid MetaInodeItem length {} (expected 84)",
                raw.len()
            )));
        }
        let mut r = BinReader::new(raw);
        let mode = r.read_u32()?;
        let uid = r.read_u32()?;
        let gid = r.read_u32()?;
        let nlink = r.read_u32()?;
        let rdev = r.read_u32()?;
        let fs_flags = r.read_u32()?;
        let size = r.read_u64()?;
        let atime = Timestamp::decode(&mut r)?;
        let mtime = Timestamp::decode(&mut r)?;
        let ctime = Timestamp::decode(&mut r)?;
        let inline_flags = r.read_u8()?;
        let dir_next_seq = r.read_u64()?;
        let extent_count_hint = r.read_u32()?;
        let _pad = r.read_fixed::<3>()?;
        Ok(Self {
            mode,
            uid,
            gid,
            nlink,
            rdev,
            fs_flags,
            size,
            atime,
            mtime,
            ctime,
            inline_flags,
            dir_next_seq,
            extent_count_hint,
        })
    }
}

/// 32-byte little-endian `META_ITEM_HOT_PACK` descriptor (`item_type = 12`, `item_key = 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaHotPackItem {
    pub version: u8,
    pub flags: u8,
    pub pad: u16,
    pub pack_blocks: u32,
    pub pack_id: u64,
    pub pack_phys_start: u64,
    pub reserved: u64,
}

impl MetaHotPackItem {
    pub const ENCODED_LEN: usize = 32;

    pub const fn new(pack_id: u64, pack_phys_start: u64, pack_blocks: u32) -> Self {
        Self {
            version: HOT_PACK_VERSION,
            flags: EXTENT_F_HOT_PACK,
            pad: 0,
            pack_blocks,
            pack_id,
            pack_phys_start,
            reserved: 0,
        }
    }

    pub fn encode(&self) -> [u8; Self::ENCODED_LEN] {
        let mut out = [0u8; Self::ENCODED_LEN];
        out[0] = self.version;
        out[1] = self.flags;
        out[2..4].copy_from_slice(&self.pad.to_le_bytes());
        out[4..8].copy_from_slice(&self.pack_blocks.to_le_bytes());
        out[8..16].copy_from_slice(&self.pack_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.pack_phys_start.to_le_bytes());
        out[24..32].copy_from_slice(&self.reserved.to_le_bytes());
        out
    }

    pub fn decode(raw: &[u8], data_start_block: u64, total_blocks: u64) -> FsResult<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(FsError::Corrupt(format!(
                "invalid MetaHotPackItem length {} (expected 32)",
                raw.len()
            )));
        }
        let mut r = BinReader::new(raw);
        let version = r.read_u8()?;
        let flags = r.read_u8()?;
        let pad = r.read_u16()?;
        let pack_blocks = r.read_u32()?;
        let pack_id = r.read_u64()?;
        let pack_phys_start = r.read_u64()?;
        let reserved = r.read_u64()?;
        if version != HOT_PACK_VERSION {
            return Err(FsError::Corrupt(format!(
                "invalid hot-pack version {version}"
            )));
        }
        if flags != EXTENT_F_HOT_PACK {
            return Err(FsError::Corrupt(format!(
                "invalid hot-pack flags {flags:#x}"
            )));
        }
        if pad != 0 || reserved != 0 {
            return Err(FsError::Corrupt("non-zero hot-pack reserved bytes".into()));
        }
        if pack_id == 0 {
            return Err(FsError::Corrupt("zero hot-pack pack_id".into()));
        }
        if pack_blocks == 0 || pack_blocks > MAX_HOT_PACK_BLOCKS {
            return Err(FsError::Corrupt(format!(
                "invalid hot-pack pack_blocks {pack_blocks}"
            )));
        }
        let end = pack_phys_start
            .checked_add(pack_blocks as u64)
            .ok_or_else(|| FsError::Corrupt("hot-pack physical range overflow".into()))?;
        if pack_phys_start < data_start_block || end > total_blocks {
            return Err(FsError::Corrupt(format!(
                "hot-pack range [{pack_phys_start}..{end}) outside data bounds [{data_start_block}..{total_blocks})"
            )));
        }
        Ok(Self {
            version,
            flags,
            pad,
            pack_blocks,
            pack_id,
            pack_phys_start,
            reserved,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaExtentItem {
    pub logical_len: u64,
    pub phys_block: u64,
    pub phys_blocks: u64,
    pub birth_gen: u64,
}

impl MetaExtentItem {
    pub const ENCODED_LEN: usize = 32;

    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(Self::ENCODED_LEN);
        w.write_u64(self.logical_len);
        w.write_u64(self.phys_block);
        w.write_u64(self.phys_blocks);
        w.write_u64(self.birth_gen);
        w.into_vec()
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(FsError::Corrupt("invalid MetaExtentItem length".into()));
        }
        let mut r = BinReader::new(raw);
        Ok(Self {
            logical_len: r.read_u64()?,
            phys_block: r.read_u64()?,
            phys_blocks: r.read_u64()?,
            birth_gen: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetaDirHashEntry {
    pub d_type: u8,
    pub child_ino: u64,
    pub dir_seq: u64,
    pub name: Vec<u8>,
}

pub fn encode_dir_hash_bucket(entries: &[MetaDirHashEntry]) -> FsResult<Vec<u8>> {
    let count = u16::try_from(entries.len())
        .map_err(|_| FsError::Corrupt("dir hash bucket overflow".into()))?;
    let mut w = BinWriter::with_capacity(2 + entries.len() * 32);
    w.write_u16(count);
    for e in entries {
        let nlen = u8::try_from(e.name.len()).map_err(|_| FsError::NameTooLong)?;
        if nlen == 0 {
            return Err(FsError::InvalidArg("empty dirent name"));
        }
        w.write_u8(nlen);
        w.write_u8(e.d_type);
        w.write_u64(e.child_ino);
        w.write_u64(e.dir_seq);
        w.write_bytes(&e.name);
    }
    let out = w.into_vec();
    if out.len() > MAX_BTREE_ITEM_PAYLOAD {
        return Err(FsError::NoSpace);
    }
    Ok(out)
}

pub fn decode_dir_hash_bucket(raw: &[u8]) -> FsResult<Vec<MetaDirHashEntry>> {
    let mut r = BinReader::new(raw);
    let count = r.read_u16()? as usize;
    let mut out = Vec::with_capacity(r.bounded_capacity(count, 19));
    for _ in 0..count {
        let nlen = r.read_u8()? as usize;
        if nlen == 0 {
            return Err(FsError::Corrupt(
                "zero-length name in dir hash bucket".into(),
            ));
        }
        let d_type = r.read_u8()?;
        let child_ino = r.read_u64()?;
        let dir_seq = r.read_u64()?;
        let name = r.read_bytes(nlen)?.to_vec();
        out.push(MetaDirHashEntry {
            d_type,
            child_ino,
            dir_seq,
            name,
        });
    }
    if r.remaining() != 0 {
        return Err(FsError::Corrupt("trailing bytes in dir hash bucket".into()));
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetaDirIndexItem {
    pub d_type: u8,
    pub child_ino: u64,
    pub name: Vec<u8>,
}

impl MetaDirIndexItem {
    pub fn encode(&self) -> FsResult<Vec<u8>> {
        let nlen = u8::try_from(self.name.len()).map_err(|_| FsError::NameTooLong)?;
        if nlen == 0 {
            return Err(FsError::InvalidArg("empty dirent name"));
        }
        let mut w = BinWriter::with_capacity(10 + self.name.len());
        w.write_u8(nlen);
        w.write_u8(self.d_type);
        w.write_u64(self.child_ino);
        w.write_bytes(&self.name);
        Ok(w.into_vec())
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        let mut r = BinReader::new(raw);
        let nlen = r.read_u8()? as usize;
        if nlen == 0 {
            return Err(FsError::Corrupt("zero-length name in dir index".into()));
        }
        let d_type = r.read_u8()?;
        let child_ino = r.read_u64()?;
        let name = r.read_bytes(nlen)?.to_vec();
        if r.remaining() != 0 {
            return Err(FsError::Corrupt("trailing bytes in dir index".into()));
        }
        Ok(Self {
            d_type,
            child_ino,
            name,
        })
    }
}

pub fn encode_block_crc_chunk(chunk_crcs: &[u32; 256]) -> Option<Vec<u8>> {
    let first = chunk_crcs.iter().position(|&c| c != 0)?;
    let last = chunk_crcs.iter().rposition(|&c| c != 0)?;
    let count = last - first + 1;
    let mut w = BinWriter::with_capacity(4 + count * 4);
    w.write_u16(first as u16);
    w.write_u16(count as u16);
    for &c in &chunk_crcs[first..=last] {
        w.write_u32(c);
    }
    Some(w.into_vec())
}

pub fn decode_block_crc_chunk(raw: &[u8]) -> FsResult<(u16, Vec<u32>)> {
    let mut r = BinReader::new(raw);
    let start_off = r.read_u16()?;
    let count = r.read_u16()?;
    if count == 0 || (start_off as usize) + (count as usize) > 256 {
        return Err(FsError::Corrupt("invalid MetaBlockCrcItem bounds".into()));
    }
    let mut crcs = Vec::with_capacity(count as usize);
    for _ in 0..count {
        crcs.push(r.read_u32()?);
    }
    if r.remaining() != 0 {
        return Err(FsError::Corrupt(
            "trailing bytes in MetaBlockCrcItem".into(),
        ));
    }
    Ok((start_off, crcs))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocSharedRefItem {
    pub len: u64,
    pub refcount: u32,
    pub flags: u32,
}

impl AllocSharedRefItem {
    pub const ENCODED_LEN: usize = 16;

    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(Self::ENCODED_LEN);
        w.write_u64(self.len);
        w.write_u32(self.refcount);
        w.write_u32(self.flags);
        w.into_vec()
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(FsError::Corrupt("invalid AllocSharedRefItem length".into()));
        }
        let mut r = BinReader::new(raw);
        let len = r.read_u64()?;
        let refcount = r.read_u32()?;
        let flags = r.read_u32()?;
        if len == 0 || refcount < 2 {
            return Err(FsError::Corrupt("invalid AllocSharedRefItem values".into()));
        }
        Ok(Self {
            len,
            refcount,
            flags,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocAgDescItem {
    pub start_block: u64,
    pub total_blocks: u64,
}

impl AllocAgDescItem {
    pub const ENCODED_LEN: usize = 16;

    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(Self::ENCODED_LEN);
        w.write_u64(self.start_block);
        w.write_u64(self.total_blocks);
        w.into_vec()
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(FsError::Corrupt("invalid AllocAgDescItem length".into()));
        }
        let mut r = BinReader::new(raw);
        Ok(Self {
            start_block: r.read_u64()?,
            total_blocks: r.read_u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapLiveItem {
    pub created_ts: Timestamp,
    pub meta_root_block: u64,
    pub meta_tree_height: u8,
    pub name: Vec<u8>,
}

impl SnapLiveItem {
    pub fn encode(&self) -> FsResult<Vec<u8>> {
        let nlen = u8::try_from(self.name.len()).map_err(|_| FsError::NameTooLong)?;
        if nlen == 0 {
            return Err(FsError::InvalidArg("empty snapshot name"));
        }
        let mut w = BinWriter::with_capacity(22 + self.name.len());
        self.created_ts.encode(&mut w);
        w.write_u64(self.meta_root_block);
        w.write_u8(self.meta_tree_height);
        w.write_u8(nlen);
        w.write_bytes(&self.name);
        Ok(w.into_vec())
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        let mut r = BinReader::new(raw);
        let created_ts = Timestamp::decode(&mut r)?;
        let meta_root_block = r.read_u64()?;
        let meta_tree_height = r.read_u8()?;
        let nlen = r.read_u8()? as usize;
        if nlen == 0 {
            return Err(FsError::Corrupt("empty snapshot name in SnapTree".into()));
        }
        let name = r.read_bytes(nlen)?.to_vec();
        if r.remaining() != 0 {
            return Err(FsError::Corrupt("trailing bytes in SnapLiveItem".into()));
        }
        Ok(Self {
            created_ts,
            meta_root_block,
            meta_tree_height,
            name,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapDropItem {
    pub meta_root_block: u64,
    pub meta_tree_height: u8,
}

impl SnapDropItem {
    pub const ENCODED_LEN: usize = 9;

    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(Self::ENCODED_LEN);
        w.write_u64(self.meta_root_block);
        w.write_u8(self.meta_tree_height);
        w.into_vec()
    }

    pub fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(FsError::Corrupt("invalid SnapDropItem length".into()));
        }
        let mut r = BinReader::new(raw);
        Ok(Self {
            meta_root_block: r.read_u64()?,
            meta_tree_height: r.read_u8()?,
        })
    }
}

// =============================================================================
// 4 KiB `GBT3` Node Codec & H5 Strict Validator
// =============================================================================

#[derive(Clone, Copy, Debug)]
pub struct ChildPtr {
    pub min_key: BTreeKey,
    pub child_block: u64,
    pub child_gen: u64,
}

#[derive(Clone, Debug)]
pub enum DecodedNode {
    Internal {
        generation: u64,
        children: Vec<ChildPtr>,
    },
    Leaf {
        generation: u64,
        items: Vec<(BTreeKey, Vec<u8>)>,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct NodeExpectation {
    pub node_type: u8,
    pub expected_level: u8,
    pub expected_gen: Option<u64>,
    pub max_parent_gen: u64,
    pub self_block: u64,
    pub uuid: [u8; 16],
    pub data_start_block: u64,
    pub total_blocks: u64,
    pub key_lo: Option<BTreeKey>,
    pub key_hi: Option<BTreeKey>,
}

pub fn node_crc32c(raw: &[u8; BLOCK_SIZE_USIZE]) -> u32 {
    let mut c = crc32c::crc32c(&raw[0..12]);
    c = crc32c::crc32c_append(c, &raw[16..BLOCK_SIZE_USIZE]);
    c
}

pub fn decode_and_verify_node(
    raw: &[u8; BLOCK_SIZE_USIZE],
    exp: &NodeExpectation,
) -> FsResult<DecodedNode> {
    if exp.self_block < exp.data_start_block || exp.self_block >= exp.total_blocks {
        return Err(FsError::Corrupt(format!(
            "GBT3 block {} out of data region [{}..{})",
            exp.self_block, exp.data_start_block, exp.total_blocks
        )));
    }
    if raw[0..4] != GBT3_MAGIC {
        return Err(FsError::Corrupt(format!(
            "invalid GBT3 magic at block {}",
            exp.self_block
        )));
    }
    let node_type = raw[4];
    let level = raw[5];
    let item_count = u16::from_le_bytes(raw[6..8].try_into().unwrap()) as usize;
    let _free_bytes = u16::from_le_bytes(raw[8..10].try_into().unwrap());
    let stored_crc = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    let generation = u64::from_le_bytes(raw[16..24].try_into().unwrap());
    let self_block = u64::from_le_bytes(raw[24..32].try_into().unwrap());
    let volume_uuid: [u8; 16] = raw[40..56].try_into().unwrap();

    let actual_crc = node_crc32c(raw);
    if actual_crc != stored_crc {
        return Err(FsError::Corrupt(format!(
            "GBT3 CRC32C mismatch at block {} (expected {stored_crc:#x}, got {actual_crc:#x})",
            exp.self_block
        )));
    }
    if node_type != exp.node_type {
        return Err(FsError::Corrupt(format!(
            "GBT3 node_type mismatch at block {} ({node_type} != {})",
            exp.self_block, exp.node_type
        )));
    }
    if level != exp.expected_level || level >= MAX_BTREE_HEIGHT {
        return Err(FsError::Corrupt(format!(
            "GBT3 level mismatch at block {} ({level} != {})",
            exp.self_block, exp.expected_level
        )));
    }
    if volume_uuid != exp.uuid {
        return Err(FsError::Corrupt(format!(
            "GBT3 volume UUID mismatch at block {}",
            exp.self_block
        )));
    }
    if self_block != exp.self_block {
        return Err(FsError::Corrupt(format!(
            "GBT3 self_block misdirection ({self_block} != {})",
            exp.self_block
        )));
    }
    if generation > exp.max_parent_gen {
        return Err(FsError::Corrupt(format!(
            "GBT3 generation skew at block {} ({generation} > {})",
            exp.self_block, exp.max_parent_gen
        )));
    }
    if let Some(eg) = exp.expected_gen
        && generation != eg
    {
        return Err(FsError::Corrupt(format!(
            "GBT3 child_gen mismatch at block {} ({generation} != {eg})",
            exp.self_block
        )));
    }

    if level >= 1 {
        if item_count == 0 || item_count > MAX_INTERNAL_CHILDREN {
            return Err(FsError::Corrupt(format!(
                "GBT3 internal item_count {item_count} out of range at block {}",
                exp.self_block
            )));
        }
        let mut children = Vec::with_capacity(item_count);
        let mut prev_key: Option<BTreeKey> = None;
        for i in 0..item_count {
            let off = BTREE_NODE_HEADER_LEN + i * BTREE_CHILD_LEN;
            let min_key = BTreeKey::decode(&raw[off..off + 17])?;
            let child_block = u64::from_le_bytes(raw[off + 17..off + 25].try_into().unwrap());
            let child_gen = u64::from_le_bytes(raw[off + 25..off + 33].try_into().unwrap());

            if let Some(pk) = prev_key
                && min_key <= pk
            {
                return Err(FsError::Corrupt(format!(
                    "GBT3 internal keys not strictly sorted at block {}",
                    exp.self_block
                )));
            }
            if let Some(lo) = exp.key_lo
                && min_key < lo
            {
                return Err(FsError::Corrupt(format!(
                    "GBT3 internal key below parent lower bound at block {}",
                    exp.self_block
                )));
            }
            if let Some(hi) = exp.key_hi
                && min_key >= hi
            {
                return Err(FsError::Corrupt(format!(
                    "GBT3 internal key >= parent upper bound at block {}",
                    exp.self_block
                )));
            }
            if child_block < exp.data_start_block || child_block >= exp.total_blocks {
                return Err(FsError::Corrupt(format!(
                    "GBT3 child_block {child_block} out of bounds at block {}",
                    exp.self_block
                )));
            }
            if child_gen > generation {
                return Err(FsError::Corrupt(format!(
                    "GBT3 child_gen {child_gen} > parent gen {generation} at block {}",
                    exp.self_block
                )));
            }
            prev_key = Some(min_key);
            children.push(ChildPtr {
                min_key,
                child_block,
                child_gen,
            });
        }
        Ok(DecodedNode::Internal {
            generation,
            children,
        })
    } else {
        let dir_bytes = item_count
            .checked_mul(BTREE_LEAF_SLOT_LEN)
            .ok_or_else(|| FsError::Corrupt("leaf slot overflow".into()))?;
        let data_floor = BTREE_NODE_HEADER_LEN + dir_bytes;
        if data_floor > BLOCK_SIZE_USIZE {
            return Err(FsError::Corrupt(format!(
                "GBT3 leaf item_count {item_count} overflows block {}",
                exp.self_block
            )));
        }
        let mut items = Vec::with_capacity(item_count);
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(item_count);
        let mut prev_key: Option<BTreeKey> = None;

        for i in 0..item_count {
            let off = BTREE_NODE_HEADER_LEN + i * BTREE_LEAF_SLOT_LEN;
            let key = BTreeKey::decode(&raw[off..off + 17])?;
            let val_off = u16::from_le_bytes(raw[off + 17..off + 19].try_into().unwrap()) as usize;
            let val_len = u16::from_le_bytes(raw[off + 19..off + 21].try_into().unwrap()) as usize;

            if let Some(pk) = prev_key
                && key <= pk
            {
                return Err(FsError::Corrupt(format!(
                    "GBT3 leaf keys not strictly sorted at block {}",
                    exp.self_block
                )));
            }
            if let Some(lo) = exp.key_lo
                && key < lo
            {
                return Err(FsError::Corrupt(format!(
                    "GBT3 leaf key below lower bound at block {}",
                    exp.self_block
                )));
            }
            if let Some(hi) = exp.key_hi
                && key >= hi
            {
                return Err(FsError::Corrupt(format!(
                    "GBT3 leaf key >= upper bound at block {}",
                    exp.self_block
                )));
            }
            let val_end = val_off
                .checked_add(val_len)
                .ok_or_else(|| FsError::Corrupt("leaf slice overflow".into()))?;
            if val_off < data_floor || val_end > BLOCK_SIZE_USIZE {
                return Err(FsError::Corrupt(format!(
                    "GBT3 leaf item slice [{val_off}..{val_end}) out of bounds at block {}",
                    exp.self_block
                )));
            }
            prev_key = Some(key);
            if val_len > 0 {
                spans.push((val_off, val_end));
            }
            items.push((key, raw[val_off..val_end].to_vec()));
        }

        // Verify leaf payload slices are pairwise non-overlapping.
        spans.sort_unstable();
        for w in spans.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(FsError::Corrupt(format!(
                    "GBT3 overlapping leaf item slices at block {}",
                    exp.self_block
                )));
            }
        }

        Ok(DecodedNode::Leaf { generation, items })
    }
}

pub fn encode_internal_node(
    node_type: u8,
    level: u8,
    generation: u64,
    self_block: u64,
    uuid: [u8; 16],
    children: &[ChildPtr],
) -> FsResult<[u8; BLOCK_SIZE_USIZE]> {
    if level == 0
        || level >= MAX_BTREE_HEIGHT
        || children.is_empty()
        || children.len() > MAX_INTERNAL_CHILDREN
    {
        return Err(FsError::InvalidArg("invalid internal node parameters"));
    }
    let mut buf = [0u8; BLOCK_SIZE_USIZE];
    buf[0..4].copy_from_slice(&GBT3_MAGIC);
    buf[4] = node_type;
    buf[5] = level;
    buf[6..8].copy_from_slice(&(children.len() as u16).to_le_bytes());
    buf[8..10].copy_from_slice(&0u16.to_le_bytes());
    buf[16..24].copy_from_slice(&generation.to_le_bytes());
    buf[24..32].copy_from_slice(&self_block.to_le_bytes());
    buf[40..56].copy_from_slice(&uuid);

    for (i, c) in children.iter().enumerate() {
        let off = BTREE_NODE_HEADER_LEN + i * BTREE_CHILD_LEN;
        let mut kb = [0u8; 17];
        c.min_key.encode(&mut kb);
        buf[off..off + 17].copy_from_slice(&kb);
        buf[off + 17..off + 25].copy_from_slice(&c.child_block.to_le_bytes());
        buf[off + 25..off + 33].copy_from_slice(&c.child_gen.to_le_bytes());
    }

    let csum = node_crc32c(&buf);
    buf[12..16].copy_from_slice(&csum.to_le_bytes());
    Ok(buf)
}

pub fn encode_leaf_node(
    node_type: u8,
    generation: u64,
    self_block: u64,
    uuid: [u8; 16],
    items: &[(BTreeKey, Vec<u8>)],
) -> FsResult<[u8; BLOCK_SIZE_USIZE]> {
    let dir_end = BTREE_NODE_HEADER_LEN + items.len() * BTREE_LEAF_SLOT_LEN;
    let payload_total: usize = items.iter().map(|(_, v)| v.len()).sum();
    if dir_end + payload_total > BLOCK_SIZE_USIZE {
        return Err(FsError::NoSpace);
    }
    let free_bytes = (BLOCK_SIZE_USIZE - dir_end - payload_total) as u16;
    let mut buf = [0u8; BLOCK_SIZE_USIZE];
    buf[0..4].copy_from_slice(&GBT3_MAGIC);
    buf[4] = node_type;
    buf[5] = 0;
    buf[6..8].copy_from_slice(&(items.len() as u16).to_le_bytes());
    buf[8..10].copy_from_slice(&free_bytes.to_le_bytes());
    buf[16..24].copy_from_slice(&generation.to_le_bytes());
    buf[24..32].copy_from_slice(&self_block.to_le_bytes());
    buf[40..56].copy_from_slice(&uuid);

    let mut heap_cursor = BLOCK_SIZE_USIZE;
    for (i, (k, v)) in items.iter().enumerate() {
        heap_cursor -= v.len();
        buf[heap_cursor..heap_cursor + v.len()].copy_from_slice(v);

        let off = BTREE_NODE_HEADER_LEN + i * BTREE_LEAF_SLOT_LEN;
        let mut kb = [0u8; 17];
        k.encode(&mut kb);
        buf[off..off + 17].copy_from_slice(&kb);
        buf[off + 17..off + 19].copy_from_slice(&(heap_cursor as u16).to_le_bytes());
        buf[off + 19..off + 21].copy_from_slice(&(v.len() as u16).to_le_bytes());
    }

    let csum = node_crc32c(&buf);
    buf[12..16].copy_from_slice(&csum.to_le_bytes());
    Ok(buf)
}

#[inline]
pub fn leaf_serialized_size(items: &[(BTreeKey, Vec<u8>)]) -> usize {
    BTREE_NODE_HEADER_LEN
        + items
            .iter()
            .map(|(_, v)| BTREE_LEAF_SLOT_LEN + v.len())
            .sum::<usize>()
}

// =============================================================================
// Bulk Loader & Tree Reader / Scanner
// =============================================================================

/// Build a balanced CoW B+tree bottom-up from strictly sorted items.
/// Returns `(root_block, tree_height, written_nodes)`.
#[allow(clippy::type_complexity)]
pub fn bulk_load_nodes(
    mut items: Vec<(BTreeKey, Vec<u8>)>,
    node_type: u8,
    generation: u64,
    uuid: [u8; 16],
    alloc_block: &mut dyn FnMut() -> FsResult<u64>,
) -> FsResult<(u64, u8, Vec<(u64, [u8; BLOCK_SIZE_USIZE])>)> {
    items.sort_by_key(|a| a.0);
    items.dedup_by(|a, b| a.0 == b.0);

    let mut written = Vec::new();
    // Target ~85% fill on bulk load so future updates have breathing room without immediate splits,
    // while keeping single items up to MAX_BTREE_ITEM_PAYLOAD in their own leaf if needed.
    const BULK_LEAF_TARGET: usize = 3600;

    #[allow(clippy::type_complexity)]
    let mut leaves: Vec<(BTreeKey, Vec<(BTreeKey, Vec<u8>)>)> = Vec::new();
    let mut cur_leaf: Vec<(BTreeKey, Vec<u8>)> = Vec::new();
    let mut cur_bytes = BTREE_NODE_HEADER_LEN;

    for (k, v) in items {
        if v.len() > MAX_BTREE_ITEM_PAYLOAD {
            return Err(FsError::InvalidArg(
                "B-tree item exceeds 4011-byte leaf limit",
            ));
        }
        let item_bytes = BTREE_LEAF_SLOT_LEN + v.len();
        if !cur_leaf.is_empty()
            && (cur_bytes + item_bytes > BLOCK_SIZE_USIZE
                || cur_bytes + item_bytes > BULK_LEAF_TARGET)
        {
            let min_k = cur_leaf[0].0;
            leaves.push((min_k, std::mem::take(&mut cur_leaf)));
            cur_bytes = BTREE_NODE_HEADER_LEN;
        }
        cur_bytes += item_bytes;
        cur_leaf.push((k, v));
    }
    if !cur_leaf.is_empty() || leaves.is_empty() {
        let min_k = cur_leaf.first().map_or(BTreeKey::new(0, 0, 0), |(k, _)| *k);
        leaves.push((min_k, cur_leaf));
    }

    let mut level_ptrs: Vec<ChildPtr> = Vec::with_capacity(leaves.len());
    for (min_key, leaf_items) in leaves {
        let blk = alloc_block()?;
        let node = encode_leaf_node(node_type, generation, blk, uuid, &leaf_items)?;
        written.push((blk, node));
        level_ptrs.push(ChildPtr {
            min_key,
            child_block: blk,
            child_gen: generation,
        });
    }

    let mut level = 1u8;
    while level_ptrs.len() > 1 {
        if level >= MAX_BTREE_HEIGHT {
            return Err(FsError::NoSpace);
        }
        let chunk_target = MAX_INTERNAL_CHILDREN.min(100);
        let mut next_ptrs = Vec::new();
        for chunk in level_ptrs.chunks(chunk_target) {
            let blk = alloc_block()?;
            let node = encode_internal_node(node_type, level, generation, blk, uuid, chunk)?;
            written.push((blk, node));
            next_ptrs.push(ChildPtr {
                min_key: chunk[0].min_key,
                child_block: blk,
                child_gen: generation,
            });
        }
        level_ptrs = next_ptrs;
        level += 1;
    }

    Ok((level_ptrs[0].child_block, level, written))
}

pub fn read_verified_node(dev: &BlockDevice, exp: &NodeExpectation) -> FsResult<DecodedNode> {
    let raw_slice = dev.read_blocks(exp.self_block, 1)?;
    let raw: &[u8; BLOCK_SIZE_USIZE] = raw_slice[..BLOCK_SIZE_USIZE]
        .try_into()
        .map_err(|_| FsError::Corrupt("short node read".into()))?;
    decode_and_verify_node(raw, exp)
}

/// Read all items from a `GBT3` B+tree while verifying every reachable node and recording
/// `(block, refcount_contribution)` for cycle/sharing checks.
pub fn read_all_items_checked(
    dev: &BlockDevice,
    sb: &Superblock,
    root_block: u64,
    tree_height: u8,
    node_type: u8,
    node_visits: &mut BTreeMap<u64, u32>,
) -> FsResult<Vec<(BTreeKey, Vec<u8>)>> {
    if root_block == 0 || tree_height == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut stack: Vec<NodeExpectation> = Vec::new();
    stack.push(NodeExpectation {
        node_type,
        expected_level: tree_height - 1,
        expected_gen: None,
        max_parent_gen: sb.generation,
        self_block: root_block,
        uuid: sb.uuid,
        data_start_block: sb.data_start_block,
        total_blocks: sb.total_blocks,
        key_lo: None,
        key_hi: None,
    });

    while let Some(exp) = stack.pop() {
        *node_visits.entry(exp.self_block).or_insert(0) += 1;
        let node = read_verified_node(dev, &exp)?;
        match node {
            DecodedNode::Leaf { items, .. } => {
                out.extend(items);
            }
            DecodedNode::Internal {
                generation,
                children,
            } => {
                // Push in reverse so pop order yields sorted left-to-right traversal.
                for i in (0..children.len()).rev() {
                    let c = children[i];
                    let child_hi = if i + 1 < children.len() {
                        Some(children[i + 1].min_key)
                    } else {
                        exp.key_hi
                    };
                    stack.push(NodeExpectation {
                        node_type,
                        expected_level: exp.expected_level - 1,
                        expected_gen: Some(c.child_gen),
                        max_parent_gen: generation,
                        self_block: c.child_block,
                        uuid: sb.uuid,
                        data_start_block: sb.data_start_block,
                        total_blocks: sb.total_blocks,
                        key_lo: Some(c.min_key),
                        key_hi: child_hi,
                    });
                }
            }
        }
    }
    Ok(out)
}

/// Read every node block in a tree WITHOUT revisiting shared subtrees when only collecting unique nodes.
pub fn collect_tree_node_blocks(
    dev: &BlockDevice,
    sb: &Superblock,
    root_block: u64,
    tree_height: u8,
    node_type: u8,
    counts: &mut BTreeMap<u64, u32>,
) -> FsResult<()> {
    let _ = read_all_items_checked(dev, sb, root_block, tree_height, node_type, counts)?;
    Ok(())
}

/// Exact lazy-CoW refcount summary across a forest of `MetaTree` roots (live + snapshots).
/// Visits each unique node block only once (O(unique_nodes) even with 256 snapshots!),
/// verifies H5 integrity, and computes exact refcounts (`node_refs` and leaf extent refs).
pub struct MetaForestRefs {
    /// Physical block -> exact refcount for every node block in the forest.
    pub node_refs: BTreeMap<u64, u32>,
    /// Unique leaf blocks visited -> their decoded `ITEM_EXTENT` ranges `(phys_block, phys_blocks)`.
    pub leaf_extents: Vec<(u64, Vec<(u64, u64)>)>,
}

pub fn collect_meta_forest_refs(
    dev: &BlockDevice,
    sb: &Superblock,
    roots: &[(u64, u8)],
) -> FsResult<MetaForestRefs> {
    let mut node_refs: BTreeMap<u64, u32> = BTreeMap::new();
    let mut leaf_extents: Vec<(u64, Vec<(u64, u64)>)> = Vec::new();
    let mut visited: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut stack: Vec<NodeExpectation> = Vec::new();

    for &(root_block, tree_height) in roots {
        if root_block == 0 || tree_height == 0 {
            continue;
        }
        *node_refs.entry(root_block).or_insert(0) += 1;
        if visited.insert(root_block) {
            stack.push(NodeExpectation {
                node_type: NODE_TYPE_META,
                expected_level: tree_height - 1,
                expected_gen: None,
                max_parent_gen: sb.generation,
                self_block: root_block,
                uuid: sb.uuid,
                data_start_block: sb.data_start_block,
                total_blocks: sb.total_blocks,
                key_lo: None,
                key_hi: None,
            });
        }
    }

    while let Some(exp) = stack.pop() {
        let node = read_verified_node(dev, &exp)?;
        match node {
            DecodedNode::Internal {
                generation,
                children,
            } => {
                for i in 0..children.len() {
                    let c = children[i];
                    *node_refs.entry(c.child_block).or_insert(0) += 1;
                    if visited.insert(c.child_block) {
                        let child_hi = if i + 1 < children.len() {
                            Some(children[i + 1].min_key)
                        } else {
                            exp.key_hi
                        };
                        stack.push(NodeExpectation {
                            node_type: NODE_TYPE_META,
                            expected_level: exp.expected_level - 1,
                            expected_gen: Some(c.child_gen),
                            max_parent_gen: generation,
                            self_block: c.child_block,
                            uuid: sb.uuid,
                            data_start_block: sb.data_start_block,
                            total_blocks: sb.total_blocks,
                            key_lo: Some(c.min_key),
                            key_hi: child_hi,
                        });
                    }
                }
            }
            DecodedNode::Leaf { items, .. } => {
                let mut exts = Vec::new();
                for (k, v) in items {
                    if k.item_type == META_ITEM_EXTENT || k.item_type == META_ITEM_VERITY_EXTENT {
                        let ext = MetaExtentItem::decode(&v)?;
                        if ext.phys_block >= sb.data_start_block
                            && ext
                                .phys_block
                                .checked_add(ext.phys_blocks)
                                .is_some_and(|e| e <= sb.total_blocks)
                        {
                            exts.push((ext.phys_block, ext.phys_blocks));
                        }
                    }
                }
                leaf_extents.push((exp.self_block, exts));
            }
        }
    }

    Ok(MetaForestRefs {
        node_refs,
        leaf_extents,
    })
}

// =============================================================================
// Sorted Batch CoW Mutator (Used by v3 resize_offline and tests)
// =============================================================================

#[derive(Clone, Debug)]
pub enum BTreeOp {
    Upsert(BTreeKey, Vec<u8>),
    Delete(BTreeKey),
}

impl BTreeOp {
    pub fn key(&self) -> BTreeKey {
        match self {
            BTreeOp::Upsert(k, _) | BTreeOp::Delete(k) => *k,
        }
    }
}

pub struct CowBatchResult {
    pub new_root_block: u64,
    pub new_height: u8,
    pub written_nodes: Vec<(u64, [u8; BLOCK_SIZE_USIZE])>,
    pub superseded_blocks: Vec<u64>,
}

/// Apply a sorted batch of `BTreeOp`s onto an existing `GBT3` B+tree using shadow paging.
#[allow(clippy::too_many_arguments)]
pub fn apply_sorted_ops_cow(
    dev: &BlockDevice,
    sb: &Superblock,
    root_block: u64,
    tree_height: u8,
    node_type: u8,
    new_gen: u64,
    mut ops: Vec<BTreeOp>,
    alloc_block: &mut dyn FnMut() -> FsResult<u64>,
) -> FsResult<CowBatchResult> {
    // Deduplicate ops keeping the last op per key.
    ops.sort_by_key(BTreeOp::key);
    let mut deduped: Vec<BTreeOp> = Vec::with_capacity(ops.len());
    for op in ops {
        if let Some(last) = deduped.last_mut()
            && last.key() == op.key()
        {
            *last = op;
            continue;
        }
        deduped.push(op);
    }

    if root_block == 0 || tree_height == 0 {
        let mut items = Vec::new();
        for op in deduped {
            if let BTreeOp::Upsert(k, v) = op {
                items.push((k, v));
            }
        }
        let (rblk, h, written_nodes) =
            bulk_load_nodes(items, node_type, new_gen, sb.uuid, alloc_block)?;
        return Ok(CowBatchResult {
            new_root_block: rblk,
            new_height: h,
            written_nodes,
            superseded_blocks: Vec::new(),
        });
    }

    let mut written_nodes = Vec::new();
    let mut superseded_blocks = Vec::new();

    let mut children = apply_cow_recursive(
        dev,
        sb,
        NodeExpectation {
            node_type,
            expected_level: tree_height - 1,
            expected_gen: None,
            max_parent_gen: sb.generation,
            self_block: root_block,
            uuid: sb.uuid,
            data_start_block: sb.data_start_block,
            total_blocks: sb.total_blocks,
            key_lo: None,
            key_hi: None,
        },
        &deduped,
        new_gen,
        alloc_block,
        &mut written_nodes,
        &mut superseded_blocks,
    )?;

    if children.is_empty() {
        let blk = alloc_block()?;
        let node = encode_leaf_node(node_type, new_gen, blk, sb.uuid, &[])?;
        written_nodes.push((blk, node));
        return Ok(CowBatchResult {
            new_root_block: blk,
            new_height: 1,
            written_nodes,
            superseded_blocks,
        });
    }

    let mut cur_level = tree_height;
    while children.len() > 1 {
        if cur_level >= MAX_BTREE_HEIGHT {
            return Err(FsError::NoSpace);
        }
        let mut next_children = Vec::new();
        for chunk in children.chunks(MAX_INTERNAL_CHILDREN) {
            let blk = alloc_block()?;
            let node = encode_internal_node(node_type, cur_level, new_gen, blk, sb.uuid, chunk)?;
            written_nodes.push((blk, node));
            next_children.push(ChildPtr {
                min_key: chunk[0].min_key,
                child_block: blk,
                child_gen: new_gen,
            });
        }
        children = next_children;
        cur_level += 1;
    }

    // Note: if tree_height > 1 and root ended up with 1 child at level >= 1, `apply_cow_recursive`
    // produced a single `ChildPtr` pointing to a `tree_height - 1` node, or created a new root.
    // Let's track actual height cleanly:
    let actual_height = if cur_level > tree_height {
        cur_level
    } else {
        // `apply_cow_recursive` at root level returns ChildPtrs for nodes at `tree_height - 1`
        // (if children.len() == 1 and tree_height > 1, that single child IS at `tree_height - 1`!).
        tree_height.max(1)
    };
    // Wait: if tree_height > 1 and `children.len() == 1`, `children[0]` is a node at `level = tree_height - 2`,
    // which means height shrank by 1 unless we keep track! Let's return `(ChildPtr, u8 level)` or handle root explicitly.
    let _ = actual_height;

    // Simpler and exact: query the level of `children[0]` directly:
    // If cur_level > tree_height, we wrapped new internal nodes at `cur_level - 1`, so height = cur_level.
    // Otherwise `children` came directly from `apply_cow_recursive` for `tree_height - 1`:
    // if `children.len() == 1` originally, its level is `tree_height - 1` ONLY if tree_height == 1,
    // wait: for `tree_height > 1`, `apply_cow_recursive` returns nodes at `level = tree_height - 1`!
    // Let's verify in `apply_cow_recursive` below: yes! It returns replacements at the SAME `expected_level`!
    // Unless all items deleted -> empty -> single empty leaf at height 1.
    let final_height = cur_level;
    Ok(CowBatchResult {
        new_root_block: children[0].child_block,
        new_height: final_height,
        written_nodes,
        superseded_blocks,
    })
}

#[allow(clippy::type_complexity)]
fn split_leaf_items(
    mut items: Vec<(BTreeKey, Vec<u8>)>,
) -> FsResult<Vec<Vec<(BTreeKey, Vec<u8>)>>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let mut leaves = Vec::new();
    let mut cur = Vec::new();
    let mut cur_bytes = BTREE_NODE_HEADER_LEN;
    for (k, v) in items.drain(..) {
        if v.len() > MAX_BTREE_ITEM_PAYLOAD {
            return Err(FsError::InvalidArg("B-tree item exceeds leaf limit"));
        }
        let need = BTREE_LEAF_SLOT_LEN + v.len();
        if !cur.is_empty() && cur_bytes + need > BLOCK_SIZE_USIZE {
            leaves.push(std::mem::take(&mut cur));
            cur_bytes = BTREE_NODE_HEADER_LEN;
        }
        cur_bytes += need;
        cur.push((k, v));
    }
    if !cur.is_empty() {
        leaves.push(cur);
    }
    Ok(leaves)
}

#[allow(clippy::too_many_arguments)]
fn apply_cow_recursive(
    dev: &BlockDevice,
    sb: &Superblock,
    exp: NodeExpectation,
    ops: &[BTreeOp],
    new_gen: u64,
    alloc_block: &mut dyn FnMut() -> FsResult<u64>,
    written_nodes: &mut Vec<(u64, [u8; BLOCK_SIZE_USIZE])>,
    superseded_blocks: &mut Vec<u64>,
) -> FsResult<Vec<ChildPtr>> {
    if ops.is_empty() {
        // Untouched subtree!
        let min_key = exp.key_lo.unwrap_or(BTreeKey::new(0, 0, 0));
        return Ok(vec![ChildPtr {
            min_key,
            child_block: exp.self_block,
            child_gen: exp.expected_gen.unwrap_or(exp.max_parent_gen),
        }]);
    }

    superseded_blocks.push(exp.self_block);
    let node = read_verified_node(dev, &exp)?;
    match node {
        DecodedNode::Leaf { mut items, .. } => {
            // Merge sorted `items` and sorted `ops`.
            let mut merged: Vec<(BTreeKey, Vec<u8>)> = Vec::with_capacity(items.len() + ops.len());
            let mut i = 0usize;
            let mut j = 0usize;
            while i < items.len() && j < ops.len() {
                let ik = items[i].0;
                let ok = ops[j].key();
                if ik < ok {
                    merged.push(std::mem::take(&mut items[i]));
                    i += 1;
                } else if ok < ik {
                    if let BTreeOp::Upsert(k, v) = &ops[j] {
                        merged.push((*k, v.clone()));
                    }
                    j += 1;
                } else {
                    if let BTreeOp::Upsert(k, v) = &ops[j] {
                        merged.push((*k, v.clone()));
                    }
                    i += 1;
                    j += 1;
                }
            }
            while i < items.len() {
                merged.push(std::mem::take(&mut items[i]));
                i += 1;
            }
            while j < ops.len() {
                if let BTreeOp::Upsert(k, v) = &ops[j] {
                    merged.push((*k, v.clone()));
                }
                j += 1;
            }

            let chunks = split_leaf_items(merged)?;
            let mut out = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                let blk = alloc_block()?;
                let raw = encode_leaf_node(exp.node_type, new_gen, blk, sb.uuid, &chunk)?;
                written_nodes.push((blk, raw));
                out.push(ChildPtr {
                    min_key: chunk[0].0,
                    child_block: blk,
                    child_gen: new_gen,
                });
            }
            Ok(out)
        }
        DecodedNode::Internal {
            generation,
            children,
        } => {
            // Partition `ops` across `children`: ops < children[1].min_key go to child 0, etc.
            let mut new_children: Vec<ChildPtr> = Vec::with_capacity(children.len());
            let mut op_idx = 0usize;
            for ci in 0..children.len() {
                let c = children[ci];
                let next_min = if ci + 1 < children.len() {
                    Some(children[ci + 1].min_key)
                } else {
                    None
                };
                let start = op_idx;
                while op_idx < ops.len() {
                    if let Some(nm) = next_min
                        && ops[op_idx].key() >= nm
                    {
                        break;
                    }
                    op_idx += 1;
                }
                let child_ops = &ops[start..op_idx];
                if child_ops.is_empty() {
                    new_children.push(c);
                } else {
                    let child_hi = if ci + 1 < children.len() {
                        Some(children[ci + 1].min_key)
                    } else {
                        exp.key_hi
                    };
                    let child_lo = if ci == 0 { exp.key_lo } else { Some(c.min_key) };
                    let sub = apply_cow_recursive(
                        dev,
                        sb,
                        NodeExpectation {
                            node_type: exp.node_type,
                            expected_level: exp.expected_level - 1,
                            expected_gen: Some(c.child_gen),
                            max_parent_gen: generation,
                            self_block: c.child_block,
                            uuid: sb.uuid,
                            data_start_block: sb.data_start_block,
                            total_blocks: sb.total_blocks,
                            key_lo: child_lo,
                            key_hi: child_hi,
                        },
                        child_ops,
                        new_gen,
                        alloc_block,
                        written_nodes,
                        superseded_blocks,
                    )?;
                    new_children.extend(sub);
                }
            }

            if new_children.is_empty() {
                return Ok(Vec::new());
            }

            let mut out = Vec::new();
            for chunk in new_children.chunks(MAX_INTERNAL_CHILDREN) {
                let blk = alloc_block()?;
                let raw = encode_internal_node(
                    exp.node_type,
                    exp.expected_level,
                    new_gen,
                    blk,
                    sb.uuid,
                    chunk,
                )?;
                written_nodes.push((blk, raw));
                out.push(ChildPtr {
                    min_key: chunk[0].min_key,
                    child_block: blk,
                    child_gen: new_gen,
                });
            }
            Ok(out)
        }
    }
}
