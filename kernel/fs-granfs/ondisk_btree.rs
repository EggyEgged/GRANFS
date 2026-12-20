// SPDX-License-Identifier: GPL-2.0
//! Zero-panic `no_std` CoW `GBT3` B+tree reader, range scanner, sorted-batch
//! shadow-paging mutator (`MetaTree`, `AllocTree`, `SnapTree`), and `AllocTree`
//! tail-reserve committer.

use crate::allocator::ExtentAllocator;
use crate::blake3::{
    compute_verity_root_hash, MerkleGeometry, VERITY_HASH_ALG_BLAKE3, VERITY_LOG_BLOCK_SIZE,
    VERITY_MAX_LEVELS, VERITY_ROOT_DESC_LEN, VERITY_ROOT_ENCODED_LEN, VERITY_VERSION,
};
use crate::format::{
    fnv1a_64, hw_crc32c_node, BinReader, BinWriter, NofsGuard, Timestamp, BLOCK_SIZE_U64,
    BLOCK_SIZE_USIZE, BTREE_CHILD_LEN, BTREE_LEAF_SLOT_LEN, BTREE_NODE_HEADER_LEN, GBT3_MAGIC,
    MAX_BTREE_HEIGHT, MAX_BTREE_ITEM_PAYLOAD, MAX_NAME_LEN, MAX_REAL_INO, NODE_TYPE_ALLOC,
    NODE_TYPE_META,
};
use crate::metacache::{BTreeKey, MetaBlockGuard, MetaCache, NodeExpectation, VerifyCtx};
use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::ffi::c_void;
use kernel::prelude::*;

pub const MAX_INTERNAL_CHILDREN: usize =
    (BLOCK_SIZE_USIZE - BTREE_NODE_HEADER_LEN) / BTREE_CHILD_LEN; // 122
pub const MAX_LEAF_SLOTS: usize =
    (BLOCK_SIZE_USIZE - BTREE_NODE_HEADER_LEN) / BTREE_LEAF_SLOT_LEN; // 192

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

// =============================================================================
// Item Codecs (Bit-for-bit aligned with `crates/granfs-core/src/btree_v3.rs`)
// =============================================================================

#[inline]
fn bin_to_kvec(w: BinWriter) -> Result<KVec<u8>> {
    clone_kvec(w.as_slice())
}

#[derive(Clone, Copy)]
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

    pub fn encode(&self) -> Result<KVec<u8>> {
        let mut w = BinWriter::with_capacity(Self::ENCODED_LEN)?;
        w.write_u32(self.mode)?;
        w.write_u32(self.uid)?;
        w.write_u32(self.gid)?;
        w.write_u32(self.nlink)?;
        w.write_u32(self.rdev)?;
        w.write_u32(self.fs_flags)?;
        w.write_u64(self.size)?;
        self.atime.encode(&mut w)?;
        self.mtime.encode(&mut w)?;
        self.ctime.encode(&mut w)?;
        w.write_u8(self.inline_flags)?;
        w.write_u64(self.dir_next_seq)?;
        w.write_u32(self.extent_count_hint)?;
        w.write_bytes(&[0u8; 3])?;
        bin_to_kvec(w)
    }

    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(EIO);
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

#[derive(Clone, Copy)]
pub struct MetaExtentItem {
    pub logical_len: u64,
    pub phys_block: u64,
    pub phys_blocks: u64,
    pub birth_gen: u64,
}

impl MetaExtentItem {
    pub const ENCODED_LEN: usize = 32;

    pub fn encode(&self) -> Result<KVec<u8>> {
        let mut w = BinWriter::with_capacity(Self::ENCODED_LEN)?;
        w.write_u64(self.logical_len)?;
        w.write_u64(self.phys_block)?;
        w.write_u64(self.phys_blocks)?;
        w.write_u64(self.birth_gen)?;
        bin_to_kvec(w)
    }

    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(EIO);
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

/// 32-byte little-endian `META_ITEM_HOT_PACK` descriptor (`item_type = 12`, `item_key = 0`).
#[derive(Clone, Copy, PartialEq, Eq)]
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

    pub fn encode_fixed(&self) -> [u8; Self::ENCODED_LEN] {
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

    pub fn encode(&self) -> Result<KVec<u8>> {
        let arr = self.encode_fixed();
        clone_kvec(&arr)
    }

    pub fn decode(raw: &[u8], data_start_block: u64, total_blocks: u64) -> Result<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(EIO);
        }
        let mut r = BinReader::new(raw);
        let version = r.read_u8()?;
        let flags = r.read_u8()?;
        let pad = r.read_u16()?;
        let pack_blocks = r.read_u32()?;
        let pack_id = r.read_u64()?;
        let pack_phys_start = r.read_u64()?;
        let reserved = r.read_u64()?;
        if version != HOT_PACK_VERSION
            || flags != EXTENT_F_HOT_PACK
            || pad != 0
            || reserved != 0
            || pack_id == 0
            || pack_blocks == 0
            || pack_blocks > MAX_HOT_PACK_BLOCKS
            || pack_phys_start < data_start_block
        {
            return Err(EIO);
        }
        let end = pack_phys_start
            .checked_add(pack_blocks as u64)
            .ok_or(EIO)?;
        if end > total_blocks {
            return Err(EIO);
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

/// 88-byte self-authenticating `META_ITEM_VERITY_ROOT` (`item_type = 10`, `item_key = 0`).
#[derive(Clone, Copy, PartialEq, Eq)]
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

    pub fn encode_fixed(&self) -> [u8; Self::ENCODED_LEN] {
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

    pub fn encode(&self) -> Result<KVec<u8>> {
        let arr = self.encode_fixed();
        clone_kvec(&arr)
    }

    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() != Self::ENCODED_LEN {
            return Err(EIO);
        }
        let mut r = BinReader::new(raw);
        let version = r.read_u8()?;
        let hash_alg = r.read_u8()?;
        let log_block_size = r.read_u8()?;
        let levels = r.read_u8()?;
        let flags = r.read_u32()?;
        let data_size = r.read_u64()?;
        let hash_block_count = r.read_u64()?;
        let merkle_root_hash = r.read_fixed::<32>()?;
        let root_hash = r.read_fixed::<32>()?;
        if version != VERITY_VERSION
            || hash_alg != VERITY_HASH_ALG_BLAKE3
            || log_block_size != VERITY_LOG_BLOCK_SIZE
            || flags != 0
            || (levels as usize) > VERITY_MAX_LEVELS
        {
            return Err(EIO);
        }
        let geom = MerkleGeometry::compute(data_size).ok_or(EIO)?;
        if geom.levels != levels || geom.total_hash_blocks != hash_block_count {
            return Err(EIO);
        }
        if data_size == 0 && merkle_root_hash != [0u8; 32] {
            return Err(EIO);
        }
        let mut hdr = [0u8; VERITY_ROOT_DESC_LEN];
        hdr.copy_from_slice(&raw[..VERITY_ROOT_DESC_LEN]);
        if compute_verity_root_hash(&hdr) != root_hash {
            return Err(EIO);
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

pub struct MetaDirHashEntry {
    pub d_type: u8,
    pub child_ino: u64,
    pub dir_seq: u64,
    pub name: KVec<u8>,
}

pub fn encode_dir_hash_bucket(entries: &[MetaDirHashEntry]) -> Result<KVec<u8>> {
    let count = u16::try_from(entries.len()).map_err(|_| ENOSPC)?;
    let mut w = BinWriter::with_capacity(2 + entries.len() * 32)?;
    w.write_u16(count)?;
    for e in entries {
        let nlen = u8::try_from(e.name.len())
            .map_err(|_| Error::from_errno(-(bindings::ENAMETOOLONG as kernel::ffi::c_int)))?;
        if nlen == 0 {
            return Err(EINVAL);
        }
        w.write_u8(nlen)?;
        w.write_u8(e.d_type)?;
        w.write_u64(e.child_ino)?;
        w.write_u64(e.dir_seq)?;
        w.write_bytes(e.name.as_slice())?;
    }
    let out = bin_to_kvec(w)?;
    if out.len() > MAX_BTREE_ITEM_PAYLOAD {
        return Err(ENOSPC);
    }
    Ok(out)
}

pub fn decode_dir_hash_bucket(raw: &[u8]) -> Result<KVec<MetaDirHashEntry>> {
    let mut r = BinReader::new(raw);
    let count = r.read_u16()? as usize;
    let mut out = KVec::with_capacity(r.bounded_capacity(count, 19), GFP_KERNEL)?;
    for _ in 0..count {
        let nlen = r.read_u8()? as usize;
        if nlen == 0 || nlen > MAX_NAME_LEN {
            return Err(EIO);
        }
        let d_type = r.read_u8()?;
        let child_ino = r.read_u64()?;
        let dir_seq = r.read_u64()?;
        let nb = r.read_bytes(nlen)?;
        let mut name = KVec::with_capacity(nlen, GFP_KERNEL)?;
        name.extend_from_slice(nb, GFP_KERNEL)?;
        out.push(
            MetaDirHashEntry {
                d_type,
                child_ino,
                dir_seq,
                name,
            },
            GFP_KERNEL,
        )?;
    }
    if r.remaining() != 0 {
        return Err(EIO);
    }
    Ok(out)
}

pub fn encode_dir_index_item(d_type: u8, child_ino: u64, name: &[u8]) -> Result<KVec<u8>> {
    let nlen = u8::try_from(name.len())
        .map_err(|_| Error::from_errno(-(bindings::ENAMETOOLONG as kernel::ffi::c_int)))?;
    if nlen == 0 {
        return Err(EINVAL);
    }
    let mut w = BinWriter::with_capacity(10 + name.len())?;
    w.write_u8(nlen)?;
    w.write_u8(d_type)?;
    w.write_u64(child_ino)?;
    w.write_bytes(name)?;
    bin_to_kvec(w)
}

pub fn decode_dir_index_item(raw: &[u8]) -> Result<(u8, u64, &[u8])> {
    let mut r = BinReader::new(raw);
    let nlen = r.read_u8()? as usize;
    if nlen == 0 || nlen > MAX_NAME_LEN {
        return Err(EIO);
    }
    let d_type = r.read_u8()?;
    let child_ino = r.read_u64()?;
    let name = r.read_bytes(nlen)?;
    if r.remaining() != 0 {
        return Err(EIO);
    }
    Ok((d_type, child_ino, name))
}

pub fn encode_block_crc_chunk(chunk_crcs: &[u32; 256]) -> Result<Option<KVec<u8>>> {
    let Some(first) = chunk_crcs.iter().position(|&c| c != 0) else {
        return Ok(None);
    };
    let last = chunk_crcs.iter().rposition(|&c| c != 0).unwrap_or(first);
    let count = last - first + 1;
    let mut w = BinWriter::with_capacity(4 + count * 4)?;
    w.write_u16(first as u16)?;
    w.write_u16(count as u16)?;
    for &c in &chunk_crcs[first..=last] {
        w.write_u32(c)?;
    }
    Ok(Some(bin_to_kvec(w)?))
}

pub fn decode_block_crc_chunk<'a>(raw: &'a [u8]) -> Result<(u16, u16, &'a [u8])> {
    let mut r = BinReader::new(raw);
    let start_off = r.read_u16()?;
    let count = r.read_u16()?;
    if count == 0 || (start_off as usize) + (count as usize) > 256 {
        return Err(EIO);
    }
    let bytes = r.read_bytes((count as usize) * 4)?;
    if r.remaining() != 0 {
        return Err(EIO);
    }
    Ok((start_off, count, bytes))
}

pub fn encode_alloc_shared_ref(len: u64, refcount: u32) -> Result<KVec<u8>> {
    let mut w = BinWriter::with_capacity(16)?;
    w.write_u64(len)?;
    w.write_u32(refcount)?;
    w.write_u32(0)?;
    bin_to_kvec(w)
}

pub fn decode_alloc_shared_ref(raw: &[u8]) -> Result<(u64, u32)> {
    if raw.len() != 16 {
        return Err(EIO);
    }
    let mut r = BinReader::new(raw);
    let len = r.read_u64()?;
    let refcount = r.read_u32()?;
    let _flags = r.read_u32()?;
    if len == 0 || refcount < 2 {
        return Err(EIO);
    }
    Ok((len, refcount))
}

pub fn encode_alloc_ag_desc(start_block: u64, total_blocks: u64) -> Result<KVec<u8>> {
    let mut w = BinWriter::with_capacity(16)?;
    w.write_u64(start_block)?;
    w.write_u64(total_blocks)?;
    bin_to_kvec(w)
}

pub fn decode_alloc_ag_desc(raw: &[u8]) -> Result<(u64, u64)> {
    if raw.len() != 16 {
        return Err(EIO);
    }
    let mut r = BinReader::new(raw);
    Ok((r.read_u64()?, r.read_u64()?))
}

pub fn encode_snap_live(
    created_ts: Timestamp,
    meta_root_block: u64,
    meta_tree_height: u8,
    name: &[u8],
) -> Result<KVec<u8>> {
    let nlen = u8::try_from(name.len())
        .map_err(|_| Error::from_errno(-(bindings::ENAMETOOLONG as kernel::ffi::c_int)))?;
    if nlen == 0 {
        return Err(EINVAL);
    }
    let mut w = BinWriter::with_capacity(22 + name.len())?;
    created_ts.encode(&mut w)?;
    w.write_u64(meta_root_block)?;
    w.write_u8(meta_tree_height)?;
    w.write_u8(nlen)?;
    w.write_bytes(name)?;
    bin_to_kvec(w)
}

pub fn decode_snap_live(raw: &[u8]) -> Result<(Timestamp, u64, u8, KVec<u8>)> {
    let mut r = BinReader::new(raw);
    let ts = Timestamp::decode(&mut r)?;
    let root = r.read_u64()?;
    let height = r.read_u8()?;
    let nlen = r.read_u8()? as usize;
    if nlen == 0 || nlen > MAX_NAME_LEN {
        return Err(EIO);
    }
    let nb = r.read_bytes(nlen)?;
    if r.remaining() != 0 {
        return Err(EIO);
    }
    let mut name = KVec::with_capacity(nlen, GFP_KERNEL)?;
    name.extend_from_slice(nb, GFP_KERNEL)?;
    Ok((ts, root, height, name))
}

pub fn encode_snap_drop(meta_root_block: u64, meta_tree_height: u8) -> Result<KVec<u8>> {
    let mut w = BinWriter::with_capacity(9)?;
    w.write_u64(meta_root_block)?;
    w.write_u8(meta_tree_height)?;
    bin_to_kvec(w)
}

pub fn decode_snap_drop(raw: &[u8]) -> Result<(u64, u8)> {
    if raw.len() != 9 {
        return Err(EIO);
    }
    let mut r = BinReader::new(raw);
    Ok((r.read_u64()?, r.read_u8()?))
}

// =============================================================================
// Node Accessors (Zero-Copy on Verified 4 KiB Buffers)
// =============================================================================

#[derive(Clone, Copy)]
pub struct ChildPtr {
    pub min_key: BTreeKey,
    pub child_block: u64,
    pub child_gen: u64,
}

#[inline]
fn node_item_count(raw: &[u8; BLOCK_SIZE_USIZE]) -> usize {
    u16::from_le_bytes([raw[6], raw[7]]) as usize
}

#[inline]
fn node_generation(raw: &[u8; BLOCK_SIZE_USIZE]) -> u64 {
    u64::from_le_bytes([
        raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
    ])
}

#[inline]
fn read_internal_child(raw: &[u8; BLOCK_SIZE_USIZE], idx: usize) -> ChildPtr {
    let off = BTREE_NODE_HEADER_LEN + idx * BTREE_CHILD_LEN;
    ChildPtr {
        min_key: BTreeKey::decode(&raw[off..off + 17]),
        child_block: u64::from_le_bytes([
            raw[off + 17],
            raw[off + 18],
            raw[off + 19],
            raw[off + 20],
            raw[off + 21],
            raw[off + 22],
            raw[off + 23],
            raw[off + 24],
        ]),
        child_gen: u64::from_le_bytes([
            raw[off + 25],
            raw[off + 26],
            raw[off + 27],
            raw[off + 28],
            raw[off + 29],
            raw[off + 30],
            raw[off + 31],
            raw[off + 32],
        ]),
    }
}

#[inline]
fn read_leaf_slot(raw: &[u8; BLOCK_SIZE_USIZE], idx: usize) -> (BTreeKey, &[u8]) {
    let off = BTREE_NODE_HEADER_LEN + idx * BTREE_LEAF_SLOT_LEN;
    let key = BTreeKey::decode(&raw[off..off + 17]);
    let val_off = u16::from_le_bytes([raw[off + 17], raw[off + 18]]) as usize;
    let val_len = u16::from_le_bytes([raw[off + 19], raw[off + 20]]) as usize;
    (key, &raw[val_off..val_off + val_len])
}

#[inline]
fn internal_find_child_idx(raw: &[u8; BLOCK_SIZE_USIZE], cnt: usize, key: BTreeKey) -> usize {
    let mut lo = 0usize;
    let mut hi = cnt;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mk = read_internal_child(raw, mid).min_key;
        if mk <= key {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo.saturating_sub(1)
}

#[inline]
fn leaf_binary_search(raw: &[u8; BLOCK_SIZE_USIZE], cnt: usize, key: BTreeKey) -> core::result::Result<usize, usize> {
    let mut lo = 0usize;
    let mut hi = cnt;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = BTREE_NODE_HEADER_LEN + mid * BTREE_LEAF_SLOT_LEN;
        let mk = BTreeKey::decode(&raw[off..off + 17]);
        if mk < key {
            lo = mid + 1;
        } else if mk > key {
            hi = mid;
        } else {
            return Ok(mid);
        }
    }
    Err(lo)
}

// =============================================================================
// Point Lookup & Iterative Range Scanner (Zero Recursion!)
// =============================================================================

pub fn lookup_item(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    root_block: u64,
    tree_height: u8,
    node_type: u8,
    max_gen: u64,
    key: BTreeKey,
) -> Result<Option<KVec<u8>>> {
    if root_block == 0 || tree_height == 0 {
        return Ok(None);
    }
    let _nofs = NofsGuard::new();
    let mut exp = NodeExpectation {
        node_type,
        expected_level: tree_height - 1,
        expected_gen: None,
        max_parent_gen: max_gen,
        self_block: root_block,
        key_lo: None,
        key_hi: None,
    };

    loop {
        let guard = cache.read_verified_block(bdev, ctx, &exp)?;
        let raw = guard.as_bytes();
        let cnt = node_item_count(raw);
        if exp.expected_level == 0 {
            return match leaf_binary_search(raw, cnt, key) {
                Ok(idx) => {
                    let (_, val) = read_leaf_slot(raw, idx);
                    let mut out = KVec::with_capacity(val.len(), GFP_KERNEL)?;
                    out.extend_from_slice(val, GFP_KERNEL)?;
                    Ok(Some(out))
                }
                Err(_) => Ok(None),
            };
        }
        let cidx = internal_find_child_idx(raw, cnt, key);
        let child = read_internal_child(raw, cidx);
        let child_hi = if cidx + 1 < cnt {
            Some(read_internal_child(raw, cidx + 1).min_key)
        } else {
            exp.key_hi
        };
        let child_lo = if cidx == 0 { exp.key_lo } else { Some(child.min_key) };
        exp = NodeExpectation {
            node_type,
            expected_level: exp.expected_level - 1,
            expected_gen: Some(child.child_gen),
            max_parent_gen: guard.generation(),
            self_block: child.child_block,
            key_lo: child_lo,
            key_hi: child_hi,
        };
    }
}

/// Iterative range scan over `[key_start ..= key_end]` without kernel-stack recursion.
/// `visitor` receives `(key, val_bytes)` and returns `Ok(true)` to continue or `Ok(false)` to stop.
pub fn scan_range<F>(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    root_block: u64,
    tree_height: u8,
    node_type: u8,
    max_gen: u64,
    key_start: BTreeKey,
    key_end: BTreeKey,
    mut visitor: F,
) -> Result
where
    F: FnMut(BTreeKey, &[u8]) -> Result<bool>,
{
    if root_block == 0 || tree_height == 0 || key_start > key_end {
        return Ok(());
    }
    let _nofs = NofsGuard::new();
    // Max 8 tree levels; stack frame stores current cursor `(NodeExpectation, next_child_idx)`.
    #[derive(Clone, Copy)]
    struct Frame {
        exp: NodeExpectation,
        next_idx: usize,
        initialized: bool,
    }
    let empty_frame = Frame {
        exp: NodeExpectation {
            node_type,
            expected_level: 0,
            expected_gen: None,
            max_parent_gen: 0,
            self_block: 0,
            key_lo: None,
            key_hi: None,
        },
        next_idx: 0,
        initialized: false,
    };
    let mut stack = [empty_frame; MAX_BTREE_HEIGHT as usize];
    let mut sp = 1usize;
    stack[0] = Frame {
        exp: NodeExpectation {
            node_type,
            expected_level: tree_height - 1,
            expected_gen: None,
            max_parent_gen: max_gen,
            self_block: root_block,
            key_lo: None,
            key_hi: None,
        },
        next_idx: 0,
        initialized: false,
    };

    while sp > 0 {
        let top_idx = sp - 1;
        let frame = stack[top_idx];
        let guard = cache.read_verified_block(bdev, ctx, &frame.exp)?;
        let raw = guard.as_bytes();
        let cnt = node_item_count(raw);

        if frame.exp.expected_level == 0 {
            let start_i = match leaf_binary_search(raw, cnt, key_start) {
                Ok(i) | Err(i) => i,
            };
            for i in start_i..cnt {
                let (k, v) = read_leaf_slot(raw, i);
                if k > key_end {
                    return Ok(());
                }
                if !visitor(k, v)? {
                    return Ok(());
                }
            }
            sp -= 1;
            continue;
        }

        let start_c = if !frame.initialized {
            internal_find_child_idx(raw, cnt, key_start)
        } else {
            frame.next_idx
        };

        if start_c >= cnt {
            sp -= 1;
            continue;
        }

        let child = read_internal_child(raw, start_c);
        if child.min_key > key_end {
            return Ok(());
        }
        let child_hi = if start_c + 1 < cnt {
            Some(read_internal_child(raw, start_c + 1).min_key)
        } else {
            frame.exp.key_hi
        };
        let child_lo = if start_c == 0 {
            frame.exp.key_lo
        } else {
            Some(child.min_key)
        };
        stack[top_idx].initialized = true;
        stack[top_idx].next_idx = start_c + 1;
        if sp >= MAX_BTREE_HEIGHT as usize {
            return Err(EIO);
        }
        stack[sp] = Frame {
            exp: NodeExpectation {
                node_type,
                expected_level: frame.exp.expected_level - 1,
                expected_gen: Some(child.child_gen),
                max_parent_gen: guard.generation(),
                self_block: child.child_block,
                key_lo: child_lo,
                key_hi: child_hi,
            },
            next_idx: 0,
            initialized: false,
        };
        sp += 1;
    }
    Ok(())
}

// =============================================================================
// Node Builders & Plugged Write Batch
// =============================================================================

pub struct WrittenNode {
    pub block: u64,
    pub node_type: u8,
    pub level: u8,
    pub buf: KBox<[u8; BLOCK_SIZE_USIZE]>,
}

fn build_internal_node(
    node_type: u8,
    level: u8,
    generation: u64,
    self_block: u64,
    uuid: [u8; 16],
    children: &[ChildPtr],
) -> Result<WrittenNode> {
    if level == 0 || level >= MAX_BTREE_HEIGHT || children.is_empty() || children.len() > MAX_INTERNAL_CHILDREN {
        return Err(EINVAL);
    }
    let _nofs = NofsGuard::new();
    let mut buf = KBox::new([0u8; BLOCK_SIZE_USIZE], GFP_KERNEL)?;
    buf[0..4].copy_from_slice(&GBT3_MAGIC);
    buf[4] = node_type;
    buf[5] = level;
    buf[6..8].copy_from_slice(&(children.len() as u16).to_le_bytes());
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
    let crc = hw_crc32c_node(&buf);
    buf[12..16].copy_from_slice(&crc.to_le_bytes());
    Ok(WrittenNode {
        block: self_block,
        node_type,
        level,
        buf,
    })
}

fn build_leaf_node(
    node_type: u8,
    generation: u64,
    self_block: u64,
    uuid: [u8; 16],
    items: &[(BTreeKey, KVec<u8>)],
) -> Result<WrittenNode> {
    let dir_end = BTREE_NODE_HEADER_LEN + items.len() * BTREE_LEAF_SLOT_LEN;
    let payload_total: usize = items.iter().map(|(_, v)| v.len()).sum();
    if dir_end + payload_total > BLOCK_SIZE_USIZE {
        return Err(ENOSPC);
    }
    let free_bytes = (BLOCK_SIZE_USIZE - dir_end - payload_total) as u16;
    let _nofs = NofsGuard::new();
    let mut buf = KBox::new([0u8; BLOCK_SIZE_USIZE], GFP_KERNEL)?;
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
        buf[heap_cursor..heap_cursor + v.len()].copy_from_slice(v.as_slice());
        let off = BTREE_NODE_HEADER_LEN + i * BTREE_LEAF_SLOT_LEN;
        let mut kb = [0u8; 17];
        k.encode(&mut kb);
        buf[off..off + 17].copy_from_slice(&kb);
        buf[off + 17..off + 19].copy_from_slice(&(heap_cursor as u16).to_le_bytes());
        buf[off + 19..off + 21].copy_from_slice(&(v.len() as u16).to_le_bytes());
    }
    let crc = hw_crc32c_node(&buf);
    buf[12..16].copy_from_slice(&crc.to_le_bytes());
    Ok(WrittenNode {
        block: self_block,
        node_type,
        level: 0,
        buf,
    })
}

#[inline(never)]
pub fn write_nodes_plugged(
    bdev: *mut bindings::block_device,
    cache: &MetaCache,
    generation: u64,
    nodes: &[WrittenNode],
) -> Result {
    if nodes.is_empty() {
        return Ok(());
    }
    let _nofs = NofsGuard::new();
    let n = nodes.len();
    let mut disk_offsets = KVVec::with_capacity(n, GFP_KERNEL)?;
    let mut bufs: KVVec<*const c_void> = KVVec::with_capacity(n, GFP_KERNEL)?;
    let mut lens = KVVec::with_capacity(n, GFP_KERNEL)?;
    let mut errs = KVVec::with_capacity(n, GFP_KERNEL)?;
    for node in nodes {
        disk_offsets.push(node.block * BLOCK_SIZE_U64, GFP_KERNEL)?;
        bufs.push(node.buf.as_ptr().cast(), GFP_KERNEL)?;
        lens.push(BLOCK_SIZE_USIZE, GFP_KERNEL)?;
        errs.push(0i32, GFP_KERNEL)?;
    }

    let rc = unsafe {
        bindings::granfs_bdev_write_segs(
            bdev,
            disk_offsets.as_ptr(),
            bufs.as_ptr(),
            lens.as_ptr(),
            errs.as_mut_ptr(),
            n,
            false,
        )
    };
    if rc < 0 {
        return Err(Error::from_errno(rc));
    }
    let frc = unsafe { bindings::granfs_bdev_flush(bdev) };
    if frc < 0 {
        return Err(Error::from_errno(frc));
    }

    for node in nodes {
        cache.insert_verified_written(
            node.block,
            generation,
            node.node_type,
            node.level,
            &node.buf,
        );
    }
    Ok(())
}

// =============================================================================
// CoW Batch Mutator (`CowOp` + Lazy Snapshot Reference Propagation)
// =============================================================================

pub enum CowOp {
    Upsert(BTreeKey, KVec<u8>),
    Delete(BTreeKey),
    /// Inclusive key range deletion `[start ..= end]`.
    DeleteRange(BTreeKey, BTreeKey),
}

impl CowOp {
    #[inline]
    pub fn sort_key(&self) -> (BTreeKey, u8) {
        match self {
            CowOp::DeleteRange(s, _) => (*s, 0),
            CowOp::Delete(k) | CowOp::Upsert(k, _) => (*k, 1),
        }
    }
}

pub struct CowSnapCtx {
    pub active_snap_count: u32,
    pub last_snap_gen: u64,
}

pub struct CowMutateResult {
    pub new_root_block: u64,
    pub new_height: u8,
    pub nodes: KVVec<WrittenNode>,
    pub superseded_blocks: KVVec<u64>,
    pub alloc_log: KVVec<(u8, u64, u64)>,
}

const ALLOC_OP_DEC_REF_DEFERRED: u8 = 0;
const ALLOC_OP_INC_REF: u8 = 1;

pub fn rollback_cow_alloc_log(allocator: &ExtentAllocator, log: &[(u8, u64, u64)]) {
    for &(kind, blk, cnt) in log.iter().rev() {
        match kind {
            ALLOC_OP_DEC_REF_DEFERRED => {
                let _ = allocator.undo_dec_ref_checkpoint(blk, cnt);
            }
            ALLOC_OP_INC_REF => {
                let _ = allocator.dec_ref(blk, cnt);
            }
            _ => {}
        }
    }
}

fn clone_kvec(src: &[u8]) -> Result<KVec<u8>> {
    let mut v = KVec::with_capacity(src.len(), GFP_KERNEL)?;
    v.extend_from_slice(src, GFP_KERNEL)?;
    Ok(v)
}

fn leaf_item_deleted(
    key: BTreeKey,
    val: &[u8],
    node_shared: bool,
    snap_ctx: &CowSnapCtx,
    allocator: &ExtentAllocator,
    wal_seq: u64,
    alloc_log: &mut KVVec<(u8, u64, u64)>,
) -> Result {
    if node_shared {
        return Ok(());
    }
    if (key.item_type == META_ITEM_EXTENT || key.item_type == META_ITEM_VERITY_EXTENT)
        && snap_ctx.active_snap_count > 0
        && val.len() == MetaExtentItem::ENCODED_LEN
    {
        let ext = MetaExtentItem::decode(val)?;
        if ext.birth_gen <= snap_ctx.last_snap_gen {
            allocator.dec_ref_deferred(ext.phys_block, ext.phys_blocks, wal_seq)?;
            if wal_seq == u64::MAX {
                let _ = alloc_log.push(
                    (ALLOC_OP_DEC_REF_DEFERRED, ext.phys_block, ext.phys_blocks),
                    GFP_KERNEL,
                );
            }
        }
    }
    Ok(())
}

fn leaf_item_survived_shared(
    key: BTreeKey,
    val: &[u8],
    node_shared: bool,
    allocator: &ExtentAllocator,
    alloc_log: &mut KVVec<(u8, u64, u64)>,
) -> Result {
    if !node_shared {
        return Ok(());
    }
    if (key.item_type == META_ITEM_EXTENT || key.item_type == META_ITEM_VERITY_EXTENT)
        && val.len() == MetaExtentItem::ENCODED_LEN
    {
        let ext = MetaExtentItem::decode(val)?;
        allocator.inc_ref(ext.phys_block, ext.phys_blocks)?;
        let _ = alloc_log.push(
            (ALLOC_OP_INC_REF, ext.phys_block, ext.phys_blocks),
            GFP_KERNEL,
        );
    }
    Ok(())
}

/// Drop an entire unshared subtree rooted at `exp` (calling `dec_ref_deferred` on nodes and
/// snapshot-protected extents). Uses explicit stack (zero recursion).
fn reclaim_unshared_subtree(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    root_exp: NodeExpectation,
    snap_ctx: &CowSnapCtx,
    allocator: &ExtentAllocator,
    wal_seq: u64,
    alloc_log: &mut KVVec<(u8, u64, u64)>,
) -> Result {
    let _nofs = NofsGuard::new();
    let mut stack: KVec<NodeExpectation> = KVec::new();
    stack.push(root_exp, GFP_KERNEL)?;

    while let Some(exp) = stack.pop() {
        // Check if this subtree root itself is shared with another snapshot.
        let rc = allocator.refcount_of(exp.self_block);
        allocator.dec_ref_deferred(exp.self_block, 1, wal_seq)?;
        if wal_seq == u64::MAX {
            let _ = alloc_log.push((ALLOC_OP_DEC_REF_DEFERRED, exp.self_block, 1), GFP_KERNEL);
        }
        if rc >= 2 {
            // Still referenced by another tree; stop descending!
            continue;
        }
        let guard = cache.read_verified_block(bdev, ctx, &exp)?;
        let raw = guard.as_bytes();
        let cnt = node_item_count(raw);
        if exp.expected_level == 0 {
            if snap_ctx.active_snap_count > 0 {
                for i in 0..cnt {
                    let (k, v) = read_leaf_slot(raw, i);
                    leaf_item_deleted(k, v, false, snap_ctx, allocator, wal_seq, alloc_log)?;
                }
            }
        } else {
            for i in 0..cnt {
                let c = read_internal_child(raw, i);
                let child_hi = if i + 1 < cnt {
                    Some(read_internal_child(raw, i + 1).min_key)
                } else {
                    exp.key_hi
                };
                let child_lo = if i == 0 { exp.key_lo } else { Some(c.min_key) };
                stack.push(
                    NodeExpectation {
                        node_type: exp.node_type,
                        expected_level: exp.expected_level - 1,
                        expected_gen: Some(c.child_gen),
                        max_parent_gen: guard.generation(),
                        self_block: c.child_block,
                        key_lo: child_lo,
                        key_hi: child_hi,
                    },
                    GFP_KERNEL,
                )?;
            }
        }
    }
    Ok(())
}

/// Crash-safe snapshot drop reclaim: decrements node refcounts down `meta_root_block`,
/// stopping wherever a node remains shared (`refcount >= 2`), and freeing leaf extents
/// whenever a leaf's refcount drops `1 -> 0`.
pub fn reclaim_dropped_snapshot_tree(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    meta_root_block: u64,
    meta_tree_height: u8,
    max_gen: u64,
    allocator: &ExtentAllocator,
    wal_seq: u64,
) -> Result {
    if meta_root_block == 0 || meta_tree_height == 0 {
        return Ok(());
    }
    let _nofs = NofsGuard::new();
    let mut stack: KVec<NodeExpectation> = KVec::new();
    stack.push(
        NodeExpectation {
            node_type: NODE_TYPE_META,
            expected_level: meta_tree_height - 1,
            expected_gen: None,
            max_parent_gen: max_gen,
            self_block: meta_root_block,
            key_lo: None,
            key_hi: None,
        },
        GFP_KERNEL,
    )?;

    while let Some(exp) = stack.pop() {
        let rc = allocator.refcount_of(exp.self_block);
        allocator.dec_ref_deferred(exp.self_block, 1, wal_seq)?;
        if rc >= 2 {
            continue;
        }
        let guard = cache.read_verified_block(bdev, ctx, &exp)?;
        let raw = guard.as_bytes();
        let cnt = node_item_count(raw);
        if exp.expected_level == 0 {
            for i in 0..cnt {
                let (k, v) = read_leaf_slot(raw, i);
                if (k.item_type == META_ITEM_EXTENT || k.item_type == META_ITEM_VERITY_EXTENT)
                    && v.len() == MetaExtentItem::ENCODED_LEN
                {
                    let ext = MetaExtentItem::decode(v)?;
                    allocator.dec_ref_deferred(ext.phys_block, ext.phys_blocks, wal_seq)?;
                }
            }
        } else {
            for i in 0..cnt {
                let c = read_internal_child(raw, i);
                let child_hi = if i + 1 < cnt {
                    Some(read_internal_child(raw, i + 1).min_key)
                } else {
                    exp.key_hi
                };
                let child_lo = if i == 0 { exp.key_lo } else { Some(c.min_key) };
                stack.push(
                    NodeExpectation {
                        node_type: NODE_TYPE_META,
                        expected_level: exp.expected_level - 1,
                        expected_gen: Some(c.child_gen),
                        max_parent_gen: guard.generation(),
                        self_block: c.child_block,
                        key_lo: child_lo,
                        key_hi: child_hi,
                    },
                    GFP_KERNEL,
                )?;
            }
        }
    }
    Ok(())
}

/// Apply sorted/unsorted `CowOp`s onto a `GBT3` tree via CoW shadow-paging.
#[inline(never)]
pub fn apply_ops_cow<A>(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    root_block: u64,
    tree_height: u8,
    node_type: u8,
    max_parent_gen: u64,
    new_gen: u64,
    mut ops: KVVec<CowOp>,
    snap_ctx: Option<&CowSnapCtx>,
    allocator: &ExtentAllocator,
    wal_seq: u64,
    alloc_block: &mut A,
) -> Result<CowMutateResult>
where
    A: FnMut() -> Result<u64>,
{
    let _nofs = NofsGuard::new();
    let mut tagged: KVVec<(usize, CowOp)> = KVVec::with_capacity(ops.len(), GFP_KERNEL)?;
    for (idx, op) in ops.into_iter().enumerate() {
        tagged.push((idx, op), GFP_KERNEL)?;
    }
    crate::format::heap_sort_by(tagged.as_mut_slice(), |a, b| {
        a.1.sort_key().cmp(&b.1.sort_key()).then(a.0.cmp(&b.0))
    });
    ops = KVVec::with_capacity(tagged.len(), GFP_KERNEL)?;
    for (_, op) in tagged.into_iter() {
        ops.push(op, GFP_KERNEL)?;
    }

    let mut nodes: KVVec<WrittenNode> = KVVec::new();
    let mut superseded_blocks: KVVec<u64> = KVVec::new();
    let mut alloc_log: KVVec<(u8, u64, u64)> = KVVec::new();
    let default_snap = CowSnapCtx {
        active_snap_count: 0,
        last_snap_gen: 0,
    };
    let sctx = snap_ctx.unwrap_or(&default_snap);

    if root_block == 0 || tree_height == 0 {
        // Build fresh tree from Upserts only.
        let mut items: KVVec<(BTreeKey, KVec<u8>)> = KVVec::new();
        for op in ops.into_iter() {
            if let CowOp::Upsert(k, v) = op {
                if let Some(last) = items.last_mut() {
                    if last.0 == k {
                        last.1 = v;
                        continue;
                    }
                }
                items.push((k, v), GFP_KERNEL)?;
            }
        }
        let mut ptrs = emit_leaves(node_type, new_gen, ctx.uuid, &items, alloc_block, &mut nodes)?;
        if ptrs.is_empty() {
            let blk = alloc_block()?;
            let empty_items: KVec<(BTreeKey, KVec<u8>)> = KVec::new();
            nodes.push(build_leaf_node(node_type, new_gen, blk, ctx.uuid, &empty_items)?, GFP_KERNEL)?;
            return Ok(CowMutateResult {
                new_root_block: blk,
                new_height: 1,
                nodes,
                superseded_blocks,
                alloc_log,
            });
        }
        let mut lvl = 1u8;
        while ptrs.len() > 1 {
            if lvl >= MAX_BTREE_HEIGHT {
                return Err(ENOSPC);
            }
            let mut next_ptrs: KVVec<ChildPtr> = KVVec::new();
            for chunk in ptrs.as_slice().chunks(MAX_INTERNAL_CHILDREN) {
                let blk = alloc_block()?;
                nodes.push(build_internal_node(node_type, lvl, new_gen, blk, ctx.uuid, chunk)?, GFP_KERNEL)?;
                next_ptrs.push(
                    ChildPtr {
                        min_key: chunk[0].min_key,
                        child_block: blk,
                        child_gen: new_gen,
                    },
                    GFP_KERNEL,
                )?;
            }
            ptrs = next_ptrs;
            lvl += 1;
        }
        return Ok(CowMutateResult {
            new_root_block: ptrs[0].child_block,
            new_height: lvl,
            nodes,
            superseded_blocks,
            alloc_log,
        });
    }

    if ops.is_empty() {
        return Ok(CowMutateResult {
            new_root_block: root_block,
            new_height: tree_height,
            nodes,
            superseded_blocks,
            alloc_log,
        });
    }

    let mut children = match apply_cow_recursive(
        cache,
        bdev,
        ctx,
        NodeExpectation {
            node_type,
            expected_level: tree_height - 1,
            expected_gen: None,
            max_parent_gen,
            self_block: root_block,
            key_lo: None,
            key_hi: None,
        },
        false,
        ops.as_slice(),
        new_gen,
        sctx,
        allocator,
        wal_seq,
        alloc_block,
        &mut nodes,
        &mut superseded_blocks,
        &mut alloc_log,
    ) {
        Ok(c) => c,
        Err(e) => {
            rollback_cow_alloc_log(allocator, alloc_log.as_slice());
            return Err(e);
        }
    };

    let finish_res: Result<(u64, u8)> = (|| {
        if children.is_empty() {
            let blk = alloc_block()?;
            let empty_items: KVec<(BTreeKey, KVec<u8>)> = KVec::new();
            nodes.push(
                build_leaf_node(node_type, new_gen, blk, ctx.uuid, &empty_items)?,
                GFP_KERNEL,
            )?;
            return Ok((blk, 1));
        }

        let mut cur_height = tree_height;
        while children.len() > 1 {
            if cur_height >= MAX_BTREE_HEIGHT {
                return Err(ENOSPC);
            }
            let mut next_children: KVVec<ChildPtr> = KVVec::new();
            for chunk in children.as_slice().chunks(MAX_INTERNAL_CHILDREN) {
                let blk = alloc_block()?;
                nodes.push(
                    build_internal_node(node_type, cur_height, new_gen, blk, ctx.uuid, chunk)?,
                    GFP_KERNEL,
                )?;
                next_children.push(
                    ChildPtr {
                        min_key: chunk[0].min_key,
                        child_block: blk,
                        child_gen: new_gen,
                    },
                    GFP_KERNEL,
                )?;
            }
            children = next_children;
            cur_height += 1;
        }

        Ok((children[0].child_block, cur_height))
    })();
    match finish_res {
        Ok((new_root_block, new_height)) => Ok(CowMutateResult {
            new_root_block,
            new_height,
            nodes,
            superseded_blocks,
            alloc_log,
        }),
        Err(e) => {
            rollback_cow_alloc_log(allocator, alloc_log.as_slice());
            Err(e)
        }
    }
}

fn emit_leaves<A>(
    node_type: u8,
    generation: u64,
    uuid: [u8; 16],
    items: &[(BTreeKey, KVec<u8>)],
    alloc_block: &mut A,
    nodes: &mut KVVec<WrittenNode>,
) -> Result<KVVec<ChildPtr>>
where
    A: FnMut() -> Result<u64>,
{
    let mut ptrs: KVVec<ChildPtr> = KVVec::new();
    let mut start = 0usize;
    while start < items.len() {
        let mut bytes = BTREE_NODE_HEADER_LEN;
        let mut end = start;
        while end < items.len() {
            let need = BTREE_LEAF_SLOT_LEN + items[end].1.len();
            if items[end].1.len() > MAX_BTREE_ITEM_PAYLOAD {
                return Err(EINVAL);
            }
            if end > start && bytes + need > BLOCK_SIZE_USIZE {
                break;
            }
            bytes += need;
            end += 1;
        }
        let blk = alloc_block()?;
        nodes.push(
            build_leaf_node(node_type, generation, blk, uuid, &items[start..end])?,
            GFP_KERNEL,
        )?;
        ptrs.push(
            ChildPtr {
                min_key: items[start].0,
                child_block: blk,
                child_gen: generation,
            },
            GFP_KERNEL,
        )?;
        start = end;
    }
    Ok(ptrs)
}

#[inline]
fn op_overlaps_range(op: &CowOp, lo: Option<BTreeKey>, hi: Option<BTreeKey>) -> bool {
    match op {
        CowOp::Upsert(k, _) | CowOp::Delete(k) => {
            lo.map_or(true, |l| *k >= l) && hi.map_or(true, |h| *k < h)
        }
        CowOp::DeleteRange(rs, re) => {
            let not_before = lo.map_or(true, |l| *re >= l);
            let not_after = hi.map_or(true, |h| *rs < h);
            not_before && not_after
        }
    }
}

#[inline]
fn key_covered_by_delete_ranges(key: BTreeKey, ops: &[CowOp]) -> bool {
    for op in ops {
        if let CowOp::DeleteRange(rs, re) = op {
            if key >= *rs && key <= *re {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn apply_cow_recursive<A>(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    exp: NodeExpectation,
    path_shared: bool,
    ops: &[CowOp],
    new_gen: u64,
    snap_ctx: &CowSnapCtx,
    allocator: &ExtentAllocator,
    wal_seq: u64,
    alloc_block: &mut A,
    nodes: &mut KVVec<WrittenNode>,
    superseded_out: &mut KVVec<u64>,
    alloc_log: &mut KVVec<(u8, u64, u64)>,
) -> Result<KVVec<ChildPtr>>
where
    A: FnMut() -> Result<u64>,
{
    let node_shared = path_shared
        || (exp.node_type == NODE_TYPE_META && allocator.refcount_of(exp.self_block) > 1);

    let guard = cache.read_verified_block(bdev, ctx, &exp)?;
    let raw = guard.as_bytes();
    let cnt = node_item_count(raw);
    let cur_gen = guard.generation();

    if exp.expected_level == 0 {
        if !path_shared {
            if exp.node_type == NODE_TYPE_ALLOC {
                superseded_out.push(exp.self_block, GFP_KERNEL)?;
            } else {
                allocator.dec_ref_deferred(exp.self_block, 1, wal_seq)?;
                if wal_seq == u64::MAX {
                    let _ = alloc_log.push((ALLOC_OP_DEC_REF_DEFERRED, exp.self_block, 1), GFP_KERNEL);
                }
            }
        }

        // Merge sorted leaf items `[0..cnt)` with `ops`.
        // Apply `DeleteRange` first conceptually: any surviving leaf item not overwritten
        // and not deleted gets kept (with `inc_ref` if `node_shared`).
        let mut point_ops: KVVec<(BTreeKey, Option<&[u8]>)> = KVVec::new();
        for op in ops {
            match op {
                CowOp::Upsert(k, v) => {
                    if let Some(last) = point_ops.last_mut() {
                        if last.0 == *k {
                            last.1 = Some(v.as_slice());
                            continue;
                        }
                    }
                    point_ops.push((*k, Some(v.as_slice())), GFP_KERNEL)?;
                }
                CowOp::Delete(k) => {
                    if let Some(last) = point_ops.last_mut() {
                        if last.0 == *k {
                            last.1 = None;
                            continue;
                        }
                    }
                    point_ops.push((*k, None), GFP_KERNEL)?;
                }
                CowOp::DeleteRange(_, _) => {}
            }
        }

        let mut merged: KVVec<(BTreeKey, KVec<u8>)> = KVVec::new();
        let mut i = 0usize;
        let mut j = 0usize;
        while i < cnt && j < point_ops.len() {
            let (ik, iv) = read_leaf_slot(raw, i);
            let (ok, ov) = point_ops[j];
            if ik < ok {
                if key_covered_by_delete_ranges(ik, ops) {
                    leaf_item_deleted(ik, iv, node_shared, snap_ctx, allocator, wal_seq, alloc_log)?;
                } else {
                    leaf_item_survived_shared(ik, iv, node_shared, allocator, alloc_log)?;
                    merged.push((ik, clone_kvec(iv)?), GFP_KERNEL)?;
                }
                i += 1;
            } else if ok < ik {
                if let Some(val) = ov {
                    merged.push((ok, clone_kvec(val)?), GFP_KERNEL)?;
                }
                j += 1;
            } else {
                if let Some(val) = ov {
                    // Replaced: old item deleted; new item inserted.
                    if (ik.item_type == META_ITEM_EXTENT || ik.item_type == META_ITEM_VERITY_EXTENT)
                        && iv.len() == MetaExtentItem::ENCODED_LEN
                        && val.len() == MetaExtentItem::ENCODED_LEN
                    {
                        let old_e = MetaExtentItem::decode(iv)?;
                        let new_e = MetaExtentItem::decode(val)?;
                        let old_s = old_e.phys_block;
                        let old_end = old_s + old_e.phys_blocks;
                        let new_s = new_e.phys_block;
                        let new_end = new_s + new_e.phys_blocks;
                        let ov_s = old_s.max(new_s);
                        let ov_end = old_end.min(new_end);
                        if ov_s < ov_end {
                            if node_shared {
                                allocator.inc_ref(ov_s, ov_end - ov_s)?;
                                let _ = alloc_log.push(
                                    (ALLOC_OP_INC_REF, ov_s, ov_end - ov_s),
                                    GFP_KERNEL,
                                );
                            }
                            if !node_shared
                                && snap_ctx.active_snap_count > 0
                                && old_e.birth_gen <= snap_ctx.last_snap_gen
                            {
                                if old_s < ov_s {
                                    allocator.dec_ref_deferred(old_s, ov_s - old_s, wal_seq)?;
                                    if wal_seq == u64::MAX {
                                        let _ = alloc_log.push(
                                            (ALLOC_OP_DEC_REF_DEFERRED, old_s, ov_s - old_s),
                                            GFP_KERNEL,
                                        );
                                    }
                                }
                                if ov_end < old_end {
                                    allocator.dec_ref_deferred(ov_end, old_end - ov_end, wal_seq)?;
                                    if wal_seq == u64::MAX {
                                        let _ = alloc_log.push(
                                            (ALLOC_OP_DEC_REF_DEFERRED, ov_end, old_end - ov_end),
                                            GFP_KERNEL,
                                        );
                                    }
                                }
                            }
                        } else {
                            leaf_item_deleted(ik, iv, node_shared, snap_ctx, allocator, wal_seq, alloc_log)?;
                        }
                    } else {
                        leaf_item_deleted(ik, iv, node_shared, snap_ctx, allocator, wal_seq, alloc_log)?;
                    }
                    merged.push((ok, clone_kvec(val)?), GFP_KERNEL)?;
                } else {
                    leaf_item_deleted(ik, iv, node_shared, snap_ctx, allocator, wal_seq, alloc_log)?;
                }
                i += 1;
                j += 1;
            }
        }
        while i < cnt {
            let (ik, iv) = read_leaf_slot(raw, i);
            if key_covered_by_delete_ranges(ik, ops) {
                leaf_item_deleted(ik, iv, node_shared, snap_ctx, allocator, wal_seq, alloc_log)?;
            } else {
                leaf_item_survived_shared(ik, iv, node_shared, allocator, alloc_log)?;
                merged.push((ik, clone_kvec(iv)?), GFP_KERNEL)?;
            }
            i += 1;
        }
        while j < point_ops.len() {
            if let (ok, Some(val)) = point_ops[j] {
                merged.push((ok, clone_kvec(val)?), GFP_KERNEL)?;
            }
            j += 1;
        }

        drop(guard);
        return emit_leaves(exp.node_type, new_gen, ctx.uuid, &merged, alloc_block, nodes);
    }

    // Internal node
    if !path_shared {
        if exp.node_type == NODE_TYPE_ALLOC {
            superseded_out.push(exp.self_block, GFP_KERNEL)?;
        } else {
            allocator.dec_ref_deferred(exp.self_block, 1, wal_seq)?;
            if wal_seq == u64::MAX {
                let _ = alloc_log.push((ALLOC_OP_DEC_REF_DEFERRED, exp.self_block, 1), GFP_KERNEL);
            }
        }
    }

    let mut new_children: KVVec<ChildPtr> = KVVec::new();
    for ci in 0..cnt {
        let c = read_internal_child(raw, ci);
        let child_hi = if ci + 1 < cnt {
            Some(read_internal_child(raw, ci + 1).min_key)
        } else {
            exp.key_hi
        };
        let child_lo = if ci == 0 { exp.key_lo } else { Some(c.min_key) };

        let mut child_ops: KVVec<CowOp> = KVVec::new();
        let mut wholly_deleted = false;
        let mut has_upsert_in_child = false;
        for op in ops {
            if !op_overlaps_range(op, child_lo, child_hi) {
                continue;
            }
            match op {
                CowOp::Upsert(k, v) => {
                    has_upsert_in_child = true;
                    wholly_deleted = false;
                    child_ops.push(CowOp::Upsert(*k, clone_kvec(v.as_slice())?), GFP_KERNEL)?;
                }
                CowOp::Delete(k) => {
                    child_ops.push(CowOp::Delete(*k), GFP_KERNEL)?;
                }
                CowOp::DeleteRange(rs, re) => {
                    let covers_lo = child_lo.map_or(false, |l| *rs <= l);
                    let covers_hi = child_hi.map_or(false, |h| *re >= h);
                    if covers_lo && covers_hi && !has_upsert_in_child {
                        wholly_deleted = true;
                    }
                    child_ops.push(CowOp::DeleteRange(*rs, *re), GFP_KERNEL)?;
                }
            }
        }

        let child_exp = NodeExpectation {
            node_type: exp.node_type,
            expected_level: exp.expected_level - 1,
            expected_gen: Some(c.child_gen),
            max_parent_gen: cur_gen,
            self_block: c.child_block,
            key_lo: child_lo,
            key_hi: child_hi,
        };

        if wholly_deleted && !has_upsert_in_child {
            if !node_shared && exp.node_type == NODE_TYPE_META {
                reclaim_unshared_subtree(
                    cache, bdev, ctx, child_exp, snap_ctx, allocator, wal_seq, alloc_log,
                )?;
            } else if exp.node_type == NODE_TYPE_ALLOC {
                let mut stack: KVec<NodeExpectation> = KVec::new();
                stack.push(child_exp, GFP_KERNEL)?;
                while let Some(se) = stack.pop() {
                    superseded_out.push(se.self_block, GFP_KERNEL)?;
                    if se.expected_level > 0 {
                        let sg = cache.read_verified_block(bdev, ctx, &se)?;
                        let sraw = sg.as_bytes();
                        let scnt = node_item_count(sraw);
                        for i in 0..scnt {
                            let sc = read_internal_child(sraw, i);
                            let chi = if i + 1 < scnt {
                                Some(read_internal_child(sraw, i + 1).min_key)
                            } else {
                                se.key_hi
                            };
                            let clo = if i == 0 { se.key_lo } else { Some(sc.min_key) };
                            stack.push(
                                NodeExpectation {
                                    node_type: NODE_TYPE_ALLOC,
                                    expected_level: se.expected_level - 1,
                                    expected_gen: Some(sc.child_gen),
                                    max_parent_gen: sg.generation(),
                                    self_block: sc.child_block,
                                    key_lo: clo,
                                    key_hi: chi,
                                },
                                GFP_KERNEL,
                            )?;
                        }
                    }
                }
            }
            continue;
        }

        if child_ops.is_empty() {
            if node_shared && exp.node_type == NODE_TYPE_META {
                allocator.inc_ref(c.child_block, 1)?;
                let _ = alloc_log.push((ALLOC_OP_INC_REF, c.child_block, 1), GFP_KERNEL);
            }
            new_children.push(c, GFP_KERNEL)?;
        } else {
            let sub = apply_cow_recursive(
                cache,
                bdev,
                ctx,
                child_exp,
                node_shared,
                child_ops.as_slice(),
                new_gen,
                snap_ctx,
                allocator,
                wal_seq,
                alloc_block,
                nodes,
                superseded_out,
                alloc_log,
            )?;
            for s in sub.into_iter() {
                new_children.push(s, GFP_KERNEL)?;
            }
        }
    }

    drop(guard);
    if new_children.is_empty() {
        return Ok(new_children);
    }

    let mut out: KVVec<ChildPtr> = KVVec::new();
    for chunk in new_children.as_slice().chunks(MAX_INTERNAL_CHILDREN) {
        let blk = alloc_block()?;
        nodes.push(
            build_internal_node(exp.node_type, exp.expected_level, new_gen, blk, ctx.uuid, chunk)?,
            GFP_KERNEL,
        )?;
        out.push(
            ChildPtr {
                min_key: chunk[0].min_key,
                child_block: blk,
                child_gen: new_gen,
            },
            GFP_KERNEL,
        )?;
    }
    Ok(out)
}

// =============================================================================
// AllocTree Tail-Reserve Incremental Commit Helper
// =============================================================================

pub struct AllocCommitResult {
    pub new_alloc_root: u64,
    pub new_alloc_height: u8,
    pub nodes: KVVec<WrittenNode>,
    pub pool_chunks: KVec<(usize, u64, u64, bool)>,
    pub unused_chunks: KVec<(usize, u64, u64, bool)>,
    pub superseded_blocks: KVVec<u64>,
}

/// Apply dirty AG snapshots + optional grow AG descriptors to `AllocTree` using a
/// single tail-reserved pool (falling back to multi-chunk / isolated blocks under heavy
/// fragmentation). Does not push `superseded_blocks` to deferred frees until caller commits SB.
#[inline(never)]
pub fn prepare_alloc_tree_commit(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    alloc_root: u64,
    alloc_height: u8,
    max_parent_gen: u64,
    new_gen: u64,
    allocator: &ExtentAllocator,
    wal_seq: u64,
    new_ags_info: &[(u64, u64, u64)], // (ag_id, start, total) for grow new AGs
    extend_last_ag: Option<(u64, u64, u64)>, // (last_ag_id, ext_start, ext_len)
) -> Result<AllocCommitResult> {
    let _nofs = NofsGuard::new();
    let mut dirty_ags = allocator.collect_commit_ags(wal_seq)?;
    if dirty_ags.is_empty() && new_ags_info.is_empty() && extend_last_ag.is_none() {
        return Ok(AllocCommitResult {
            new_alloc_root: alloc_root,
            new_alloc_height: alloc_height,
            nodes: KVVec::new(),
            pool_chunks: KVec::new(),
            unused_chunks: KVec::new(),
            superseded_blocks: KVVec::new(),
        });
    }

    // Reserve K_max pool blocks BEFORE building final ops (tail-reserve fast path + fragmented fallback).
    let mut approx_dirty_leaves = dirty_ags.len().max(1);
    for d in dirty_ags.iter() {
        let items_n = d.free_runs.len() + d.shared_runs.len() + 1;
        approx_dirty_leaves += items_n / 100;
    }
    let k_max = ((approx_dirty_leaves * (alloc_height as usize + 3)) + 32) as u64;

    let mut pool_chunks = match allocator.tail_reserve_chunks(k_max) {
        Ok(c) => c,
        Err(e) => {
            let mut ids = KVec::with_capacity(dirty_ags.len(), GFP_KERNEL)?;
            for d in dirty_ags.iter() {
                ids.push(d.ag_id, GFP_KERNEL)?;
            }
            allocator.mark_ags_dirty(ids.as_slice());
            return Err(e);
        }
    };

    coalesce_pool_chunks(&mut pool_chunks);

    // Refresh any AG touched between collect and tail_reserve_chunks.
    let extra_ags = allocator.collect_commit_ags(wal_seq)?;
    for ex in extra_ags.into_iter() {
        if let Some(pos) = dirty_ags.iter().position(|d| d.ag_id == ex.ag_id) {
            dirty_ags[pos] = ex;
        } else {
            dirty_ags.push(ex, GFP_KERNEL)?;
        }
    }

    let mut desc_updated: KVec<u64> = KVec::new();
    if let Some((last_ag_id, ext_s, ext_l)) = extend_last_ag {
        desc_updated.push(last_ag_id, GFP_KERNEL)?;
        if dirty_ags.iter().position(|d| d.ag_id == last_ag_id).is_none() {
            dirty_ags.push(allocator.collect_commit_ag(last_ag_id as usize, wal_seq)?, GFP_KERNEL)?;
        }
        if let Some(pos) = dirty_ags.iter().position(|d| d.ag_id == last_ag_id) {
            dirty_ags[pos].total_blocks += ext_l;
            dirty_ags[pos].free_runs.push((ext_s, ext_l), GFP_KERNEL)?;
            ExtentAllocator::coalesce_runs(&mut dirty_ags[pos].free_runs);
        }
    }
    for &(ag_id, s, l) in new_ags_info {
        desc_updated.push(ag_id, GFP_KERNEL)?;
        let mut fr = KVec::with_capacity(1, GFP_KERNEL)?;
        fr.push((s, l), GFP_KERNEL)?;
        dirty_ags.push(
            crate::allocator::DirtyAgSnapshot {
                ag_id,
                start_block: s,
                total_blocks: l,
                free_runs: fr,
                shared_runs: KVec::new(),
            },
            GFP_KERNEL,
        )?;
    }

    let release_all_pool = |chunks: &[(usize, u64, u64, bool)], dags: &[crate::allocator::DirtyAgSnapshot]| {
        for &(ag, s, l, _) in chunks.iter() {
            let _ = allocator.release_pool_tail(ag, s, l);
        }
        let mut ids = KVec::new();
        for d in dags.iter() {
            let _ = ids.push(d.ag_id, GFP_KERNEL);
        }
        allocator.mark_ags_dirty(ids.as_slice());
    };

    let mut prev_old_alloc: KVVec<u64> = KVVec::new();
    let mut final_res: Option<CowMutateResult> = None;
    let mut final_cursors: KVec<u64> = KVec::new();
    let mut fully_exact = false;

    for _iter in 0..32 {
        let mut work_ags: KVec<crate::allocator::DirtyAgSnapshot> =
            KVec::with_capacity(dirty_ags.len(), GFP_KERNEL)?;
        for d in dirty_ags.iter() {
            let mut fr = KVec::with_capacity(d.free_runs.len(), GFP_KERNEL)?;
            fr.extend_from_slice(d.free_runs.as_slice(), GFP_KERNEL)?;
            let mut sr = KVec::with_capacity(d.shared_runs.len(), GFP_KERNEL)?;
            sr.extend_from_slice(d.shared_runs.as_slice(), GFP_KERNEL)?;
            work_ags.push(
                crate::allocator::DirtyAgSnapshot {
                    ag_id: d.ag_id,
                    start_block: d.start_block,
                    total_blocks: d.total_blocks,
                    free_runs: fr,
                    shared_runs: sr,
                },
                GFP_KERNEL,
            )?;
        }
        for &old_blk in prev_old_alloc.iter() {
            let ag_id = allocator.ag_index_of(old_blk) as u64;
            if !dirty_ags.iter().any(|d| d.ag_id == ag_id) {
                let fresh = allocator.collect_commit_ag(ag_id as usize, wal_seq)?;
                let fresh_start = fresh.start_block;
                let fresh_total = fresh.total_blocks;
                let mut fr2 = KVec::with_capacity(fresh.free_runs.len(), GFP_KERNEL)?;
                fr2.extend_from_slice(fresh.free_runs.as_slice(), GFP_KERNEL)?;
                let mut sr2 = KVec::with_capacity(fresh.shared_runs.len(), GFP_KERNEL)?;
                sr2.extend_from_slice(fresh.shared_runs.as_slice(), GFP_KERNEL)?;
                dirty_ags.push(fresh, GFP_KERNEL)?;
                work_ags.push(
                    crate::allocator::DirtyAgSnapshot {
                        ag_id,
                        start_block: fresh_start,
                        total_blocks: fresh_total,
                        free_runs: fr2,
                        shared_runs: sr2,
                    },
                    GFP_KERNEL,
                )?;
            }
            if let Some(wpos) = work_ags.iter().position(|d| d.ag_id == ag_id) {
                work_ags[wpos].free_runs.push((old_blk, 1), GFP_KERNEL)?;
            }
        }
        for w in work_ags.iter_mut() {
            ExtentAllocator::coalesce_runs(&mut w.free_runs);
        }

        let mut ops: KVVec<CowOp> = KVVec::new();
        for d in work_ags.iter() {
            ops.push(
                CowOp::DeleteRange(
                    BTreeKey::new(d.ag_id, ALLOC_ITEM_FREE_RUN, 0),
                    BTreeKey::new(d.ag_id, ALLOC_ITEM_SHARED_REF, u64::MAX),
                ),
                GFP_KERNEL,
            )?;
            for &(fs, fl) in d.free_runs.iter() {
                let mut v = KVec::with_capacity(8, GFP_KERNEL)?;
                v.extend_from_slice(&fl.to_le_bytes(), GFP_KERNEL)?;
                ops.push(
                    CowOp::Upsert(BTreeKey::new(d.ag_id, ALLOC_ITEM_FREE_RUN, fs), v),
                    GFP_KERNEL,
                )?;
            }
            for &(ss, sl, rc) in d.shared_runs.iter() {
                ops.push(
                    CowOp::Upsert(
                        BTreeKey::new(d.ag_id, ALLOC_ITEM_SHARED_REF, ss),
                        encode_alloc_shared_ref(sl, rc)?,
                    ),
                    GFP_KERNEL,
                )?;
            }
            if desc_updated.iter().any(|&id| id == d.ag_id) {
                ops.push(
                    CowOp::Upsert(
                        BTreeKey::new(d.ag_id, ALLOC_ITEM_AG_DESC, 0),
                        encode_alloc_ag_desc(d.start_block, d.total_blocks)?,
                    ),
                    GFP_KERNEL,
                )?;
            }
        }

        let mut cursors: KVec<u64> = KVec::with_capacity(pool_chunks.len(), GFP_KERNEL)?;
        for &(_, _, len, _) in pool_chunks.iter() {
            cursors.push(len, GFP_KERNEL)?;
        }
        let res = apply_ops_cow(
            cache,
            bdev,
            ctx,
            alloc_root,
            alloc_height,
            NODE_TYPE_ALLOC,
            max_parent_gen,
            new_gen,
            ops,
            None,
            allocator,
            u64::MAX,
            &mut || {
                // Consume isolated (`!is_tail`) chunks first so any unused blocks remain in
                // tail-reserved chunks that `patch_pool_free_run_in_nodes` updates in-place.
                for want_tail in [false, true] {
                    for j in 0..cursors.len() {
                        if pool_chunks[j].3 == want_tail && cursors[j] > 0 {
                            cursors[j] -= 1;
                            return Ok(pool_chunks[j].1 + cursors[j]);
                        }
                    }
                }
                Err(ENOSPC)
            },
        );

        let mut r = match res {
            Ok(r) => r,
            Err(e) if e == ENOSPC => {
                let more = match allocator.tail_reserve_chunks(8) {
                    Ok(c) => c,
                    Err(e2) => {
                        release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                        return Err(e2);
                    }
                };
                for mc in more.into_iter() {
                    if let Err(pe) = pool_chunks.push(mc, GFP_KERNEL) {
                        let _ = allocator.release_pool_tail(mc.0, mc.1, mc.2);
                        release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                        return Err(pe.into());
                    }
                    let mag = mc.0;
                    if !new_ags_info.iter().any(|&(nid, _, _)| nid == mag as u64) {
                        let mut fresh = match allocator.collect_commit_ag(mag, wal_seq) {
                            Ok(f) => f,
                            Err(ce) => {
                                release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                                return Err(ce);
                            }
                        };
                        if let Some((last_ag_id, ext_s, ext_l)) = extend_last_ag {
                            if mag as u64 == last_ag_id {
                                fresh.total_blocks += ext_l;
                                if let Err(pe) = fresh.free_runs.push((ext_s, ext_l), GFP_KERNEL) {
                                    release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                                    return Err(pe.into());
                                }
                                ExtentAllocator::coalesce_runs(&mut fresh.free_runs);
                            }
                        }
                        if let Some(pos) = dirty_ags.iter().position(|d| d.ag_id == mag as u64) {
                            dirty_ags[pos] = fresh;
                        } else if let Err(pe) = dirty_ags.push(fresh, GFP_KERNEL) {
                            release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                            return Err(pe.into());
                        }
                    }
                }
                coalesce_pool_chunks(&mut pool_chunks);
                continue;
            }
            Err(e) => {
                release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                return Err(e);
            }
        };

        crate::format::heap_sort_by(r.superseded_blocks.as_mut_slice(), |a, b| a.cmp(b));
        let converged = r.superseded_blocks.as_slice() == prev_old_alloc.as_slice();
        prev_old_alloc = r.superseded_blocks;
        r.superseded_blocks = KVVec::new();
        if converged {
            // Return any unused pool slice that cannot be cleanly patched into the written
            // `AllocTree` leaves (missing predecessor anchor or adjacent free/ephemeral run).
            let mut returned_any = false;
            let mut j = pool_chunks.len();
            while j > 0 {
                j -= 1;
                let (ag, c_start, c_len, _is_tail) = pool_chunks[j];
                let unused = cursors[j];
                if unused == 0 {
                    continue;
                }
                let can_patch = nodes_have_pred_free_run(&r.nodes, ag as u64, c_start)
                    && !nodes_have_free_run_at(&r.nodes, ag as u64, c_start.saturating_add(unused));
                if !can_patch {
                    if let Err(re) = allocator.release_pool_tail(ag, c_start, unused) {
                        release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                        return Err(re);
                    }
                    if let Some(pos) = dirty_ags.iter().position(|d| d.ag_id == ag as u64) {
                        if let Err(pe) = dirty_ags[pos].free_runs.push((c_start, unused), GFP_KERNEL)
                        {
                            release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                            return Err(pe.into());
                        }
                        ExtentAllocator::coalesce_runs(&mut dirty_ags[pos].free_runs);
                    } else {
                        let mut fresh = match allocator.collect_commit_ag(ag, wal_seq) {
                            Ok(f) => f,
                            Err(ce) => {
                                release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                                return Err(ce);
                            }
                        };
                        if let Err(pe) = fresh.free_runs.push((c_start, unused), GFP_KERNEL) {
                            release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                            return Err(pe.into());
                        }
                        ExtentAllocator::coalesce_runs(&mut fresh.free_runs);
                        if let Err(pe) = dirty_ags.push(fresh, GFP_KERNEL) {
                            release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                            return Err(pe.into());
                        }
                    }
                    if unused == c_len {
                        let _ = pool_chunks.remove(j);
                    } else {
                        pool_chunks[j] = (ag, c_start.saturating_add(unused), c_len - unused, false);
                    }
                    returned_any = true;
                }
            }
            if !returned_any {
                final_cursors = cursors;
                final_res = Some(r);
                fully_exact = true;
                break;
            }
        }
        final_cursors = cursors;
        final_res = Some(r);
    }

    if !fully_exact {
        release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
        return Err(ENOSPC);
    }

    let mut res = match final_res {
        Some(r) => r,
        None => {
            release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
            return Err(EIO);
        }
    };
    let mut unused_chunks: KVec<(usize, u64, u64, bool)> = KVec::new();
    for (j, &(ag, c_start, _, _is_tail)) in pool_chunks.iter().enumerate() {
        let unused = final_cursors[j];
        if unused > 0 {
            if !patch_pool_free_run_in_nodes(&mut res.nodes, ag as u64, c_start, unused) {
                release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                return Err(EIO);
            }
            if let Err(pe) = unused_chunks.push((ag, c_start, unused, true), GFP_KERNEL) {
                release_all_pool(pool_chunks.as_slice(), dirty_ags.as_slice());
                return Err(pe.into());
            }
        }
    }

    Ok(AllocCommitResult {
        new_alloc_root: res.new_root_block,
        new_alloc_height: res.new_height,
        nodes: res.nodes,
        pool_chunks,
        unused_chunks,
        superseded_blocks: prev_old_alloc,
    })
}

fn coalesce_pool_chunks(chunks: &mut KVec<(usize, u64, u64, bool)>) {
    if chunks.len() <= 1 {
        return;
    }
    crate::format::heap_sort_by(chunks.as_mut_slice(), |a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut w = 0usize;
    for i in 0..chunks.len() {
        let (ag, s, l, t) = chunks[i];
        if l == 0 {
            continue;
        }
        if w > 0 && chunks[w - 1].0 == ag {
            let prev_end = chunks[w - 1].1.saturating_add(chunks[w - 1].2);
            if prev_end >= s {
                let new_end = prev_end.max(s.saturating_add(l));
                chunks[w - 1].2 = new_end.saturating_sub(chunks[w - 1].1);
                continue;
            }
        }
        chunks[w] = (ag, s, l, t);
        w += 1;
    }
    chunks.truncate(w);
}

fn nodes_have_pred_free_run(nodes: &[WrittenNode], ag_id: u64, pool_start: u64) -> bool {
    let target = BTreeKey::new(ag_id, ALLOC_ITEM_FREE_RUN, pool_start);
    for node in nodes.iter() {
        if node.level != 0 || node.node_type != NODE_TYPE_ALLOC {
            continue;
        }
        let cnt = node_item_count(&node.buf);
        let pos = match leaf_binary_search(&node.buf, cnt, target) {
            Ok(i) | Err(i) => i,
        };
        if pos > 0 {
            let off = BTREE_NODE_HEADER_LEN + (pos - 1) * BTREE_LEAF_SLOT_LEN;
            let k = BTreeKey::decode(&node.buf[off..off + 17]);
            if k.obj_id == ag_id && k.item_type == ALLOC_ITEM_FREE_RUN {
                let val_off = u16::from_le_bytes([node.buf[off + 17], node.buf[off + 18]]) as usize;
                let val_len = u16::from_le_bytes([node.buf[off + 19], node.buf[off + 20]]) as usize;
                if val_len == 8 && val_off.saturating_add(8) <= BLOCK_SIZE_USIZE {
                    let cur_len = u64::from_le_bytes([
                        node.buf[val_off],
                        node.buf[val_off + 1],
                        node.buf[val_off + 2],
                        node.buf[val_off + 3],
                        node.buf[val_off + 4],
                        node.buf[val_off + 5],
                        node.buf[val_off + 6],
                        node.buf[val_off + 7],
                    ]);
                    if k.item_key.checked_add(cur_len) == Some(pool_start) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn nodes_have_free_run_at(nodes: &[WrittenNode], ag_id: u64, start_blk: u64) -> bool {
    let target = BTreeKey::new(ag_id, ALLOC_ITEM_FREE_RUN, start_blk);
    for node in nodes.iter() {
        if node.level != 0 || node.node_type != NODE_TYPE_ALLOC {
            continue;
        }
        let cnt = node_item_count(&node.buf);
        if leaf_binary_search(&node.buf, cnt, target).is_ok() {
            return true;
        }
    }
    false
}

fn patch_pool_free_run_in_nodes(
    nodes: &mut [WrittenNode],
    pool_ag: u64,
    pool_start: u64,
    unused: u64,
) -> bool {
    let target = BTreeKey::new(pool_ag, ALLOC_ITEM_FREE_RUN, pool_start);
    for node in nodes.iter_mut() {
        if node.level != 0 || node.node_type != NODE_TYPE_ALLOC {
            continue;
        }
        let cnt = node_item_count(&node.buf);
        let pos = match leaf_binary_search(&node.buf, cnt, target) {
            Ok(i) | Err(i) => i,
        };
        if pos > 0 {
            let off = BTREE_NODE_HEADER_LEN + (pos - 1) * BTREE_LEAF_SLOT_LEN;
            let k = BTreeKey::decode(&node.buf[off..off + 17]);
            if k.obj_id == pool_ag && k.item_type == ALLOC_ITEM_FREE_RUN {
                let val_off = u16::from_le_bytes([node.buf[off + 17], node.buf[off + 18]]) as usize;
                let val_len = u16::from_le_bytes([node.buf[off + 19], node.buf[off + 20]]) as usize;
                if val_len == 8 && val_off.saturating_add(8) <= BLOCK_SIZE_USIZE {
                    let cur_len = u64::from_le_bytes([
                        node.buf[val_off],
                        node.buf[val_off + 1],
                        node.buf[val_off + 2],
                        node.buf[val_off + 3],
                        node.buf[val_off + 4],
                        node.buf[val_off + 5],
                        node.buf[val_off + 6],
                        node.buf[val_off + 7],
                    ]);
                    if k.item_key.checked_add(cur_len) == Some(pool_start) {
                        let Some(new_len) = cur_len.checked_add(unused) else {
                            return false;
                        };
                        node.buf[val_off..val_off + 8].copy_from_slice(&new_len.to_le_bytes());
                        let crc = hw_crc32c_node(&node.buf);
                        node.buf[12..16].copy_from_slice(&crc.to_le_bytes());
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Helper: compute `fnv1a_64` hash bucket key for directory name.
#[inline]
pub fn dir_hash_key(dir_ino: u64, name: &[u8]) -> BTreeKey {
    BTreeKey::new(dir_ino, META_ITEM_DIR_HASH, fnv1a_64(name))
}

// =============================================================================
// Synchronized Subtree-Pruned MetaTree Diff (O(changed_inodes * log N))
// =============================================================================

pub const SNAP_DIFF_ADDED: u8 = 1;
pub const SNAP_DIFF_MODIFIED: u8 = 2;
pub const SNAP_DIFF_DELETED: u8 = 3;

#[derive(Clone, Copy)]
pub struct SnapDiffEnt {
    pub ino: u64,
    pub kind: u8,
}

pub struct SnapDiffResult {
    pub entries: KVVec<SnapDiffEnt>,
    pub next_resume_ino: u64,
    pub has_more: bool,
    pub nodes_visited: u64,
    pub nodes_pruned: u64,
}

struct CursorLevel {
    exp: NodeExpectation,
    guard: Option<MetaBlockGuard>,
    next_idx: usize,
    cnt: usize,
    min_key: BTreeKey,
    end_key: Option<BTreeKey>,
}

#[derive(Clone, Copy)]
enum CursorFront {
    Subtree {
        level: u8,
        block: u64,
        min_key: BTreeKey,
        end_key: Option<BTreeKey>,
    },
    LeafItem {
        key: BTreeKey,
    },
    Eof,
}

struct MetaDiffCursor {
    stack: [Option<CursorLevel>; MAX_BTREE_HEIGHT as usize],
    sp: usize,
    nodes_visited: u64,
}

impl MetaDiffCursor {
    fn new(root_block: u64, tree_height: u8, max_gen: u64) -> Self {
        let mut stack: [Option<CursorLevel>; MAX_BTREE_HEIGHT as usize] = [const { None }; MAX_BTREE_HEIGHT as usize];
        let mut sp = 0usize;
        if root_block != 0 && tree_height > 0 && (tree_height as usize) <= MAX_BTREE_HEIGHT as usize {
            stack[0] = Some(CursorLevel {
                exp: NodeExpectation {
                    node_type: NODE_TYPE_META,
                    expected_level: tree_height - 1,
                    expected_gen: None,
                    max_parent_gen: max_gen,
                    self_block: root_block,
                    key_lo: None,
                    key_hi: None,
                },
                guard: None,
                next_idx: 0,
                cnt: 0,
                min_key: BTreeKey::new(0, 0, 0),
                end_key: None,
            });
            sp = 1;
        }
        Self {
            stack,
            sp,
            nodes_visited: 0,
        }
    }

    fn empty() -> Self {
        Self {
            stack: [const { None }; MAX_BTREE_HEIGHT as usize],
            sp: 0,
            nodes_visited: 0,
        }
    }

    #[inline]
    fn clear_eof(&mut self) {
        while self.sp > 0 {
            self.sp -= 1;
            self.stack[self.sp] = None;
        }
    }

    fn normalize(&mut self) {
        while self.sp > 0 {
            let Some(ref top) = self.stack[self.sp - 1] else {
                self.sp -= 1;
                continue;
            };
            if top.guard.is_some() && top.next_idx >= top.cnt {
                self.sp -= 1;
                self.stack[self.sp] = None;
                continue;
            }
            break;
        }
    }

    fn peek(&mut self) -> CursorFront {
        self.normalize();
        if self.sp == 0 {
            return CursorFront::Eof;
        }
        let Some(ref top) = self.stack[self.sp - 1] else {
            return CursorFront::Eof;
        };
        let Some(ref guard) = top.guard else {
            return CursorFront::Subtree {
                level: top.exp.expected_level,
                block: top.exp.self_block,
                min_key: top.min_key,
                end_key: top.end_key,
            };
        };
        let raw = guard.as_bytes();
        if top.exp.expected_level == 0 {
            let (k, _) = read_leaf_slot(raw, top.next_idx);
            if k.obj_id > MAX_REAL_INO {
                self.clear_eof();
                return CursorFront::Eof;
            }
            return CursorFront::LeafItem { key: k };
        }
        let c = read_internal_child(raw, top.next_idx);
        if c.min_key.obj_id > MAX_REAL_INO {
            self.clear_eof();
            return CursorFront::Eof;
        }
        let c_end = if top.next_idx + 1 < top.cnt {
            Some(read_internal_child(raw, top.next_idx + 1).min_key)
        } else {
            top.end_key
        };
        CursorFront::Subtree {
            level: top.exp.expected_level - 1,
            block: c.child_block,
            min_key: c.min_key,
            end_key: c_end,
        }
    }

    fn current_leaf_val(&self) -> &[u8] {
        let Some(ref top) = self.stack[self.sp - 1] else {
            return &[];
        };
        let Some(ref guard) = top.guard else {
            return &[];
        };
        let (_, val) = read_leaf_slot(guard.as_bytes(), top.next_idx);
        val
    }

    fn skip_subtree(&mut self) {
        if self.sp == 0 {
            return;
        }
        let is_unopened_root = self.stack[self.sp - 1]
            .as_ref()
            .map_or(false, |t| t.guard.is_none());
        if is_unopened_root {
            self.clear_eof();
            return;
        }
        if let Some(ref mut top) = self.stack[self.sp - 1] {
            top.next_idx += 1;
        }
        self.normalize();
    }

    fn advance_leaf(&mut self) {
        if self.sp > 0 {
            if let Some(ref mut top) = self.stack[self.sp - 1] {
                top.next_idx += 1;
            }
            self.normalize();
        }
    }

    fn descend(
        &mut self,
        cache: &MetaCache,
        bdev: *mut bindings::block_device,
        ctx: &VerifyCtx,
    ) -> Result {
        self.normalize();
        if self.sp == 0 {
            return Ok(());
        }
        let unopened_root = self.stack[self.sp - 1]
            .as_ref()
            .map_or(false, |t| t.guard.is_none());
        if unopened_root {
            let exp = self.stack[self.sp - 1].as_ref().ok_or(EIO)?.exp;
            let guard = cache.read_verified_block(bdev, ctx, &exp)?;
            self.nodes_visited += 1;
            let cnt = node_item_count(guard.as_bytes());
            if let Some(ref mut top) = self.stack[self.sp - 1] {
                top.guard = Some(guard);
                top.cnt = cnt;
                top.next_idx = 0;
            }
            self.normalize();
            return Ok(());
        }
        if self.sp >= MAX_BTREE_HEIGHT as usize {
            return Err(EIO);
        }
        let (child_exp, child_min, child_end) = {
            let Some(ref mut top) = self.stack[self.sp - 1] else {
                return Err(EIO);
            };
            if top.exp.expected_level == 0 || top.next_idx >= top.cnt {
                return Err(EIO);
            }
            let Some(ref guard) = top.guard else {
                return Err(EIO);
            };
            let raw = guard.as_bytes();
            let c = read_internal_child(raw, top.next_idx);
            let c_end = if top.next_idx + 1 < top.cnt {
                Some(read_internal_child(raw, top.next_idx + 1).min_key)
            } else {
                top.end_key
            };
            let parent_gen = guard.generation();
            let c_exp = NodeExpectation {
                node_type: NODE_TYPE_META,
                expected_level: top.exp.expected_level - 1,
                expected_gen: Some(c.child_gen),
                max_parent_gen: parent_gen,
                self_block: c.child_block,
                key_lo: Some(c.min_key),
                key_hi: c_end,
            };
            top.next_idx += 1;
            (c_exp, c.min_key, c_end)
        };
        let guard = cache.read_verified_block(bdev, ctx, &child_exp)?;
        self.nodes_visited += 1;
        let cnt = node_item_count(guard.as_bytes());
        self.stack[self.sp] = Some(CursorLevel {
            exp: child_exp,
            guard: Some(guard),
            next_idx: 0,
            cnt,
            min_key: child_min,
            end_key: child_end,
        });
        self.sp += 1;
        self.normalize();
        Ok(())
    }

    fn seek_to(
        &mut self,
        cache: &MetaCache,
        bdev: *mut bindings::block_device,
        ctx: &VerifyCtx,
        target: BTreeKey,
    ) -> Result {
        if target.obj_id > MAX_REAL_INO {
            self.clear_eof();
            return Ok(());
        }
        while self.sp > 0 {
            self.normalize();
            if self.sp == 0 {
                break;
            }
            let top_end = self.stack[self.sp - 1].as_ref().and_then(|t| t.end_key);
            if let Some(ek) = top_end {
                if ek <= target {
                    self.sp -= 1;
                    self.stack[self.sp] = None;
                    continue;
                }
            }
            let unopened = self.stack[self.sp - 1]
                .as_ref()
                .map_or(false, |t| t.guard.is_none());
            if unopened {
                if target == BTreeKey::new(0, 0, 0) {
                    return Ok(());
                }
                self.descend(cache, bdev, ctx)?;
                continue;
            }
            let lvl = self.stack[self.sp - 1]
                .as_ref()
                .map_or(0, |t| t.exp.expected_level);
            if lvl == 0 {
                if let Some(ref mut top) = self.stack[self.sp - 1] {
                    if let Some(ref guard) = top.guard {
                        let raw = guard.as_bytes();
                        let pos = match leaf_binary_search(raw, top.cnt, target) {
                            Ok(i) | Err(i) => i,
                        };
                        if pos > top.next_idx {
                            top.next_idx = pos;
                        }
                    }
                }
                self.normalize();
                return Ok(());
            }
            let need_descend = {
                let Some(ref mut top) = self.stack[self.sp - 1] else {
                    break;
                };
                let Some(ref guard) = top.guard else {
                    break;
                };
                let raw = guard.as_bytes();
                let mut pos = internal_find_child_idx(raw, top.cnt, target);
                if pos < top.next_idx {
                    pos = top.next_idx;
                }
                if pos >= top.cnt {
                    top.next_idx = top.cnt;
                    false
                } else {
                    top.next_idx = pos;
                    let c = read_internal_child(raw, pos);
                    c.min_key < target
                }
            };
            if !need_descend {
                self.normalize();
                if self.sp > 0 {
                    return Ok(());
                }
            } else {
                self.descend(cache, bdev, ctx)?;
            }
        }
        Ok(())
    }
}

#[inline]
fn opt_end_lte_key(end: Option<BTreeKey>, k: BTreeKey) -> bool {
    match end {
        Some(ek) => ek <= k,
        None => false,
    }
}

#[inline]
fn opt_end_cmp_descend_a(end_a: Option<BTreeKey>, end_b: Option<BTreeKey>) -> bool {
    match (end_a, end_b) {
        (None, Some(_)) => true,
        (Some(a), Some(b)) => a >= b,
        (None, None) => true,
        (Some(_), None) => false,
    }
}

/// Read and verify just the root B+tree node generation (`child_gen` bound for snapshot diff).
pub fn read_tree_root_gen(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    root_block: u64,
    tree_height: u8,
    max_gen: u64,
) -> Result<u64> {
    if root_block == 0 || tree_height == 0 {
        return Ok(0);
    }
    let exp = NodeExpectation {
        node_type: NODE_TYPE_META,
        expected_level: tree_height - 1,
        expected_gen: None,
        max_parent_gen: max_gen,
        self_block: root_block,
        key_lo: None,
        key_hi: None,
    };
    let guard = cache.read_verified_block(bdev, ctx, &exp)?;
    Ok(guard.generation())
}

/// Paginated `O(changed_inodes * log N)` synchronized diff between optional `base` snapshot
/// `MetaTree` and `tgt` snapshot `MetaTree`, pruning identical physical CoW subtrees in O(1).
#[inline(never)]
pub fn diff_meta_trees_pruned(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    base: Option<(u64, u8, u64)>,
    tgt: (u64, u8, u64),
    resume_ino: u64,
    max_entries: usize,
) -> Result<SnapDiffResult> {
    let _nofs = NofsGuard::new();
    let mut entries: KVVec<SnapDiffEnt> = KVVec::new();
    if max_entries == 0 || resume_ino > MAX_REAL_INO {
        return Ok(SnapDiffResult {
            entries,
            next_resume_ino: resume_ino,
            has_more: false,
            nodes_visited: 0,
            nodes_pruned: 0,
        });
    }

    let mut cur_a = match base {
        Some((rb, th, mg)) => MetaDiffCursor::new(rb, th, mg),
        None => MetaDiffCursor::empty(),
    };
    let mut cur_b = MetaDiffCursor::new(tgt.0, tgt.1, tgt.2);
    if resume_ino > 0 {
        let sk = BTreeKey::new(resume_ino, 0, 0);
        cur_a.seek_to(cache, bdev, ctx, sk)?;
        cur_b.seek_to(cache, bdev, ctx, sk)?;
    }

    let mut nodes_pruned = 0u64;
    let mut next_resume_ino = 0u64;
    let mut has_more = false;

    loop {
        let fa = cur_a.peek();
        let fb = cur_b.peek();

        let record_diff: Option<(u64, u8)> = match (fa, fb) {
            (CursorFront::Eof, CursorFront::Eof) => break,
            (CursorFront::Eof, CursorFront::Subtree { .. }) => {
                cur_b.descend(cache, bdev, ctx)?;
                None
            }
            (CursorFront::Eof, CursorFront::LeafItem { key }) => Some((key.obj_id, SNAP_DIFF_ADDED)),
            (CursorFront::Subtree { .. }, CursorFront::Eof) => {
                cur_a.descend(cache, bdev, ctx)?;
                None
            }
            (CursorFront::LeafItem { key }, CursorFront::Eof) => {
                Some((key.obj_id, SNAP_DIFF_DELETED))
            }
            (CursorFront::LeafItem { key: ka }, CursorFront::LeafItem { key: kb }) => {
                if ka < kb {
                    let kind = if ka.item_type == META_ITEM_INODE {
                        SNAP_DIFF_DELETED
                    } else {
                        SNAP_DIFF_MODIFIED
                    };
                    Some((ka.obj_id, kind))
                } else if kb < ka {
                    let kind = if kb.item_type == META_ITEM_INODE {
                        SNAP_DIFF_ADDED
                    } else {
                        SNAP_DIFF_MODIFIED
                    };
                    Some((kb.obj_id, kind))
                } else if cur_a.current_leaf_val() != cur_b.current_leaf_val() {
                    Some((ka.obj_id, SNAP_DIFF_MODIFIED))
                } else {
                    cur_a.advance_leaf();
                    cur_b.advance_leaf();
                    None
                }
            }
            (CursorFront::Subtree { min_key, end_key, .. }, CursorFront::LeafItem { key: kb }) => {
                if opt_end_lte_key(end_key, kb) || kb >= min_key {
                    cur_a.descend(cache, bdev, ctx)?;
                    None
                } else {
                    let kind = if kb.item_type == META_ITEM_INODE {
                        SNAP_DIFF_ADDED
                    } else {
                        SNAP_DIFF_MODIFIED
                    };
                    Some((kb.obj_id, kind))
                }
            }
            (CursorFront::LeafItem { key: ka }, CursorFront::Subtree { min_key, end_key, .. }) => {
                if opt_end_lte_key(end_key, ka) || ka >= min_key {
                    cur_b.descend(cache, bdev, ctx)?;
                    None
                } else {
                    let kind = if ka.item_type == META_ITEM_INODE {
                        SNAP_DIFF_DELETED
                    } else {
                        SNAP_DIFF_MODIFIED
                    };
                    Some((ka.obj_id, kind))
                }
            }
            (
                CursorFront::Subtree {
                    level: la,
                    block: ba,
                    min_key: ma,
                    end_key: ea,
                },
                CursorFront::Subtree {
                    level: lb,
                    block: bb,
                    min_key: mb,
                    end_key: eb,
                },
            ) => {
                if la == lb && ba == bb {
                    cur_a.skip_subtree();
                    cur_b.skip_subtree();
                    nodes_pruned += 1;
                    None
                } else if opt_end_lte_key(ea, mb) {
                    cur_a.descend(cache, bdev, ctx)?;
                    None
                } else if opt_end_lte_key(eb, ma) {
                    cur_b.descend(cache, bdev, ctx)?;
                    None
                } else if la > lb {
                    cur_a.descend(cache, bdev, ctx)?;
                    None
                } else if lb > la {
                    cur_b.descend(cache, bdev, ctx)?;
                    None
                } else if ma < mb {
                    cur_a.descend(cache, bdev, ctx)?;
                    None
                } else if mb < ma {
                    cur_b.descend(cache, bdev, ctx)?;
                    None
                } else if ea == eb {
                    cur_a.descend(cache, bdev, ctx)?;
                    cur_b.descend(cache, bdev, ctx)?;
                    None
                } else if opt_end_cmp_descend_a(ea, eb) {
                    cur_a.descend(cache, bdev, ctx)?;
                    None
                } else {
                    cur_b.descend(cache, bdev, ctx)?;
                    None
                }
            }
        };

        if let Some((ino, kind)) = record_diff {
            if entries.len() >= max_entries {
                next_resume_ino = ino;
                has_more = true;
                break;
            }
            entries.push(SnapDiffEnt { ino, kind }, GFP_KERNEL)?;
            let next_k = BTreeKey::new(ino.saturating_add(1), 0, 0);
            cur_a.seek_to(cache, bdev, ctx, next_k)?;
            cur_b.seek_to(cache, bdev, ctx, next_k)?;
        }
    }

    Ok(SnapDiffResult {
        entries,
        next_resume_ino,
        has_more,
        nodes_visited: cur_a.nodes_visited + cur_b.nodes_visited,
        nodes_pruned,
    })
}

/// Paginated streaming of raw `MetaTree` items `[item_type, item_key, val_len, val]` for `ino`.
pub fn read_snapshot_meta_items(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    root_block: u64,
    tree_height: u8,
    max_gen: u64,
    ino: u64,
    resume_type: u8,
    resume_key: u64,
    max_bytes: usize,
) -> Result<(KVVec<u8>, bool, u8, u64)> {
    let _nofs = NofsGuard::new();
    let mut out: KVVec<u8> = KVVec::new();
    let mut has_more = false;
    let mut next_type = 0u8;
    let mut next_key = 0u64;
    let mut scan_err: Option<Error> = None;

    scan_range(
        cache,
        bdev,
        ctx,
        root_block,
        tree_height,
        NODE_TYPE_META,
        max_gen,
        BTreeKey::new(ino, resume_type, resume_key),
        BTreeKey::new(ino, u8::MAX, u64::MAX),
        |k, val| {
            let need = 13usize.saturating_add(val.len());
            if out.len().saturating_add(need) > max_bytes {
                if out.is_empty() {
                    scan_err = Some(EINVAL);
                    return Ok(false);
                }
                has_more = true;
                next_type = k.item_type;
                next_key = k.item_key;
                return Ok(false);
            }
            if out.push(k.item_type, GFP_KERNEL).is_err()
                || out.extend_from_slice(&k.item_key.to_le_bytes(), GFP_KERNEL).is_err()
                || out
                    .extend_from_slice(&(val.len() as u32).to_le_bytes(), GFP_KERNEL)
                    .is_err()
                || out.extend_from_slice(val, GFP_KERNEL).is_err()
            {
                scan_err = Some(ENOMEM);
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }
    Ok((out, has_more, next_type, next_key))
}
