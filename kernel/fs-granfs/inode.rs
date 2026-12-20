// SPDX-License-Identifier: GPL-2.0
//! In-kernel GRANFS inode metadata: inline small files (<= 3.5 KiB), L1-cache contiguous
//! extent list, FastDir, xattrs, and CoW snapshots.

use crate::btree::{ExtentBTree, ExtentBTreeIter, NodePool};
use crate::format::{
    nonzero_crc, BinReader, BinWriter, NofsGuard, Timestamp, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE,
};
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::prelude::*;

pub const DIRTY_ATTR: u32 = 1 << 0;
pub const DIRTY_INLINE: u32 = 1 << 1;
pub const DIRTY_EXTENTS: u32 = 1 << 2;
pub const DIRTY_CRCS: u32 = 1 << 3;
pub const DIRTY_DIR: u32 = 1 << 4;
pub const DIRTY_SYMLINK: u32 = 1 << 5;
pub const DIRTY_XATTR: u32 = 1 << 6;
pub const DIRTY_DELETED: u32 = 1 << 7;
pub const DIRTY_ORPHAN: u32 = 1 << 8;
pub const DIRTY_NEW: u32 = 1 << 9;
pub const DIRTY_VERITY: u32 = 1 << 10;
pub const DIRTY_HOT_PACK: u32 = 1 << 11;

/// Internal `fs_flags` bit (bit 24, unused by Linux `FS_*_FL`) persisted on top-level
/// `granfs.ephemeral` root directories so they remain empty ephemeral roots after crash/remount.
pub const INODE_F_EPHEMERAL: u32 = 1 << 24;
/// Linux `FS_VERITY_FL` (bit 20) persisted on verity-sealed regular files.
pub const INODE_F_VERITY: u32 = 0x0010_0000;

pub const EPHEM_DURABLE: u8 = 0;
pub const EPHEM_ROOT: u8 = 1;
pub const EPHEM_CHILD: u8 = 2;

/// Compact 40-byte extent descriptor stored in a contiguous sorted B-tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub logical_offset: u64,
    pub logical_len: u64,
    pub phys_block: u64,
    pub phys_blocks: u64,
    pub birth_gen: u64,
}

impl Extent {
    pub fn encode(&self, w: &mut BinWriter) -> Result {
        w.write_u64(self.logical_offset)?;
        w.write_u64(self.logical_len)?;
        w.write_u64(self.phys_block)?;
        w.write_u64(self.phys_blocks)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self> {
        Ok(Self {
            logical_offset: r.read_u64()?,
            logical_len: r.read_u64()?,
            phys_block: r.read_u64()?,
            phys_blocks: r.read_u64()?,
            birth_gen: 0,
        })
    }
}

/// O(log N) B-tree extent table with automatic contiguous merging and O(1) block count.
pub struct ExtentList {
    tree: ExtentBTree,
}

impl ExtentList {
    pub fn new() -> Self {
        Self {
            tree: ExtentBTree::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.tree.clear();
    }

    #[inline]
    pub fn iter(&self) -> ExtentBTreeIter<'_> {
        self.tree.iter()
    }

    #[inline]
    pub fn set_all_birth_gen(&mut self, birth_gen: u64) {
        self.tree.set_all_birth_gen(birth_gen);
    }

    #[inline]
    pub fn push_ordered(&mut self, ext: Extent) -> Result {
        let _ = self.tree.insert(ext)?;
        Ok(())
    }

    pub fn clone_list(&self) -> Result<Self> {
        Ok(Self {
            tree: self.tree.clone_tree()?,
        })
    }

    /// Find extent covering `pos`.
    #[inline]
    pub fn find_covering(&self, pos: u64) -> Option<(usize, Extent)> {
        let ext = self.tree.find_le(pos)?;
        if pos >= ext.logical_offset && pos < ext.logical_offset + ext.logical_len {
            Some((0, ext))
        } else {
            None
        }
    }

    /// Return the next extent starting at or after `pos` (for hole lengths & SEEK_DATA).
    #[inline]
    pub fn next_extent_after(&self, pos: u64) -> Option<Extent> {
        self.tree.find_ge(pos)
    }

    #[inline]
    pub fn total_phys_blocks(&self) -> u64 {
        self.tree.total_phys_blocks()
    }

    fn count_overlapping(&self, range_start: u64, range_end: u64) -> usize {
        if range_start >= range_end {
            return 0;
        }
        let mut cnt = 0usize;
        let mut cur = range_start;
        if let Some(ext) = self.tree.find_le(range_start) {
            let ext_e = ext.logical_offset + ext.logical_len;
            if ext_e > range_start && ext.logical_offset < range_end {
                cnt += 1;
                cur = ext_e;
            }
        }
        while cur < range_end {
            let Some(ext) = self.tree.find_ge(cur) else {
                break;
            };
            if ext.logical_offset >= range_end {
                break;
            }
            cnt += 1;
            cur = ext.logical_offset + ext.logical_len;
        }
        cnt
    }

    fn next_overlapping(&self, range_start: u64, range_end: u64) -> Option<Extent> {
        if range_start >= range_end {
            return None;
        }
        if let Some(ext) = self.tree.find_le(range_start) {
            let ext_e = ext.logical_offset + ext.logical_len;
            if ext_e > range_start && ext.logical_offset < range_end {
                return Some(ext);
            }
        }
        let ext = self.tree.find_ge(range_start)?;
        if ext.logical_offset < range_end {
            Some(ext)
        } else {
            None
        }
    }

    /// Splice `[range_start .. range_end)` out of the list (collecting overwritten
    /// `(phys_block, count, birth_gen)` runs into `freed_out` for H1 deferred reclamation)
    /// and optionally insert `new_ext`.
    pub fn splice_range_collect(
        &mut self,
        range_start: u64,
        range_end: u64,
        new_ext: Option<Extent>,
        mut freed_out: Option<&mut KVec<(u64, u64, u64)>>,
    ) -> Result {
        let _nofs = NofsGuard::new();
        // Pre-reserve freed_out & B-tree NodePool BEFORE mutating so ENOMEM cannot happen mid-splice.
        if let Some(ref mut out) = freed_out {
            let overlaps = self.count_overlapping(range_start, range_end);
            if overlaps > 0 {
                out.reserve(overlaps, GFP_KERNEL)?;
            }
        }
        let mut pool = NodePool::new();
        pool.reserve(self.tree.height().saturating_add(2).saturating_mul(3))?;

        while let Some(ext) = self.next_overlapping(range_start, range_end) {
            let ext_s = ext.logical_offset;
            let ext_e = ext_s + ext.logical_len;

            let ov_s = range_start.max(ext_s);
            let ov_e = range_end.min(ext_e);
            if let Some(ref mut out) = freed_out {
                if ov_e > ov_s {
                    let skip_blks = (ov_s - ext_s) / BLOCK_SIZE_U64;
                    let ov_blks = (ov_e - ov_s + BLOCK_SIZE_U64 - 1) / BLOCK_SIZE_U64;
                    let clamped = ov_blks.min(ext.phys_blocks.saturating_sub(skip_blks));
                    if clamped > 0 {
                        out.push((ext.phys_block + skip_blks, clamped, ext.birth_gen), GFP_KERNEL)?;
                    }
                }
            }

            let _ = self.tree.remove(ext_s);

            if range_start > ext_s {
                let left_len = range_start - ext_s;
                let left_blks = left_len / BLOCK_SIZE_U64;
                if left_blks > 0 {
                    self.insert_merged_with_pool(
                        Extent {
                            logical_offset: ext_s,
                            logical_len: left_blks * BLOCK_SIZE_U64,
                            phys_block: ext.phys_block,
                            phys_blocks: left_blks,
                            birth_gen: ext.birth_gen,
                        },
                        &mut pool,
                    )?;
                }
            }

            if range_end < ext_e {
                let skip_blks = (range_end - ext_s) / BLOCK_SIZE_U64;
                let right_blks = ext.phys_blocks.saturating_sub(skip_blks);
                if right_blks > 0 {
                    self.insert_merged_with_pool(
                        Extent {
                            logical_offset: range_end,
                            logical_len: right_blks * BLOCK_SIZE_U64,
                            phys_block: ext.phys_block + skip_blks,
                            phys_blocks: right_blks,
                            birth_gen: ext.birth_gen,
                        },
                        &mut pool,
                    )?;
                }
            }
        }

        if let Some(ext) = new_ext {
            self.insert_merged_with_pool(ext, &mut pool)?;
        }
        Ok(())
    }

    #[inline]
    pub fn splice_range(
        &mut self,
        range_start: u64,
        range_end: u64,
        new_ext: Option<Extent>,
    ) -> Result {
        self.splice_range_collect(range_start, range_end, new_ext, None)
    }

    pub fn insert_merged(&mut self, ext: Extent) -> Result {
        let _nofs = NofsGuard::new();
        let mut pool = NodePool::new();
        pool.reserve(self.tree.height().saturating_add(2))?;
        self.insert_merged_with_pool(ext, &mut pool)
    }

    fn insert_merged_with_pool(&mut self, ext: Extent, pool: &mut NodePool) -> Result {
        if let Some(prev) = self.tree.find_le(ext.logical_offset) {
            if prev.logical_offset < ext.logical_offset
                && prev.logical_offset + prev.logical_len == ext.logical_offset
                && prev.phys_block + prev.phys_blocks == ext.phys_block
                && prev.birth_gen == ext.birth_gen
            {
                let prev_off = prev.logical_offset;
                if let Some(prev_mut) = self.tree.get_mut(prev_off) {
                    prev_mut.logical_len += ext.logical_len;
                    prev_mut.phys_blocks += ext.phys_blocks;
                }
                self.tree.adjust_total_blocks(ext.phys_blocks, 0);

                if let Some(next) = self.tree.find_gt(prev_off) {
                    let merged_end = prev.logical_offset + prev.logical_len + ext.logical_len;
                    let merged_phys_end = prev.phys_block + prev.phys_blocks + ext.phys_blocks;
                    if merged_end == next.logical_offset
                        && merged_phys_end == next.phys_block
                        && prev.birth_gen == next.birth_gen
                    {
                        let next_off = next.logical_offset;
                        if let Some(removed_next) = self.tree.remove(next_off) {
                            if let Some(prev_mut) = self.tree.get_mut(prev_off) {
                                prev_mut.logical_len += removed_next.logical_len;
                                prev_mut.phys_blocks += removed_next.phys_blocks;
                            }
                            self.tree.adjust_total_blocks(removed_next.phys_blocks, 0);
                        }
                    }
                }
                return Ok(());
            }
        }

        if let Some(next) = self.tree.find_gt(ext.logical_offset) {
            if ext.logical_offset + ext.logical_len == next.logical_offset
                && ext.phys_block + ext.phys_blocks == next.phys_block
                && ext.birth_gen == next.birth_gen
            {
                let next_off = next.logical_offset;
                if let Some(removed_next) = self.tree.remove(next_off) {
                    let merged = Extent {
                        logical_offset: ext.logical_offset,
                        logical_len: ext.logical_len + removed_next.logical_len,
                        phys_block: ext.phys_block,
                        phys_blocks: ext.phys_blocks + removed_next.phys_blocks,
                        birth_gen: ext.birth_gen,
                    };
                    let _ = self.tree.insert_with_pool(merged, pool)?;
                    return Ok(());
                }
            }
        }

        let _ = self.tree.insert_with_pool(ext, pool)?;
        Ok(())
    }
}

#[inline]
pub fn fnv1a_hash(name: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub struct DirSlot {
    pub hash: u64,
    pub name: KVec<u8>,
    pub ino: u64,
    pub d_type: u8,
    pub dir_seq: u64,
}

pub enum DirDelta {
    Insert {
        hash: u64,
        name: KVec<u8>,
        child_ino: u64,
        d_type: u8,
        dir_seq: u64,
    },
    Remove {
        hash: u64,
        name: KVec<u8>,
        dir_seq: u64,
    },
}

const DIR_HASH_EMPTY: u32 = u32::MAX;
const DIR_HASH_TOMB: u32 = u32::MAX - 1;

/// Fast directory with:
/// - Contiguous `slots` array for 17M+ entries/s cache-linear `readdir` with stable offsets
/// - O(1) open-addressed FNV-1a hash index (`index`) for sub-microsecond `lookup`/`insert`/`remove`!
pub struct FastDir {
    pub slots: KVVec<Option<DirSlot>>,
    pub free_slots: KVVec<usize>,
    pub count: usize,
    pub next_seq: u64,
    index: KVVec<u32>,
    index_used: usize,
}

impl FastDir {
    pub fn new() -> Self {
        Self {
            slots: KVVec::new(),
            free_slots: KVVec::new(),
            count: 0,
            next_seq: 0,
            index: KVVec::new(),
            index_used: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn rebuild_index(&mut self, new_cap: usize) -> Result {
        let cap = new_cap.next_power_of_two().max(16);
        let mut tbl = KVVec::with_capacity(cap, GFP_KERNEL)?;
        tbl.resize(cap, DIR_HASH_EMPTY, GFP_KERNEL)?;
        let mask = cap - 1;
        let mut used = 0usize;
        for (slot_idx, slot) in self.slots.iter().enumerate() {
            if let Some(ent) = slot {
                let mut b = (ent.hash as usize) & mask;
                while tbl[b] != DIR_HASH_EMPTY {
                    b = (b + 1) & mask;
                }
                tbl[b] = slot_idx as u32;
                used += 1;
            }
        }
        self.index = tbl;
        self.index_used = used;
        Ok(())
    }

    #[inline]
    fn find_slot_with_hash(&self, name: &[u8], h: u64) -> Option<(usize, usize)> {
        if self.index.is_empty() {
            for (idx, slot) in self.slots.iter().enumerate() {
                if let Some(ent) = slot {
                    if ent.hash == h && ent.name.as_slice() == name {
                        return Some((idx, usize::MAX));
                    }
                }
            }
            return None;
        }
        let mask = self.index.len() - 1;
        let mut b = (h as usize) & mask;
        loop {
            let v = self.index[b];
            if v == DIR_HASH_EMPTY {
                return None;
            }
            if v != DIR_HASH_TOMB {
                let idx = v as usize;
                if let Some(ent) = &self.slots[idx] {
                    if ent.hash == h && ent.name.as_slice() == name {
                        return Some((idx, b));
                    }
                }
            }
            b = (b + 1) & mask;
        }
    }

    pub fn lookup(&self, name: &[u8]) -> Option<u64> {
        let h = fnv1a_hash(name);
        let (idx, _) = self.find_slot_with_hash(name, h)?;
        self.slots[idx].as_ref().map(|e| e.ino)
    }

    pub fn lookup_with_dtype(&self, name: &[u8]) -> Option<(u64, u8)> {
        let h = fnv1a_hash(name);
        let (idx, _) = self.find_slot_with_hash(name, h)?;
        self.slots[idx].as_ref().map(|e| (e.ino, e.d_type))
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_slots.clear();
        self.count = 0;
        self.next_seq = 0;
        self.index.clear();
        self.index_used = 0;
    }

    pub fn lookup_seq(&self, name: &[u8]) -> Option<u64> {
        let h = fnv1a_hash(name);
        let (idx, _) = self.find_slot_with_hash(name, h)?;
        self.slots[idx].as_ref().map(|e| e.dir_seq)
    }

    pub fn insert(&mut self, name: &[u8], ino: u64, d_type: u8) -> Result<Option<u64>> {
        let seq = self.next_seq;
        let res = self.insert_with_seq(name, ino, d_type, seq)?;
        if res.is_none() {
            self.next_seq = self.next_seq.saturating_add(1);
        }
        Ok(res)
    }

    pub fn insert_with_seq(
        &mut self,
        name: &[u8],
        ino: u64,
        d_type: u8,
        dir_seq: u64,
    ) -> Result<Option<u64>> {
        let h = fnv1a_hash(name);
        if let Some((idx, _)) = self.find_slot_with_hash(name, h) {
            if let Some(ent) = &mut self.slots[idx] {
                let old = ent.ino;
                ent.ino = ino;
                ent.d_type = d_type;
                ent.dir_seq = dir_seq;
                self.next_seq = self.next_seq.max(dir_seq.saturating_add(1));
                return Ok(Some(old));
            }
        }
        self.next_seq = self.next_seq.max(dir_seq.saturating_add(1));

        let mut owned = KVec::with_capacity(name.len(), GFP_KERNEL)?;
        owned.extend_from_slice(name, GFP_KERNEL)?;
        let entry = DirSlot {
            hash: h,
            name: owned,
            ino,
            d_type,
            dir_seq,
        };
        let slot_idx = if let Some(idx) = self.free_slots.pop() {
            self.slots[idx] = Some(entry);
            idx
        } else {
            let idx = self.slots.len();
            self.slots.push(Some(entry), GFP_KERNEL)?;
            idx
        };
        self.count += 1;

        // Upgrade to O(1) hash index once dir has > 8 entries, and keep load factor <= 60%.
        if self.index.is_empty() {
            if self.count > 8 {
                self.rebuild_index(32)?;
            }
        } else {
            if (self.index_used + 1) * 10 >= self.index.len() * 6 {
                let target = (self.count * 2).max(self.index.len() * 2);
                self.rebuild_index(target)?;
            } else {
                let mask = self.index.len() - 1;
                let mut b = (h as usize) & mask;
                loop {
                    let v = self.index[b];
                    if v == DIR_HASH_EMPTY {
                        self.index[b] = slot_idx as u32;
                        self.index_used += 1;
                        break;
                    }
                    if v == DIR_HASH_TOMB {
                        self.index[b] = slot_idx as u32;
                        break;
                    }
                    b = (b + 1) & mask;
                }
            }
        }
        Ok(None)
    }

    pub fn remove_with_seq(&mut self, name: &[u8]) -> Option<(u64, u64)> {
        let h = fnv1a_hash(name);
        let (idx, bucket) = self.find_slot_with_hash(name, h)?;
        let (ino, seq) = {
            let ent = self.slots[idx].as_ref()?;
            (ent.ino, ent.dir_seq)
        };
        self.slots[idx] = None;
        let _ = self.free_slots.push(idx, GFP_KERNEL);
        self.count = self.count.saturating_sub(1);
        if bucket != usize::MAX && bucket < self.index.len() {
            self.index[bucket] = DIR_HASH_TOMB;
        }
        Some((ino, seq))
    }

    pub fn remove(&mut self, name: &[u8]) -> Option<u64> {
        self.remove_with_seq(name).map(|(ino, _)| ino)
    }

    pub fn clone_dir(&self) -> Result<Self> {
        let mut d = Self::new();
        for slot in self.slots.iter() {
            if let Some(ent) = slot {
                d.insert(ent.name.as_slice(), ent.ino, ent.d_type)?;
            }
        }
        Ok(d)
    }
}

pub struct XattrItem {
    pub name: KVec<u8>,
    pub value: KVec<u8>,
}

/// Strictly validate a decoded physical extent against `[data_start, total_blocks)`.
#[inline]
pub fn validate_extent(ext: &Extent, data_start: u64, total_blocks: u64) -> Result {
    if ext.phys_blocks == 0 || ext.logical_len == 0 {
        return Err(EINVAL);
    }
    if (ext.logical_offset & (BLOCK_SIZE_U64 - 1)) != 0 {
        return Err(EINVAL);
    }
    let expected_len = ext.phys_blocks.checked_mul(BLOCK_SIZE_U64).ok_or(EINVAL)?;
    if ext.logical_len != expected_len {
        return Err(EINVAL);
    }
    if ext.logical_offset.checked_add(ext.logical_len).is_none() {
        return Err(EINVAL);
    }
    if ext.phys_block < data_start {
        return Err(EINVAL);
    }
    let phys_end = ext.phys_block.checked_add(ext.phys_blocks).ok_or(EINVAL)?;
    if phys_end > total_blocks {
        return Err(EINVAL);
    }
    Ok(())
}

pub const CRC_CHUNK_BLKS: usize = 1024;

/// Sparse chunked per-4 KiB logical block CRC32C map (O(populated 4 MiB windows) RAM, handles 8 EiB offsets).
pub struct BlockCrcMap {
    chunks: KVVec<(u64, KBox<[u32; CRC_CHUNK_BLKS]>)>,
}

impl BlockCrcMap {
    pub fn new() -> Self {
        Self { chunks: KVVec::new() }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.chunks.clear();
    }

    pub fn max_blk_end(&self) -> u64 {
        for &(cid, ref arr) in self.chunks.iter().rev() {
            for i in (0..CRC_CHUNK_BLKS).rev() {
                if arr[i] != 0 {
                    return cid * (CRC_CHUNK_BLKS as u64) + (i as u64) + 1;
                }
            }
        }
        0
    }

    #[inline]
    pub fn get(&self, blk_idx: u64) -> Option<u32> {
        let cid = blk_idx / (CRC_CHUNK_BLKS as u64);
        let off = (blk_idx % (CRC_CHUNK_BLKS as u64)) as usize;
        let idx = self.chunks.binary_search_by_key(&cid, |&(k, _)| k).ok()?;
        let v = self.chunks[idx].1[off];
        if v == 0 {
            None
        } else {
            Some(v)
        }
    }

    fn get_or_alloc_chunk(&mut self, cid: u64) -> Result<&mut [u32; CRC_CHUNK_BLKS]> {
        let _nofs = NofsGuard::new();
        match self.chunks.binary_search_by_key(&cid, |&(k, _)| k) {
            Ok(pos) => Ok(&mut *self.chunks[pos].1),
            Err(pos) => {
                let boxed = KBox::new([0u32; CRC_CHUNK_BLKS], GFP_KERNEL)?;
                self.chunks.push((cid, boxed), GFP_KERNEL)?;
                let mut i = self.chunks.len() - 1;
                while i > pos {
                    self.chunks.as_mut_slice().swap(i, i - 1);
                    i -= 1;
                }
                Ok(&mut *self.chunks[pos].1)
            }
        }
    }

    #[inline]
    pub fn set(&mut self, blk_idx: u64, crc: u32) -> Result {
        let cid = blk_idx / (CRC_CHUNK_BLKS as u64);
        let off = (blk_idx % (CRC_CHUNK_BLKS as u64)) as usize;
        let arr = self.get_or_alloc_chunk(cid)?;
        arr[off] = nonzero_crc(crc);
        Ok(())
    }

    pub fn set_range(&mut self, start_blk: u64, crcs: &[u32]) -> Result {
        let mut idx = 0usize;
        while idx < crcs.len() {
            let b = start_blk.checked_add(idx as u64).ok_or(EINVAL)?;
            let cid = b / (CRC_CHUNK_BLKS as u64);
            let off = (b % (CRC_CHUNK_BLKS as u64)) as usize;
            let take = (CRC_CHUNK_BLKS - off).min(crcs.len() - idx);
            let any_nz = crcs[idx..idx + take].iter().any(|&v| v != 0);
            if any_nz || self.chunks.binary_search_by_key(&cid, |&(k, _)| k).is_ok() {
                let arr = self.get_or_alloc_chunk(cid)?;
                arr[off..off + take].copy_from_slice(&crcs[idx..idx + take]);
            }
            idx += take;
        }
        Ok(())
    }

    pub fn clear_range(&mut self, start_blk: u64, count: u64) {
        let end_blk = start_blk.saturating_add(count);
        if end_blk <= start_blk || self.chunks.is_empty() {
            return;
        }
        let s_cid = start_blk / (CRC_CHUNK_BLKS as u64);
        let e_cid = (end_blk - 1) / (CRC_CHUNK_BLKS as u64);
        let mut i = match self.chunks.binary_search_by_key(&s_cid, |&(k, _)| k) {
            Ok(p) | Err(p) => p,
        };
        while i < self.chunks.len() {
            let cid = self.chunks[i].0;
            if cid > e_cid {
                break;
            }
            let c_start = cid * (CRC_CHUNK_BLKS as u64);
            let s_off = start_blk.saturating_sub(c_start) as usize;
            let e_off = (end_blk - c_start).min(CRC_CHUNK_BLKS as u64) as usize;
            self.chunks[i].1[s_off..e_off].fill(0);
            if self.chunks[i].1.iter().all(|&v| v == 0) {
                let _ = self.chunks.remove(i);
            } else {
                i += 1;
            }
        }
    }

    pub fn truncate_from(&mut self, keep_blks: u64) {
        if keep_blks == 0 {
            self.chunks.clear();
            return;
        }
        let keep_cid = keep_blks / (CRC_CHUNK_BLKS as u64);
        let keep_off = (keep_blks % (CRC_CHUNK_BLKS as u64)) as usize;
        let mut i = match self.chunks.binary_search_by_key(&keep_cid, |&(k, _)| k) {
            Ok(p) | Err(p) => p,
        };
        while i < self.chunks.len() {
            if self.chunks[i].0 == keep_cid && keep_off > 0 {
                self.chunks[i].1[keep_off..].fill(0);
                if self.chunks[i].1.iter().all(|&v| v == 0) {
                    let _ = self.chunks.remove(i);
                } else {
                    i += 1;
                }
            } else {
                self.chunks.truncate(i);
                break;
            }
        }
    }

    pub fn copy_window(&self, start_blk: u64, out: &mut [u32]) -> usize {
        if out.is_empty() || self.chunks.is_empty() {
            return 0;
        }
        out.fill(0);
        let end_blk = start_blk.saturating_add(out.len() as u64);
        let s_cid = start_blk / (CRC_CHUNK_BLKS as u64);
        let e_cid = (end_blk.saturating_sub(1)) / (CRC_CHUNK_BLKS as u64);
        let mut i = match self.chunks.binary_search_by_key(&s_cid, |&(k, _)| k) {
            Ok(p) | Err(p) => p,
        };
        while i < self.chunks.len() {
            let cid = self.chunks[i].0;
            if cid > e_cid {
                break;
            }
            let c_start = cid * (CRC_CHUNK_BLKS as u64);
            let s_off = start_blk.saturating_sub(c_start) as usize;
            let e_off = (end_blk - c_start).min(CRC_CHUNK_BLKS as u64) as usize;
            let dst_off = (c_start + (s_off as u64) - start_blk) as usize;
            let cnt = e_off - s_off;
            out[dst_off..dst_off + cnt].copy_from_slice(&self.chunks[i].1[s_off..e_off]);
            i += 1;
        }
        out.len()
    }

    pub fn append_disk_cids(&self, out: &mut KVec<u64>) -> Result {
        for &(cid, ref arr) in self.chunks.iter() {
            for sub in 0..4usize {
                let s = sub * 256;
                if arr[s..s + 256].iter().any(|&v| v != 0) {
                    out.push(cid * 4 + (sub as u64), GFP_KERNEL)?;
                }
            }
        }
        Ok(())
    }

    pub fn collect_runs(
        &self,
        in_start_blk: u64,
        n_blks: u64,
        out_start_blk: u64,
        runs: &mut KVVec<(u64, KVec<u32>)>,
    ) -> Result {
        if n_blks == 0 || self.chunks.is_empty() {
            return Ok(());
        }
        let in_end_blk = in_start_blk.saturating_add(n_blks);
        let s_cid = in_start_blk / (CRC_CHUNK_BLKS as u64);
        let e_cid = (in_end_blk - 1) / (CRC_CHUNK_BLKS as u64);
        let mut i = match self.chunks.binary_search_by_key(&s_cid, |&(k, _)| k) {
            Ok(p) | Err(p) => p,
        };
        while i < self.chunks.len() {
            let cid = self.chunks[i].0;
            if cid > e_cid {
                break;
            }
            let c_start = cid * (CRC_CHUNK_BLKS as u64);
            let s_off = in_start_blk.saturating_sub(c_start) as usize;
            let e_off = (in_end_blk - c_start).min(CRC_CHUNK_BLKS as u64) as usize;
            let slice = &self.chunks[i].1[s_off..e_off];
            if slice.iter().any(|&v| v != 0) {
                let mut v = KVec::with_capacity(slice.len(), GFP_KERNEL)?;
                v.extend_from_slice(slice, GFP_KERNEL)?;
                let dst_blk = out_start_blk + (c_start + (s_off as u64) - in_start_blk);
                runs.push((dst_blk, v), GFP_KERNEL)?;
            }
            i += 1;
        }
        Ok(())
    }
}

pub struct InodeMeta {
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
    pub is_inline: bool,
    pub inline_data: KVec<u8>,
    pub extents: ExtentList,
    /// Sparse per-4 KiB logical block hardware CRC32C map (0 = unset/hole; non-zero = `nonzero_crc(crc)`).
    pub block_crcs: BlockCrcMap,
    pub dir: FastDir,
    pub dir_deltas: KVVec<DirDelta>,
    pub dir_entry_count: u64,
    pub dirty_crc_chunks: KVec<u64>,
    pub crc_dirty_all: bool,
    pub symlink: KVec<u8>,
    pub xattrs: KVec<XattrItem>,
    pub verity_root: Option<crate::ondisk_btree::MetaVerityRootItem>,
    pub verity_extents: ExtentList,
    pub hot_pack: Option<crate::ondisk_btree::MetaHotPackItem>,
}

impl InodeMeta {
    #[inline]
    pub fn set_block_crc(&mut self, blk_idx: u64, crc: u32) -> Result {
        self.block_crcs.set(blk_idx, crc)
    }

    #[inline]
    pub fn set_block_crc_range(&mut self, start_blk: u64, crcs: &[u32]) -> Result {
        self.block_crcs.set_range(start_blk, crcs)
    }

    #[inline]
    pub fn get_block_crc(&self, blk_idx: u64) -> Option<u32> {
        self.block_crcs.get(blk_idx)
    }

    #[inline]
    pub fn truncate_block_crcs(&mut self, new_size: u64) {
        let keep = bytes_to_blocks(new_size);
        self.block_crcs.truncate_from(keep);
    }

    #[inline]
    pub fn clear_block_crc_range(&mut self, start_blk: u64, count: u64) {
        self.block_crcs.clear_range(start_blk, count);
    }
}

/// Pending CoW extent allocated for a synchronous `O_DIRECT` write (committed on `dio_end_io`).
#[derive(Clone, Copy)]
pub struct PendingDioExtent {
    pub logical_offset: u64,
    pub logical_len: u64,
    pub phys_block: u64,
    pub phys_blocks: u64,
}

/// Core refcounted in-kernel GRANFS inode payload (`inode->i_private` & `GranfsSb` table).
pub struct GranfsInode {
    pub ino: u64,
    pub refcount: AtomicU32,
    pub dirty_flags: AtomicU32,
    pub dirty_listed: AtomicBool,
    pub dirty_seq: AtomicU64,
    pub dir_loaded: AtomicBool,
    pub xattrs_loaded: AtomicBool,
    pub crcs_loaded: AtomicBool,
    pub is_inline_atomic: AtomicBool,
    pub has_shared_extents: AtomicBool,
    pub pending_alloc_blks: AtomicU64,
    pub pending_new_blks: AtomicU64,
    pub times_dirty: AtomicBool,
    pub ephemeral_state: AtomicU8,
    pub is_verity: AtomicBool,
    pub has_hot_pack: AtomicBool,
    pub tx_id: AtomicU64,
    pub is_tx_root: AtomicBool,
    pub tx_gen: AtomicU64,
    lock: UnsafeCell<bindings::rw_semaphore>,
    meta: UnsafeCell<InodeMeta>,
}

unsafe impl Send for GranfsInode {}
unsafe impl Sync for GranfsInode {}

impl GranfsInode {
    pub fn new(ino: u64, mode: u32, uid: u32, gid: u32, nlink: u32) -> Result<*mut Self> {
        Self::new_with_rdev(ino, mode, uid, gid, nlink, 0)
    }

    pub fn new_with_rdev(
        ino: u64,
        mode: u32,
        uid: u32,
        gid: u32,
        nlink: u32,
        rdev: u32,
    ) -> Result<*mut Self> {
        let now = Timestamp::now();
        let is_reg = (mode & (bindings::S_IFMT as u32)) == (bindings::S_IFREG as u32);
        let node = KBox::new(
            Self {
                ino,
                refcount: AtomicU32::new(1),
                dirty_flags: AtomicU32::new(0),
                dirty_listed: AtomicBool::new(false),
                dirty_seq: AtomicU64::new(0),
                dir_loaded: AtomicBool::new(true),
                xattrs_loaded: AtomicBool::new(true),
                crcs_loaded: AtomicBool::new(true),
                is_inline_atomic: AtomicBool::new(is_reg),
                has_shared_extents: AtomicBool::new(false),
                pending_alloc_blks: AtomicU64::new(0),
                pending_new_blks: AtomicU64::new(0),
                times_dirty: AtomicBool::new(false),
                ephemeral_state: AtomicU8::new(EPHEM_DURABLE),
                is_verity: AtomicBool::new(false),
                has_hot_pack: AtomicBool::new(false),
                tx_id: AtomicU64::new(0),
                is_tx_root: AtomicBool::new(false),
                tx_gen: AtomicU64::new(0),
                lock: UnsafeCell::new(unsafe { core::mem::zeroed() }),
                meta: UnsafeCell::new(InodeMeta {
                    mode,
                    uid,
                    gid,
                    nlink,
                    rdev,
                    fs_flags: 0,
                    size: 0,
                    atime: now,
                    mtime: now,
                    ctime: now,
                    is_inline: is_reg,
                    inline_data: KVec::new(),
                    extents: ExtentList::new(),
                    block_crcs: BlockCrcMap::new(),
                    dir: FastDir::new(),
                    dir_deltas: KVVec::new(),
                    dir_entry_count: 0,
                    dirty_crc_chunks: KVec::new(),
                    crc_dirty_all: false,
                    symlink: KVec::new(),
                    xattrs: KVec::new(),
                    verity_root: None,
                    verity_extents: ExtentList::new(),
                    hot_pack: None,
                }),
            },
            GFP_KERNEL,
        )?;
        let ptr = KBox::into_raw(node);
        unsafe {
            bindings::granfs_rwsem_init_class((*ptr).lock.get(), 3);
        }
        Ok(ptr)
    }

    #[inline]
    pub fn inc_ref(&self) {
        self.refcount.fetch_add(1, Ordering::Relaxed);
    }

    /// Decrement refcount and free `GranfsInode` when last reference drops.
    pub unsafe fn dec_ref(ptr: *mut Self) {
        if ptr.is_null() {
            return;
        }
        if unsafe { (*ptr).refcount.fetch_sub(1, Ordering::AcqRel) } == 1 {
            drop(unsafe { KBox::from_raw(ptr) });
        }
    }

    #[inline]
    pub fn is_tx_staged(&self) -> bool {
        self.tx_id.load(Ordering::Acquire) != 0
    }

    #[inline]
    pub fn read<R>(&self, f: impl FnOnce(&InodeMeta) -> R) -> R {
        unsafe {
            bindings::granfs_rwsem_down_read(self.lock.get());
            let r = f(&*self.meta.get());
            bindings::granfs_rwsem_up_read(self.lock.get());
            r
        }
    }

    #[inline]
    pub fn write<R>(&self, f: impl FnOnce(&mut InodeMeta) -> R) -> R {
        unsafe {
            bindings::granfs_rwsem_down_write(self.lock.get());
            let r = f(&mut *self.meta.get());
            bindings::granfs_rwsem_up_write(self.lock.get());
            r
        }
    }

    #[inline]
    pub fn is_ephemeral(&self) -> bool {
        self.ephemeral_state.load(Ordering::Acquire) != EPHEM_DURABLE
    }

    #[inline]
    pub fn is_ephemeral_root(&self) -> bool {
        self.ephemeral_state.load(Ordering::Acquire) == EPHEM_ROOT
    }

    #[inline]
    pub fn is_ephemeral_child(&self) -> bool {
        self.ephemeral_state.load(Ordering::Acquire) == EPHEM_CHILD
    }

    #[inline]
    pub fn mode_to_dtype(mode: u32) -> u8 {
        match mode & (bindings::S_IFMT as u32) {
            x if x == bindings::S_IFREG as u32 => bindings::DT_REG as u8,
            x if x == bindings::S_IFDIR as u32 => bindings::DT_DIR as u8,
            x if x == bindings::S_IFLNK as u32 => bindings::DT_LNK as u8,
            x if x == bindings::S_IFIFO as u32 => bindings::DT_FIFO as u8,
            x if x == bindings::S_IFCHR as u32 => bindings::DT_CHR as u8,
            x if x == bindings::S_IFBLK as u32 => bindings::DT_BLK as u8,
            x if x == bindings::S_IFSOCK as u32 => bindings::DT_SOCK as u8,
            _ => bindings::DT_UNKNOWN as u8,
        }
    }
}

/// Lightweight O(1) CoW snapshot descriptor backed by an immutable `MetaTree` root.
pub struct SnapDescriptor {
    pub id: u64,
    pub created_ts: Timestamp,
    pub meta_root_block: u64,
    pub meta_tree_height: u8,
    pub name: KVec<u8>,
}

/// Convert byte length to 4 KiB blocks rounding up.
#[inline]
pub fn bytes_to_blocks(bytes: u64) -> u64 {
    (bytes + BLOCK_SIZE_U64 - 1) / BLOCK_SIZE_U64
}

#[inline]
pub fn stat_blocks_from_meta(m: &InodeMeta) -> u64 {
    if m.is_inline {
        if m.inline_data.is_empty() {
            0
        } else {
            ((m.inline_data.len() + 511) / 512) as u64
        }
    } else {
        m.extents.total_phys_blocks() * ((BLOCK_SIZE_USIZE / 512) as u64)
    }
}
