//! v3 formatting (`mkfs_v3_with_blocks`), offline grow (`resize_offline_v3`),
//! and crash-safe 5-pass offline checker/scrubber/repair (`fsck_v3_volume`).

use crate::btree_v3::{
    ALLOC_ITEM_AG_DESC, ALLOC_ITEM_FREE_RUN, ALLOC_ITEM_SHARED_REF, AllocAgDescItem,
    AllocSharedRefItem, BTreeKey, BTreeOp, INODE_FLAG_HAS_CRCS, INODE_FLAG_HAS_HOT_PACK,
    INODE_FLAG_HAS_VERITY, INODE_FLAG_HAS_XATTRS, INODE_FLAG_INLINE, META_ITEM_BLOCK_CRC,
    META_ITEM_DIR_HASH, META_ITEM_DIR_INDEX, META_ITEM_EXTENT, META_ITEM_HOT_PACK,
    META_ITEM_INLINE_DATA, META_ITEM_INODE, META_ITEM_ORPHAN, META_ITEM_SYMLINK_CHUNK,
    META_ITEM_VERITY_EXTENT, META_ITEM_VERITY_ROOT, META_ITEM_XATTR_CHUNK, MetaDirHashEntry,
    MetaDirIndexItem, MetaExtentItem, MetaHotPackItem, MetaInodeItem, ORPHAN_OBJ_ID,
    SNAP_ITEM_DROP, SNAP_ITEM_LIVE, SYMLINK_CHUNK_MAX, SnapDropItem, SnapLiveItem, XATTR_CHUNK_MAX,
    apply_sorted_ops_cow, bulk_load_nodes, collect_meta_forest_refs, decode_block_crc_chunk,
    decode_dir_hash_bucket, encode_block_crc_chunk, encode_dir_hash_bucket, fnv1a_64,
    read_all_items_checked,
};
use crate::error::{FsError, FsResult};
use crate::format::{
    BLOCK_SIZE, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, BinReader, BinWriter, GRANFS_MAGIC,
    GRANFS_VERSION_V3, INLINE_MAX_SIZE, INODE_F_VERITY, MAX_WAL_BLOCKS, NODE_TYPE_ALLOC,
    NODE_TYPE_META, NODE_TYPE_SNAP, ROOT_INO, Superblock,
};
use crate::fs::{MAX_REAL_INO, MkfsOptions};
use crate::fsck_common::{
    FsckMode, FsckOptions, FsckReport, SuperblockPair, V2WalScan, repair_namespace_graph,
    scan_v2_wal_ring,
};
use crate::kernel_fsck::{
    KExtent, KInode, KSnapshot, apply_wal_record, check_kernel_cow_collisions, nonzero_crc,
    sanitize_kernel_extents, splice_kextent, validate_wal_record,
};
use crate::verity::{
    MerkleGeometry, MetaVerityRootItem, VERITY_BLOCK_SIZE, VERITY_BLOCK_SIZE_U64, VERITY_FANOUT,
    VERITY_HASH_SIZE, VERITY_KEY_LEAF, VERITY_KEY_NODE, blake3_keyed, zero_data_leaf_hash,
};
use granfs_io::{BlockDevice, WriteSliceOp};
use std::collections::{BTreeMap, BTreeSet, HashSet};

const MAX_SYMLINK_LEN: usize = 4096;
const MAX_XATTR_NAME_LEN: usize = 255;
const MAX_XATTR_VALUE_LEN: usize = 65_536;
const MAX_XATTRS_PER_INODE: usize = 128;
const MAX_SNAPSHOTS: usize = 256;

fn write_blocks_and_sync(
    dev: &BlockDevice,
    nodes: &[(u64, [u8; BLOCK_SIZE_USIZE])],
) -> FsResult<()> {
    if nodes.is_empty() {
        return Ok(());
    }
    // Sort by physical block so write_batch_slices submits clean I/O.
    let mut sorted: Vec<&(u64, [u8; BLOCK_SIZE_USIZE])> = nodes.iter().collect();
    sorted.sort_unstable_by_key(|(b, _)| *b);
    let mut ops = Vec::with_capacity(sorted.len());
    for (blk, raw) in sorted {
        ops.push(WriteSliceOp {
            offset: *blk * BLOCK_SIZE_U64,
            src: &raw[..],
        });
    }
    dev.write_batch_slices(&ops)?;
    dev.fdatasync()?;
    Ok(())
}

fn write_superblocks_and_sync(dev: &BlockDevice, sb: &Superblock) -> FsResult<()> {
    let raw = sb.encode();
    let mut buf = dev.alloc_buf(BLOCK_SIZE_USIZE);
    buf[..BLOCK_SIZE_USIZE].copy_from_slice(&raw);
    dev.write_batch_slices(&[
        WriteSliceOp {
            offset: 0,
            src: &buf[..],
        },
        WriteSliceOp {
            offset: BLOCK_SIZE_U64,
            src: &buf[..],
        },
    ])?;
    dev.fdatasync()?;
    Ok(())
}

fn encode_xattr_items(
    ino: u64,
    xattrs: &[(Vec<u8>, Vec<u8>)],
    out: &mut Vec<(BTreeKey, Vec<u8>)>,
) -> FsResult<()> {
    let mut used_bases: HashSet<u64> = HashSet::new();
    for (name, val) in xattrs {
        let mut base = fnv1a_64(name) & ((1u64 << 56) - 1);
        while used_bases.contains(&base) {
            base = (base + 1) & ((1u64 << 56) - 1);
        }
        used_bases.insert(base);

        let first_len = val.len().min(XATTR_CHUNK_MAX);
        let mut w = BinWriter::with_capacity(6 + name.len() + first_len);
        w.write_u16(name.len() as u16);
        w.write_u32(val.len() as u32);
        w.write_bytes(name);
        w.write_bytes(&val[..first_len]);
        out.push((
            BTreeKey::new(ino, META_ITEM_XATTR_CHUNK, base << 8),
            w.into_vec(),
        ));

        let mut off = first_len;
        let mut chunk_idx = 1u64;
        while off < val.len() {
            let end = (off + XATTR_CHUNK_MAX).min(val.len());
            out.push((
                BTreeKey::new(ino, META_ITEM_XATTR_CHUNK, (base << 8) | chunk_idx),
                val[off..end].to_vec(),
            ));
            off = end;
            chunk_idx += 1;
        }
    }
    Ok(())
}

pub(crate) fn encode_kinode_to_meta_items(
    ki: &KInode,
    out: &mut Vec<(BTreeKey, Vec<u8>)>,
) -> FsResult<()> {
    let mut inline_flags = 0u8;
    if ki.is_inline {
        inline_flags |= INODE_FLAG_INLINE;
    }
    if !ki.xattrs.is_empty() {
        inline_flags |= INODE_FLAG_HAS_XATTRS;
    }
    if !ki.block_crcs.is_empty() {
        inline_flags |= INODE_FLAG_HAS_CRCS;
    }
    if ki.verity_root.is_some() {
        inline_flags |= INODE_FLAG_HAS_VERITY;
    }
    if ki.hot_pack.is_some() {
        inline_flags |= INODE_FLAG_HAS_HOT_PACK;
    }

    let is_dir = (ki.mode & libc::S_IFMT) == libc::S_IFDIR;
    let dir_next_seq = if is_dir { ki.entries.len() as u64 } else { 0 };
    let extent_count_hint = if is_dir {
        ki.entries.len().min(u32::MAX as usize) as u32
    } else {
        ki.extents.len().min(u32::MAX as usize) as u32
    };

    let inode_item = MetaInodeItem {
        mode: ki.mode,
        uid: ki.uid,
        gid: ki.gid,
        nlink: ki.nlink,
        rdev: ki.rdev,
        fs_flags: ki.fs_flags,
        size: ki.size,
        atime: ki.atime,
        mtime: ki.mtime,
        ctime: ki.ctime,
        inline_flags,
        dir_next_seq,
        extent_count_hint,
    };
    out.push((
        BTreeKey::new(ki.ino, META_ITEM_INODE, 0),
        inode_item.encode(),
    ));

    if ki.is_inline && !ki.inline_data.is_empty() {
        out.push((
            BTreeKey::new(ki.ino, META_ITEM_INLINE_DATA, 0),
            ki.inline_data.clone(),
        ));
    } else if !ki.is_inline {
        for ext in &ki.extents {
            out.push((
                BTreeKey::new(ki.ino, META_ITEM_EXTENT, ext.logical_offset),
                MetaExtentItem {
                    logical_len: ext.logical_len,
                    phys_block: ext.phys_block,
                    phys_blocks: ext.phys_blocks,
                    birth_gen: ext.birth_gen,
                }
                .encode(),
            ));
        }
        let mut by_chunk: BTreeMap<u64, [u32; 256]> = BTreeMap::new();
        for (&lblk, &crc) in &ki.block_crcs {
            if crc != 0 {
                let cid = lblk / 256;
                let idx = (lblk % 256) as usize;
                by_chunk.entry(cid).or_insert([0u32; 256])[idx] = crc;
            }
        }
        for (cid, arr) in by_chunk {
            if let Some(payload) = encode_block_crc_chunk(&arr) {
                out.push((BTreeKey::new(ki.ino, META_ITEM_BLOCK_CRC, cid), payload));
            }
        }
    }

    if is_dir {
        let mut hash_buckets: BTreeMap<u64, Vec<MetaDirHashEntry>> = BTreeMap::new();
        for (seq, (name, &(child_ino, d_type))) in ki.entries.iter().enumerate() {
            let dir_seq = seq as u64;
            let h = fnv1a_64(name);
            hash_buckets.entry(h).or_default().push(MetaDirHashEntry {
                d_type,
                child_ino,
                dir_seq,
                name: name.clone(),
            });
            out.push((
                BTreeKey::new(ki.ino, META_ITEM_DIR_INDEX, dir_seq),
                MetaDirIndexItem {
                    d_type,
                    child_ino,
                    name: name.clone(),
                }
                .encode()?,
            ));
        }
        for (h, bucket) in hash_buckets {
            out.push((
                BTreeKey::new(ki.ino, META_ITEM_DIR_HASH, h),
                encode_dir_hash_bucket(&bucket)?,
            ));
        }
    }

    if (ki.mode & libc::S_IFMT) == libc::S_IFLNK && !ki.symlink.is_empty() {
        for (chunk_idx, chunk) in ki.symlink.chunks(SYMLINK_CHUNK_MAX).enumerate() {
            out.push((
                BTreeKey::new(ki.ino, META_ITEM_SYMLINK_CHUNK, chunk_idx as u64),
                chunk.to_vec(),
            ));
        }
    }

    if !ki.xattrs.is_empty() {
        encode_xattr_items(ki.ino, &ki.xattrs, out)?;
    }

    if let Some(vr) = ki.verity_root {
        out.push((
            BTreeKey::new(ki.ino, META_ITEM_VERITY_ROOT, 0),
            vr.encode().to_vec(),
        ));
        for ext in &ki.verity_extents {
            out.push((
                BTreeKey::new(ki.ino, META_ITEM_VERITY_EXTENT, ext.logical_offset),
                MetaExtentItem {
                    logical_len: ext.logical_len,
                    phys_block: ext.phys_block,
                    phys_blocks: ext.phys_blocks,
                    birth_gen: ext.birth_gen,
                }
                .encode(),
            ));
        }
    }

    if let Some(hp) = ki.hot_pack {
        out.push((
            BTreeKey::new(ki.ino, META_ITEM_HOT_PACK, 0),
            hp.encode().to_vec(),
        ));
    }

    Ok(())
}

/// Format a block device or image with GRANFS v3 (paged CoW B+trees, no fixed checkpoint slots).
pub fn mkfs_v3_with_blocks(
    dev: &BlockDevice,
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

    let max_wal_blocks = (total_blocks / 8).max(128);
    let requested_wal_blocks = (opts.wal_mb * 1024 * 1024) / BLOCK_SIZE_U64;
    let wal_block_count = requested_wal_blocks
        .clamp(128, max_wal_blocks)
        .min(MAX_WAL_BLOCKS);
    let wal_start_block = 2u64;
    let data_start_block = wal_start_block + wal_block_count;

    if data_start_block + 256 >= total_blocks {
        return Err(FsError::InvalidArg(
            "device too small after reserving WAL region",
        ));
    }

    let num_alloc_groups = opts.alloc_groups.clamp(1, 64);
    let total_data_blocks = total_blocks - data_start_block;
    let ag_size_blocks = (total_data_blocks / num_alloc_groups as u64).max(1);

    let mut uuid = [0u8; 16];
    let _ = getrandom::getrandom(&mut uuid);
    let mut label = [0u8; 64];
    let lb = opts.label.as_bytes();
    let copy_len = lb.len().min(63);
    label[..copy_len].copy_from_slice(&lb[..copy_len]);

    // Zero WAL ring so no stale frames remain from previous filesystems.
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

    let generation = 1u64;
    let mut root = KInode::new_empty(ROOT_INO, libc::S_IFDIR | 0o755, 0, 0, 2, 0);
    root.is_inline = false;
    let mut meta_items = Vec::new();
    encode_kinode_to_meta_items(&root, &mut meta_items)?;

    // Block `data_start_block` holds initial MetaTree root; `data_start_block + 1` holds AllocTree root.
    let meta_root_alloc = data_start_block;
    let alloc_root_alloc = data_start_block + 1;

    let mut meta_next = meta_root_alloc;
    let (meta_root_block, meta_tree_height, meta_nodes) =
        bulk_load_nodes(meta_items, NODE_TYPE_META, generation, uuid, &mut || {
            let blk = meta_next;
            meta_next += 1;
            if blk != meta_root_alloc {
                return Err(FsError::NoSpace);
            }
            Ok(blk)
        })?;

    // Build initial AllocTree items (AG_DESC + FREE_RUN for all AGs, reserving first 2 blocks of AG 0).
    let mut alloc_items = Vec::new();
    let mut cur = data_start_block;
    for ag_id in 0..num_alloc_groups {
        let rem = total_blocks.saturating_sub(cur);
        let ag_len = if ag_id + 1 == num_alloc_groups {
            rem
        } else {
            ag_size_blocks.min(rem)
        };
        alloc_items.push((
            BTreeKey::new(ag_id as u64, ALLOC_ITEM_AG_DESC, 0),
            AllocAgDescItem {
                start_block: cur,
                total_blocks: ag_len,
            }
            .encode(),
        ));
        let (free_start, free_len) = if ag_id == 0 {
            (cur + 2, ag_len.saturating_sub(2))
        } else {
            (cur, ag_len)
        };
        if free_len > 0 {
            alloc_items.push((
                BTreeKey::new(ag_id as u64, ALLOC_ITEM_FREE_RUN, free_start),
                free_len.to_le_bytes().to_vec(),
            ));
        }
        cur += ag_len;
    }

    let mut alloc_next = alloc_root_alloc;
    let (alloc_root_block, alloc_tree_height, alloc_nodes) =
        bulk_load_nodes(alloc_items, NODE_TYPE_ALLOC, generation, uuid, &mut || {
            let blk = alloc_next;
            alloc_next += 1;
            if blk != alloc_root_alloc {
                return Err(FsError::NoSpace);
            }
            Ok(blk)
        })?;

    let mut all_nodes = meta_nodes;
    all_nodes.extend(alloc_nodes);
    write_blocks_and_sync(dev, &all_nodes)?;

    let sb = Superblock {
        magic: GRANFS_MAGIC,
        version: GRANFS_VERSION_V3,
        block_size: BLOCK_SIZE,
        total_blocks,
        generation,
        wal_start_block,
        wal_block_count,
        wal_head_seq: 0,
        checkpoint_a_block: 0,
        checkpoint_b_block: 0,
        checkpoint_max_blocks: 0,
        checkpoint_a_bytes: 0,
        checkpoint_b_bytes: 0,
        active_checkpoint: 0,
        compression_mode: opts.compression,
        checksum_mode: opts.checksum,
        flags: 0,
        data_start_block,
        num_alloc_groups,
        root_ino: ROOT_INO,
        next_ino: ROOT_INO + 1,
        uuid,
        label,
        wal_epoch: 1,
        meta_root_block,
        alloc_root_block,
        snap_root_block: 0,
        meta_tree_height,
        alloc_tree_height,
        snap_tree_height: 0,
        node_size_shift: 12,
        active_snap_count: 0,
        live_inode_count: 1,
        free_blocks_hint: total_data_blocks.saturating_sub(2),
        last_snap_gen: 0,
        next_snap_id: 1,
        orphan_count: 0,
        ag_size_blocks,
    };

    write_superblocks_and_sync(dev, &sb)?;
    Ok(sb)
}

// =============================================================================
// Exact Refcount Interval Model (for AllocTree checks & Pass 5 rebuild)
// =============================================================================

#[derive(Clone, Default)]
struct RefIntervalMap {
    /// Non-overlapping intervals `start -> (len, refcount)` where `refcount >= 1`.
    runs: BTreeMap<u64, (u64, u32)>,
}

impl RefIntervalMap {
    fn split_at(&mut self, pos: u64) {
        if let Some((&s, &(len, rc))) = self.runs.range(..pos).next_back()
            && s + len > pos
        {
            self.runs.insert(s, (pos - s, rc));
            self.runs.insert(pos, (s + len - pos, rc));
        }
    }

    fn add_ref(&mut self, start: u64, len: u64, delta: u32) {
        if len == 0 || delta == 0 {
            return;
        }
        let end = start + len;
        self.split_at(start);
        self.split_at(end);

        let existing: Vec<(u64, u64, u32)> = self
            .runs
            .range(start..end)
            .map(|(&s, &(l, rc))| (s, l, rc))
            .collect();

        let mut cursor = start;
        for (s, l, rc) in existing {
            if s > cursor {
                self.runs.insert(cursor, (s - cursor, delta));
            }
            self.runs.insert(s, (l, rc.saturating_add(delta)));
            cursor = s + l;
        }
        if cursor < end {
            self.runs.insert(cursor, (end - cursor, delta));
        }

        // Coalesce touched boundary neighbors with identical refcount.
        let keys: Vec<u64> = self
            .runs
            .range(start.saturating_sub(1)..=end)
            .map(|(&k, _)| k)
            .collect();
        let _ = (len, start, keys);
        self.coalesce_around(start, end);
    }

    fn coalesce_around(&mut self, start: u64, end: u64) {
        let prev_start = self
            .runs
            .range(..start)
            .next_back()
            .map(|(&s, _)| s)
            .unwrap_or(start);
        let next_end = self
            .runs
            .range(end..)
            .next()
            .map(|(&s, &(l, _))| s + l)
            .unwrap_or(end);
        let segs: Vec<(u64, u64, u32)> = self
            .runs
            .range(prev_start..next_end)
            .map(|(&s, &(l, rc))| (s, l, rc))
            .collect();
        for (s, _, _) in &segs {
            self.runs.remove(s);
        }
        let mut merged: Vec<(u64, u64, u32)> = Vec::with_capacity(segs.len());
        for (s, l, rc) in segs {
            if let Some(last) = merged.last_mut()
                && last.0 + last.1 == s
                && last.2 == rc
            {
                last.1 += l;
                continue;
            }
            merged.push((s, l, rc));
        }
        for (s, l, rc) in merged {
            self.runs.insert(s, (l, rc));
        }
    }

    /// Compute exact free runs within `[ag_start .. ag_start + ag_len)`.
    fn free_runs_in(&self, ag_start: u64, ag_len: u64) -> Vec<(u64, u64)> {
        let ag_end = ag_start + ag_len;
        let mut free = Vec::new();
        let mut cursor = ag_start;

        if let Some((&s, &(l, _))) = self.runs.range(..ag_start).next_back()
            && s + l > ag_start
        {
            cursor = (s + l).min(ag_end);
        }
        for (&s, &(l, _)) in self.runs.range(ag_start..ag_end) {
            if s > cursor {
                free.push((cursor, s - cursor));
            }
            cursor = cursor.max((s + l).min(ag_end));
        }
        if cursor < ag_end {
            free.push((cursor, ag_end - cursor));
        }
        free
    }

    /// Compute exact `SHARED_REF` (`refcount >= 2`) runs clipped to `[ag_start .. ag_start + ag_len)`.
    fn shared_runs_in(&self, ag_start: u64, ag_len: u64) -> Vec<(u64, u64, u32)> {
        let ag_end = ag_start + ag_len;
        let mut shared = Vec::new();
        if let Some((&s, &(l, rc))) = self.runs.range(..ag_start).next_back()
            && rc >= 2
            && s + l > ag_start
        {
            let end = (s + l).min(ag_end);
            if end > ag_start {
                shared.push((ag_start, end - ag_start, rc));
            }
        }
        for (&s, &(l, rc)) in self.runs.range(ag_start..ag_end) {
            if rc >= 2 {
                let end = (s + l).min(ag_end);
                if end > s {
                    shared.push((s, end - s, rc));
                }
            }
        }
        shared
    }
}

fn ag_bounds_from_alloc_items(
    sb: &Superblock,
    alloc_items: &[(BTreeKey, Vec<u8>)],
) -> FsResult<Vec<(u64, u64)>> {
    let mut descs: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for (k, v) in alloc_items {
        if k.item_type == ALLOC_ITEM_AG_DESC {
            let d = AllocAgDescItem::decode(v)?;
            descs.insert(k.obj_id, (d.start_block, d.total_blocks));
        }
    }
    let n = (sb.num_alloc_groups as usize).clamp(1, 64);
    let mut out = Vec::with_capacity(n);
    if descs.len() == n && (0..n as u64).all(|i| descs.contains_key(&i)) {
        for i in 0..n as u64 {
            out.push(descs[&i]);
        }
        return Ok(out);
    }
    // Fallback deterministic partition from `ag_size_blocks`.
    let mut cur = sb.data_start_block;
    for i in 0..n {
        let rem = sb.total_blocks.saturating_sub(cur);
        let len = if i + 1 == n {
            rem
        } else {
            sb.ag_size_blocks.min(rem)
        };
        out.push((cur, len));
        cur += len;
    }
    Ok(out)
}

// =============================================================================
// Offline Volume Grow (`resize_offline_v3`)
// =============================================================================

pub fn resize_offline_v3(
    dev: &BlockDevice,
    sb_pair: SuperblockPair,
    target_blocks: Option<u64>,
) -> FsResult<Superblock> {
    let sb = sb_pair.sb;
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

    let mut alloc_visits = BTreeMap::new();
    let alloc_items = read_all_items_checked(
        dev,
        &sb,
        sb.alloc_root_block,
        sb.alloc_tree_height,
        NODE_TYPE_ALLOC,
        &mut alloc_visits,
    )?;
    if alloc_visits.values().any(|&c| c > 1) {
        return Err(FsError::Corrupt(
            "AllocTree contains shared/cyclic nodes".into(),
        ));
    }

    let ag_bounds = ag_bounds_from_alloc_items(&sb, &alloc_items)?;
    let old_groups = ag_bounds.len();

    // Parse existing free runs per AG.
    let mut free_runs_by_ag: Vec<BTreeMap<u64, u64>> = vec![BTreeMap::new(); old_groups];
    for (k, v) in &alloc_items {
        if k.item_type == ALLOC_ITEM_FREE_RUN && (k.obj_id as usize) < old_groups {
            if v.len() != 8 {
                return Err(FsError::Corrupt(
                    "invalid ALLOC_ITEM_FREE_RUN length".into(),
                ));
            }
            let len = u64::from_le_bytes(v[..8].try_into().unwrap());
            free_runs_by_ag[k.obj_id as usize].insert(k.item_key, len);
        }
    }

    // Plan added AGs / last-AG extension matching kernel `prepare_grow`.
    let mut ops: Vec<BTreeOp> = Vec::new();
    let mut cur = sb.total_blocks;
    let mut new_ags: Vec<(u64, u64, u64)> = Vec::new(); // (ag_id, start, len)
    let mut new_groups = old_groups;
    while new_groups < 64 {
        let rem = target.saturating_sub(cur);
        if rem < sb.ag_size_blocks {
            break;
        }
        let is_last_possible = new_groups + 1 == 64;
        let len = if is_last_possible || rem < sb.ag_size_blocks.saturating_mul(2) {
            rem
        } else {
            sb.ag_size_blocks
        };
        new_ags.push((new_groups as u64, cur, len));
        cur += len;
        new_groups += 1;
    }

    // Also track candidate free runs for allocating the AllocTree CoW nodes themselves.
    let mut extend_run: Option<(u64, u64, u64)> = None; // (ag_id, run_start, run_len)
    if cur < target {
        let ext_start = cur;
        let ext_len = target - cur;
        let last_ag = old_groups - 1;
        let (last_start, last_total) = ag_bounds[last_ag];
        ops.push(BTreeOp::Upsert(
            BTreeKey::new(last_ag as u64, ALLOC_ITEM_AG_DESC, 0),
            AllocAgDescItem {
                start_block: last_start,
                total_blocks: last_total + ext_len,
            }
            .encode(),
        ));
        // Coalesce with trailing free run in `last_ag` if one ends at `ext_start`.
        let merged =
            if let Some((&rs, &rl)) = free_runs_by_ag[last_ag].range(..ext_start).next_back() {
                if rs + rl == ext_start {
                    free_runs_by_ag[last_ag].insert(rs, rl + ext_len);
                    (last_ag as u64, rs, rl + ext_len)
                } else {
                    free_runs_by_ag[last_ag].insert(ext_start, ext_len);
                    (last_ag as u64, ext_start, ext_len)
                }
            } else {
                free_runs_by_ag[last_ag].insert(ext_start, ext_len);
                (last_ag as u64, ext_start, ext_len)
            };
        ops.push(BTreeOp::Upsert(
            BTreeKey::new(merged.0, ALLOC_ITEM_FREE_RUN, merged.1),
            merged.2.to_le_bytes().to_vec(),
        ));
        extend_run = Some(merged);
    }

    for &(ag_id, start, len) in &new_ags {
        ops.push(BTreeOp::Upsert(
            BTreeKey::new(ag_id, ALLOC_ITEM_AG_DESC, 0),
            AllocAgDescItem {
                start_block: start,
                total_blocks: len,
            }
            .encode(),
        ));
        ops.push(BTreeOp::Upsert(
            BTreeKey::new(ag_id, ALLOC_ITEM_FREE_RUN, start),
            len.to_le_bytes().to_vec(),
        ));
    }

    let added_blocks = target - sb.total_blocks;
    let new_gen = sb
        .generation
        .checked_add(1)
        .ok_or_else(|| FsError::Corrupt("superblock generation overflow".into()))?;

    // Choose a free run large enough (> alloc_tree_height + 16) to tail-allocate CoW AllocTree nodes.
    let min_pool = (sb.alloc_tree_height as u64) + 16;
    let mut pool_run: Option<(u64, u64, u64)> = None;
    for (ag_id, start, len) in &new_ags {
        if *len > min_pool {
            pool_run = Some((*ag_id, *start, *len));
            break;
        }
    }
    if pool_run.is_none()
        && let Some(er) = extend_run
        && er.2 > min_pool
    {
        pool_run = Some(er);
    }
    if pool_run.is_none() {
        for (ag_id, runs) in free_runs_by_ag.iter().enumerate() {
            if let Some((&rs, &rl)) = runs.iter().find(|&(_, &l)| l > min_pool) {
                pool_run = Some((ag_id as u64, rs, rl));
                break;
            }
        }
    }

    let Some((pool_ag, pool_start, pool_len)) = pool_run else {
        return Err(FsError::NoSpace);
    };

    // Fixed-point CoW AllocTree update:
    // 1. Reserve `used` blocks from tail of `pool_run`.
    // 2. Reclaim `superseded` old AllocTree blocks into `free_runs_by_ag` (coalescing neighbors).
    // Converges in 1-2 iterations with 100% exact AllocTree parity.
    let mut sb_view = sb.clone();
    sb_view.total_blocks = target;

    let mut base_free_by_ag = free_runs_by_ag;
    for &(ag_id, start, len) in &new_ags {
        base_free_by_ag.resize_with(ag_id as usize + 1, BTreeMap::new);
        base_free_by_ag[ag_id as usize].insert(start, len);
    }

    let find_ag_for_block = |blk: u64| -> usize {
        for (i, &(s, l)) in ag_bounds.iter().enumerate() {
            if blk >= s && blk < s + l {
                return i;
            }
        }
        0
    };
    let insert_coalesced = |runs: &mut BTreeMap<u64, u64>, mut start: u64, mut len: u64| {
        if let Some((&ps, &pl)) = runs.range(..start).next_back()
            && ps + pl == start
        {
            runs.remove(&ps);
            start = ps;
            len += pl;
        }
        let end = start + len;
        if let Some(&nl) = runs.get(&end) {
            runs.remove(&end);
            len += nl;
        }
        runs.insert(start, len);
    };

    let mut est_used = 1u64;
    let mut est_superseded: Vec<u64> = Vec::new();
    let final_res = loop {
        if est_used >= pool_len {
            return Err(FsError::NoSpace);
        }
        let mut iter_free = base_free_by_ag.clone();
        // Deduct `est_used` from tail of `pool_run`.
        iter_free[pool_ag as usize].insert(pool_start, pool_len - est_used);
        // Reclaim `est_superseded` old AllocTree blocks into their AG free maps.
        for &old_blk in &est_superseded {
            let ag = find_ag_for_block(old_blk);
            insert_coalesced(&mut iter_free[ag], old_blk, 1);
        }

        // Emit ops for all modified AGs (pool_ag, last_ag if extended, new_ags, and any AG with reclaimed blocks).
        let mut touched_ags: BTreeSet<usize> = BTreeSet::new();
        touched_ags.insert(pool_ag as usize);
        if extend_run.is_some() {
            touched_ags.insert(old_groups - 1);
        }
        for &(ag_id, _, _) in &new_ags {
            touched_ags.insert(ag_id as usize);
        }
        for &old_blk in &est_superseded {
            touched_ags.insert(find_ag_for_block(old_blk));
        }

        let mut iter_ops = ops.clone();
        for ag in touched_ags {
            // Delete any old FREE_RUN keys in `ag` that are no longer keys in `iter_free[ag]`,
            // and upsert all current free runs in `iter_free[ag]`.
            for (k, _) in &alloc_items {
                if k.item_type == ALLOC_ITEM_FREE_RUN
                    && k.obj_id == ag as u64
                    && !iter_free[ag].contains_key(&k.item_key)
                {
                    iter_ops.push(BTreeOp::Delete(*k));
                }
            }
            for (&rs, &rl) in &iter_free[ag] {
                iter_ops.push(BTreeOp::Upsert(
                    BTreeKey::new(ag as u64, ALLOC_ITEM_FREE_RUN, rs),
                    rl.to_le_bytes().to_vec(),
                ));
            }
        }

        let mut next_blk = pool_start + pool_len;
        let res = apply_sorted_ops_cow(
            dev,
            &sb_view,
            sb.alloc_root_block,
            sb.alloc_tree_height,
            NODE_TYPE_ALLOC,
            new_gen,
            iter_ops,
            &mut || {
                next_blk -= 1;
                Ok(next_blk)
            },
        )?;
        let actual_used = res.written_nodes.len() as u64;
        if actual_used == est_used && res.superseded_blocks == est_superseded {
            break res;
        }
        est_used = actual_used;
        est_superseded = res.superseded_blocks;
    };
    let used = final_res.written_nodes.len() as u64;
    let reclaimed = final_res.superseded_blocks.len() as u64;

    write_blocks_and_sync(dev, &final_res.written_nodes)?;

    let mut new_sb = sb;
    new_sb.generation = new_gen;
    new_sb.total_blocks = target;
    new_sb.num_alloc_groups = new_groups as u32;
    new_sb.alloc_root_block = final_res.new_root_block;
    new_sb.alloc_tree_height = final_res.new_height;
    new_sb.free_blocks_hint = new_sb
        .free_blocks_hint
        .saturating_add(added_blocks)
        .saturating_add(reclaimed)
        .saturating_sub(used);

    write_superblocks_and_sync(dev, &new_sb)?;
    Ok(new_sb)
}

// =============================================================================
// Pass 1..5 Offline Check, Scrub & Crash-Safe Repair (`fsck_v3_volume`)
// =============================================================================

struct LoadedV3State {
    inodes: BTreeMap<u64, KInode>,
    orphans: BTreeSet<u64>,
    snapshots: Vec<(u64, SnapLiveItem)>,
    alloc_items: Vec<(BTreeKey, Vec<u8>)>,
    live_meta_nodes: BTreeMap<u64, u32>,
    alloc_nodes: BTreeMap<u64, u32>,
    snap_nodes: BTreeMap<u64, u32>,
    has_snap_drops: bool,
    dir_hash_mismatch: bool,
    tree_issues: Vec<String>,
}

fn decode_meta_tree_into_inodes(
    items: Vec<(BTreeKey, Vec<u8>)>,
    data_start_block: u64,
    total_blocks: u64,
    issues: &mut Vec<String>,
) -> FsResult<(BTreeMap<u64, KInode>, BTreeSet<u64>, bool)> {
    let mut inodes: BTreeMap<u64, KInode> = BTreeMap::new();
    let mut orphans: BTreeSet<u64> = BTreeSet::new();
    let mut hot_pack_flagged: BTreeSet<u64> = BTreeSet::new();
    let mut dir_hash_seen: BTreeMap<u64, BTreeMap<Vec<u8>, (u64, u8)>> = BTreeMap::new();
    let mut dir_index_seen: BTreeMap<u64, BTreeMap<Vec<u8>, (u64, u8)>> = BTreeMap::new();
    #[allow(clippy::type_complexity)]
    let mut xattr_builders: BTreeMap<(u64, u64), (Vec<u8>, u32, Vec<u8>)> = BTreeMap::new();
    let mut symlink_chunks: BTreeMap<u64, BTreeMap<u64, Vec<u8>>> = BTreeMap::new();

    for (k, v) in items {
        if k.obj_id == ORPHAN_OBJ_ID && k.item_type == META_ITEM_ORPHAN {
            orphans.insert(k.item_key);
            continue;
        }
        let ino = k.obj_id;
        match k.item_type {
            META_ITEM_INODE => {
                let item = MetaInodeItem::decode(&v)?;
                let mut ki =
                    KInode::new_empty(ino, item.mode, item.uid, item.gid, item.nlink, item.rdev);
                ki.fs_flags = item.fs_flags;
                ki.size = item.size;
                ki.atime = item.atime;
                ki.mtime = item.mtime;
                ki.ctime = item.ctime;
                ki.is_inline = (item.inline_flags & INODE_FLAG_INLINE) != 0;
                if (item.inline_flags & INODE_FLAG_HAS_HOT_PACK) != 0 {
                    hot_pack_flagged.insert(ino);
                }
                inodes.insert(ino, ki);
            }
            META_ITEM_INLINE_DATA => {
                if v.len() > INLINE_MAX_SIZE {
                    return Err(FsError::Corrupt("MetaTree inline data exceeds 3584".into()));
                }
                if let Some(ki) = inodes.get_mut(&ino) {
                    ki.inline_data = v;
                } else {
                    issues.push(format!("orphan ITEM_INLINE_DATA for missing inode {ino}"));
                }
            }
            META_ITEM_EXTENT => {
                let ext = MetaExtentItem::decode(&v)?;
                if let Some(ki) = inodes.get_mut(&ino) {
                    ki.extents.push(KExtent {
                        logical_offset: k.item_key,
                        logical_len: ext.logical_len,
                        phys_block: ext.phys_block,
                        phys_blocks: ext.phys_blocks,
                        birth_gen: ext.birth_gen,
                    });
                } else {
                    issues.push(format!("orphan ITEM_EXTENT for missing inode {ino}"));
                }
            }
            META_ITEM_BLOCK_CRC => {
                let (start_off, crcs) = decode_block_crc_chunk(&v)?;
                if let Some(ki) = inodes.get_mut(&ino) {
                    let base = k.item_key * 256;
                    for (idx, c) in crcs.into_iter().enumerate() {
                        if c != 0 {
                            ki.block_crcs
                                .insert(base + start_off as u64 + idx as u64, c);
                        }
                    }
                } else {
                    issues.push(format!("orphan ITEM_BLOCK_CRC for missing inode {ino}"));
                }
            }
            META_ITEM_DIR_HASH => {
                let entries = decode_dir_hash_bucket(&v)?;
                let map = dir_hash_seen.entry(ino).or_default();
                for e in entries {
                    map.insert(e.name, (e.child_ino, e.d_type));
                }
            }
            META_ITEM_DIR_INDEX => {
                let ent = MetaDirIndexItem::decode(&v)?;
                dir_index_seen
                    .entry(ino)
                    .or_default()
                    .insert(ent.name, (ent.child_ino, ent.d_type));
            }
            META_ITEM_SYMLINK_CHUNK => {
                symlink_chunks.entry(ino).or_default().insert(k.item_key, v);
            }
            META_ITEM_XATTR_CHUNK => {
                let base = k.item_key >> 8;
                let chunk_idx = k.item_key & 0xFF;
                if chunk_idx == 0 {
                    let mut r = BinReader::new(&v);
                    let nlen = r.read_u16()? as usize;
                    let total_len = r.read_u32()?;
                    if nlen == 0
                        || nlen > MAX_XATTR_NAME_LEN
                        || total_len as usize > MAX_XATTR_VALUE_LEN
                    {
                        return Err(FsError::Corrupt("MetaTree xattr bounds invalid".into()));
                    }
                    let name = r.read_bytes(nlen)?.to_vec();
                    let slice = r.read_bytes(r.remaining())?.to_vec();
                    xattr_builders.insert((ino, base), (name, total_len, slice));
                } else if let Some((_, _, buf)) = xattr_builders.get_mut(&(ino, base)) {
                    buf.extend_from_slice(&v);
                } else {
                    issues.push(format!("orphan xattr continuation chunk for inode {ino}"));
                }
            }
            META_ITEM_VERITY_ROOT => {
                let vr = MetaVerityRootItem::decode(&v)?;
                if let Some(ki) = inodes.get_mut(&ino) {
                    ki.verity_root = Some(vr);
                } else {
                    issues.push(format!("orphan ITEM_VERITY_ROOT for missing inode {ino}"));
                }
            }
            META_ITEM_VERITY_EXTENT => {
                let ext = MetaExtentItem::decode(&v)?;
                if let Some(ki) = inodes.get_mut(&ino) {
                    ki.verity_extents.push(KExtent {
                        logical_offset: k.item_key,
                        logical_len: ext.logical_len,
                        phys_block: ext.phys_block,
                        phys_blocks: ext.phys_blocks,
                        birth_gen: ext.birth_gen,
                    });
                } else {
                    issues.push(format!("orphan ITEM_VERITY_EXTENT for missing inode {ino}"));
                }
            }
            META_ITEM_HOT_PACK => {
                if k.item_key != 0 {
                    issues.push(format!(
                        "inode {ino} ITEM_HOT_PACK has non-zero item_key {}",
                        k.item_key
                    ));
                } else if let Some(ki) = inodes.get_mut(&ino) {
                    if (ki.mode & libc::S_IFMT) != libc::S_IFREG || ki.is_inline {
                        issues.push(format!(
                            "inode {ino} has ITEM_HOT_PACK on non-regular or inline inode"
                        ));
                        ki.hot_pack = None;
                    } else {
                        match MetaHotPackItem::decode(&v, data_start_block, total_blocks) {
                            Ok(hp) => {
                                ki.hot_pack = Some(hp);
                                if !hot_pack_flagged.contains(&ino) {
                                    issues.push(format!(
                                        "inode {ino} has ITEM_HOT_PACK without INODE_FLAG_HAS_HOT_PACK"
                                    ));
                                }
                            }
                            Err(e) => {
                                issues.push(format!("inode {ino} corrupt ITEM_HOT_PACK: {e}"));
                                ki.hot_pack = None;
                            }
                        }
                    }
                } else {
                    issues.push(format!("orphan ITEM_HOT_PACK for missing inode {ino}"));
                }
            }
            other => {
                issues.push(format!("unknown MetaTree item_type {other} for ino {ino}"));
            }
        }
    }

    for (ino, chunks) in symlink_chunks {
        if let Some(ki) = inodes.get_mut(&ino) {
            for (_, part) in chunks {
                ki.symlink.extend_from_slice(&part);
            }
        } else {
            issues.push(format!("orphan symlink chunk for missing inode {ino}"));
        }
    }

    for ((ino, _), (name, total_len, mut buf)) in xattr_builders {
        if buf.len() != total_len as usize {
            issues.push(format!("xattr value truncated for inode {ino}"));
            buf.truncate(total_len as usize);
        }
        if let Some(ki) = inodes.get_mut(&ino)
            && ki.xattrs.len() < MAX_XATTRS_PER_INODE
        {
            ki.xattrs.push((name, buf));
        }
    }

    let mut dir_hash_mismatch = false;
    for (&dir_ino, idx_map) in &dir_index_seen {
        if let Some(ki) = inodes.get_mut(&dir_ino) {
            ki.entries = idx_map.clone();
            if dir_hash_seen.get(&dir_ino) != Some(idx_map) {
                dir_hash_mismatch = true;
                issues.push(format!("dir {dir_ino} DIR_HASH and DIR_INDEX differ"));
            }
        } else {
            issues.push(format!("orphan DIR_INDEX for missing dir {dir_ino}"));
        }
    }
    for (&dir_ino, hash_map) in &dir_hash_seen {
        if !dir_index_seen.contains_key(&dir_ino) && !hash_map.is_empty() {
            dir_hash_mismatch = true;
            issues.push(format!("dir {dir_ino} has DIR_HASH without DIR_INDEX"));
            if let Some(ki) = inodes.get_mut(&dir_ino) {
                ki.entries = hash_map.clone();
            }
        }
    }

    for ino in hot_pack_flagged {
        if inodes.get(&ino).and_then(|ki| ki.hot_pack).is_none() {
            issues.push(format!(
                "inode {ino} has INODE_FLAG_HAS_HOT_PACK set without valid ITEM_HOT_PACK"
            ));
        }
    }

    Ok((inodes, orphans, dir_hash_mismatch))
}

fn load_v3_trees_for_sb(
    dev: &BlockDevice,
    sb: &Superblock,
) -> FsResult<Result<LoadedV3State, String>> {
    let mut tree_issues = Vec::new();
    let mut live_meta_nodes = BTreeMap::new();
    let meta_items = match read_all_items_checked(
        dev,
        sb,
        sb.meta_root_block,
        sb.meta_tree_height,
        NODE_TYPE_META,
        &mut live_meta_nodes,
    ) {
        Ok(items) => items,
        Err(e) => return Ok(Err(format!("MetaTree read failed: {e}"))),
    };
    if live_meta_nodes.values().any(|&c| c > 1) {
        return Ok(Err(
            "MetaTree contains cyclic or duplicate internal pointers".into(),
        ));
    }

    let (inodes, orphans, dir_hash_mismatch) = match decode_meta_tree_into_inodes(
        meta_items,
        sb.data_start_block,
        sb.total_blocks,
        &mut tree_issues,
    ) {
        Ok(v) => v,
        Err(e) => return Ok(Err(format!("MetaTree decode failed: {e}"))),
    };

    let mut alloc_nodes = BTreeMap::new();
    let alloc_items = match read_all_items_checked(
        dev,
        sb,
        sb.alloc_root_block,
        sb.alloc_tree_height,
        NODE_TYPE_ALLOC,
        &mut alloc_nodes,
    ) {
        Ok(items) => items,
        Err(e) => return Ok(Err(format!("AllocTree read failed: {e}"))),
    };
    if alloc_nodes.values().any(|&c| c > 1) {
        return Ok(Err(
            "AllocTree contains cyclic or duplicate internal pointers".into(),
        ));
    }

    let mut snap_nodes = BTreeMap::new();
    let mut snapshots = Vec::new();
    let mut has_snap_drops = false;
    if sb.snap_root_block != 0 {
        let snap_items = match read_all_items_checked(
            dev,
            sb,
            sb.snap_root_block,
            sb.snap_tree_height,
            NODE_TYPE_SNAP,
            &mut snap_nodes,
        ) {
            Ok(items) => items,
            Err(e) => return Ok(Err(format!("SnapTree read failed: {e}"))),
        };
        if snap_nodes.values().any(|&c| c > 1) {
            return Ok(Err(
                "SnapTree contains cyclic or duplicate internal pointers".into(),
            ));
        }
        for (k, v) in snap_items {
            if k.item_type == SNAP_ITEM_LIVE {
                let s = match SnapLiveItem::decode(&v) {
                    Ok(s) => s,
                    Err(e) => return Ok(Err(format!("SnapLiveItem decode failed: {e}"))),
                };
                if snapshots.len() >= MAX_SNAPSHOTS {
                    return Ok(Err("snapshot count exceeds MAX_SNAPSHOTS".into()));
                }
                let mut s_nodes = BTreeMap::new();
                let s_items = match read_all_items_checked(
                    dev,
                    sb,
                    s.meta_root_block,
                    s.meta_tree_height,
                    NODE_TYPE_META,
                    &mut s_nodes,
                ) {
                    Ok(items) => items,
                    Err(e) => {
                        return Ok(Err(format!(
                            "snapshot '{}' MetaTree read failed: {e}",
                            String::from_utf8_lossy(&s.name)
                        )));
                    }
                };
                let mut s_dummy_issues = Vec::new();
                if let Err(e) = decode_meta_tree_into_inodes(
                    s_items,
                    sb.data_start_block,
                    sb.total_blocks,
                    &mut s_dummy_issues,
                ) {
                    return Ok(Err(format!("snapshot MetaTree decode failed: {e}")));
                }
                let sid = if k.obj_id != 0 { k.obj_id } else { k.item_key };
                snapshots.push((sid, s));
            } else if k.item_type == SNAP_ITEM_DROP {
                if SnapDropItem::decode(&v).is_err() {
                    return Ok(Err("SnapDropItem decode failed".into()));
                }
                has_snap_drops = true;
            }
        }
    }

    // Disjointness check between AllocTree and MetaTree/SnapTree.
    for blk in alloc_nodes.keys() {
        if live_meta_nodes.contains_key(blk) || snap_nodes.contains_key(blk) {
            return Ok(Err(format!(
                "AllocTree block {blk} overlaps MetaTree/SnapTree"
            )));
        }
    }
    for blk in snap_nodes.keys() {
        if live_meta_nodes.contains_key(blk) {
            return Ok(Err(format!("SnapTree block {blk} overlaps MetaTree")));
        }
    }
    Ok(Ok(LoadedV3State {
        inodes,
        orphans,
        snapshots,
        alloc_items,
        live_meta_nodes,
        alloc_nodes,
        snap_nodes,
        has_snap_drops,
        dir_hash_mismatch,
        tree_issues,
    }))
}

pub fn fsck_v3_volume(
    dev: &BlockDevice,
    sb_pair: SuperblockPair,
    opts: FsckOptions,
) -> FsResult<FsckReport> {
    let apply_fixes = opts.mode != FsckMode::CheckOnly;
    let mut sb = sb_pair.sb;
    let mut issues = sb_pair.issues;
    let mut uncorrected_errors = Vec::new();
    let mut needs_commit = sb_pair.sb_needs_rewrite;

    let dev_blocks = dev.total_blocks();
    if let Err(e) = sb.validate_geometry_v3(dev_blocks) {
        uncorrected_errors.push(format!("{e}"));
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

    // Pass 1: Load & verify MetaTree, AllocTree, SnapTree (with fallback to alternate SB).
    let loaded = match load_v3_trees_for_sb(dev, &sb)? {
        Ok(st) => st,
        Err(primary_err) => {
            if let Some(alt_sb) = sb_pair.alt {
                match load_v3_trees_for_sb(dev, &alt_sb)? {
                    Ok(st) => {
                        issues.push(format!(
                            "primary v3 trees invalid ({primary_err}); fell back to alternate SB gen {}",
                            alt_sb.generation
                        ));
                        sb = alt_sb;
                        needs_commit = true;
                        st
                    }
                    Err(alt_err) => {
                        uncorrected_errors
                            .push(format!("{primary_err}; fallback failed: {alt_err}"));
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
                }
            } else {
                uncorrected_errors.push(primary_err);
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
        }
    };

    if loaded.has_snap_drops {
        issues.push("pending SNAP_DROP entries found in SnapTree".into());
        needs_commit = true;
    }
    if loaded.dir_hash_mismatch {
        issues.push("directory DIR_HASH / DIR_INDEX mismatch".into());
        needs_commit = true;
    }
    if !loaded.tree_issues.is_empty() {
        issues.extend(loaded.tree_issues);
        needs_commit = true;
    }
    if !loaded.orphans.is_empty() {
        issues.push(format!(
            "{} crash orphans recorded in MetaTree",
            loaded.orphans.len()
        ));
        needs_commit = true;
    }

    let mut inodes = loaded.inodes;
    let snapshots = loaded.snapshots;
    let mut next_ino = sb.next_ino.max(ROOT_INO + 1);
    inodes
        .entry(ROOT_INO)
        .or_insert_with(|| KInode::new_empty(ROOT_INO, libc::S_IFDIR | 0o755, 0, 0, 2, 0));

    // Pass 2: Replay v2 GWAL frames newer than `sb.wal_head_seq`.
    let V2WalScan {
        raw: wal_bytes,
        chain,
        corrupt_header_blocks,
        max_epoch_seen,
        max_seq_seen,
        issues: wal_issues,
        needs_truncation,
    } = scan_v2_wal_ring(dev, &sb)?;

    let mut wal_records_replayed = 0usize;
    let mut corrupt_wal_blocks = corrupt_header_blocks;
    if !wal_issues.is_empty() {
        issues.extend(wal_issues);
    }
    if needs_truncation || !chain.is_empty() {
        needs_commit = true;
    }
    let new_wal_epoch = max_epoch_seen.saturating_add(1);
    let mut new_wal_head_seq = max_seq_seen;
    let mut dummy_snaps: Vec<KSnapshot> = Vec::new();

    for (ci_pos, c) in chain.iter().enumerate() {
        let p_start = c.start * BLOCK_SIZE_USIZE + crate::wal::WAL_FRAME_HEADER_LEN;
        let p_len = c.hdr.payload_len as usize;
        let mut r = BinReader::new(&wal_bytes[p_start..p_start + p_len]);
        let mut frame_bad = false;
        let mut staged: Vec<&[u8]> = Vec::new();
        while r.remaining() > 0 {
            let Ok(rec_len) = r.read_u32() else {
                frame_bad = true;
                break;
            };
            let Ok(rec) = r.read_bytes(rec_len as usize) else {
                frame_bad = true;
                break;
            };
            staged.push(rec);
        }
        if !frame_bad {
            for &rec in &staged {
                let mut rr = BinReader::new(rec);
                let Ok(tag) = rr.read_u8() else {
                    frame_bad = true;
                    break;
                };
                if validate_wal_record(tag, &mut rr).is_err() {
                    frame_bad = true;
                    break;
                }
            }
        }
        if !frame_bad {
            for &rec in &staged {
                let mut rr = BinReader::new(rec);
                let tag = rr.read_u8()?;
                apply_wal_record(tag, &mut rr, &mut inodes, &mut dummy_snaps, &mut next_ino)?;
                wal_records_replayed += 1;
            }
            new_wal_head_seq = new_wal_head_seq.max(c.hdr.batch_seq);
            continue;
        }
        issues.push(format!(
            "WAL frame at wal_block {} contains malformed record; truncating tail",
            c.start
        ));
        needs_commit = true;
        for tail in &chain[ci_pos..] {
            corrupt_wal_blocks.push(tail.start as u64);
        }
        break;
    }

    // Verify AllocTree against committed state when no WAL replay/snap drops obscured it.
    if wal_records_replayed == 0 && !loaded.has_snap_drops && !needs_truncation {
        let mut forest_roots = Vec::with_capacity(1 + snapshots.len());
        forest_roots.push((sb.meta_root_block, sb.meta_tree_height));
        for (_, s_item) in &snapshots {
            forest_roots.push((s_item.meta_root_block, s_item.meta_tree_height));
        }
        let forest = collect_meta_forest_refs(dev, &sb, &forest_roots)?;
        let mut expected_refs = RefIntervalMap::default();
        for (&blk, &rc) in &forest.node_refs {
            expected_refs.add_ref(blk, 1, rc);
        }
        for (_leaf_blk, exts) in forest.leaf_extents {
            for (pblk, pblks) in exts {
                expected_refs.add_ref(pblk, pblks, 1);
            }
        }
        for (&blk, &cnt) in &loaded.alloc_nodes {
            expected_refs.add_ref(blk, 1, cnt);
        }
        for (&blk, &cnt) in &loaded.snap_nodes {
            expected_refs.add_ref(blk, 1, cnt);
        }

        let ag_bounds = ag_bounds_from_alloc_items(&sb, &loaded.alloc_items)?;
        let mut ondisk_free: Vec<(u64, u64, u64)> = Vec::new();
        let mut ondisk_shared: Vec<(u64, u64, u64, u32)> = Vec::new();
        for (k, v) in &loaded.alloc_items {
            match k.item_type {
                ALLOC_ITEM_FREE_RUN => {
                    if v.len() == 8 {
                        let len = u64::from_le_bytes(v[..8].try_into().unwrap());
                        ondisk_free.push((k.obj_id, k.item_key, len));
                    }
                }
                ALLOC_ITEM_SHARED_REF => {
                    let sref = AllocSharedRefItem::decode(v)?;
                    ondisk_shared.push((k.obj_id, k.item_key, sref.len, sref.refcount));
                }
                _ => {}
            }
        }
        let mut exp_free: Vec<(u64, u64, u64)> = Vec::new();
        let mut exp_shared: Vec<(u64, u64, u64, u32)> = Vec::new();
        for (ag_id, &(s, l)) in ag_bounds.iter().enumerate() {
            for (fs, fl) in expected_refs.free_runs_in(s, l) {
                exp_free.push((ag_id as u64, fs, fl));
            }
            for (ss, sl, rc) in expected_refs.shared_runs_in(s, l) {
                exp_shared.push((ag_id as u64, ss, sl, rc));
            }
        }
        if ondisk_free != exp_free || ondisk_shared != exp_shared {
            let ondisk_sum: u64 = ondisk_free.iter().map(|x| x.2).sum();
            let exp_sum: u64 = exp_free.iter().map(|x| x.2).sum();
            let first_f_diff = ondisk_free
                .iter()
                .zip(exp_free.iter())
                .find(|(a, b)| a != b)
                .map(|(a, b)| {
                    format!(
                        "free_diff ondisk={a:?} next={:?} exp={b:?} sum=({ondisk_sum} vs {exp_sum})",
                        ondisk_free.get(1)
                    )
                })
                .unwrap_or_else(|| {
                    format!(
                        "free_len ondisk={} exp={} sum=({ondisk_sum} vs {exp_sum})",
                        ondisk_free.len(),
                        exp_free.len()
                    )
                });
            let first_s_diff = ondisk_shared
                .iter()
                .zip(exp_shared.iter())
                .find(|(a, b)| a != b)
                .map(|(a, b)| format!("shared_diff ondisk={a:?} exp={b:?}"))
                .unwrap_or_else(|| {
                    format!(
                        "shared_len ondisk={} exp={}",
                        ondisk_shared.len(),
                        exp_shared.len()
                    )
                });
            let probe_blk = ondisk_shared
                .iter()
                .zip(exp_shared.iter())
                .find(|(a, b)| a != b)
                .map(|(a, b)| {
                    if a.1 == b.1 && a.2 < b.2 {
                        a.1 + a.2
                    } else {
                        b.1
                    }
                })
                .unwrap_or(0);
            let mut owners = Vec::new();
            if probe_blk != 0 {
                for (&oino, ki) in &inodes {
                    for ext in &ki.extents {
                        if probe_blk >= ext.phys_block
                            && probe_blk < ext.phys_block + ext.phys_blocks
                        {
                            owners.push(format!(
                                "ino={oino}@{}..{}->{}..{}",
                                ext.logical_offset,
                                ext.logical_offset + ext.logical_len,
                                ext.phys_block,
                                ext.phys_block + ext.phys_blocks
                            ));
                        }
                    }
                }
            }
            issues.push(format!(
                "AllocTree free/shared runs disagree with MetaTree + SnapTree ({first_f_diff}; {first_s_diff}; owners({probe_blk})={owners:?})"
            ));
            needs_commit = true;
        }
    }

    // Pass 3: Sanitize inode fields, extent bounds, intra-inode overlaps, and CoW collisions.
    let bad_inos: Vec<u64> = inodes
        .keys()
        .copied()
        .filter(|&ino| ino == 0 || ino > MAX_REAL_INO)
        .collect();
    for ino in bad_inos {
        issues.push(format!("inode number {ino} out of range"));
        if apply_fixes {
            inodes.remove(&ino);
            needs_commit = true;
        }
    }

    let ino_keys: Vec<u64> = inodes.keys().copied().collect();
    for ino in ino_keys {
        let Some(ki) = inodes.get_mut(&ino) else {
            continue;
        };
        next_ino = next_ino.max(ino.saturating_add(1));
        if ki.inline_data.len() > INLINE_MAX_SIZE {
            issues.push(format!(
                "inode {ino} inline data exceeds {INLINE_MAX_SIZE} bytes"
            ));
            if apply_fixes {
                ki.inline_data.truncate(INLINE_MAX_SIZE);
                needs_commit = true;
            }
        }
        if ki.is_inline && (!ki.extents.is_empty() || !ki.block_crcs.is_empty()) {
            issues.push(format!("inline inode {ino} carries stray block extents"));
            if apply_fixes {
                ki.extents.clear();
                ki.block_crcs.clear();
                needs_commit = true;
            }
        }
        if !ki.is_inline && !ki.inline_data.is_empty() {
            issues.push(format!("extent inode {ino} carries stray inline data"));
            if apply_fixes {
                ki.inline_data.clear();
                needs_commit = true;
            }
        }
        if ki.symlink.len() > MAX_SYMLINK_LEN {
            issues.push(format!(
                "inode {ino} symlink exceeds {MAX_SYMLINK_LEN} bytes"
            ));
            if apply_fixes {
                ki.symlink.truncate(MAX_SYMLINK_LEN);
                needs_commit = true;
            }
        }
        let bad_xattr = ki.xattrs.iter().any(|(k, v)| {
            k.is_empty() || k.len() > MAX_XATTR_NAME_LEN || v.len() > MAX_XATTR_VALUE_LEN
        }) || ki.xattrs.len() > MAX_XATTRS_PER_INODE;
        if bad_xattr {
            issues.push(format!("inode {ino} has malformed or excessive xattrs"));
            if apply_fixes {
                ki.xattrs.retain(|(k, v)| {
                    !k.is_empty() && k.len() <= MAX_XATTR_NAME_LEN && v.len() <= MAX_XATTR_VALUE_LEN
                });
                ki.xattrs.truncate(MAX_XATTRS_PER_INODE);
                needs_commit = true;
            }
        }
        if (ki.mode & libc::S_IFMT) == libc::S_IFREG && !ki.is_inline {
            let (fixed_exts, ext_issues) = sanitize_kernel_extents(
                ino,
                &ki.extents,
                &mut ki.block_crcs,
                sb.data_start_block,
                sb.total_blocks,
                apply_fixes,
            );
            if !ext_issues.is_empty() {
                issues.extend(ext_issues);
                if apply_fixes {
                    ki.extents = fixed_exts;
                    needs_commit = true;
                }
            }
        }
        if (ki.fs_flags & INODE_F_VERITY) != 0 || ki.verity_root.is_some() {
            match ki.verity_root {
                None => {
                    issues.push(format!(
                        "inode {ino} has INODE_F_VERITY set without ITEM_VERITY_ROOT"
                    ));
                    uncorrected_errors
                        .push(format!("inode {ino} missing ITEM_VERITY_ROOT metadata"));
                }
                Some(vr) => {
                    if (ki.fs_flags & INODE_F_VERITY) == 0 {
                        issues.push(format!(
                            "inode {ino} has ITEM_VERITY_ROOT without INODE_F_VERITY flag"
                        ));
                        if apply_fixes {
                            ki.fs_flags |= INODE_F_VERITY;
                            needs_commit = true;
                        }
                    }
                    if vr.data_size != ki.size {
                        uncorrected_errors.push(format!(
                            "inode {ino} verity data_size {} != inode size {}",
                            vr.data_size, ki.size
                        ));
                    }
                    let mut dummy_crcs = BTreeMap::new();
                    let (fixed_vexts, vext_issues) = sanitize_kernel_extents(
                        ino,
                        &ki.verity_extents,
                        &mut dummy_crcs,
                        sb.data_start_block,
                        sb.total_blocks,
                        false,
                    );
                    if !vext_issues.is_empty() {
                        for vi in vext_issues {
                            uncorrected_errors.push(format!("verity extent error: {vi}"));
                        }
                    }
                    let exp_bytes = vr.hash_block_count.saturating_mul(VERITY_BLOCK_SIZE_U64);
                    let mut covered = 0u64;
                    let mut vcov_ok = true;
                    for ext in &fixed_vexts {
                        if ext.logical_offset != covered {
                            vcov_ok = false;
                            break;
                        }
                        covered = covered.saturating_add(ext.logical_len);
                    }
                    if !vcov_ok || covered != exp_bytes {
                        uncorrected_errors.push(format!(
                            "inode {ino} verity extents cover {covered} bytes (expected {exp_bytes})"
                        ));
                    }
                }
            }
        }
    }

    if check_kernel_cow_collisions(
        dev,
        &mut inodes,
        opts.mode,
        &mut issues,
        &mut uncorrected_errors,
        &mut needs_commit,
    )? {
        needs_commit = true;
    }

    // Pass 4: Directory graph, cycle/multi-parent break, orphan reap, /lost+found, nlink recount.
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

    // Scrub surviving data extents and full BLAKE3 verity Merkle trees if `--scrub` was requested.
    let mut total_extents = 0usize;
    let mut extents_scrubbed = 0usize;
    let scrub_inos: Vec<u64> = inodes.keys().copied().collect();
    for ino in scrub_inos {
        let Some(ki) = inodes.get_mut(&ino) else {
            continue;
        };
        if (ki.mode & libc::S_IFMT) != libc::S_IFREG {
            continue;
        }
        if opts.scrub_data
            && let Some(vr) = ki.verity_root
            && let Err(msg) = scrub_verity_inode(dev, &sb, ki, vr)
        {
            uncorrected_errors.push(format!("inode {ino} {msg}"));
        }
        if ki.is_inline {
            continue;
        }
        let exts = ki.extents.clone();
        for ext in exts {
            total_extents += 1;
            if ext.phys_block < sb.data_start_block
                || ext
                    .phys_block
                    .checked_add(ext.phys_blocks)
                    .is_none_or(|e| e > sb.total_blocks)
                || ext.logical_len != ext.phys_blocks.saturating_mul(BLOCK_SIZE_U64)
            {
                continue;
            }
            if opts.scrub_data {
                let mut blk_off = 0u64;
                let start_blk = ext.logical_offset / BLOCK_SIZE_U64;
                while blk_off < ext.phys_blocks {
                    let take = 256u64.min(ext.phys_blocks - blk_off);
                    let data = dev.read_blocks(ext.phys_block + blk_off, take as usize)?;
                    for b in 0..take {
                        let lblk = start_blk + blk_off + b;
                        if let Some(&expected) = ki.block_crcs.get(&lblk)
                            && expected != 0
                        {
                            let off = (b as usize) * BLOCK_SIZE_USIZE;
                            let slice = &data[off..off + BLOCK_SIZE_USIZE];
                            let actual = nonzero_crc(crc32c::crc32c(slice));
                            if actual != expected {
                                if opts.zero_corrupt_data && opts.mode == FsckMode::YesRepair {
                                    let lo = lblk * BLOCK_SIZE_U64;
                                    splice_kextent(&mut ki.extents, lo, lo + BLOCK_SIZE_U64, None);
                                    ki.block_crcs.remove(&lblk);
                                    issues.push(format!(
                                        "zeroed/punched corrupt block {lblk} in inode {ino}"
                                    ));
                                    needs_commit = true;
                                } else {
                                    uncorrected_errors.push(format!(
                                            "inode {ino} bit-rot at blk {lblk}: expected {expected:#x}, got {actual:#x}"
                                        ));
                                }
                            }
                        }
                    }
                    blk_off += take;
                }
                extents_scrubbed += 1;
            }
        }
    }

    // Pass 5: Crash-safe rebuild of MetaTree, SnapTree, and AllocTree + atomic SB flip.
    let mut repairs = Vec::new();
    let mut final_gen = sb.generation;
    if apply_fixes && needs_commit {
        let new_gen = sb
            .generation
            .checked_add(1)
            .ok_or_else(|| FsError::Corrupt("superblock generation overflow".into()))?;
        let ag_bounds = ag_bounds_from_alloc_items(&sb, &loaded.alloc_items)?;

        // Build `occupied` map for allocation avoidance (live extents + snapshot extents +
        // snapshot MetaTree nodes + old live tree nodes so crash pre-SB-flip preserves old roots!).
        let mut occupied_for_alloc = RefIntervalMap::default();
        let mut final_refs = RefIntervalMap::default();

        for ki in inodes.values() {
            if !ki.is_inline {
                for ext in &ki.extents {
                    occupied_for_alloc.add_ref(ext.phys_block, ext.phys_blocks, 1);
                    final_refs.add_ref(ext.phys_block, ext.phys_blocks, 1);
                }
            }
            for ext in &ki.verity_extents {
                occupied_for_alloc.add_ref(ext.phys_block, ext.phys_blocks, 1);
                final_refs.add_ref(ext.phys_block, ext.phys_blocks, 1);
            }
        }
        if !snapshots.is_empty() {
            let snap_roots: Vec<(u64, u8)> = snapshots
                .iter()
                .map(|(_, s_item)| (s_item.meta_root_block, s_item.meta_tree_height))
                .collect();
            let snap_forest = collect_meta_forest_refs(dev, &sb, &snap_roots)?;
            for (&blk, &rc) in &snap_forest.node_refs {
                occupied_for_alloc.add_ref(blk, 1, rc);
                final_refs.add_ref(blk, 1, rc);
            }
            for (_leaf_blk, exts) in snap_forest.leaf_extents {
                for (pblk, pblks) in exts {
                    occupied_for_alloc.add_ref(pblk, pblks, 1);
                    final_refs.add_ref(pblk, pblks, 1);
                }
            }
        }
        for &blk in loaded.live_meta_nodes.keys() {
            occupied_for_alloc.add_ref(blk, 1, 1);
        }
        for &blk in loaded.alloc_nodes.keys() {
            occupied_for_alloc.add_ref(blk, 1, 1);
        }
        for &blk in loaded.snap_nodes.keys() {
            occupied_for_alloc.add_ref(blk, 1, 1);
        }

        // Gather remaining truly free blocks from `occupied_for_alloc`.
        let mut free_cursor_runs: Vec<(u64, u64)> = Vec::new();
        for &(ag_s, ag_l) in &ag_bounds {
            free_cursor_runs.extend(occupied_for_alloc.free_runs_in(ag_s, ag_l));
        }
        let mut run_idx = 0usize;
        let mut run_off = 0u64;
        let mut alloc_new_block = || -> FsResult<u64> {
            while run_idx < free_cursor_runs.len() {
                let (s, l) = free_cursor_runs[run_idx];
                if run_off < l {
                    let blk = s + run_off;
                    run_off += 1;
                    return Ok(blk);
                }
                run_idx += 1;
                run_off = 0;
            }
            Err(FsError::NoSpace)
        };

        // Build MetaTree.
        let mut meta_items = Vec::new();
        for ki in inodes.values() {
            encode_kinode_to_meta_items(ki, &mut meta_items)?;
        }
        let (new_meta_root, new_meta_height, meta_nodes) = bulk_load_nodes(
            meta_items,
            NODE_TYPE_META,
            new_gen,
            sb.uuid,
            &mut alloc_new_block,
        )?;
        for (blk, _) in &meta_nodes {
            final_refs.add_ref(*blk, 1, 1);
        }

        // Build SnapTree if snapshots remain.
        let (new_snap_root, new_snap_height, snap_nodes) = if snapshots.is_empty() {
            (0u64, 0u8, Vec::new())
        } else {
            let mut snap_items = Vec::with_capacity(snapshots.len());
            for (sid, s_item) in &snapshots {
                snap_items.push((BTreeKey::new(*sid, SNAP_ITEM_LIVE, 0), s_item.encode()?));
            }
            let (sr, sh, sn) = bulk_load_nodes(
                snap_items,
                NODE_TYPE_SNAP,
                new_gen,
                sb.uuid,
                &mut alloc_new_block,
            )?;
            for (blk, _) in &sn {
                final_refs.add_ref(*blk, 1, 1);
            }
            (sr, sh, sn)
        };

        // Fixed-point allocation for AllocTree nodes (using blocks not colliding with live/snap/new trees).
        // First pass: estimate exact node count `K` using dry allocator.
        let build_alloc_items = |refs: &RefIntervalMap| -> Vec<(BTreeKey, Vec<u8>)> {
            let mut items = Vec::new();
            for (ag_id, &(ag_s, ag_l)) in ag_bounds.iter().enumerate() {
                items.push((
                    BTreeKey::new(ag_id as u64, ALLOC_ITEM_AG_DESC, 0),
                    AllocAgDescItem {
                        start_block: ag_s,
                        total_blocks: ag_l,
                    }
                    .encode(),
                ));
                for (fs, fl) in refs.free_runs_in(ag_s, ag_l) {
                    items.push((
                        BTreeKey::new(ag_id as u64, ALLOC_ITEM_FREE_RUN, fs),
                        fl.to_le_bytes().to_vec(),
                    ));
                }
                for (ss, sl, rc) in refs.shared_runs_in(ag_s, ag_l) {
                    items.push((
                        BTreeKey::new(ag_id as u64, ALLOC_ITEM_SHARED_REF, ss),
                        AllocSharedRefItem {
                            len: sl,
                            refcount: rc,
                            flags: 0,
                        }
                        .encode(),
                    ));
                }
            }
            items
        };

        // Reserve `K_est` blocks from `alloc_new_block`, retrying once if adding those blocks
        // splits an extra AllocTree leaf.
        let mut reserved_alloc_blks: Vec<u64> = Vec::new();
        let mut alloc_refs = final_refs.clone();
        let (new_alloc_root, new_alloc_height, alloc_nodes) = loop {
            let est_items = build_alloc_items(&alloc_refs);
            let mut dry_blks = Vec::new();
            let mut dry_idx = 0usize;
            let (_, _, dry_nodes) =
                bulk_load_nodes(est_items, NODE_TYPE_ALLOC, new_gen, sb.uuid, &mut || {
                    if dry_idx < reserved_alloc_blks.len() {
                        let b = reserved_alloc_blks[dry_idx];
                        dry_idx += 1;
                        Ok(b)
                    } else {
                        let b = alloc_new_block()?;
                        dry_blks.push(b);
                        Ok(b)
                    }
                })?;
            let needed = dry_nodes.len();
            if needed <= reserved_alloc_blks.len() {
                // Exact fit using the first `needed` reserved blocks! Return unused tail.
                for unused in reserved_alloc_blks.drain(needed..) {
                    // Rebuild `alloc_refs` cleanly from `final_refs` + exact `reserved_alloc_blks`.
                    let _ = unused;
                }
                let mut exact_refs = final_refs.clone();
                for &b in &reserved_alloc_blks {
                    exact_refs.add_ref(b, 1, 1);
                }
                let exact_items = build_alloc_items(&exact_refs);
                let mut idx = 0usize;
                let (ar, ah, an) =
                    bulk_load_nodes(exact_items, NODE_TYPE_ALLOC, new_gen, sb.uuid, &mut || {
                        let b = reserved_alloc_blks
                            .get(idx)
                            .copied()
                            .ok_or(FsError::NoSpace)?;
                        idx += 1;
                        Ok(b)
                    })?;
                if an.len() == reserved_alloc_blks.len() {
                    alloc_refs = exact_refs;
                    break (ar, ah, an);
                }
                // Need more blocks than `reserved_alloc_blks.len()` due to split; loop again.
                for b in reserved_alloc_blks.iter().copied() {
                    let _ = b;
                }
                while reserved_alloc_blks.len() < an.len() {
                    let b = alloc_new_block()?;
                    reserved_alloc_blks.push(b);
                    alloc_refs.add_ref(b, 1, 1);
                }
                continue;
            }
            for b in dry_blks {
                reserved_alloc_blks.push(b);
                alloc_refs.add_ref(b, 1, 1);
            }
        };

        let mut free_total = 0u64;
        for &(ag_s, ag_l) in &ag_bounds {
            for (_, fl) in alloc_refs.free_runs_in(ag_s, ag_l) {
                free_total += fl;
            }
        }

        let mut all_nodes = meta_nodes;
        all_nodes.extend(snap_nodes);
        all_nodes.extend(alloc_nodes);
        write_blocks_and_sync(dev, &all_nodes)?;

        let mut new_sb = sb.clone();
        new_sb.generation = new_gen;
        new_sb.wal_head_seq = new_wal_head_seq;
        new_sb.wal_epoch = new_wal_epoch;
        new_sb.next_ino = next_ino;
        new_sb.meta_root_block = new_meta_root;
        new_sb.alloc_root_block = new_alloc_root;
        new_sb.snap_root_block = new_snap_root;
        new_sb.meta_tree_height = new_meta_height;
        new_sb.alloc_tree_height = new_alloc_height;
        new_sb.snap_tree_height = new_snap_height;
        new_sb.active_snap_count = snapshots.len() as u32;
        new_sb.live_inode_count = inodes.len() as u64;
        new_sb.free_blocks_hint = free_total;
        new_sb.orphan_count = 0;

        write_superblocks_and_sync(dev, &new_sb)?;

        if !corrupt_wal_blocks.is_empty() {
            let zero_blk = dev.alloc_buf(BLOCK_SIZE_USIZE);
            let mut ops = Vec::with_capacity(corrupt_wal_blocks.len());
            for &rel_blk in &corrupt_wal_blocks {
                if rel_blk < sb.wal_block_count {
                    ops.push(WriteSliceOp {
                        offset: (sb.wal_start_block + rel_blk) * BLOCK_SIZE_U64,
                        src: &zero_blk[..],
                    });
                }
            }
            if !ops.is_empty() {
                dev.write_batch_slices(&ops)?;
                dev.fdatasync()?;
            }
        }

        final_gen = new_sb.generation;
        repairs = issues;
    } else {
        uncorrected_errors.extend(issues);
    }

    Ok(FsckReport {
        superblock_gen: final_gen,
        wal_records_replayed,
        live_inodes: inodes.len(),
        snapshots: snapshots.len(),
        total_extents,
        extents_scrubbed,
        repairs,
        errors: uncorrected_errors,
    })
}

fn scrub_verity_inode(
    dev: &BlockDevice,
    sb: &Superblock,
    ki: &KInode,
    vr: MetaVerityRootItem,
) -> Result<(), String> {
    if vr.data_size != ki.size {
        return Err(format!(
            "verity data_size mismatch ({} != {})",
            vr.data_size, ki.size
        ));
    }
    if vr.data_size == 0 {
        if vr.merkle_root_hash != [0u8; 32] {
            return Err("verity empty file has non-zero merkle_root_hash".into());
        }
        return Ok(());
    }
    let find_phys = |exts: &[KExtent], log_blk: u64| -> Option<u64> {
        let loff = log_blk.checked_mul(VERITY_BLOCK_SIZE_U64)?;
        for ext in exts {
            let end = ext.logical_offset.checked_add(ext.logical_len)?;
            if loff >= ext.logical_offset && loff < end {
                let rel = (loff - ext.logical_offset) / VERITY_BLOCK_SIZE_U64;
                let p = ext.phys_block.checked_add(rel)?;
                if p >= sb.data_start_block && p < sb.total_blocks {
                    return Some(p);
                }
            }
        }
        None
    };

    if vr.levels == 0 {
        let mut blk4k = [0u8; VERITY_BLOCK_SIZE];
        if ki.is_inline {
            let n = ki.inline_data.len().min(VERITY_BLOCK_SIZE);
            blk4k[..n].copy_from_slice(&ki.inline_data[..n]);
        } else if let Some(pblk) = find_phys(&ki.extents, 0) {
            let raw = dev
                .read_blocks(pblk, 1)
                .map_err(|e| format!("verity read error: {e}"))?;
            blk4k.copy_from_slice(&raw[..VERITY_BLOCK_SIZE]);
        }
        let actual = blake3_keyed(&VERITY_KEY_LEAF, &blk4k);
        if actual != vr.merkle_root_hash {
            return Err("verity inline BLAKE3 digest mismatch".into());
        }
        return Ok(());
    }

    let geom = MerkleGeometry::compute(vr.data_size)
        .ok_or_else(|| "verity geometry overflow".to_string())?;
    let mut hash_blks: Vec<[u8; VERITY_BLOCK_SIZE]> =
        Vec::with_capacity(vr.hash_block_count as usize);
    for lb in 0..vr.hash_block_count {
        let pblk = find_phys(&ki.verity_extents, lb)
            .ok_or_else(|| format!("verity Merkle block {lb} unmapped or out of bounds"))?;
        let raw = dev
            .read_blocks(pblk, 1)
            .map_err(|e| format!("verity Merkle block {lb} read error: {e}"))?;
        let mut arr = [0u8; VERITY_BLOCK_SIZE];
        arr.copy_from_slice(&raw[..VERITY_BLOCK_SIZE]);
        hash_blks.push(arr);
    }

    // Verify top block against merkle_root_hash.
    let top_idx = (vr.hash_block_count - 1) as usize;
    let top_digest = blake3_keyed(&VERITY_KEY_NODE, &hash_blks[top_idx]);
    if top_digest != vr.merkle_root_hash {
        return Err("verity Merkle root block digest mismatch".into());
    }

    // Verify internal Merkle levels top-down.
    for lvl in (1..geom.levels as usize).rev() {
        let parent_off = geom.level_offsets[lvl] as usize;
        let child_off = geom.level_offsets[lvl - 1] as usize;
        let child_cnt = geom.level_counts[lvl - 1] as usize;
        for ci in 0..child_cnt {
            let p_blk = parent_off + ci / (VERITY_FANOUT as usize);
            let slot = ci % (VERITY_FANOUT as usize);
            let exp = &hash_blks[p_blk][slot * VERITY_HASH_SIZE..(slot + 1) * VERITY_HASH_SIZE];
            let actual = blake3_keyed(&VERITY_KEY_NODE, &hash_blks[child_off + ci]);
            if actual.as_slice() != exp {
                return Err(format!(
                    "verity Merkle level {} block {ci} digest mismatch",
                    lvl - 1
                ));
            }
        }
    }

    // Verify every 4 KiB data block against Level-0 Merkle hashes.
    let zero_leaf = zero_data_leaf_hash();
    let num_data_blocks = vr.data_size.div_ceil(VERITY_BLOCK_SIZE_U64);
    for bi in 0..num_data_blocks {
        let l0_blk = (geom.level_offsets[0] + bi / VERITY_FANOUT) as usize;
        let slot = (bi % VERITY_FANOUT) as usize;
        let exp = &hash_blks[l0_blk][slot * VERITY_HASH_SIZE..(slot + 1) * VERITY_HASH_SIZE];
        let actual = if let Some(pblk) = find_phys(&ki.extents, bi) {
            let raw = dev
                .read_blocks(pblk, 1)
                .map_err(|e| format!("verity data block {bi} read error: {e}"))?;
            blake3_keyed(&VERITY_KEY_LEAF, &raw[..VERITY_BLOCK_SIZE])
        } else {
            zero_leaf
        };
        if actual.as_slice() != exp {
            return Err(format!("verity data block {bi} BLAKE3 mismatch"));
        }
    }
    Ok(())
}
