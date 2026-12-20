//! Sub-millisecond `birth_gen` delta streams (`GSND` v1 codec), `ChildPtr::child_gen`-pruned
//! snapshot tree diffing, incremental stream receiver (`granfs recv`), and logarithmic
//! micro-snapshot retention helpers.

use crate::Timestamp;
use crate::btree_v3::{
    DecodedNode, META_ITEM_BLOCK_CRC, META_ITEM_DIR_INDEX, META_ITEM_EXTENT, META_ITEM_INLINE_DATA,
    META_ITEM_INODE, META_ITEM_SYMLINK_CHUNK, META_ITEM_VERITY_ROOT, META_ITEM_XATTR_CHUNK,
    MetaDirIndexItem, MetaExtentItem, MetaInodeItem, NodeExpectation, SnapLiveItem,
    decode_block_crc_chunk, read_all_items_checked, read_verified_node,
};
use crate::compress::decompress_extent;
use crate::error::{FsError, FsResult};
use crate::format::{
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, ChecksumMode, INODE_F_VERITY, NODE_TYPE_META, NODE_TYPE_SNAP,
    ROOT_INO, Superblock,
};
use crate::fs::MAX_REAL_INO;
use crate::verity::{
    MetaVerityRootItem, VERITY_BLOCK_SIZE, VERITY_HASH_ALG_BLAKE3, VERITY_ROOT_ENCODED_LEN,
    VERITY_VERSION, compute_verity_root_for_file,
};
use crc32c::{crc32c, crc32c_append};
use granfs_io::{BlockDevice, IoError};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

const MAX_NAME_LEN: usize = 255;
const MAX_XATTR_NAME_LEN: usize = 255;
const MAX_XATTR_VALUE_LEN: usize = 65536;

#[inline]
fn nonzero_crc(c: u32) -> u32 {
    if c == 0 { 1 } else { c }
}

#[inline]
fn io_err(e: std::io::Error) -> FsError {
    FsError::Io(IoError::Os(e))
}

#[inline]
fn io_msg(msg: &str) -> FsError {
    FsError::Io(IoError::Os(std::io::Error::other(msg)))
}

fn validate_name(name: &[u8]) -> FsResult<()> {
    if name.is_empty() || name.len() > MAX_NAME_LEN {
        return Err(FsError::InvalidArg("invalid entry name length"));
    }
    if name == b"." || name == b".." || name.contains(&0) || name.contains(&b'/') {
        return Err(FsError::InvalidArg("invalid entry name characters"));
    }
    Ok(())
}

pub const GSND_MAGIC: [u8; 4] = *b"GSND";
pub const GSND_VERSION: u32 = 1;
pub const GSND_FLAG_INCREMENTAL: u32 = 1 << 0;
pub const GSND_HEADER_LEN: usize = 64;
pub const GSND_DATA_CHUNK_MAX: usize = 1024 * 1024;

pub const DIFF_ADDED: u8 = 1;
pub const DIFF_MODIFIED: u8 = 2;
pub const DIFF_DELETED: u8 = 3;

const REC_INODE_META: u8 = 1;
const REC_EXTENT_DATA: u8 = 2;
const REC_INLINE_DATA: u8 = 3;
const REC_SYMLINK: u8 = 4;
const REC_XATTR_CLEAR: u8 = 5;
const REC_XATTR_SET: u8 = 6;
const REC_DIR_LINK: u8 = 7;
const REC_DIR_UNLINK: u8 = 8;
const REC_DELETE_INODE: u8 = 9;
const REC_PUNCH_HOLE: u8 = 10;
const REC_VERITY_ROOT: u8 = 11;
const REC_END: u8 = 255;

const GRANFS_SUPER_MAGIC: i64 = 0x4752_414E;
const GRANFS_IOC_ENABLE_VERITY: libc::Ioctl = 0xC040_4705u32 as libc::Ioctl;
const GRANFS_IOC_MEASURE_VERITY: libc::Ioctl = 0x8040_4706u32 as libc::Ioctl;

#[repr(C)]
struct VerityEnableArgs {
    version: u32,
    hash_alg: u32,
    block_size: u32,
    flags: u32,
    data_size: u64,
    hash_blocks: u64,
    root_hash: [u8; 32],
}

#[repr(C)]
struct VerityMeasureArgs {
    version: u32,
    hash_alg: u32,
    block_size: u32,
    levels: u32,
    data_size: u64,
    hash_blocks: u64,
    root_hash: [u8; 32],
}

/// Internal kernel-only flag bit masked out cleanly during send/recv.
const INODE_F_EPHEMERAL: u32 = 1 << 24;

pub const AUTO_SNAP_KEEP_5M: usize = 12;
pub const AUTO_SNAP_KEEP_1H: usize = 24;
pub const AUTO_SNAP_KEEP_1D: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapInfo {
    pub id: u64,
    pub created_ts: Timestamp,
    pub meta_root_block: u64,
    pub meta_tree_height: u8,
    pub snap_gen: u64,
    pub vol_uuid: [u8; 16],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapDiffEntry {
    pub ino: u64,
    pub kind: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffStats {
    pub nodes_visited: u64,
    pub nodes_pruned: u64,
    pub changed_inodes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SendSummary {
    pub changed_inodes: u64,
    pub records_sent: u64,
    pub data_bytes_sent: u64,
    pub nodes_visited: u64,
    pub nodes_pruned: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecvSummary {
    pub target_snap_id: u64,
    pub target_snap_gen: u64,
    pub records_applied: u64,
    pub data_bytes_written: u64,
}

#[derive(Clone, Debug, Default)]
pub struct InodeSnapshotBundle {
    pub attr: Option<MetaInodeItem>,
    pub inline_data: Option<Vec<u8>>,
    pub extents: Vec<(u64, MetaExtentItem)>,
    pub dir_entries: BTreeMap<Vec<u8>, (u64, u8)>,
    pub symlink: Option<Vec<u8>>,
    pub xattrs: Vec<(Vec<u8>, Vec<u8>)>,
    pub verity_root: Option<MetaVerityRootItem>,
}

/// Unified metadata & data source implemented by both offline disk images and live kernel ioctls.
pub trait SnapshotMetaSource {
    fn snap_info(&mut self, name: &str) -> FsResult<SnapInfo>;
    fn diff_inodes(
        &mut self,
        base_snap_id: Option<u64>,
        tgt_snap_id: u64,
    ) -> FsResult<(Vec<SnapDiffEntry>, DiffStats)>;
    fn read_inode_bundle(&mut self, snap_id: u64, ino: u64) -> FsResult<InodeSnapshotBundle>;
    fn read_file_range(
        &mut self,
        snap_id: u64,
        ino: u64,
        offset: u64,
        len: usize,
    ) -> FsResult<Vec<u8>>;
}

// =============================================================================
// Offline Synchronized ChildPtr::child_gen-Pruned Tree Diff (GranFs v3 Image)
// =============================================================================

#[derive(Clone, Copy)]
struct OffLevel {
    level: u8,
    block: u64,
    node_gen: u64,
    min_key: crate::btree_v3::BTreeKey,
    end_key: Option<crate::btree_v3::BTreeKey>,
    next_idx: usize,
    children: Option<usize>, // index into OffCursor::nodes
    leaf_len: usize,
}

#[derive(Clone, Copy)]
enum OffFront {
    Subtree {
        level: u8,
        block: u64,
        child_gen: u64,
        min_key: crate::btree_v3::BTreeKey,
        end_key: Option<crate::btree_v3::BTreeKey>,
    },
    LeafItem {
        key: crate::btree_v3::BTreeKey,
        node_idx: usize,
        slot_idx: usize,
    },
    Eof,
}

struct OffCursor {
    stack: Vec<OffLevel>,
    loaded: Vec<DecodedNode>,
    nodes_visited: u64,
    max_parent_gen: u64,
}

impl OffCursor {
    fn new(root_block: u64, tree_height: u8, max_gen: u64) -> Self {
        let mut stack = Vec::new();
        if root_block != 0 && tree_height > 0 {
            stack.push(OffLevel {
                level: tree_height - 1,
                block: root_block,
                node_gen: max_gen,
                min_key: crate::btree_v3::BTreeKey::new(0, 0, 0),
                end_key: None,
                next_idx: 0,
                children: None,
                leaf_len: 0,
            });
        }
        Self {
            stack,
            loaded: Vec::new(),
            nodes_visited: 0,
            max_parent_gen: max_gen,
        }
    }

    fn empty() -> Self {
        Self {
            stack: Vec::new(),
            loaded: Vec::new(),
            nodes_visited: 0,
            max_parent_gen: 0,
        }
    }

    fn normalize(&mut self) {
        while let Some(top) = self.stack.last() {
            if top.children.is_some() && top.next_idx >= top.leaf_len {
                self.stack.pop();
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> OffFront {
        self.normalize();
        let Some(&top) = self.stack.last() else {
            return OffFront::Eof;
        };
        let Some(nidx) = top.children else {
            return OffFront::Subtree {
                level: top.level,
                block: top.block,
                child_gen: top.node_gen,
                min_key: top.min_key,
                end_key: top.end_key,
            };
        };
        match &self.loaded[nidx] {
            DecodedNode::Leaf { items, .. } => {
                let k = items[top.next_idx].0;
                if k.obj_id > MAX_REAL_INO {
                    self.stack.clear();
                    return OffFront::Eof;
                }
                OffFront::LeafItem {
                    key: k,
                    node_idx: nidx,
                    slot_idx: top.next_idx,
                }
            }
            DecodedNode::Internal { children, .. } => {
                let c = children[top.next_idx];
                if c.min_key.obj_id > MAX_REAL_INO {
                    self.stack.clear();
                    return OffFront::Eof;
                }
                let c_end = if top.next_idx + 1 < children.len() {
                    Some(children[top.next_idx + 1].min_key)
                } else {
                    top.end_key
                };
                OffFront::Subtree {
                    level: top.level - 1,
                    block: c.child_block,
                    child_gen: c.child_gen,
                    min_key: c.min_key,
                    end_key: c_end,
                }
            }
        }
    }

    fn skip_subtree(&mut self) {
        if let Some(top) = self.stack.last_mut() {
            if top.children.is_none() {
                self.stack.clear();
                return;
            }
            top.next_idx += 1;
        }
        self.normalize();
    }

    fn advance_leaf(&mut self) {
        if let Some(top) = self.stack.last_mut() {
            top.next_idx += 1;
        }
        self.normalize();
    }

    fn descend(&mut self, dev: &BlockDevice, sb: &Superblock) -> FsResult<()> {
        self.normalize();
        let Some(top) = self.stack.last().copied() else {
            return Ok(());
        };
        if top.children.is_none() {
            let exp = NodeExpectation {
                node_type: NODE_TYPE_META,
                expected_level: top.level,
                expected_gen: None,
                max_parent_gen: self.max_parent_gen,
                self_block: top.block,
                uuid: sb.uuid,
                data_start_block: sb.data_start_block,
                total_blocks: sb.total_blocks,
                key_lo: None,
                key_hi: None,
            };
            let node = read_verified_node(dev, &exp)?;
            self.nodes_visited += 1;
            let cnt = match &node {
                DecodedNode::Internal { children, .. } => children.len(),
                DecodedNode::Leaf { items, .. } => items.len(),
            };
            let idx = self.loaded.len();
            self.loaded.push(node);
            if let Some(t) = self.stack.last_mut() {
                t.children = Some(idx);
                t.leaf_len = cnt;
                t.next_idx = 0;
            }
            self.normalize();
            return Ok(());
        }
        let nidx = top.children.unwrap();
        let (child, c_end, parent_gen) = match &self.loaded[nidx] {
            DecodedNode::Internal {
                generation,
                children,
            } => {
                let c = children[top.next_idx];
                let ce = if top.next_idx + 1 < children.len() {
                    Some(children[top.next_idx + 1].min_key)
                } else {
                    top.end_key
                };
                (c, ce, *generation)
            }
            DecodedNode::Leaf { .. } => return Ok(()),
        };
        let exp = NodeExpectation {
            node_type: NODE_TYPE_META,
            expected_level: top.level - 1,
            expected_gen: Some(child.child_gen),
            max_parent_gen: parent_gen,
            self_block: child.child_block,
            uuid: sb.uuid,
            data_start_block: sb.data_start_block,
            total_blocks: sb.total_blocks,
            key_lo: Some(child.min_key),
            key_hi: c_end,
        };
        let node = read_verified_node(dev, &exp)?;
        self.nodes_visited += 1;
        let cnt = match &node {
            DecodedNode::Internal { children, .. } => children.len(),
            DecodedNode::Leaf { items, .. } => items.len(),
        };
        let c_idx = self.loaded.len();
        self.loaded.push(node);
        if let Some(t) = self.stack.last_mut() {
            t.next_idx += 1;
        }
        self.stack.push(OffLevel {
            level: top.level - 1,
            block: child.child_block,
            node_gen: child.child_gen,
            min_key: child.min_key,
            end_key: c_end,
            next_idx: 0,
            children: Some(c_idx),
            leaf_len: cnt,
        });
        self.normalize();
        Ok(())
    }

    fn seek_to(
        &mut self,
        dev: &BlockDevice,
        sb: &Superblock,
        target: crate::btree_v3::BTreeKey,
    ) -> FsResult<()> {
        if target.obj_id > MAX_REAL_INO {
            self.stack.clear();
            return Ok(());
        }
        while !self.stack.is_empty() {
            self.normalize();
            let Some(&top) = self.stack.last() else {
                break;
            };
            if let Some(ek) = top.end_key
                && ek <= target
            {
                self.stack.pop();
                continue;
            }
            let Some(nidx) = top.children else {
                if target == crate::btree_v3::BTreeKey::new(0, 0, 0) {
                    return Ok(());
                }
                self.descend(dev, sb)?;
                continue;
            };
            match &self.loaded[nidx] {
                DecodedNode::Leaf { items, .. } => {
                    let pos =
                        items[top.next_idx..].partition_point(|(k, _)| *k < target) + top.next_idx;
                    self.stack.last_mut().unwrap().next_idx = pos;
                    self.normalize();
                    return Ok(());
                }
                DecodedNode::Internal { children, .. } => {
                    let lo = children[top.next_idx..].partition_point(|c| c.min_key <= target)
                        + top.next_idx;
                    let idx = lo.saturating_sub(1).max(top.next_idx);
                    self.stack.last_mut().unwrap().next_idx = idx;
                    if idx >= children.len() {
                        self.normalize();
                        continue;
                    }
                    if children[idx].min_key < target {
                        self.descend(dev, sb)?;
                    } else {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }
}

pub struct OfflineImageSource<'a> {
    dev: &'a BlockDevice,
    sb: Superblock,
    snaps_by_name: BTreeMap<String, SnapInfo>,
    snaps_by_id: BTreeMap<u64, SnapInfo>,
}

impl<'a> OfflineImageSource<'a> {
    pub fn open(dev: &'a BlockDevice) -> FsResult<Self> {
        let raw_sb_vec = dev.read_blocks(0, 1)?;
        let raw_sb: &[u8; BLOCK_SIZE_USIZE] = raw_sb_vec[..BLOCK_SIZE_USIZE]
            .try_into()
            .map_err(|_| FsError::Corrupt("short superblock read".into()))?;
        let sb = Superblock::decode(raw_sb)?;
        let mut snap_visits = BTreeMap::new();
        let snap_items = read_all_items_checked(
            dev,
            &sb,
            sb.snap_root_block,
            sb.snap_tree_height,
            NODE_TYPE_SNAP,
            &mut snap_visits,
        )?;
        let mut snaps_by_name = BTreeMap::new();
        let mut snaps_by_id = BTreeMap::new();
        for (k, v) in snap_items {
            if k.item_type == crate::btree_v3::SNAP_ITEM_LIVE {
                let sli = SnapLiveItem::decode(&v)?;
                let name = String::from_utf8_lossy(&sli.name).into_owned();
                let root_gen = if sli.meta_root_block != 0 && sli.meta_tree_height > 0 {
                    let exp = NodeExpectation {
                        node_type: NODE_TYPE_META,
                        expected_level: sli.meta_tree_height - 1,
                        expected_gen: None,
                        max_parent_gen: sb.generation,
                        self_block: sli.meta_root_block,
                        uuid: sb.uuid,
                        data_start_block: sb.data_start_block,
                        total_blocks: sb.total_blocks,
                        key_lo: None,
                        key_hi: None,
                    };
                    match read_verified_node(dev, &exp)? {
                        DecodedNode::Internal { generation, .. }
                        | DecodedNode::Leaf { generation, .. } => generation,
                    }
                } else {
                    0
                };
                let info = SnapInfo {
                    id: k.obj_id,
                    created_ts: sli.created_ts,
                    meta_root_block: sli.meta_root_block,
                    meta_tree_height: sli.meta_tree_height,
                    snap_gen: root_gen,
                    vol_uuid: sb.uuid,
                };
                snaps_by_id.insert(info.id, info);
                snaps_by_name.insert(name, info);
            }
        }
        Ok(Self {
            dev,
            sb,
            snaps_by_name,
            snaps_by_id,
        })
    }

    pub fn total_meta_nodes(&self, snap_id: u64) -> FsResult<u64> {
        let s = self.snaps_by_id.get(&snap_id).ok_or(FsError::NotFound)?;
        let mut visits = BTreeMap::new();
        let _ = read_all_items_checked(
            self.dev,
            &self.sb,
            s.meta_root_block,
            s.meta_tree_height,
            NODE_TYPE_META,
            &mut visits,
        )?;
        Ok(visits.len() as u64)
    }

    fn scan_inode_items(
        &self,
        snap: SnapInfo,
        ino: u64,
    ) -> FsResult<Vec<(crate::btree_v3::BTreeKey, Vec<u8>)>> {
        if snap.meta_root_block == 0 || snap.meta_tree_height == 0 {
            return Ok(Vec::new());
        }
        let start = crate::btree_v3::BTreeKey::new(ino, 0, 0);
        let end = crate::btree_v3::BTreeKey::new(ino, u8::MAX, u64::MAX);
        let mut out = Vec::new();
        let mut stack = vec![NodeExpectation {
            node_type: NODE_TYPE_META,
            expected_level: snap.meta_tree_height - 1,
            expected_gen: None,
            max_parent_gen: self.sb.generation,
            self_block: snap.meta_root_block,
            uuid: self.sb.uuid,
            data_start_block: self.sb.data_start_block,
            total_blocks: self.sb.total_blocks,
            key_lo: None,
            key_hi: None,
        }];
        while let Some(exp) = stack.pop() {
            match read_verified_node(self.dev, &exp)? {
                DecodedNode::Leaf { items, .. } => {
                    for (k, v) in items {
                        if k >= start && k <= end {
                            out.push((k, v));
                        }
                    }
                }
                DecodedNode::Internal {
                    generation,
                    children,
                } => {
                    for i in (0..children.len()).rev() {
                        let c = children[i];
                        let hi = if i + 1 < children.len() {
                            Some(children[i + 1].min_key)
                        } else {
                            exp.key_hi
                        };
                        if c.min_key > end {
                            continue;
                        }
                        if let Some(h) = hi
                            && h <= start
                        {
                            continue;
                        }
                        stack.push(NodeExpectation {
                            node_type: NODE_TYPE_META,
                            expected_level: exp.expected_level - 1,
                            expected_gen: Some(c.child_gen),
                            max_parent_gen: generation,
                            self_block: c.child_block,
                            uuid: self.sb.uuid,
                            data_start_block: self.sb.data_start_block,
                            total_blocks: self.sb.total_blocks,
                            key_lo: Some(c.min_key),
                            key_hi: hi,
                        });
                    }
                }
            }
        }
        Ok(out)
    }
}

fn end_lte(end: Option<crate::btree_v3::BTreeKey>, k: crate::btree_v3::BTreeKey) -> bool {
    match end {
        Some(ek) => ek <= k,
        None => false,
    }
}

fn decode_inode_bundle_from_raw(
    items: &[(crate::btree_v3::BTreeKey, Vec<u8>)],
) -> FsResult<InodeSnapshotBundle> {
    let mut bundle = InodeSnapshotBundle::default();
    let mut syms: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut xparts: BTreeMap<u64, (Vec<u8>, usize, Vec<u8>)> = BTreeMap::new();

    for (k, v) in items {
        match k.item_type {
            META_ITEM_INODE => {
                bundle.attr = Some(MetaInodeItem::decode(v)?);
            }
            META_ITEM_INLINE_DATA => {
                bundle.inline_data = Some(v.clone());
            }
            META_ITEM_EXTENT => {
                bundle
                    .extents
                    .push((k.item_key, MetaExtentItem::decode(v)?));
            }
            META_ITEM_DIR_INDEX => {
                let d = MetaDirIndexItem::decode(v)?;
                bundle.dir_entries.insert(d.name, (d.child_ino, d.d_type));
            }
            META_ITEM_SYMLINK_CHUNK => {
                syms.push((k.item_key, v.clone()));
            }
            META_ITEM_VERITY_ROOT => {
                if k.item_key != 0 {
                    return Err(FsError::Corrupt("invalid META_ITEM_VERITY_ROOT key".into()));
                }
                bundle.verity_root = Some(MetaVerityRootItem::decode(v)?);
            }
            META_ITEM_XATTR_CHUNK => {
                let base = k.item_key >> 8;
                let chunk_idx = k.item_key & 0xFF;
                if chunk_idx == 0 {
                    if v.len() < 6 {
                        return Err(FsError::Corrupt("short xattr chunk header".into()));
                    }
                    let nlen = u16::from_le_bytes(v[0..2].try_into().unwrap()) as usize;
                    let tlen = u32::from_le_bytes(v[2..6].try_into().unwrap()) as usize;
                    if nlen == 0
                        || nlen > MAX_XATTR_NAME_LEN
                        || tlen > MAX_XATTR_VALUE_LEN
                        || 6 + nlen > v.len()
                    {
                        return Err(FsError::Corrupt("invalid xattr chunk lengths".into()));
                    }
                    let name = v[6..6 + nlen].to_vec();
                    let mut val = Vec::with_capacity(tlen);
                    val.extend_from_slice(&v[6 + nlen..]);
                    xparts.insert(base, (name, tlen, val));
                } else if let Some(entry) = xparts.get_mut(&base) {
                    entry.2.extend_from_slice(v);
                }
            }
            _ => {}
        }
    }

    if !syms.is_empty() {
        syms.sort_unstable_by_key(|(idx, _)| *idx);
        let mut s = Vec::new();
        for (_, part) in syms {
            s.extend_from_slice(&part);
        }
        bundle.symlink = Some(s);
    }
    for (_, (name, tlen, mut val)) in xparts {
        val.truncate(tlen);
        bundle.xattrs.push((name, val));
    }
    Ok(bundle)
}

impl SnapshotMetaSource for OfflineImageSource<'_> {
    fn snap_info(&mut self, name: &str) -> FsResult<SnapInfo> {
        self.snaps_by_name
            .get(name)
            .copied()
            .ok_or(FsError::NotFound)
    }

    fn diff_inodes(
        &mut self,
        base_snap_id: Option<u64>,
        tgt_snap_id: u64,
    ) -> FsResult<(Vec<SnapDiffEntry>, DiffStats)> {
        let tgt = *self
            .snaps_by_id
            .get(&tgt_snap_id)
            .ok_or(FsError::NotFound)?;
        let base_opt = match base_snap_id {
            Some(bid) => Some(*self.snaps_by_id.get(&bid).ok_or(FsError::NotFound)?),
            None => None,
        };

        let mut cur_a = match base_opt {
            Some(b) => OffCursor::new(b.meta_root_block, b.meta_tree_height, self.sb.generation),
            None => OffCursor::empty(),
        };
        let mut cur_b = OffCursor::new(
            tgt.meta_root_block,
            tgt.meta_tree_height,
            self.sb.generation,
        );

        let mut entries = Vec::new();
        let mut nodes_pruned = 0u64;

        loop {
            let fa = cur_a.peek();
            let fb = cur_b.peek();
            let hit: Option<(u64, u8)> = match (fa, fb) {
                (OffFront::Eof, OffFront::Eof) => break,
                (OffFront::Eof, OffFront::Subtree { .. }) => {
                    cur_b.descend(self.dev, &self.sb)?;
                    None
                }
                (OffFront::Eof, OffFront::LeafItem { key, .. }) => Some((key.obj_id, DIFF_ADDED)),
                (OffFront::Subtree { .. }, OffFront::Eof) => {
                    cur_a.descend(self.dev, &self.sb)?;
                    None
                }
                (OffFront::LeafItem { key, .. }, OffFront::Eof) => Some((key.obj_id, DIFF_DELETED)),
                (
                    OffFront::LeafItem {
                        key: ka,
                        node_idx: na,
                        slot_idx: sa,
                    },
                    OffFront::LeafItem {
                        key: kb,
                        node_idx: nb,
                        slot_idx: sb_idx,
                    },
                ) => {
                    if ka < kb {
                        let k = if ka.item_type == META_ITEM_INODE {
                            DIFF_DELETED
                        } else {
                            DIFF_MODIFIED
                        };
                        Some((ka.obj_id, k))
                    } else if kb < ka {
                        let k = if kb.item_type == META_ITEM_INODE {
                            DIFF_ADDED
                        } else {
                            DIFF_MODIFIED
                        };
                        Some((kb.obj_id, k))
                    } else {
                        let va = match &cur_a.loaded[na] {
                            DecodedNode::Leaf { items, .. } => &items[sa].1,
                            _ => unreachable!(),
                        };
                        let vb = match &cur_b.loaded[nb] {
                            DecodedNode::Leaf { items, .. } => &items[sb_idx].1,
                            _ => unreachable!(),
                        };
                        if va != vb {
                            Some((ka.obj_id, DIFF_MODIFIED))
                        } else {
                            cur_a.advance_leaf();
                            cur_b.advance_leaf();
                            None
                        }
                    }
                }
                (
                    OffFront::Subtree {
                        min_key, end_key, ..
                    },
                    OffFront::LeafItem { key: kb, .. },
                ) => {
                    if end_lte(end_key, kb) || kb >= min_key {
                        cur_a.descend(self.dev, &self.sb)?;
                        None
                    } else {
                        let k = if kb.item_type == META_ITEM_INODE {
                            DIFF_ADDED
                        } else {
                            DIFF_MODIFIED
                        };
                        Some((kb.obj_id, k))
                    }
                }
                (
                    OffFront::LeafItem { key: ka, .. },
                    OffFront::Subtree {
                        min_key, end_key, ..
                    },
                ) => {
                    if end_lte(end_key, ka) || ka >= min_key {
                        cur_b.descend(self.dev, &self.sb)?;
                        None
                    } else {
                        let k = if ka.item_type == META_ITEM_INODE {
                            DIFF_DELETED
                        } else {
                            DIFF_MODIFIED
                        };
                        Some((ka.obj_id, k))
                    }
                }
                (
                    OffFront::Subtree {
                        level: la,
                        block: ba,
                        child_gen: _ga,
                        min_key: ma,
                        end_key: ea,
                    },
                    OffFront::Subtree {
                        level: lb,
                        block: bb,
                        child_gen: _gb,
                        min_key: mb,
                        end_key: eb,
                    },
                ) => {
                    if la == lb && ba == bb {
                        cur_a.skip_subtree();
                        cur_b.skip_subtree();
                        nodes_pruned += 1;
                        None
                    } else if end_lte(ea, mb) {
                        cur_a.descend(self.dev, &self.sb)?;
                        None
                    } else if end_lte(eb, ma) {
                        cur_b.descend(self.dev, &self.sb)?;
                        None
                    } else if la > lb {
                        cur_a.descend(self.dev, &self.sb)?;
                        None
                    } else if lb > la {
                        cur_b.descend(self.dev, &self.sb)?;
                        None
                    } else if ma < mb {
                        cur_a.descend(self.dev, &self.sb)?;
                        None
                    } else if mb < ma {
                        cur_b.descend(self.dev, &self.sb)?;
                        None
                    } else if ea == eb {
                        cur_a.descend(self.dev, &self.sb)?;
                        cur_b.descend(self.dev, &self.sb)?;
                        None
                    } else {
                        let a_wider = match (ea, eb) {
                            (None, Some(_)) => true,
                            (Some(a), Some(b)) => a >= b,
                            (None, None) => true,
                            (Some(_), None) => false,
                        };
                        if a_wider {
                            cur_a.descend(self.dev, &self.sb)?;
                        } else {
                            cur_b.descend(self.dev, &self.sb)?;
                        }
                        None
                    }
                }
            };

            if let Some((ino, kind)) = hit {
                entries.push(SnapDiffEntry { ino, kind });
                let nk = crate::btree_v3::BTreeKey::new(ino.saturating_add(1), 0, 0);
                cur_a.seek_to(self.dev, &self.sb, nk)?;
                cur_b.seek_to(self.dev, &self.sb, nk)?;
            }
        }

        let stats = DiffStats {
            nodes_visited: cur_a.nodes_visited + cur_b.nodes_visited,
            nodes_pruned,
            changed_inodes: entries.len() as u64,
        };
        Ok((entries, stats))
    }

    fn read_inode_bundle(&mut self, snap_id: u64, ino: u64) -> FsResult<InodeSnapshotBundle> {
        let snap = *self.snaps_by_id.get(&snap_id).ok_or(FsError::NotFound)?;
        let raw = self.scan_inode_items(snap, ino)?;
        decode_inode_bundle_from_raw(&raw)
    }

    fn read_file_range(
        &mut self,
        snap_id: u64,
        ino: u64,
        offset: u64,
        len: usize,
    ) -> FsResult<Vec<u8>> {
        let snap = *self.snaps_by_id.get(&snap_id).ok_or(FsError::NotFound)?;
        let raw = self.scan_inode_items(snap, ino)?;
        let bundle = decode_inode_bundle_from_raw(&raw)?;
        let attr = bundle.attr.ok_or(FsError::NotFound)?;
        if offset >= attr.size || len == 0 {
            return Ok(Vec::new());
        }
        let want = ((attr.size - offset) as usize).min(len);
        if let Some(idata) = bundle.inline_data {
            let s = (offset as usize).min(idata.len());
            let e = s.saturating_add(want).min(idata.len());
            return Ok(idata[s..e].to_vec());
        }

        let mut crc_chunks: BTreeMap<u64, [u32; 256]> = BTreeMap::new();
        for (k, v) in &raw {
            if k.item_type == META_ITEM_BLOCK_CRC {
                let (soff, vals) = decode_block_crc_chunk(v)?;
                let mut arr = [0u32; 256];
                for (i, &c) in vals.iter().enumerate() {
                    arr[soff as usize + i] = c;
                }
                crc_chunks.insert(k.item_key, arr);
            }
        }

        let mut out = vec![0u8; want];
        let end_off = offset + want as u64;
        for (ext_off, ext) in &bundle.extents {
            let ext_end = ext_off.saturating_add(ext.logical_len);
            if ext_end <= offset || *ext_off >= end_off {
                continue;
            }
            let phys_buf = self
                .dev
                .read_blocks(ext.phys_block, ext.phys_blocks as usize)?;
            let is_compressed = (ext.phys_blocks * BLOCK_SIZE_U64) < ext.logical_len;
            let logical_buf = if is_compressed {
                decompress_extent(&phys_buf, ext.logical_len as usize)?
            } else {
                // Verify per-4K hardware CRC32C when present on uncompressed extents
                if self.sb.checksum_mode == ChecksumMode::Crc32c {
                    for bi in 0..ext.phys_blocks {
                        let lblk = ext_off / BLOCK_SIZE_U64 + bi;
                        let cid = lblk / 256;
                        let slot = (lblk % 256) as usize;
                        if let Some(arr) = crc_chunks.get(&cid)
                            && arr[slot] != 0
                        {
                            let blk = &phys_buf[bi as usize * BLOCK_SIZE_USIZE
                                ..(bi as usize + 1) * BLOCK_SIZE_USIZE];
                            if nonzero_crc(crc32c(blk)) != arr[slot] {
                                return Err(FsError::Corrupt(format!(
                                    "snapshot CRC32C mismatch at ino {ino} block {lblk}"
                                )));
                            }
                        }
                    }
                }
                phys_buf.to_vec()
            };

            let ov_start = offset.max(*ext_off);
            let ov_end = end_off.min(ext_end);
            let dst_off = (ov_start - offset) as usize;
            let src_off = (ov_start - *ext_off) as usize;
            let copy_len = (ov_end - ov_start) as usize;
            out[dst_off..dst_off + copy_len]
                .copy_from_slice(&logical_buf[src_off..src_off + copy_len]);
        }
        Ok(out)
    }
}

/// Public helper for CLI live-mode to decode streamed raw `(item_type, item_key, val_len, val)` blobs.
pub fn decode_streamed_meta_items(raw_blob: &[u8]) -> FsResult<InodeSnapshotBundle> {
    let mut items = Vec::new();
    let mut pos = 0usize;
    while pos < raw_blob.len() {
        if pos + 13 > raw_blob.len() {
            return Err(FsError::Corrupt("truncated raw meta item header".into()));
        }
        let item_type = raw_blob[pos];
        let item_key = u64::from_le_bytes(raw_blob[pos + 1..pos + 9].try_into().unwrap());
        let val_len = u32::from_le_bytes(raw_blob[pos + 9..pos + 13].try_into().unwrap()) as usize;
        pos += 13;
        if pos + val_len > raw_blob.len() {
            return Err(FsError::Corrupt("truncated raw meta item value".into()));
        }
        items.push((
            crate::btree_v3::BTreeKey::new(0, item_type, item_key),
            raw_blob[pos..pos + val_len].to_vec(),
        ));
        pos += val_len;
    }
    decode_inode_bundle_from_raw(&items)
}

// =============================================================================
// GSND Stream Serialization (`granfs send`)
// =============================================================================

fn write_record<W: Write>(
    w: &mut W,
    rec_type: u8,
    payload: &[u8],
    running_crc: &mut u32,
    count: &mut u64,
) -> FsResult<()> {
    let len_u32 = u32::try_from(payload.len())
        .map_err(|_| FsError::InvalidArg("GSND record payload exceeds u32"))?;
    let mut hdr = [0u8; 5];
    hdr[0] = rec_type;
    hdr[1..5].copy_from_slice(&len_u32.to_le_bytes());
    let mut rc = crc32c(&hdr);
    rc = crc32c_append(rc, payload);
    *running_crc = crc32c_append(*running_crc, &hdr);
    *running_crc = crc32c_append(*running_crc, payload);
    *count += 1;
    w.write_all(&hdr).map_err(io_err)?;
    w.write_all(payload).map_err(io_err)?;
    w.write_all(&rc.to_le_bytes()).map_err(io_err)?;
    Ok(())
}

/// Subtract `cover` intervals `[start, start+len)` from `target = [t_start, t_end)`.
fn uncovered_subranges(t_start: u64, t_end: u64, cover: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut rem = vec![(t_start, t_end)];
    for &(cs, ce) in cover {
        let mut next = Vec::new();
        for (rs, re) in rem {
            if ce <= rs || cs >= re {
                next.push((rs, re));
            } else {
                if rs < cs {
                    next.push((rs, cs));
                }
                if ce < re {
                    next.push((ce, re));
                }
            }
        }
        rem = next;
    }
    rem
}

pub fn encode_send_stream<S: SnapshotMetaSource, W: Write>(
    src: &mut S,
    base_snap_name: Option<&str>,
    tgt_snap_name: &str,
    out: &mut W,
) -> FsResult<SendSummary> {
    let tgt = src.snap_info(tgt_snap_name)?;
    let base_opt = match base_snap_name {
        Some(bn) => Some(src.snap_info(bn)?),
        None => None,
    };
    if let Some(base) = base_opt
        && base.vol_uuid != tgt.vol_uuid
    {
        return Err(FsError::InvalidArg(
            "base and target snapshots belong to different GRANFS volumes",
        ));
    }

    let (diff_ents, dstats) = src.diff_inodes(base_opt.map(|b| b.id), tgt.id)?;

    // Build 64-byte GSND header
    let mut hdr = [0u8; GSND_HEADER_LEN];
    hdr[0..4].copy_from_slice(&GSND_MAGIC);
    hdr[4..8].copy_from_slice(&GSND_VERSION.to_le_bytes());
    let flags = if base_opt.is_some() {
        GSND_FLAG_INCREMENTAL
    } else {
        0
    };
    hdr[8..12].copy_from_slice(&flags.to_le_bytes());
    hdr[16..32].copy_from_slice(&tgt.vol_uuid);
    let base_id = base_opt.map_or(0, |b| b.id);
    let base_gen = base_opt.map_or(0, |b| b.snap_gen);
    hdr[32..40].copy_from_slice(&base_id.to_le_bytes());
    hdr[40..48].copy_from_slice(&base_gen.to_le_bytes());
    hdr[48..56].copy_from_slice(&tgt.id.to_le_bytes());
    hdr[56..64].copy_from_slice(&tgt.snap_gen.to_le_bytes());
    let mut hcrc = crc32c(&hdr[0..12]);
    hcrc = crc32c_append(hcrc, &hdr[16..GSND_HEADER_LEN]);
    hdr[12..16].copy_from_slice(&hcrc.to_le_bytes());

    let mut bw = BufWriter::new(out);
    bw.write_all(&hdr).map_err(io_err)?;

    let mut running_crc = crc32c(&hdr);
    let mut records_sent = 0u64;
    let mut data_bytes_sent = 0u64;

    for ent in &diff_ents {
        if ent.kind == DIFF_DELETED {
            let p = ent.ino.to_le_bytes();
            write_record(
                &mut bw,
                REC_DELETE_INODE,
                &p,
                &mut running_crc,
                &mut records_sent,
            )?;
            continue;
        }

        let tgt_b = src.read_inode_bundle(tgt.id, ent.ino)?;
        let Some(attr) = tgt_b.attr else {
            continue;
        };
        let is_dir = (attr.mode & libc::S_IFMT) == libc::S_IFDIR;
        let is_lnk = (attr.mode & libc::S_IFMT) == libc::S_IFLNK;
        let is_reg = (attr.mode & libc::S_IFMT) == libc::S_IFREG;

        // 1. Inode metadata
        let mut mp = Vec::with_capacity(77);
        mp.extend_from_slice(&ent.ino.to_le_bytes());
        mp.extend_from_slice(&attr.mode.to_le_bytes());
        mp.extend_from_slice(&attr.uid.to_le_bytes());
        mp.extend_from_slice(&attr.gid.to_le_bytes());
        mp.extend_from_slice(&attr.nlink.to_le_bytes());
        mp.extend_from_slice(&attr.rdev.to_le_bytes());
        mp.extend_from_slice(
            &(attr.fs_flags & !(INODE_F_EPHEMERAL | INODE_F_VERITY)).to_le_bytes(),
        );
        mp.extend_from_slice(&attr.size.to_le_bytes());
        mp.extend_from_slice(&attr.atime.sec.to_le_bytes());
        mp.extend_from_slice(&attr.atime.nsec.to_le_bytes());
        mp.extend_from_slice(&attr.mtime.sec.to_le_bytes());
        mp.extend_from_slice(&attr.mtime.nsec.to_le_bytes());
        mp.extend_from_slice(&attr.ctime.sec.to_le_bytes());
        mp.extend_from_slice(&attr.ctime.nsec.to_le_bytes());
        mp.push(attr.inline_flags);
        write_record(
            &mut bw,
            REC_INODE_META,
            &mp,
            &mut running_crc,
            &mut records_sent,
        )?;

        // 2. Xattrs
        if ent.kind == DIFF_MODIFIED {
            write_record(
                &mut bw,
                REC_XATTR_CLEAR,
                &ent.ino.to_le_bytes(),
                &mut running_crc,
                &mut records_sent,
            )?;
        }
        for (xn, xv) in &tgt_b.xattrs {
            if xn == b"user.granfs.ephemeral" {
                continue;
            }
            let mut xp = Vec::with_capacity(14 + xn.len() + xv.len());
            xp.extend_from_slice(&ent.ino.to_le_bytes());
            xp.extend_from_slice(&(xn.len() as u16).to_le_bytes());
            xp.extend_from_slice(&(xv.len() as u32).to_le_bytes());
            xp.extend_from_slice(xn);
            xp.extend_from_slice(xv);
            write_record(
                &mut bw,
                REC_XATTR_SET,
                &xp,
                &mut running_crc,
                &mut records_sent,
            )?;
        }

        // 3. Symlink
        if is_lnk {
            let sym = tgt_b.symlink.as_deref().unwrap_or(&[]);
            let mut sp = Vec::with_capacity(12 + sym.len());
            sp.extend_from_slice(&ent.ino.to_le_bytes());
            sp.extend_from_slice(&(sym.len() as u32).to_le_bytes());
            sp.extend_from_slice(sym);
            write_record(
                &mut bw,
                REC_SYMLINK,
                &sp,
                &mut running_crc,
                &mut records_sent,
            )?;
        }

        // 4. File data (inline vs birth_gen-filtered extents)
        if is_reg {
            if let Some(idata) = &tgt_b.inline_data {
                let mut ip = Vec::with_capacity(16 + idata.len());
                ip.extend_from_slice(&ent.ino.to_le_bytes());
                ip.extend_from_slice(&attr.size.to_le_bytes());
                ip.extend_from_slice(idata);
                data_bytes_sent += idata.len() as u64;
                write_record(
                    &mut bw,
                    REC_INLINE_DATA,
                    &ip,
                    &mut running_crc,
                    &mut records_sent,
                )?;
            } else {
                let base_b_opt = if ent.kind == DIFF_MODIFIED {
                    if let Some(base) = base_opt {
                        Some(src.read_inode_bundle(base.id, ent.ino)?)
                    } else {
                        None
                    }
                } else {
                    None
                };

                // Detect sparse holes punched out since base snapshot within [0..attr.size)
                if let Some(ref base_b) = base_b_opt {
                    let tgt_cov: Vec<(u64, u64)> = tgt_b
                        .extents
                        .iter()
                        .map(|(o, e)| (*o, o.saturating_add(e.logical_len)))
                        .collect();
                    for (boff, bext) in &base_b.extents {
                        let start = *boff;
                        let end = boff.saturating_add(bext.logical_len).min(attr.size);
                        if start >= end {
                            continue;
                        }
                        for (hs, he) in uncovered_subranges(start, end, &tgt_cov) {
                            let mut hp = Vec::with_capacity(24);
                            hp.extend_from_slice(&ent.ino.to_le_bytes());
                            hp.extend_from_slice(&hs.to_le_bytes());
                            hp.extend_from_slice(&(he - hs).to_le_bytes());
                            write_record(
                                &mut bw,
                                REC_PUNCH_HOLE,
                                &hp,
                                &mut running_crc,
                                &mut records_sent,
                            )?;
                        }
                    }
                }

                for (ext_off, ext) in &tgt_b.extents {
                    if ent.kind == DIFF_MODIFIED && ext.birth_gen <= base_gen {
                        // birth_gen filtering: skip unmodified extents in O(1)!
                        continue;
                    }
                    let ext_bytes_total = ext.logical_len.min(attr.size.saturating_sub(*ext_off));
                    let mut done = 0u64;
                    while done < ext_bytes_total {
                        let chunk =
                            (ext_bytes_total - done).min(GSND_DATA_CHUNK_MAX as u64) as usize;
                        let data = src.read_file_range(tgt.id, ent.ino, *ext_off + done, chunk)?;
                        let mut ep = Vec::with_capacity(36 + data.len());
                        ep.extend_from_slice(&ent.ino.to_le_bytes());
                        ep.extend_from_slice(&(*ext_off + done).to_le_bytes());
                        ep.extend_from_slice(&(data.len() as u64).to_le_bytes());
                        ep.extend_from_slice(&ext.birth_gen.to_le_bytes());
                        ep.extend_from_slice(&(data.len() as u32).to_le_bytes());
                        ep.extend_from_slice(&data);
                        data_bytes_sent += data.len() as u64;
                        write_record(
                            &mut bw,
                            REC_EXTENT_DATA,
                            &ep,
                            &mut running_crc,
                            &mut records_sent,
                        )?;
                        done += data.len() as u64;
                        if data.is_empty() {
                            break;
                        }
                    }
                }
            }
            if let Some(vr) = tgt_b.verity_root {
                let mut vp = Vec::with_capacity(8 + VERITY_ROOT_ENCODED_LEN);
                vp.extend_from_slice(&ent.ino.to_le_bytes());
                vp.extend_from_slice(&vr.encode());
                write_record(
                    &mut bw,
                    REC_VERITY_ROOT,
                    &vp,
                    &mut running_crc,
                    &mut records_sent,
                )?;
            }
        }

        // 5. Directory link deltas
        if is_dir {
            if let Some(base) = base_opt
                && ent.kind == DIFF_MODIFIED
            {
                let base_b = src.read_inode_bundle(base.id, ent.ino)?;
                for (name, (bc_ino, bc_dt)) in &base_b.dir_entries {
                    validate_name(name)?;
                    if tgt_b.dir_entries.get(name) != Some(&(*bc_ino, *bc_dt)) {
                        let mut up = Vec::with_capacity(10 + name.len());
                        up.extend_from_slice(&ent.ino.to_le_bytes());
                        up.extend_from_slice(&(name.len() as u16).to_le_bytes());
                        up.extend_from_slice(name);
                        write_record(
                            &mut bw,
                            REC_DIR_UNLINK,
                            &up,
                            &mut running_crc,
                            &mut records_sent,
                        )?;
                    }
                }
                for (name, (tc_ino, tc_dt)) in &tgt_b.dir_entries {
                    validate_name(name)?;
                    if base_b.dir_entries.get(name) != Some(&(*tc_ino, *tc_dt)) {
                        let mut lp = Vec::with_capacity(19 + name.len());
                        lp.extend_from_slice(&ent.ino.to_le_bytes());
                        lp.extend_from_slice(&tc_ino.to_le_bytes());
                        lp.push(*tc_dt);
                        lp.extend_from_slice(&(name.len() as u16).to_le_bytes());
                        lp.extend_from_slice(name);
                        write_record(
                            &mut bw,
                            REC_DIR_LINK,
                            &lp,
                            &mut running_crc,
                            &mut records_sent,
                        )?;
                    }
                }
            } else {
                for (name, (tc_ino, tc_dt)) in &tgt_b.dir_entries {
                    validate_name(name)?;
                    let mut lp = Vec::with_capacity(19 + name.len());
                    lp.extend_from_slice(&ent.ino.to_le_bytes());
                    lp.extend_from_slice(&tc_ino.to_le_bytes());
                    lp.push(*tc_dt);
                    lp.extend_from_slice(&(name.len() as u16).to_le_bytes());
                    lp.extend_from_slice(name);
                    write_record(
                        &mut bw,
                        REC_DIR_LINK,
                        &lp,
                        &mut running_crc,
                        &mut records_sent,
                    )?;
                }
            }
        }
    }

    // Final REC_END trailer commits running stream CRC and exact record count BEFORE REC_END
    let mut end_p = Vec::with_capacity(12);
    end_p.extend_from_slice(&records_sent.to_le_bytes());
    end_p.extend_from_slice(&running_crc.to_le_bytes());
    let mut dummy_crc = 0u32;
    let mut dummy_cnt = 0u64;
    write_record(&mut bw, REC_END, &end_p, &mut dummy_crc, &mut dummy_cnt)?;
    bw.flush().map_err(io_err)?;

    Ok(SendSummary {
        changed_inodes: dstats.changed_inodes,
        records_sent,
        data_bytes_sent,
        nodes_visited: dstats.nodes_visited,
        nodes_pruned: dstats.nodes_pruned,
    })
}

// =============================================================================
// Stream Verification, Out-of-Tree State Map (.gmap), & `granfs recv`
// =============================================================================

#[derive(Clone, Debug)]
struct DecodedInodeMeta {
    ino: u64,
    mode: u32,
    uid: u32,
    gid: u32,
    rdev: u32,
    size: u64,
    atime: Timestamp,
    mtime: Timestamp,
}

#[derive(Clone)]
enum VerifiedRecord {
    InodeMeta(DecodedInodeMeta),
    ExtentRef {
        ino: u64,
        logical_offset: u64,
        spool_offset: u64,
        data_len: usize,
    },
    InlineData {
        ino: u64,
        size: u64,
        data: Vec<u8>,
    },
    Symlink {
        ino: u64,
        target: Vec<u8>,
    },
    XattrClear {
        ino: u64,
    },
    XattrSet {
        ino: u64,
        name: Vec<u8>,
        val: Vec<u8>,
    },
    DirLink {
        dir_ino: u64,
        child_ino: u64,
        d_type: u8,
        name: Vec<u8>,
    },
    DirUnlink {
        dir_ino: u64,
        name: Vec<u8>,
    },
    DeleteInode {
        ino: u64,
    },
    PunchHole {
        ino: u64,
        offset: u64,
        len: u64,
    },
    VerityRoot {
        ino: u64,
        root: MetaVerityRootItem,
    },
}

#[derive(Clone, Debug, Default)]
struct RecvStateMap {
    vol_uuid: [u8; 16],
    last_snap_id: u64,
    last_snap_gen: u64,
    dir_entries: BTreeMap<u64, BTreeMap<String, (u64, u8)>>,
    ino_modes: BTreeMap<u64, u32>,
}

const GMAP_MAGIC: [u8; 4] = *b"GMAP";

impl RecvStateMap {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GMAP_MAGIC);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&self.vol_uuid);
        out.extend_from_slice(&self.last_snap_id.to_le_bytes());
        out.extend_from_slice(&self.last_snap_gen.to_le_bytes());
        out.extend_from_slice(&(self.ino_modes.len() as u64).to_le_bytes());
        for (&ino, &mode) in &self.ino_modes {
            out.extend_from_slice(&ino.to_le_bytes());
            out.extend_from_slice(&mode.to_le_bytes());
        }
        out.extend_from_slice(&(self.dir_entries.len() as u64).to_le_bytes());
        for (&dir_ino, entries) in &self.dir_entries {
            out.extend_from_slice(&dir_ino.to_le_bytes());
            out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (name, &(cino, dt)) in entries {
                out.extend_from_slice(&cino.to_le_bytes());
                out.push(dt);
                out.extend_from_slice(&(name.len() as u16).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
            }
        }
        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    fn decode(raw: &[u8]) -> FsResult<Self> {
        if raw.len() < 48 || raw[0..4] != GMAP_MAGIC {
            return Err(FsError::Corrupt("invalid .gmap header".into()));
        }
        let body_len = raw.len() - 4;
        let stored = u32::from_le_bytes(raw[body_len..].try_into().unwrap());
        if crc32c(&raw[..body_len]) != stored {
            return Err(FsError::Corrupt(".gmap CRC32C mismatch".into()));
        }
        let body = &raw[..body_len];
        let mut pos = 8usize;
        let vol_uuid: [u8; 16] = body[pos..pos + 16].try_into().unwrap();
        pos += 16;
        let last_snap_id = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let last_snap_gen = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let mode_cnt = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let mut ino_modes = BTreeMap::new();
        for _ in 0..mode_cnt {
            if pos + 12 > body.len() {
                return Err(FsError::Corrupt("truncated .gmap ino_modes".into()));
            }
            let ino = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
            let mode = u32::from_le_bytes(body[pos + 8..pos + 12].try_into().unwrap());
            pos += 12;
            ino_modes.insert(ino, mode);
        }
        if pos + 8 > body.len() {
            return Err(FsError::Corrupt("truncated .gmap dir count".into()));
        }
        let dir_cnt = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let mut dir_entries = BTreeMap::new();
        for _ in 0..dir_cnt {
            if pos + 16 > body.len() {
                return Err(FsError::Corrupt("truncated .gmap dir header".into()));
            }
            let dir_ino = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
            let ent_cnt = u64::from_le_bytes(body[pos + 8..pos + 16].try_into().unwrap()) as usize;
            pos += 16;
            let mut m = BTreeMap::new();
            for _ in 0..ent_cnt {
                if pos + 11 > body.len() {
                    return Err(FsError::Corrupt("truncated .gmap dirent".into()));
                }
                let cino = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
                let dt = body[pos + 8];
                let nlen = u16::from_le_bytes(body[pos + 9..pos + 11].try_into().unwrap()) as usize;
                pos += 11;
                if pos + nlen > body.len() {
                    return Err(FsError::Corrupt("truncated .gmap dirent name".into()));
                }
                let name = String::from_utf8(body[pos..pos + nlen].to_vec())
                    .map_err(|_| FsError::Corrupt("non-utf8 .gmap name".into()))?;
                pos += nlen;
                m.insert(name, (cino, dt));
            }
            dir_entries.insert(dir_ino, m);
        }
        if pos != body.len() {
            return Err(FsError::Corrupt("trailing bytes in .gmap".into()));
        }
        Ok(Self {
            vol_uuid,
            last_snap_id,
            last_snap_gen,
            dir_entries,
            ino_modes,
        })
    }

    fn build_parent_index(&self) -> BTreeMap<u64, BTreeSet<(u64, String)>> {
        let mut out: BTreeMap<u64, BTreeSet<(u64, String)>> = BTreeMap::new();
        for (&dir_ino, entries) in &self.dir_entries {
            for (name, &(cino, _)) in entries {
                out.entry(cino).or_default().insert((dir_ino, name.clone()));
            }
        }
        out
    }

    fn resolve_rel_paths(
        target_root: &Path,
        dir_entries: &BTreeMap<u64, BTreeMap<String, (u64, u8)>>,
    ) -> BTreeMap<u64, Vec<PathBuf>> {
        let mut out: BTreeMap<u64, Vec<PathBuf>> = BTreeMap::new();
        out.insert(ROOT_INO, vec![target_root.to_path_buf()]);
        let mut queue = std::collections::VecDeque::new();
        queue.push_back((ROOT_INO, target_root.to_path_buf()));
        let mut seen_dirs = BTreeSet::new();
        seen_dirs.insert(ROOT_INO);
        while let Some((dino, dpath)) = queue.pop_front() {
            if let Some(entries) = dir_entries.get(&dino) {
                for (name, &(cino, dt)) in entries {
                    let cpath = dpath.join(name);
                    out.entry(cino).or_default().push(cpath.clone());
                    if dt == libc::DT_DIR && seen_dirs.insert(cino) {
                        queue.push_back((cino, cpath));
                    }
                }
            }
        }
        out
    }
}

pub fn default_state_map_path(vol_uuid: &[u8; 16], target_dir: &Path) -> FsResult<PathBuf> {
    let meta = std::fs::metadata(target_dir).map_err(io_err)?;
    let uuid_hex: String = vol_uuid.iter().map(|b| format!("{b:02x}")).collect();
    let dir = Path::new("/var/tmp/granfs-recv");
    Ok(dir.join(format!("{uuid_hex}_{}_{}.gmap", meta.dev(), meta.ino())))
}

fn validate_recv_name(name: &[u8]) -> FsResult<String> {
    validate_name(name)?;
    if name.len() > MAX_NAME_LEN {
        return Err(FsError::NameTooLong);
    }
    let s = std::str::from_utf8(name)
        .map_err(|_| FsError::InvalidArg("non-UTF-8 path component in GSND stream"))?;
    if s.contains('/') || s == "." || s == ".." {
        return Err(FsError::InvalidArg("unsafe path traversal in GSND stream"));
    }
    Ok(s.to_string())
}

fn open_spool_file() -> FsResult<(File, PathBuf)> {
    let base = std::env::temp_dir();
    for attempt in 0..32u32 {
        let p = base.join(format!(
            "granfs_recv_{}_{attempt}.spool",
            std::process::id()
        ));
        match OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&p)
        {
            Ok(f) => {
                // Immediately unlink so no stale temp files remain even on crash
                let _ = std::fs::remove_file(&p);
                return Ok((f, p));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_err(e)),
        }
    }
    Err(io_msg("unable to create temporary recv spool file"))
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> FsResult<bool> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = r.read(&mut buf[off..]).map_err(io_err)?;
        if n == 0 {
            if off == 0 {
                return Ok(false);
            }
            return Err(FsError::Corrupt("truncated GSND record".into()));
        }
        off += n;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn apply_inode_content(
    ino: u64,
    path: &Path,
    existing_ok: bool,
    metas: &BTreeMap<u64, DecodedInodeMeta>,
    ino_modes: &BTreeMap<u64, u32>,
    symlinks: &BTreeMap<u64, Vec<u8>>,
    inline_datas: &BTreeMap<u64, (u64, Vec<u8>)>,
    ext_writes: &BTreeMap<u64, Vec<(u64, u64, usize)>>,
    hole_punches: &BTreeMap<u64, Vec<(u64, u64)>>,
    xattr_clears: &BTreeSet<u64>,
    xattr_sets: &BTreeMap<u64, Vec<(Vec<u8>, Vec<u8>)>>,
    staged_ino_paths: &mut BTreeMap<u64, PathBuf>,
    old_paths_by_ino: &BTreeMap<u64, Vec<PathBuf>>,
    spool: &mut File,
    data_bytes_written: &mut u64,
) -> FsResult<()> {
    let mode = metas
        .get(&ino)
        .map(|m| m.mode)
        .or_else(|| ino_modes.get(&ino).copied())
        .unwrap_or(libc::S_IFREG | 0o644);
    let fmt = mode & libc::S_IFMT;

    if fmt == libc::S_IFLNK {
        if let Some(target) = symlinks.get(&ino) {
            if path.symlink_metadata().is_ok() {
                let _ = std::fs::remove_file(path);
            }
            let tgt_str = std::str::from_utf8(target)
                .map_err(|_| FsError::InvalidArg("non-UTF-8 symlink target"))?;
            std::os::unix::fs::symlink(tgt_str, path).map_err(io_err)?;
        }
        return Ok(());
    }

    if (fmt == libc::S_IFIFO || fmt == libc::S_IFCHR || fmt == libc::S_IFBLK)
        && !path.exists()
        && let Some(m) = metas.get(&ino)
        && let Ok(cp) = std::ffi::CString::new(path.to_string_lossy().as_bytes())
    {
        unsafe { libc::mknod(cp.as_ptr(), m.mode, m.rdev as libc::dev_t) };
    }

    if fmt == libc::S_IFREG {
        if let Some(src_stage) = staged_ino_paths.remove(&ino) {
            if path.exists() || path.symlink_metadata().is_ok() {
                let _ = std::fs::remove_file(path);
            }
            std::fs::rename(&src_stage, path).map_err(io_err)?;
        } else if let Some(first_old) = old_paths_by_ino.get(&ino).and_then(|v| v.first())
            && *first_old != path
            && !path.exists()
            && first_old.exists()
        {
            std::fs::hard_link(first_old, path).map_err(io_err)?;
        }

        let need_content = metas.contains_key(&ino)
            || inline_datas.contains_key(&ino)
            || ext_writes.contains_key(&ino)
            || hole_punches.contains_key(&ino);
        if need_content {
            if path.exists() {
                let cur_p = std::fs::metadata(path)
                    .map_err(io_err)?
                    .permissions()
                    .mode();
                if (cur_p & 0o200) == 0 {
                    let _ = std::fs::set_permissions(
                        path,
                        std::fs::Permissions::from_mode(cur_p | 0o200),
                    );
                }
            }
            let mut f = if existing_ok && path.exists() {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(path)
                    .map_err(io_err)?
            } else {
                OpenOptions::new()
                    .create(true)
                    .read(true)
                    .write(true)
                    .truncate(false)
                    .open(path)
                    .map_err(io_err)?
            };
            if let Some((sz, idata)) = inline_datas.get(&ino) {
                f.set_len(0).map_err(io_err)?;
                f.seek(SeekFrom::Start(0)).map_err(io_err)?;
                f.write_all(idata).map_err(io_err)?;
                f.set_len(*sz).map_err(io_err)?;
                *data_bytes_written += idata.len() as u64;
            } else {
                if let Some(holes) = hole_punches.get(&ino) {
                    for &(hoff, hlen) in holes {
                        let zeros = vec![0u8; (hlen as usize).min(GSND_DATA_CHUNK_MAX)];
                        let mut rem = hlen as usize;
                        let mut cur = hoff;
                        f.seek(SeekFrom::Start(cur)).map_err(io_err)?;
                        while rem > 0 {
                            let w = rem.min(zeros.len());
                            f.write_all(&zeros[..w]).map_err(io_err)?;
                            rem -= w;
                            cur += w as u64;
                        }
                        let _ = cur;
                    }
                }
                if let Some(writes) = ext_writes.get(&ino) {
                    let mut buf = Vec::new();
                    for &(loff, soff, dlen) in writes {
                        spool.seek(SeekFrom::Start(soff)).map_err(io_err)?;
                        buf.resize(dlen, 0);
                        spool.read_exact(&mut buf).map_err(io_err)?;
                        f.seek(SeekFrom::Start(loff)).map_err(io_err)?;
                        f.write_all(&buf).map_err(io_err)?;
                        *data_bytes_written += dlen as u64;
                    }
                }
                if let Some(m) = metas.get(&ino) {
                    f.set_len(m.size).map_err(io_err)?;
                }
            }
            f.sync_data().map_err(io_err)?;
        }
    }

    if let Some(m) = metas.get(&ino)
        && let Ok(cp) = std::ffi::CString::new(path.to_string_lossy().as_bytes())
    {
        if unsafe { libc::geteuid() } == 0 {
            unsafe {
                libc::lchown(cp.as_ptr(), m.uid, m.gid);
            }
        }
        if fmt != libc::S_IFLNK {
            let perm = std::fs::Permissions::from_mode(m.mode & 0o7777);
            let _ = std::fs::set_permissions(path, perm);
        }
        let times = [
            libc::timespec {
                tv_sec: m.atime.sec,
                tv_nsec: m.atime.nsec as libc::c_long,
            },
            libc::timespec {
                tv_sec: m.mtime.sec,
                tv_nsec: m.mtime.nsec as libc::c_long,
            },
        ];
        unsafe {
            libc::utimensat(
                libc::AT_FDCWD,
                cp.as_ptr(),
                times.as_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            );
        }
        if xattr_clears.contains(&ino) || xattr_sets.contains_key(&ino) {
            if xattr_clears.contains(&ino) {
                let mut lbuf = vec![0u8; 4096];
                let lsz =
                    unsafe { libc::llistxattr(cp.as_ptr(), lbuf.as_mut_ptr().cast(), lbuf.len()) };
                if lsz > 0 {
                    for xn in lbuf[..lsz as usize].split(|&b| b == 0) {
                        if !xn.is_empty()
                            && let Ok(cxn) = std::ffi::CString::new(xn)
                        {
                            unsafe { libc::lremovexattr(cp.as_ptr(), cxn.as_ptr()) };
                        }
                    }
                }
            }
            if let Some(xs) = xattr_sets.get(&ino) {
                for (xn, xv) in xs {
                    if let Ok(cxn) = std::ffi::CString::new(xn.as_slice()) {
                        unsafe {
                            libc::lsetxattr(
                                cp.as_ptr(),
                                cxn.as_ptr(),
                                xv.as_ptr().cast(),
                                xv.len(),
                                0,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn recv_stream<R: Read>(
    stream: &mut R,
    target_dir: &Path,
    state_path_override: Option<&Path>,
) -> FsResult<RecvSummary> {
    if !target_dir.exists() {
        std::fs::create_dir_all(target_dir).map_err(io_err)?;
    }
    if !target_dir.is_dir() {
        return Err(FsError::NotDir);
    }

    // Phase 1: Decode, CRC-verify, and spool the entire stream BEFORE mutating target_dir!
    let mut br = BufReader::new(stream);
    let mut hdr = [0u8; GSND_HEADER_LEN];
    if !read_exact_or_eof(&mut br, &mut hdr)? {
        return Err(FsError::Corrupt("empty GSND stream".into()));
    }
    if hdr[0..4] != GSND_MAGIC {
        return Err(FsError::Corrupt("invalid GSND magic".into()));
    }
    let ver = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    if ver != GSND_VERSION {
        return Err(FsError::Corrupt(format!("unsupported GSND version {ver}")));
    }
    let flags = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let stored_hcrc = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let mut actual_hcrc = crc32c(&hdr[0..12]);
    actual_hcrc = crc32c_append(actual_hcrc, &hdr[16..GSND_HEADER_LEN]);
    if actual_hcrc != stored_hcrc {
        return Err(FsError::Corrupt("GSND header CRC32C mismatch".into()));
    }
    let vol_uuid: [u8; 16] = hdr[16..32].try_into().unwrap();
    let base_snap_id = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
    let _base_snap_gen = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
    let tgt_snap_id = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
    let tgt_snap_gen = u64::from_le_bytes(hdr[56..64].try_into().unwrap());
    let is_incremental = (flags & GSND_FLAG_INCREMENTAL) != 0;

    let (mut spool, _) = open_spool_file()?;
    let mut spool_pos = 0u64;
    let mut running_crc = crc32c(&hdr);
    let mut rec_count = 0u64;
    let mut records = Vec::new();

    loop {
        let mut rhdr = [0u8; 5];
        if !read_exact_or_eof(&mut br, &mut rhdr)? {
            return Err(FsError::Corrupt(
                "unexpected EOF before GSND trailer".into(),
            ));
        }
        let rec_type = rhdr[0];
        let plen = u32::from_le_bytes(rhdr[1..5].try_into().unwrap()) as usize;
        if plen > GSND_DATA_CHUNK_MAX + 64 {
            return Err(FsError::Corrupt(format!(
                "oversized GSND record ({plen} bytes)"
            )));
        }
        let mut payload = vec![0u8; plen];
        br.read_exact(&mut payload).map_err(io_err)?;
        let mut crc_raw = [0u8; 4];
        br.read_exact(&mut crc_raw).map_err(io_err)?;
        let stored_rcrc = u32::from_le_bytes(crc_raw);
        let mut actual_rcrc = crc32c(&rhdr);
        actual_rcrc = crc32c_append(actual_rcrc, &payload);
        if actual_rcrc != stored_rcrc {
            return Err(FsError::Corrupt("GSND record CRC32C mismatch".into()));
        }

        if rec_type == REC_END {
            if payload.len() != 12 {
                return Err(FsError::Corrupt("invalid REC_END length".into()));
            }
            let exp_cnt = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let exp_crc = u32::from_le_bytes(payload[8..12].try_into().unwrap());
            if exp_cnt != rec_count || exp_crc != running_crc {
                return Err(FsError::Corrupt(format!(
                    "GSND trailer mismatch (cnt {rec_count} vs {exp_cnt}, crc {running_crc:#x} vs {exp_crc:#x})"
                )));
            }
            break;
        }

        running_crc = crc32c_append(running_crc, &rhdr);
        running_crc = crc32c_append(running_crc, &payload);
        rec_count += 1;

        match rec_type {
            REC_INODE_META => {
                if payload.len() != 77 {
                    return Err(FsError::Corrupt("invalid REC_INODE_META length".into()));
                }
                let ino = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let mode = u32::from_le_bytes(payload[8..12].try_into().unwrap());
                let uid = u32::from_le_bytes(payload[12..16].try_into().unwrap());
                let gid = u32::from_le_bytes(payload[16..20].try_into().unwrap());
                let rdev = u32::from_le_bytes(payload[24..28].try_into().unwrap());
                let size = u64::from_le_bytes(payload[32..40].try_into().unwrap());
                let atime = Timestamp {
                    sec: i64::from_le_bytes(payload[40..48].try_into().unwrap()),
                    nsec: u32::from_le_bytes(payload[48..52].try_into().unwrap()),
                };
                let mtime = Timestamp {
                    sec: i64::from_le_bytes(payload[52..60].try_into().unwrap()),
                    nsec: u32::from_le_bytes(payload[60..64].try_into().unwrap()),
                };
                records.push(VerifiedRecord::InodeMeta(DecodedInodeMeta {
                    ino,
                    mode,
                    uid,
                    gid,
                    rdev,
                    size,
                    atime,
                    mtime,
                }));
            }
            REC_EXTENT_DATA => {
                if payload.len() < 36 {
                    return Err(FsError::Corrupt("invalid REC_EXTENT_DATA length".into()));
                }
                let ino = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let logical_offset = u64::from_le_bytes(payload[8..16].try_into().unwrap());
                let _logical_len = u64::from_le_bytes(payload[16..24].try_into().unwrap());
                let _birth_gen = u64::from_le_bytes(payload[24..32].try_into().unwrap());
                let dlen = u32::from_le_bytes(payload[32..36].try_into().unwrap()) as usize;
                if 36 + dlen != payload.len() {
                    return Err(FsError::Corrupt("REC_EXTENT_DATA length mismatch".into()));
                }
                spool.write_all(&payload[36..]).map_err(io_err)?;
                let off = spool_pos;
                spool_pos += dlen as u64;
                records.push(VerifiedRecord::ExtentRef {
                    ino,
                    logical_offset,
                    spool_offset: off,
                    data_len: dlen,
                });
            }
            REC_INLINE_DATA => {
                if payload.len() < 16 {
                    return Err(FsError::Corrupt("invalid REC_INLINE_DATA".into()));
                }
                let ino = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let size = u64::from_le_bytes(payload[8..16].try_into().unwrap());
                records.push(VerifiedRecord::InlineData {
                    ino,
                    size,
                    data: payload[16..].to_vec(),
                });
            }
            REC_SYMLINK => {
                if payload.len() < 12 {
                    return Err(FsError::Corrupt("invalid REC_SYMLINK".into()));
                }
                let ino = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let tlen = u32::from_le_bytes(payload[8..12].try_into().unwrap()) as usize;
                if 12 + tlen != payload.len() {
                    return Err(FsError::Corrupt("REC_SYMLINK length mismatch".into()));
                }
                records.push(VerifiedRecord::Symlink {
                    ino,
                    target: payload[12..].to_vec(),
                });
            }
            REC_XATTR_CLEAR => {
                if payload.len() != 8 {
                    return Err(FsError::Corrupt("invalid REC_XATTR_CLEAR".into()));
                }
                records.push(VerifiedRecord::XattrClear {
                    ino: u64::from_le_bytes(payload[0..8].try_into().unwrap()),
                });
            }
            REC_XATTR_SET => {
                if payload.len() < 14 {
                    return Err(FsError::Corrupt("invalid REC_XATTR_SET".into()));
                }
                let ino = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let nlen = u16::from_le_bytes(payload[8..10].try_into().unwrap()) as usize;
                let vlen = u32::from_le_bytes(payload[10..14].try_into().unwrap()) as usize;
                if 14 + nlen + vlen != payload.len() {
                    return Err(FsError::Corrupt("REC_XATTR_SET length mismatch".into()));
                }
                records.push(VerifiedRecord::XattrSet {
                    ino,
                    name: payload[14..14 + nlen].to_vec(),
                    val: payload[14 + nlen..].to_vec(),
                });
            }
            REC_DIR_LINK => {
                if payload.len() < 19 {
                    return Err(FsError::Corrupt("invalid REC_DIR_LINK".into()));
                }
                let dir_ino = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let child_ino = u64::from_le_bytes(payload[8..16].try_into().unwrap());
                let d_type = payload[16];
                let nlen = u16::from_le_bytes(payload[17..19].try_into().unwrap()) as usize;
                if 19 + nlen != payload.len() {
                    return Err(FsError::Corrupt("REC_DIR_LINK length mismatch".into()));
                }
                let _ = validate_recv_name(&payload[19..])?;
                records.push(VerifiedRecord::DirLink {
                    dir_ino,
                    child_ino,
                    d_type,
                    name: payload[19..].to_vec(),
                });
            }
            REC_DIR_UNLINK => {
                if payload.len() < 10 {
                    return Err(FsError::Corrupt("invalid REC_DIR_UNLINK".into()));
                }
                let dir_ino = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let nlen = u16::from_le_bytes(payload[8..10].try_into().unwrap()) as usize;
                if 10 + nlen != payload.len() {
                    return Err(FsError::Corrupt("REC_DIR_UNLINK length mismatch".into()));
                }
                let _ = validate_recv_name(&payload[10..])?;
                records.push(VerifiedRecord::DirUnlink {
                    dir_ino,
                    name: payload[10..].to_vec(),
                });
            }
            REC_DELETE_INODE => {
                if payload.len() != 8 {
                    return Err(FsError::Corrupt("invalid REC_DELETE_INODE".into()));
                }
                records.push(VerifiedRecord::DeleteInode {
                    ino: u64::from_le_bytes(payload[0..8].try_into().unwrap()),
                });
            }
            REC_PUNCH_HOLE => {
                if payload.len() != 24 {
                    return Err(FsError::Corrupt("invalid REC_PUNCH_HOLE".into()));
                }
                records.push(VerifiedRecord::PunchHole {
                    ino: u64::from_le_bytes(payload[0..8].try_into().unwrap()),
                    offset: u64::from_le_bytes(payload[8..16].try_into().unwrap()),
                    len: u64::from_le_bytes(payload[16..24].try_into().unwrap()),
                });
            }
            REC_VERITY_ROOT => {
                if payload.len() != 8 + VERITY_ROOT_ENCODED_LEN {
                    return Err(FsError::Corrupt("invalid REC_VERITY_ROOT length".into()));
                }
                let ino = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let root = MetaVerityRootItem::decode(&payload[8..])?;
                records.push(VerifiedRecord::VerityRoot { ino, root });
            }
            other => {
                return Err(FsError::Corrupt(format!(
                    "unknown GSND record type {other}"
                )));
            }
        }
    }
    spool.flush().map_err(io_err)?;

    // Phase 2: Load or verify out-of-tree .gmap state
    let state_path = match state_path_override {
        Some(p) => p.to_path_buf(),
        None => default_state_map_path(&vol_uuid, target_dir)?,
    };
    let mut state = if is_incremental {
        let raw_map = std::fs::read(&state_path).map_err(io_err)?;
        let st = RecvStateMap::decode(&raw_map)?;
        if st.vol_uuid != vol_uuid {
            return Err(FsError::InvalidArg("volume UUID mismatch in .gmap state"));
        }
        if base_snap_id != 0 && st.last_snap_id != base_snap_id {
            return Err(FsError::InvalidArg(
                "incremental base_snap_id does not match last received snapshot in .gmap",
            ));
        }
        st
    } else {
        RecvStateMap {
            vol_uuid,
            last_snap_id: 0,
            last_snap_gen: 0,
            dir_entries: BTreeMap::new(),
            ino_modes: BTreeMap::new(),
        }
    };

    // Index incoming updates cleanly by inode & directory operations
    let mut metas: BTreeMap<u64, DecodedInodeMeta> = BTreeMap::new();
    let mut deleted_inos: BTreeSet<u64> = BTreeSet::new();
    let mut symlinks: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut inline_datas: BTreeMap<u64, (u64, Vec<u8>)> = BTreeMap::new();
    let mut ext_writes: BTreeMap<u64, Vec<(u64, u64, usize)>> = BTreeMap::new();
    let mut hole_punches: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
    let mut xattr_clears: BTreeSet<u64> = BTreeSet::new();
    #[allow(clippy::type_complexity)]
    let mut xattr_sets: BTreeMap<u64, Vec<(Vec<u8>, Vec<u8>)>> = BTreeMap::new();
    let mut unlinks: Vec<(u64, String)> = Vec::new();
    let mut links: Vec<(u64, u64, u8, String)> = Vec::new();
    let mut verity_roots: BTreeMap<u64, MetaVerityRootItem> = BTreeMap::new();

    for rec in &records {
        match rec {
            VerifiedRecord::InodeMeta(m) => {
                state.ino_modes.insert(m.ino, m.mode);
                metas.insert(m.ino, m.clone());
            }
            VerifiedRecord::ExtentRef {
                ino,
                logical_offset,
                spool_offset,
                data_len,
                ..
            } => {
                ext_writes.entry(*ino).or_default().push((
                    *logical_offset,
                    *spool_offset,
                    *data_len,
                ));
            }
            VerifiedRecord::InlineData { ino, size, data } => {
                inline_datas.insert(*ino, (*size, data.clone()));
            }
            VerifiedRecord::Symlink { ino, target } => {
                symlinks.insert(*ino, target.clone());
            }
            VerifiedRecord::XattrClear { ino } => {
                xattr_clears.insert(*ino);
            }
            VerifiedRecord::XattrSet { ino, name, val } => {
                xattr_sets
                    .entry(*ino)
                    .or_default()
                    .push((name.clone(), val.clone()));
            }
            VerifiedRecord::DirLink {
                dir_ino,
                child_ino,
                d_type,
                name,
            } => {
                let s = validate_recv_name(name)?;
                links.push((*dir_ino, *child_ino, *d_type, s));
            }
            VerifiedRecord::DirUnlink { dir_ino, name } => {
                let s = validate_recv_name(name)?;
                unlinks.push((*dir_ino, s));
            }
            VerifiedRecord::DeleteInode { ino } => {
                deleted_inos.insert(*ino);
            }
            VerifiedRecord::PunchHole { ino, offset, len } => {
                hole_punches.entry(*ino).or_default().push((*offset, *len));
            }
            VerifiedRecord::VerityRoot { ino, root } => {
                verity_roots.insert(*ino, *root);
            }
        }
    }

    let old_dir_entries = state.dir_entries.clone();
    let old_paths_by_ino = RecvStateMap::resolve_rel_paths(target_dir, &old_dir_entries);

    // Apply directory tree diffs in memory first to determine final namespace
    for (dir_ino, name) in &unlinks {
        if let Some(m) = state.dir_entries.get_mut(dir_ino) {
            m.remove(name);
        }
    }
    for (dir_ino, child_ino, dt, name) in &links {
        state
            .dir_entries
            .entry(*dir_ino)
            .or_default()
            .insert(name.clone(), (*child_ino, *dt));
    }
    for dino in &deleted_inos {
        state.ino_modes.remove(dino);
        state.dir_entries.remove(dino);
    }

    // Stash any surviving inodes whose old paths are removed OR overwritten, so renames/swaps never lose data
    let old_parents = {
        let tmp = RecvStateMap {
            dir_entries: old_dir_entries.clone(),
            ..Default::default()
        };
        tmp.build_parent_index()
    };
    let new_parents = state.build_parent_index();
    let stage_dir = target_dir.join(format!(".granfs-recv-stage-{}", std::process::id()));
    let mut staged_ino_paths: BTreeMap<u64, PathBuf> = BTreeMap::new();

    // Remove unlinked non-surviving paths, or move surviving renamed paths to stage_dir first
    for (ino, old_links) in &old_parents {
        let surviving = !deleted_inos.contains(ino) && new_parents.contains_key(ino);
        for (p_ino, name) in old_links {
            let link_kept = new_parents
                .get(ino)
                .is_some_and(|s| s.contains(&(*p_ino, name.clone())));
            if link_kept {
                continue;
            }
            let Some(p_paths) = old_paths_by_ino.get(p_ino) else {
                continue;
            };
            let Some(parent_path) = p_paths.first() else {
                continue;
            };
            let old_p = parent_path.join(name);
            if !old_p.exists() && old_p.symlink_metadata().is_err() {
                continue;
            }
            if surviving && !staged_ino_paths.contains_key(ino) {
                std::fs::create_dir_all(&stage_dir).map_err(io_err)?;
                let st_p = stage_dir.join(format!("ino_{ino}"));
                let _ = std::fs::rename(&old_p, &st_p);
                staged_ino_paths.insert(*ino, st_p);
            } else if old_p.is_dir()
                && !old_p
                    .symlink_metadata()
                    .map_err(io_err)?
                    .file_type()
                    .is_symlink()
            {
                let _ = std::fs::remove_dir_all(&old_p);
            } else {
                let _ = std::fs::remove_file(&old_p);
            }
        }
    }

    // Materialize directories & files top-down from ROOT_INO!
    let mut data_bytes_written = 0u64;
    let mut queue = std::collections::VecDeque::new();
    queue.push_back((ROOT_INO, target_dir.to_path_buf()));
    let mut visited_inos = BTreeSet::new();
    visited_inos.insert(ROOT_INO);
    let mut dir_post_attrs: Vec<(PathBuf, DecodedInodeMeta)> = Vec::new();
    if let Some(root_m) = metas.get(&ROOT_INO) {
        dir_post_attrs.push((target_dir.to_path_buf(), root_m.clone()));
    }

    while let Some((dir_ino, dir_path)) = queue.pop_front() {
        let Some(entries) = state.dir_entries.get(&dir_ino).cloned() else {
            continue;
        };
        for (name, (child_ino, d_type)) in entries {
            let child_path = dir_path.join(&name);
            let first_visit = visited_inos.insert(child_ino);
            if d_type == libc::DT_DIR {
                if first_visit {
                    if let Some(staged_dir) = staged_ino_paths.remove(&child_ino) {
                        if child_path.exists() {
                            let _ = std::fs::remove_dir_all(&child_path);
                        }
                        std::fs::rename(&staged_dir, &child_path).map_err(io_err)?;
                    } else if !child_path.is_dir() {
                        if child_path.symlink_metadata().is_ok() {
                            let _ = std::fs::remove_file(&child_path);
                        }
                        std::fs::create_dir(&child_path).map_err(io_err)?;
                    } else {
                        // Ensure writable temporarily while applying child diffs
                        let cur_p = std::fs::metadata(&child_path)
                            .map_err(io_err)?
                            .permissions()
                            .mode();
                        if (cur_p & 0o200) == 0 {
                            let _ = std::fs::set_permissions(
                                &child_path,
                                std::fs::Permissions::from_mode(cur_p | 0o700),
                            );
                        }
                    }
                    if let Some(cm) = metas.get(&child_ino) {
                        dir_post_attrs.push((child_path.clone(), cm.clone()));
                    }
                    queue.push_back((child_ino, child_path));
                }
            } else if first_visit {
                apply_inode_content(
                    child_ino,
                    &child_path,
                    true,
                    &metas,
                    &state.ino_modes,
                    &symlinks,
                    &inline_datas,
                    &ext_writes,
                    &hole_punches,
                    &xattr_clears,
                    &xattr_sets,
                    &mut staged_ino_paths,
                    &old_paths_by_ino,
                    &mut spool,
                    &mut data_bytes_written,
                )?;
            } else if d_type != libc::DT_DIR {
                // Hardlink target to already-materialized child_ino!
                let live_src = RecvStateMap::resolve_rel_paths(target_dir, &state.dir_entries)
                    .get(&child_ino)
                    .and_then(|v| v.first().cloned());
                if let Some(src_p) = live_src
                    && src_p != child_path
                    && src_p.exists()
                {
                    if child_path.exists() || child_path.symlink_metadata().is_ok() {
                        let _ = std::fs::remove_file(&child_path);
                    }
                    std::fs::hard_link(&src_p, &child_path).map_err(io_err)?;
                }
            }
        }
    }

    // Apply directory permissions bottom-up after all child files/subdirs are in place
    for (dpath, dm) in dir_post_attrs.into_iter().rev() {
        let perm = std::fs::Permissions::from_mode(dm.mode & 0o7777);
        let _ = std::fs::set_permissions(&dpath, perm);
    }

    // Clean temporary staging directory if created
    if stage_dir.exists() {
        let _ = std::fs::remove_dir_all(&stage_dir);
    }

    // Re-seal & verify received verity files after all writes/xattrs/handles have completed
    if !verity_roots.is_empty() {
        use std::os::unix::io::AsRawFd;
        let dir_file = File::open(target_dir).map_err(io_err)?;
        let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
        let on_granfs = unsafe { libc::fstatfs(dir_file.as_raw_fd(), &mut sfs) } == 0
            && sfs.f_type == GRANFS_SUPER_MAGIC;
        let resolved = RecvStateMap::resolve_rel_paths(target_dir, &state.dir_entries);
        for (ino, expected) in &verity_roots {
            if deleted_inos.contains(ino) {
                continue;
            }
            let Some(fpath) = resolved.get(ino).and_then(|v| v.first()) else {
                return Err(FsError::Corrupt(format!(
                    "missing path for REC_VERITY_ROOT inode {ino}"
                )));
            };
            if on_granfs {
                let f = File::open(fpath).map_err(io_err)?;
                let mut eargs = VerityEnableArgs {
                    version: VERITY_VERSION as u32,
                    hash_alg: VERITY_HASH_ALG_BLAKE3 as u32,
                    block_size: VERITY_BLOCK_SIZE as u32,
                    flags: 0,
                    data_size: 0,
                    hash_blocks: 0,
                    root_hash: [0u8; 32],
                };
                let rc = unsafe {
                    libc::ioctl(
                        f.as_raw_fd(),
                        GRANFS_IOC_ENABLE_VERITY,
                        &mut eargs as *mut VerityEnableArgs,
                    )
                };
                let actual_hash = if rc == 0 {
                    eargs.root_hash
                } else {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EEXIST) {
                        let mut margs = VerityMeasureArgs {
                            version: 0,
                            hash_alg: 0,
                            block_size: 0,
                            levels: 0,
                            data_size: 0,
                            hash_blocks: 0,
                            root_hash: [0u8; 32],
                        };
                        let mrc = unsafe {
                            libc::ioctl(
                                f.as_raw_fd(),
                                GRANFS_IOC_MEASURE_VERITY,
                                &mut margs as *mut VerityMeasureArgs,
                            )
                        };
                        if mrc < 0 {
                            return Err(io_err(std::io::Error::last_os_error()));
                        }
                        margs.root_hash
                    } else {
                        return Err(io_err(err));
                    }
                };
                if actual_hash != expected.root_hash {
                    return Err(FsError::Corrupt(format!(
                        "verity root_hash mismatch on received inode {ino}"
                    )));
                }
            } else {
                let computed = compute_verity_root_for_file(fpath)?;
                if computed.root_hash != expected.root_hash {
                    return Err(FsError::Corrupt(format!(
                        "verity root_hash mismatch on received inode {ino}"
                    )));
                }
            }
        }
    }

    // Persist updated out-of-tree .gmap state atomically
    state.last_snap_id = tgt_snap_id;
    state.last_snap_gen = tgt_snap_gen;
    if let Some(parent) = state_path.parent() {
        std::fs::create_dir_all(parent).map_err(io_err)?;
    }
    let tmp_map = state_path.with_extension("gmap.tmp");
    std::fs::write(&tmp_map, state.encode()).map_err(io_err)?;
    std::fs::rename(&tmp_map, &state_path).map_err(io_err)?;

    Ok(RecvSummary {
        target_snap_id: tgt_snap_id,
        target_snap_gen: tgt_snap_gen,
        records_applied: rec_count,
        data_bytes_written,
    })
}

/// Shared logarithmic retention bucket selector (`12 x 5m`, `24 x 1h`, `7 x 1d`) mirrored by kernel.
pub fn retention_select_victims(snaps: &[(String, Timestamp, u64)]) -> Vec<String> {
    let mut b5m = Vec::new();
    let mut b1h = Vec::new();
    let mut b1d = Vec::new();
    for (name, ts, id) in snaps {
        if name.starts_with("auto-5m-") {
            b5m.push((ts.sec, ts.nsec, *id, name.clone()));
        } else if name.starts_with("auto-1h-") {
            b1h.push((ts.sec, ts.nsec, *id, name.clone()));
        } else if name.starts_with("auto-1d-") {
            b1d.push((ts.sec, ts.nsec, *id, name.clone()));
        }
    }
    let mut victims = Vec::new();
    for (bucket, cap) in [
        (&mut b5m, AUTO_SNAP_KEEP_5M),
        (&mut b1h, AUTO_SNAP_KEEP_1H),
        (&mut b1d, AUTO_SNAP_KEEP_1D),
    ] {
        if bucket.len() > cap {
            bucket.sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for (_, _, _, v) in bucket.iter().take(bucket.len() - cap) {
                victims.push(v.clone());
            }
        }
    }
    victims
}
