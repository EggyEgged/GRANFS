// SPDX-License-Identifier: GPL-2.0
//! GRANFS v3 demand-paged metadata faulting, incremental CoW `CowOp` generation,
//! lazy snapshot reference reconciliation, orphan scanning, and snapshot readers.

use crate::allocator::ExtentAllocator;
use crate::blake3::VERITY_BLOCK_SIZE_U64;
use crate::format::{
    fnv1a_64, BinReader, NofsGuard, Timestamp, MAX_REAL_INO, MAX_SYMLINK_LEN, MAX_XATTRS_PER_INODE,
    MAX_XATTR_NAME_LEN, MAX_XATTR_VALUE_LEN, NODE_TYPE_META,
};
use crate::inode::{
    validate_extent, DirDelta, Extent, ExtentList, FastDir, GranfsInode, XattrItem, DIRTY_ATTR,
    DIRTY_CRCS, DIRTY_DELETED, DIRTY_DIR, DIRTY_EXTENTS, DIRTY_INLINE, DIRTY_NEW, DIRTY_ORPHAN,
    DIRTY_SYMLINK, DIRTY_VERITY, DIRTY_XATTR, EPHEM_ROOT, INODE_F_EPHEMERAL, INODE_F_VERITY,
    DIRTY_HOT_PACK,
};
use crate::metacache::{BTreeKey, MetaCache, VerifyCtx};
use crate::ondisk_btree::{
    decode_block_crc_chunk, decode_dir_hash_bucket, decode_dir_index_item, dir_hash_key,
    encode_block_crc_chunk, encode_dir_hash_bucket, encode_dir_index_item, lookup_item,
    scan_range, CowOp, CowSnapCtx, MetaDirHashEntry, MetaExtentItem, MetaInodeItem,
    MetaHotPackItem, MetaVerityRootItem, INODE_FLAG_HAS_CRCS, INODE_FLAG_HAS_HOT_PACK,
    INODE_FLAG_HAS_VERITY, INODE_FLAG_HAS_XATTRS, INODE_FLAG_INLINE, META_ITEM_BLOCK_CRC,
    META_ITEM_DIR_HASH, META_ITEM_DIR_INDEX, META_ITEM_EXTENT, META_ITEM_HOT_PACK,
    META_ITEM_INLINE_DATA, META_ITEM_INODE, META_ITEM_MAX_PER_INODE, META_ITEM_ORPHAN,
    META_ITEM_SYMLINK_CHUNK, META_ITEM_VERITY_EXTENT, META_ITEM_VERITY_ROOT,
    META_ITEM_XATTR_CHUNK, ORPHAN_OBJ_ID, SYMLINK_CHUNK_MAX, XATTR_CHUNK_MAX,
};
use core::sync::atomic::Ordering;
use kernel::alloc::{KVVec, KVec};
use kernel::bindings;
use kernel::prelude::*;

#[derive(Clone, Copy)]
pub struct MetaTreeRef {
    pub root_block: u64,
    pub tree_height: u8,
    pub max_gen: u64,
}

#[inline]
fn is_dir_mode(mode: u32) -> bool {
    (mode & (bindings::S_IFMT as u32)) == (bindings::S_IFDIR as u32)
}

#[inline]
fn is_reg_mode(mode: u32) -> bool {
    (mode & (bindings::S_IFMT as u32)) == (bindings::S_IFREG as u32)
}

#[inline]
fn is_lnk_mode(mode: u32) -> bool {
    (mode & (bindings::S_IFMT as u32)) == (bindings::S_IFLNK as u32)
}

// =============================================================================
// Demand Paging & Lazy Loaders (`MetaTree` -> `GranfsInode`)
// =============================================================================

/// Fault an inode from the on-disk `MetaTree` into a freshly allocated `GranfsInode`.
/// Eagerly loads `INODE_ITEM`, inline data / extents, and symlinks; leaves large dirs,
/// block CRCs, and xattrs for lazy on-demand loading.
pub fn fault_inode_from_meta_tree(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    allocator: &ExtentAllocator,
    ino: u64,
) -> Result<Option<*mut GranfsInode>> {
    if ino == 0 || ino > MAX_REAL_INO {
        return Err(EINVAL);
    }
    let _nofs = NofsGuard::new();
    let Some(raw_inode) = lookup_item(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(ino, META_ITEM_INODE, 0),
    )?
    else {
        return Ok(None);
    };

    let mi = MetaInodeItem::decode(raw_inode.as_slice())?;
    let is_inline = is_reg_mode(mi.mode) && (mi.inline_flags & INODE_FLAG_INLINE) != 0;
    let has_xattrs = (mi.inline_flags & INODE_FLAG_HAS_XATTRS) != 0;
    let has_crcs = (mi.inline_flags & INODE_FLAG_HAS_CRCS) != 0;
    let is_dir = is_dir_mode(mi.mode);
    let is_lnk = is_lnk_mode(mi.mode);

    let mut inline_data = KVec::new();
    let mut extents = ExtentList::new();
    let mut symlink = KVec::new();

    if is_inline {
        if let Some(idata) = lookup_item(
            cache,
            bdev,
            ctx,
            tree.root_block,
            tree.tree_height,
            NODE_TYPE_META,
            tree.max_gen,
            BTreeKey::new(ino, META_ITEM_INLINE_DATA, 0),
        )? {
            inline_data = idata;
        }
    } else if is_reg_mode(mi.mode) {
        let mut ext_err: Option<Error> = None;
        scan_range(
            cache,
            bdev,
            ctx,
            tree.root_block,
            tree.tree_height,
            NODE_TYPE_META,
            tree.max_gen,
            BTreeKey::new(ino, META_ITEM_EXTENT, 0),
            BTreeKey::new(ino, META_ITEM_EXTENT, u64::MAX),
            |k, val| {
                let me = match MetaExtentItem::decode(val) {
                    Ok(v) => v,
                    Err(e) => {
                        ext_err = Some(e);
                        return Ok(false);
                    }
                };
                let ext = Extent {
                    logical_offset: k.item_key,
                    logical_len: me.logical_len,
                    phys_block: me.phys_block,
                    phys_blocks: me.phys_blocks,
                    birth_gen: me.birth_gen,
                };
                if let Err(e) = extents.push_ordered(ext) {
                    ext_err = Some(e);
                    return Ok(false);
                }
                Ok(true)
            },
        )?;
        if let Some(e) = ext_err {
            return Err(e);
        }
    } else if is_lnk {
        let mut sym_err: Option<Error> = None;
        scan_range(
            cache,
            bdev,
            ctx,
            tree.root_block,
            tree.tree_height,
            NODE_TYPE_META,
            tree.max_gen,
            BTreeKey::new(ino, META_ITEM_SYMLINK_CHUNK, 0),
            BTreeKey::new(ino, META_ITEM_SYMLINK_CHUNK, u64::MAX),
            |_k, val| {
                if symlink.len() + val.len() > MAX_SYMLINK_LEN {
                    sym_err = Some(EIO);
                    return Ok(false);
                }
                if let Err(e) = symlink.extend_from_slice(val, GFP_KERNEL) {
                    sym_err = Some(e.into());
                    return Ok(false);
                }
                Ok(true)
            },
        )?;
        if let Some(e) = sym_err {
            return Err(e);
        }
    }

    let has_shared = is_reg_mode(mi.mode)
        && !is_inline
        && extents
            .iter()
            .any(|e| !allocator.is_exclusive(e.phys_block, e.phys_blocks));

    let has_verity = is_reg_mode(mi.mode)
        && ((mi.fs_flags & INODE_F_VERITY) != 0 || (mi.inline_flags & INODE_FLAG_HAS_VERITY) != 0);
    let mut verity_root: Option<MetaVerityRootItem> = None;
    let mut verity_extents = ExtentList::new();
    if has_verity {
        if (mi.fs_flags & INODE_F_VERITY) == 0 {
            return Err(EIO);
        }
        let Some(raw_vr) = lookup_item(
            cache,
            bdev,
            ctx,
            tree.root_block,
            tree.tree_height,
            NODE_TYPE_META,
            tree.max_gen,
            BTreeKey::new(ino, META_ITEM_VERITY_ROOT, 0),
        )?
        else {
            return Err(EIO);
        };
        let vr = MetaVerityRootItem::decode(raw_vr.as_slice())?;
        if vr.data_size != mi.size {
            return Err(EIO);
        }
        if vr.hash_block_count > 0 {
            let mut ext_err: Option<Error> = None;
            scan_range(
                cache,
                bdev,
                ctx,
                tree.root_block,
                tree.tree_height,
                NODE_TYPE_META,
                tree.max_gen,
                BTreeKey::new(ino, META_ITEM_VERITY_EXTENT, 0),
                BTreeKey::new(ino, META_ITEM_VERITY_EXTENT, u64::MAX),
                |k, val| {
                    let me = match MetaExtentItem::decode(val) {
                        Ok(v) => v,
                        Err(e) => {
                            ext_err = Some(e);
                            return Ok(false);
                        }
                    };
                    let ext = Extent {
                        logical_offset: k.item_key,
                        logical_len: me.logical_len,
                        phys_block: me.phys_block,
                        phys_blocks: me.phys_blocks,
                        birth_gen: me.birth_gen,
                    };
                    if validate_extent(&ext, ctx.data_start_block, ctx.total_blocks).is_err() {
                        ext_err = Some(EIO);
                        return Ok(false);
                    }
                    if let Err(e) = verity_extents.push_ordered(ext) {
                        ext_err = Some(e);
                        return Ok(false);
                    }
                    Ok(true)
                },
            )?;
            if let Some(e) = ext_err {
                return Err(e);
            }
            let expected_bytes = vr
                .hash_block_count
                .checked_mul(VERITY_BLOCK_SIZE_U64)
                .ok_or(EIO)?;
            let mut covered = 0u64;
            for ext in verity_extents.iter() {
                if ext.logical_offset != covered {
                    return Err(EIO);
                }
                covered = covered.checked_add(ext.logical_len).ok_or(EIO)?;
            }
            if covered != expected_bytes {
                return Err(EIO);
            }
        }
        verity_root = Some(vr);
    }

    let has_hot_pack = (mi.inline_flags & INODE_FLAG_HAS_HOT_PACK) != 0;
    let mut hot_pack: Option<MetaHotPackItem> = None;
    if has_hot_pack {
        if !is_reg_mode(mi.mode) || is_inline {
            return Err(EIO);
        }
        let Some(raw_hp) = lookup_item(
            cache,
            bdev,
            ctx,
            tree.root_block,
            tree.tree_height,
            NODE_TYPE_META,
            tree.max_gen,
            BTreeKey::new(ino, META_ITEM_HOT_PACK, 0),
        )?
        else {
            return Err(EIO);
        };
        let hp = MetaHotPackItem::decode(
            raw_hp.as_slice(),
            ctx.data_start_block,
            ctx.total_blocks,
        )?;
        hot_pack = Some(hp);
    }

    let is_ephem_root = is_dir && (mi.fs_flags & INODE_F_EPHEMERAL) != 0;
    let dir_empty_init = !is_dir || is_ephem_root || mi.dir_next_seq == 0;
    let ptr = GranfsInode::new_with_rdev(ino, mi.mode, mi.uid, mi.gid, mi.nlink, mi.rdev)?;
    // SAFETY: `ptr` was freshly allocated and is not yet published to any other thread.
    let res = unsafe {
        if is_ephem_root {
            (*ptr).ephemeral_state.store(EPHEM_ROOT, Ordering::Release);
        }
        (*ptr)
            .is_verity
            .store(verity_root.is_some(), Ordering::Release);
        (*ptr)
            .has_hot_pack
            .store(hot_pack.is_some(), Ordering::Release);
        (*ptr).is_inline_atomic.store(is_inline, Ordering::Release);
        (*ptr).has_shared_extents.store(has_shared, Ordering::Release);
        (*ptr)
            .dir_loaded
            .store(dir_empty_init, Ordering::Release);
        (*ptr).xattrs_loaded.store(!has_xattrs, Ordering::Release);
        (*ptr).crcs_loaded.store(!has_crcs, Ordering::Release);
        (*ptr).write(|m| -> Result {
            m.fs_flags = mi.fs_flags;
            m.size = mi.size;
            m.atime = mi.atime;
            m.mtime = mi.mtime;
            m.ctime = mi.ctime;
            m.is_inline = is_inline;
            m.inline_data = inline_data;
            m.extents = extents;
            m.dir.next_seq = if is_ephem_root { 0 } else { mi.dir_next_seq };
            m.symlink = symlink;
            m.verity_root = verity_root;
            m.verity_extents = verity_extents;
            m.hot_pack = hot_pack;
            Ok(())
        })
    };
    if let Err(e) = res {
        unsafe { GranfsInode::dec_ref(ptr) };
        return Err(e);
    }
    Ok(Some(ptr))
}

fn clone_kvec(src: &[u8]) -> Result<KVec<u8>> {
    let mut v = KVec::with_capacity(src.len(), GFP_KERNEL)?;
    v.extend_from_slice(src, GFP_KERNEL)?;
    Ok(v)
}

fn apply_deltas_to_dir(dir: &mut FastDir, deltas: &[DirDelta]) -> Result {
    for d in deltas {
        match d {
            DirDelta::Insert {
                name,
                child_ino,
                d_type,
                dir_seq,
                ..
            } => {
                let _ = dir.insert_with_seq(name.as_slice(), *child_ino, *d_type, *dir_seq)?;
            }
            DirDelta::Remove { name, .. } => {
                let _ = dir.remove_with_seq(name.as_slice());
            }
        }
    }
    Ok(())
}

/// Ensure a directory's full `FastDir` is populated from `META_ITEM_DIR_INDEX` + pending `dir_deltas`.
pub fn ensure_dir_loaded(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    gi: &GranfsInode,
) -> Result {
    if gi.dir_loaded.load(Ordering::Acquire) {
        return Ok(());
    }
    let _nofs = NofsGuard::new();
    let mut loaded = FastDir::new();
    let mut scan_err: Option<Error> = None;
    scan_range(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(gi.ino, META_ITEM_DIR_INDEX, 0),
        BTreeKey::new(gi.ino, META_ITEM_DIR_INDEX, u64::MAX),
        |k, val| {
            let (d_type, child_ino, name) = match decode_dir_index_item(val) {
                Ok(v) => v,
                Err(e) => {
                    scan_err = Some(e);
                    return Ok(false);
                }
            };
            if let Err(e) = loaded.insert_with_seq(name, child_ino, d_type, k.item_key) {
                scan_err = Some(e);
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }

    gi.write(|m| -> Result {
        if gi.dir_loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        apply_deltas_to_dir(&mut loaded, m.dir_deltas.as_slice())?;
        loaded.next_seq = loaded.next_seq.max(m.dir.next_seq);
        m.dir = loaded;
        m.dir_entry_count = m.dir.count as u64;
        gi.dir_loaded.store(true, Ordering::Release);
        Ok(())
    })
}

/// Ensure all xattrs for `gi` are faulted from `META_ITEM_XATTR_CHUNK`.
pub fn ensure_xattrs_loaded(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    gi: &GranfsInode,
) -> Result {
    if gi.xattrs_loaded.load(Ordering::Acquire) {
        return Ok(());
    }
    let _nofs = NofsGuard::new();
    struct PartialXattr {
        base: u64,
        name: KVec<u8>,
        total_len: usize,
        value: KVec<u8>,
    }
    let mut parts: KVec<PartialXattr> = KVec::new();
    let mut scan_err: Option<Error> = None;

    scan_range(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(gi.ino, META_ITEM_XATTR_CHUNK, 0),
        BTreeKey::new(gi.ino, META_ITEM_XATTR_CHUNK, u64::MAX),
        |k, val| {
            let base = k.item_key >> 8;
            let chunk_idx = k.item_key & 0xFF;
            if chunk_idx == 0 {
                let mut r = BinReader::new(val);
                let nlen = match r.read_u16() {
                    Ok(v) => v as usize,
                    Err(e) => {
                        scan_err = Some(e);
                        return Ok(false);
                    }
                };
                let tlen = match r.read_u32() {
                    Ok(v) => v as usize,
                    Err(e) => {
                        scan_err = Some(e);
                        return Ok(false);
                    }
                };
                if nlen == 0 || nlen > MAX_XATTR_NAME_LEN || tlen > MAX_XATTR_VALUE_LEN {
                    scan_err = Some(EIO);
                    return Ok(false);
                }
                let nb = match r.read_bytes(nlen) {
                    Ok(v) => v,
                    Err(e) => {
                        scan_err = Some(e);
                        return Ok(false);
                    }
                };
                let first_val = match r.read_bytes(r.remaining()) {
                    Ok(v) => v,
                    Err(e) => {
                        scan_err = Some(e);
                        return Ok(false);
                    }
                };
                let name = match clone_kvec(nb) {
                    Ok(v) => v,
                    Err(e) => {
                        scan_err = Some(e);
                        return Ok(false);
                    }
                };
                let mut value = match KVec::with_capacity(tlen, GFP_KERNEL) {
                    Ok(v) => v,
                    Err(e) => {
                        scan_err = Some(e.into());
                        return Ok(false);
                    }
                };
                if let Err(e) = value.extend_from_slice(first_val, GFP_KERNEL) {
                    scan_err = Some(e.into());
                    return Ok(false);
                }
                if parts.len() >= MAX_XATTRS_PER_INODE {
                    scan_err = Some(EIO);
                    return Ok(false);
                }
                if let Err(e) = parts.push(
                    PartialXattr {
                        base,
                        name,
                        total_len: tlen,
                        value,
                    },
                    GFP_KERNEL,
                ) {
                    scan_err = Some(e.into());
                    return Ok(false);
                }
            } else if let Some(last) = parts.last_mut() {
                if last.base != base {
                    scan_err = Some(EIO);
                    return Ok(false);
                }
                if last.value.len() + val.len() > MAX_XATTR_VALUE_LEN {
                    scan_err = Some(EIO);
                    return Ok(false);
                }
                if let Err(e) = last.value.extend_from_slice(val, GFP_KERNEL) {
                    scan_err = Some(e.into());
                    return Ok(false);
                }
            } else {
                scan_err = Some(EIO);
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }

    let mut loaded: KVec<XattrItem> = KVec::with_capacity(parts.len(), GFP_KERNEL)?;
    for p in parts.into_iter() {
        if p.value.len() != p.total_len {
            return Err(EIO);
        }
        loaded.push(
            XattrItem {
                name: p.name,
                value: p.value,
            },
            GFP_KERNEL,
        )?;
    }

    gi.write(|m| -> Result {
        if !gi.xattrs_loaded.load(Ordering::Acquire) {
            m.xattrs = loaded;
            gi.xattrs_loaded.store(true, Ordering::Release);
        }
        Ok(())
    })
}

/// Ensure per-4 KiB block CRCs are loaded from `META_ITEM_BLOCK_CRC` chunks.
pub fn ensure_crcs_loaded(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    gi: &GranfsInode,
) -> Result {
    if gi.crcs_loaded.load(Ordering::Acquire) {
        return Ok(());
    }
    let _nofs = NofsGuard::new();
    let mut disk_chunks: KVec<(u64, u16, KVec<u32>)> = KVec::new();
    let mut scan_err: Option<Error> = None;

    scan_range(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(gi.ino, META_ITEM_BLOCK_CRC, 0),
        BTreeKey::new(gi.ino, META_ITEM_BLOCK_CRC, u64::MAX),
        |k, val| {
            let (start_off, count, bytes) = match decode_block_crc_chunk(val) {
                Ok(v) => v,
                Err(e) => {
                    scan_err = Some(e);
                    return Ok(false);
                }
            };
            let mut crcs = match KVec::with_capacity(count as usize, GFP_KERNEL) {
                Ok(v) => v,
                Err(e) => {
                    scan_err = Some(e.into());
                    return Ok(false);
                }
            };
            for ch in bytes.chunks_exact(4) {
                let c = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if let Err(e) = crcs.push(c, GFP_KERNEL) {
                    scan_err = Some(e.into());
                    return Ok(false);
                }
            }
            if let Err(e) = disk_chunks.push((k.item_key, start_off, crcs), GFP_KERNEL) {
                scan_err = Some(e.into());
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }

    gi.write(|m| -> Result {
        if gi.crcs_loaded.load(Ordering::Acquire) {
            return Ok(());
        }
        for (disk_cid, start_off, crcs) in disk_chunks.into_iter() {
            // Do not overwrite uncommitted dirty CRC chunks modified in RAM before load.
            if m.crc_dirty_all || m.dirty_crc_chunks.iter().any(|&dc| dc == disk_cid) {
                continue;
            }
            let base_blk = disk_cid * 256 + (start_off as u64);
            m.block_crcs.set_range(base_blk, crcs.as_slice())?;
        }
        gi.crcs_loaded.store(true, Ordering::Release);
        Ok(())
    })
}

/// O(1) lookup when `FastDir` is loaded, or O(log N) on-disk `META_ITEM_DIR_HASH` + delta lookup.
pub fn lookup_dir_entry_v3(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    gi: &GranfsInode,
    name: &[u8],
) -> Result<Option<u64>> {
    if gi.dir_loaded.load(Ordering::Acquire) {
        return Ok(gi.read(|m| m.dir.lookup(name)));
    }
    let _nofs = NofsGuard::new();
    let h = crate::inode::fnv1a_hash(name);
    let delta_res = gi.read(|m| -> Option<Option<u64>> {
        if gi.dir_loaded.load(Ordering::Acquire) {
            return Some(m.dir.lookup(name));
        }
        for d in m.dir_deltas.iter().rev() {
            match d {
                DirDelta::Insert {
                    hash,
                    name: dn,
                    child_ino,
                    ..
                } if *hash == h && dn.as_slice() == name => return Some(Some(*child_ino)),
                DirDelta::Remove { hash, name: dn, .. } if *hash == h && dn.as_slice() == name => {
                    return Some(None);
                }
                _ => {}
            }
        }
        None
    });
    if let Some(hit) = delta_res {
        return Ok(hit);
    }

    let Some(raw_bucket) = lookup_item(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        dir_hash_key(gi.ino, name),
    )?
    else {
        return Ok(None);
    };
    let entries = decode_dir_hash_bucket(raw_bucket.as_slice())?;
    for ent in entries.iter() {
        if ent.name.as_slice() == name {
            return Ok(Some(ent.child_ino));
        }
    }
    Ok(None)
}

/// Check if directory has any entry (without hydrating huge `FastDir` unnecessarily).
pub fn dir_has_any_entry_v3(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    gi: &GranfsInode,
) -> Result<bool> {
    if gi.dir_loaded.load(Ordering::Acquire) {
        return Ok(gi.read(|m| !m.dir.is_empty()));
    }
    let _nofs = NofsGuard::new();
    // Capture snapshot of dir_deltas quickly under read lock.
    let deltas = gi.read(|m| -> Result<Option<(bool, KVec<(KVec<u8>, bool)>)>> {
        if gi.dir_loaded.load(Ordering::Acquire) {
            return Ok(Some((!m.dir.is_empty(), KVec::new())));
        }
        let mut ops: KVec<(KVec<u8>, bool)> = KVec::with_capacity(m.dir_deltas.len(), GFP_KERNEL)?;
        for d in m.dir_deltas.iter() {
            match d {
                DirDelta::Insert { name, .. } => {
                    ops.push((clone_kvec(name.as_slice())?, true), GFP_KERNEL)?;
                }
                DirDelta::Remove { name, .. } => {
                    ops.push((clone_kvec(name.as_slice())?, false), GFP_KERNEL)?;
                }
            }
        }
        Ok(Some((false, ops)))
    })?;
    if gi.dir_loaded.load(Ordering::Acquire) {
        return Ok(deltas.map_or(false, |(nonempty, _)| nonempty));
    }
    let deltas_vec = deltas.map(|(_, v)| v).unwrap_or_else(KVec::new);

    // Latest Insert delta guarantees non-empty without disk scan unless shadowed by later Remove.
    for idx in 0..deltas_vec.len() {
        let (ref name, is_ins) = deltas_vec[idx];
        if is_ins {
            let later_removed = deltas_vec[idx + 1..]
                .iter()
                .any(|(n2, ins2)| !ins2 && n2.as_slice() == name.as_slice());
            if !later_removed {
                return Ok(true);
            }
        }
    }

    let mut found_live = false;
    let mut scan_err: Option<Error> = None;
    scan_range(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(gi.ino, META_ITEM_DIR_INDEX, 0),
        BTreeKey::new(gi.ino, META_ITEM_DIR_INDEX, u64::MAX),
        |_k, val| {
            let (_dt, _cino, name) = match decode_dir_index_item(val) {
                Ok(v) => v,
                Err(e) => {
                    scan_err = Some(e);
                    return Ok(false);
                }
            };
            let mut removed = false;
            for (dname, is_ins) in deltas_vec.iter() {
                if dname.as_slice() == name {
                    removed = !*is_ins;
                }
            }
            if !removed {
                found_live = true;
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }
    Ok(found_live)
}

// =============================================================================
// Read-Only Snapshot Helpers (Directly Against Paged `SnapDescriptor` Tree)
// =============================================================================

pub fn snap_get_inode_attr(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    ino: u64,
) -> Result<Option<MetaInodeItem>> {
    let Some(raw) = lookup_item(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(ino, META_ITEM_INODE, 0),
    )?
    else {
        return Ok(None);
    };
    Ok(Some(MetaInodeItem::decode(raw.as_slice())?))
}

pub fn snap_lookup_dir(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    dir_ino: u64,
    name: &[u8],
) -> Result<Option<(u64, u8)>> {
    let Some(raw_bucket) = lookup_item(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        dir_hash_key(dir_ino, name),
    )?
    else {
        return Ok(None);
    };
    let entries = decode_dir_hash_bucket(raw_bucket.as_slice())?;
    for ent in entries.iter() {
        if ent.name.as_slice() == name {
            return Ok(Some((ent.child_ino, ent.d_type)));
        }
    }
    Ok(None)
}

pub fn snap_stream_dir<F>(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    dir_ino: u64,
    start_seq: u64,
    mut visitor: F,
) -> Result
where
    F: FnMut(u64, u8, u64, &[u8]) -> Result<bool>,
{
    let mut scan_err: Option<Error> = None;
    scan_range(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(dir_ino, META_ITEM_DIR_INDEX, start_seq),
        BTreeKey::new(dir_ino, META_ITEM_DIR_INDEX, u64::MAX),
        |k, val| {
            let (d_type, child_ino, name) = match decode_dir_index_item(val) {
                Ok(v) => v,
                Err(e) => {
                    scan_err = Some(e);
                    return Ok(false);
                }
            };
            match visitor(k.item_key, d_type, child_ino, name) {
                Ok(cont) => Ok(cont),
                Err(e) => {
                    scan_err = Some(e);
                    Ok(false)
                }
            }
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }
    Ok(())
}

pub fn snap_read_symlink(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    ino: u64,
) -> Result<KVec<u8>> {
    let mut symlink = KVec::new();
    let mut scan_err: Option<Error> = None;
    scan_range(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(ino, META_ITEM_SYMLINK_CHUNK, 0),
        BTreeKey::new(ino, META_ITEM_SYMLINK_CHUNK, u64::MAX),
        |_k, val| {
            if symlink.len() + val.len() > MAX_SYMLINK_LEN {
                scan_err = Some(EIO);
                return Ok(false);
            }
            if let Err(e) = symlink.extend_from_slice(val, GFP_KERNEL) {
                scan_err = Some(e.into());
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }
    Ok(symlink)
}

pub fn snap_read_inline_or_extents(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    ino: u64,
    is_inline: bool,
) -> Result<(Option<KVec<u8>>, ExtentList)> {
    let _nofs = NofsGuard::new();
    if is_inline {
        let data = lookup_item(
            cache,
            bdev,
            ctx,
            tree.root_block,
            tree.tree_height,
            NODE_TYPE_META,
            tree.max_gen,
            BTreeKey::new(ino, META_ITEM_INLINE_DATA, 0),
        )?;
        return Ok((Some(data.unwrap_or_else(KVec::new)), ExtentList::new()));
    }
    let mut extents = ExtentList::new();
    let mut scan_err: Option<Error> = None;
    scan_range(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(ino, META_ITEM_EXTENT, 0),
        BTreeKey::new(ino, META_ITEM_EXTENT, u64::MAX),
        |k, val| {
            let me = match MetaExtentItem::decode(val) {
                Ok(v) => v,
                Err(e) => {
                    scan_err = Some(e);
                    return Ok(false);
                }
            };
            if let Err(e) = extents.push_ordered(Extent {
                logical_offset: k.item_key,
                logical_len: me.logical_len,
                phys_block: me.phys_block,
                phys_blocks: me.phys_blocks,
                birth_gen: me.birth_gen,
            }) {
                scan_err = Some(e);
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }
    Ok((None, extents))
}

// =============================================================================
// Incremental Checkpoint Capture & CoW Op Builder
// =============================================================================

pub struct CapturedDirtyInode {
    pub ino: u64,
    pub flags: u32,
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
    pub has_xattrs: bool,
    pub has_crcs: bool,
    pub has_verity: bool,
    pub has_hot_pack: bool,
    pub dir_next_seq: u64,
    pub extent_count_hint: u32,
    pub inline_data: KVec<u8>,
    pub extents: KVec<Extent>,
    pub crc_dirty_all: bool,
    pub dirty_crc_chunks: KVec<(u64, KVec<u8>)>,
    pub dir_deltas: KVVec<DirDelta>,
    pub symlink: KVec<u8>,
    pub xattrs: KVec<XattrItem>,
    pub verity_root: Option<MetaVerityRootItem>,
    pub verity_extents: KVec<Extent>,
    pub hot_pack: Option<MetaHotPackItem>,
}

/// Snapshot dirty fields from `gi` while `checkpoint_quiesce` write lock is held without clearing
/// in-RAM dirty state; caller clears dirty bits via `clear_dirty_inode_after_commit` only after
/// the checkpoint superblock commit succeeds.
#[inline(never)]
pub fn capture_dirty_inode(gi: &GranfsInode) -> Result<Option<CapturedDirtyInode>> {
    let _nofs = NofsGuard::new();
    if gi.is_ephemeral_child() || gi.is_tx_staged() {
        return Ok(None);
    }
    let is_ephem_root = gi.is_ephemeral_root();
    let mut flags = gi.dirty_flags.load(Ordering::Acquire);
    if is_ephem_root {
        flags &= !DIRTY_DIR;
    }
    if flags == 0 {
        return Ok(None);
    }

    let res = gi.read(|m| -> Result<CapturedDirtyInode> {
        let mut cap_extents = KVec::new();
        if (flags & DIRTY_EXTENTS) != 0 && (flags & DIRTY_DELETED) == 0 {
            cap_extents.reserve(m.extents.len(), GFP_KERNEL)?;
            for ext in m.extents.iter() {
                cap_extents.push(ext, GFP_KERNEL)?;
            }
        }

        let mut cap_inline = KVec::new();
        if (flags & DIRTY_INLINE) != 0 && m.is_inline && (flags & DIRTY_DELETED) == 0 {
            cap_inline.extend_from_slice(m.inline_data.as_slice(), GFP_KERNEL)?;
        }

        let mut cap_symlink = KVec::new();
        if (flags & DIRTY_SYMLINK) != 0 && is_lnk_mode(m.mode) && (flags & DIRTY_DELETED) == 0 {
            cap_symlink.extend_from_slice(m.symlink.as_slice(), GFP_KERNEL)?;
        }

        let mut cap_xattrs = KVec::new();
        if (flags & DIRTY_XATTR) != 0 && (flags & DIRTY_DELETED) == 0 {
            cap_xattrs.reserve(m.xattrs.len(), GFP_KERNEL)?;
            for xa in m.xattrs.iter() {
                cap_xattrs.push(
                    XattrItem {
                        name: clone_kvec(xa.name.as_slice())?,
                        value: clone_kvec(xa.value.as_slice())?,
                    },
                    GFP_KERNEL,
                )?;
            }
        }

        let mut cap_crcs: KVec<(u64, KVec<u8>)> = KVec::new();
        let crc_all = m.crc_dirty_all;
        if (flags & DIRTY_CRCS) != 0 && (flags & DIRTY_DELETED) == 0 {
            let mut cids = KVec::new();
            if crc_all {
                m.block_crcs.append_disk_cids(&mut cids)?;
            } else {
                cids.extend_from_slice(m.dirty_crc_chunks.as_slice(), GFP_KERNEL)?;
            }
            for &dcid in cids.iter() {
                let mut arr = [0u32; 256];
                m.block_crcs.copy_window(dcid * 256, &mut arr);
                if let Some(payload) = encode_block_crc_chunk(&arr)? {
                    cap_crcs.push((dcid, payload), GFP_KERNEL)?;
                } else if !crc_all {
                    // Empty KVec payload signals Delete of that chunk!
                    cap_crcs.push((dcid, KVec::new()), GFP_KERNEL)?;
                }
            }
        }

        let mut cap_deltas = KVVec::new();
        if !is_ephem_root {
            cap_deltas.reserve(m.dir_deltas.len(), GFP_KERNEL)?;
            for d in m.dir_deltas.iter() {
                let cloned = match d {
                    DirDelta::Insert {
                        hash,
                        name,
                        child_ino,
                        d_type,
                        dir_seq,
                    } => DirDelta::Insert {
                        hash: *hash,
                        name: clone_kvec(name.as_slice())?,
                        child_ino: *child_ino,
                        d_type: *d_type,
                        dir_seq: *dir_seq,
                    },
                    DirDelta::Remove {
                        hash,
                        name,
                        dir_seq,
                    } => DirDelta::Remove {
                        hash: *hash,
                        name: clone_kvec(name.as_slice())?,
                        dir_seq: *dir_seq,
                    },
                };
                cap_deltas.push(cloned, GFP_KERNEL)?;
            }
        }

        let mut cap_verity_extents = KVec::new();
        let cap_verity_root = if (flags & DIRTY_DELETED) == 0 {
            if (flags & DIRTY_VERITY) != 0 {
                cap_verity_extents.reserve(m.verity_extents.len(), GFP_KERNEL)?;
                for ext in m.verity_extents.iter() {
                    cap_verity_extents.push(ext, GFP_KERNEL)?;
                }
            }
            m.verity_root
        } else {
            None
        };

        let has_xattrs = if gi.xattrs_loaded.load(Ordering::Acquire) {
            !m.xattrs.is_empty()
        } else {
            true
        };
        let has_crcs = if gi.crcs_loaded.load(Ordering::Acquire) {
            !m.block_crcs.is_empty()
        } else {
            true
        };

        Ok(CapturedDirtyInode {
            ino: gi.ino,
            flags,
            mode: m.mode,
            uid: m.uid,
            gid: m.gid,
            nlink: if is_ephem_root { 2 } else { m.nlink },
            rdev: m.rdev,
            fs_flags: m.fs_flags,
            size: m.size,
            atime: m.atime,
            mtime: m.mtime,
            ctime: m.ctime,
            is_inline: m.is_inline,
            has_xattrs,
            has_crcs,
            has_verity: cap_verity_root.is_some(),
            has_hot_pack: if (flags & DIRTY_DELETED) == 0 {
                m.hot_pack.is_some()
            } else {
                false
            },
            dir_next_seq: if is_ephem_root { 0 } else { m.dir.next_seq },
            extent_count_hint: m.extents.len() as u32,
            inline_data: cap_inline,
            extents: cap_extents,
            crc_dirty_all: crc_all,
            dirty_crc_chunks: cap_crcs,
            dir_deltas: cap_deltas,
            symlink: cap_symlink,
            xattrs: cap_xattrs,
            verity_root: cap_verity_root,
            verity_extents: cap_verity_extents,
            hot_pack: if (flags & DIRTY_DELETED) == 0
                && ((flags & DIRTY_HOT_PACK) != 0 || m.hot_pack.is_some())
            {
                m.hot_pack
            } else {
                None
            },
        })
    })?;

    Ok(Some(res))
}

/// Capture a staged transaction inode (`gi.is_tx_staged()`) for atomic `TX_COMMIT` persistence
/// WITHOUT mutating `gi` before Superblock FUA succeeds. Stamps `commit_birth_gen` on all extents
/// and verity extents so snapshots taken after commit track them identically to normal files.
pub fn capture_staged_inode_for_commit(
    gi: &GranfsInode,
    commit_birth_gen: u64,
    is_new_dir_promoted: bool,
) -> Result<CapturedDirtyInode> {
    let _nofs = NofsGuard::new();
    let res = gi.read(|m| -> Result<CapturedDirtyInode> {
        let mut flags = DIRTY_NEW | DIRTY_ATTR;
        let mut cap_inline = KVec::new();
        let mut cap_extents = KVec::new();
        if m.is_inline {
            flags |= DIRTY_INLINE;
            cap_inline.extend_from_slice(m.inline_data.as_slice(), GFP_KERNEL)?;
        } else if !m.extents.is_empty() {
            flags |= DIRTY_EXTENTS;
            cap_extents.reserve(m.extents.len(), GFP_KERNEL)?;
            for mut ext in m.extents.iter() {
                ext.birth_gen = commit_birth_gen;
                cap_extents.push(ext, GFP_KERNEL)?;
            }
        }
        let mut cap_symlink = KVec::new();
        if is_lnk_mode(m.mode) {
            flags |= DIRTY_SYMLINK;
            cap_symlink.extend_from_slice(m.symlink.as_slice(), GFP_KERNEL)?;
        }
        let mut cap_xattrs = KVec::new();
        if !m.xattrs.is_empty() {
            flags |= DIRTY_XATTR;
            cap_xattrs.reserve(m.xattrs.len(), GFP_KERNEL)?;
            for xa in m.xattrs.iter() {
                cap_xattrs.push(
                    XattrItem {
                        name: clone_kvec(xa.name.as_slice())?,
                        value: clone_kvec(xa.value.as_slice())?,
                    },
                    GFP_KERNEL,
                )?;
            }
        }
        let mut cap_crcs: KVec<(u64, KVec<u8>)> = KVec::new();
        let has_crcs = !m.block_crcs.is_empty();
        if has_crcs {
            flags |= DIRTY_CRCS;
            let mut cids = KVec::new();
            m.block_crcs.append_disk_cids(&mut cids)?;
            for &dcid in cids.iter() {
                let mut arr = [0u32; 256];
                m.block_crcs.copy_window(dcid * 256, &mut arr);
                if let Some(payload) = encode_block_crc_chunk(&arr)? {
                    cap_crcs.push((dcid, payload), GFP_KERNEL)?;
                }
            }
        }
        let mut cap_deltas: KVVec<DirDelta> = KVVec::new();
        if is_dir_mode(m.mode) && is_new_dir_promoted && !m.dir.is_empty() {
            flags |= DIRTY_DIR;
            for slot_opt in m.dir.slots.iter() {
                if let Some(slot) = slot_opt {
                    cap_deltas.push(
                        DirDelta::Insert {
                            hash: slot.hash,
                            name: clone_kvec(slot.name.as_slice())?,
                            child_ino: slot.ino,
                            d_type: slot.d_type,
                            dir_seq: slot.dir_seq,
                        },
                        GFP_KERNEL,
                    )?;
                }
            }
        }
        let mut cap_verity_extents = KVec::new();
        let cap_verity_root = m.verity_root;
        if cap_verity_root.is_some() {
            flags |= DIRTY_VERITY;
            cap_verity_extents.reserve(m.verity_extents.len(), GFP_KERNEL)?;
            for mut ext in m.verity_extents.iter() {
                ext.birth_gen = commit_birth_gen;
                cap_verity_extents.push(ext, GFP_KERNEL)?;
            }
        }
        Ok(CapturedDirtyInode {
            ino: gi.ino,
            flags,
            mode: m.mode,
            uid: m.uid,
            gid: m.gid,
            nlink: m.nlink,
            rdev: m.rdev,
            fs_flags: m.fs_flags,
            size: m.size,
            atime: m.atime,
            mtime: m.mtime,
            ctime: m.ctime,
            is_inline: m.is_inline,
            has_xattrs: !cap_xattrs.is_empty(),
            has_crcs,
            has_verity: cap_verity_root.is_some(),
            has_hot_pack: false,
            dir_next_seq: m.dir.next_seq,
            extent_count_hint: m.extents.len() as u32,
            inline_data: cap_inline,
            extents: cap_extents,
            crc_dirty_all: has_crcs,
            dirty_crc_chunks: cap_crcs,
            dir_deltas: cap_deltas,
            symlink: cap_symlink,
            xattrs: cap_xattrs,
            verity_root: cap_verity_root,
            verity_extents: cap_verity_extents,
            hot_pack: None,
        })
    })?;
    Ok(res)
}

/// Clear all checkpointed dirty flags and delta buffers on `gi` AFTER superblock FUA commit
/// under `checkpoint_quiesce` write lock.
pub fn clear_dirty_inode_after_commit(gi: &GranfsInode) {
    gi.write(|m| {
        m.dir_deltas.clear();
        m.dirty_crc_chunks.clear();
        m.crc_dirty_all = false;
    });
    gi.times_dirty.store(false, Ordering::Release);
    gi.dirty_flags.store(0, Ordering::Release);
    gi.dirty_seq.store(0, Ordering::Release);
    gi.dirty_listed.store(false, Ordering::Release);
}

/// Convert a captured dirty inode into sorted/unsorted `CowOp`s against the previous `MetaTree`.
#[inline(never)]
pub fn append_captured_inode_ops(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    snap_ctx: &CowSnapCtx,
    allocator: &ExtentAllocator,
    cap: &CapturedDirtyInode,
    ops: &mut KVVec<CowOp>,
) -> Result {
    let _nofs = NofsGuard::new();
    let ino = cap.ino;

    if (cap.flags & DIRTY_DELETED) != 0 {
        ops.push(
            CowOp::DeleteRange(
                BTreeKey::new(ino, META_ITEM_INODE, 0),
                BTreeKey::new(ino, META_ITEM_MAX_PER_INODE, u64::MAX),
            ),
            GFP_KERNEL,
        )?;
        ops.push(
            CowOp::Delete(BTreeKey::new(ORPHAN_OBJ_ID, META_ITEM_ORPHAN, ino)),
            GFP_KERNEL,
        )?;
        return Ok(());
    }

    if (cap.flags & DIRTY_ORPHAN) != 0 {
        if cap.nlink == 0 {
            ops.push(
                CowOp::Upsert(BTreeKey::new(ORPHAN_OBJ_ID, META_ITEM_ORPHAN, ino), KVec::new()),
                GFP_KERNEL,
            )?;
        } else {
            ops.push(
                CowOp::Delete(BTreeKey::new(ORPHAN_OBJ_ID, META_ITEM_ORPHAN, ino)),
                GFP_KERNEL,
            )?;
        }
    }

    if (cap.flags
        & (DIRTY_NEW
            | DIRTY_ATTR
            | DIRTY_INLINE
            | DIRTY_EXTENTS
            | DIRTY_DIR
            | DIRTY_CRCS
            | DIRTY_XATTR
            | DIRTY_SYMLINK
            | DIRTY_VERITY
            | DIRTY_HOT_PACK))
        != 0
    {
        let mut iflags = 0u8;
        if cap.is_inline && is_reg_mode(cap.mode) {
            iflags |= INODE_FLAG_INLINE;
        }
        if cap.has_xattrs {
            iflags |= INODE_FLAG_HAS_XATTRS;
        }
        if cap.has_crcs {
            iflags |= INODE_FLAG_HAS_CRCS;
        }
        if cap.has_verity {
            iflags |= INODE_FLAG_HAS_VERITY;
        }
        if cap.has_hot_pack {
            iflags |= INODE_FLAG_HAS_HOT_PACK;
        }
        let mi = MetaInodeItem {
            mode: cap.mode,
            uid: cap.uid,
            gid: cap.gid,
            nlink: cap.nlink,
            rdev: cap.rdev,
            fs_flags: cap.fs_flags,
            size: cap.size,
            atime: cap.atime,
            mtime: cap.mtime,
            ctime: cap.ctime,
            inline_flags: iflags,
            dir_next_seq: cap.dir_next_seq,
            extent_count_hint: cap.extent_count_hint,
        };
        ops.push(
            CowOp::Upsert(BTreeKey::new(ino, META_ITEM_INODE, 0), mi.encode()?),
            GFP_KERNEL,
        )?;
    }

    if (cap.flags & DIRTY_INLINE) != 0 {
        if cap.is_inline {
            ops.push(
                CowOp::Upsert(
                    BTreeKey::new(ino, META_ITEM_INLINE_DATA, 0),
                    clone_kvec(cap.inline_data.as_slice())?,
                ),
                GFP_KERNEL,
            )?;
        } else {
            ops.push(
                CowOp::Delete(BTreeKey::new(ino, META_ITEM_INLINE_DATA, 0)),
                GFP_KERNEL,
            )?;
        }
    }

    if (cap.flags & DIRTY_EXTENTS) != 0 {
        append_extent_diff_ops(cache, bdev, ctx, tree, snap_ctx, allocator, ino, cap, ops)?;
    }

    if (cap.flags & DIRTY_CRCS) != 0 {
        if cap.crc_dirty_all {
            ops.push(
                CowOp::DeleteRange(
                    BTreeKey::new(ino, META_ITEM_BLOCK_CRC, 0),
                    BTreeKey::new(ino, META_ITEM_BLOCK_CRC, u64::MAX),
                ),
                GFP_KERNEL,
            )?;
        }
        for (dcid, payload) in cap.dirty_crc_chunks.iter() {
            let k = BTreeKey::new(ino, META_ITEM_BLOCK_CRC, *dcid);
            if payload.is_empty() {
                if !cap.crc_dirty_all {
                    ops.push(CowOp::Delete(k), GFP_KERNEL)?;
                }
            } else {
                ops.push(CowOp::Upsert(k, clone_kvec(payload.as_slice())?), GFP_KERNEL)?;
            }
        }
    }

    if (cap.flags & DIRTY_DIR) != 0 && !cap.dir_deltas.is_empty() {
        append_dir_delta_ops(cache, bdev, ctx, tree, ino, cap.dir_deltas.as_slice(), ops)?;
    }

    if (cap.flags & DIRTY_SYMLINK) != 0 {
        ops.push(
            CowOp::DeleteRange(
                BTreeKey::new(ino, META_ITEM_SYMLINK_CHUNK, 0),
                BTreeKey::new(ino, META_ITEM_SYMLINK_CHUNK, u64::MAX),
            ),
            GFP_KERNEL,
        )?;
        for (idx, chunk) in cap.symlink.as_slice().chunks(SYMLINK_CHUNK_MAX).enumerate() {
            ops.push(
                CowOp::Upsert(
                    BTreeKey::new(ino, META_ITEM_SYMLINK_CHUNK, idx as u64),
                    clone_kvec(chunk)?,
                ),
                GFP_KERNEL,
            )?;
        }
    }

    if (cap.flags & DIRTY_XATTR) != 0 {
        ops.push(
            CowOp::DeleteRange(
                BTreeKey::new(ino, META_ITEM_XATTR_CHUNK, 0),
                BTreeKey::new(ino, META_ITEM_XATTR_CHUNK, u64::MAX),
            ),
            GFP_KERNEL,
        )?;
        let mut used_bases: KVec<u64> = KVec::with_capacity(cap.xattrs.len(), GFP_KERNEL)?;
        for xa in cap.xattrs.iter() {
            let mut base = fnv1a_64(xa.name.as_slice()) & ((1u64 << 56) - 1);
            while used_bases.iter().any(|&b| b == base) {
                base = (base + 1) & ((1u64 << 56) - 1);
            }
            used_bases.push(base, GFP_KERNEL)?;

            let val = xa.value.as_slice();
            let first_len = val.len().min(XATTR_CHUNK_MAX);
            let mut buf = KVec::with_capacity(6 + xa.name.len() + first_len, GFP_KERNEL)?;
            buf.extend_from_slice(&(xa.name.len() as u16).to_le_bytes(), GFP_KERNEL)?;
            buf.extend_from_slice(&(val.len() as u32).to_le_bytes(), GFP_KERNEL)?;
            buf.extend_from_slice(xa.name.as_slice(), GFP_KERNEL)?;
            buf.extend_from_slice(&val[..first_len], GFP_KERNEL)?;
            ops.push(
                CowOp::Upsert(BTreeKey::new(ino, META_ITEM_XATTR_CHUNK, base << 8), buf),
                GFP_KERNEL,
            )?;

            let mut off = first_len;
            let mut cidx = 1u64;
            while off < val.len() {
                let end = (off + XATTR_CHUNK_MAX).min(val.len());
                ops.push(
                    CowOp::Upsert(
                        BTreeKey::new(ino, META_ITEM_XATTR_CHUNK, (base << 8) | cidx),
                        clone_kvec(&val[off..end])?,
                    ),
                    GFP_KERNEL,
                )?;
                off = end;
                cidx += 1;
            }
        }
    }

    if (cap.flags & DIRTY_VERITY) != 0 {
        if let Some(ref vr) = cap.verity_root {
            ops.push(
                CowOp::Upsert(BTreeKey::new(ino, META_ITEM_VERITY_ROOT, 0), vr.encode()?),
                GFP_KERNEL,
            )?;
            ops.push(
                CowOp::DeleteRange(
                    BTreeKey::new(ino, META_ITEM_VERITY_EXTENT, 0),
                    BTreeKey::new(ino, META_ITEM_VERITY_EXTENT, u64::MAX),
                ),
                GFP_KERNEL,
            )?;
            for ext in cap.verity_extents.iter() {
                let enc = MetaExtentItem {
                    logical_len: ext.logical_len,
                    phys_block: ext.phys_block,
                    phys_blocks: ext.phys_blocks,
                    birth_gen: ext.birth_gen,
                }
                .encode()?;
                ops.push(
                    CowOp::Upsert(
                        BTreeKey::new(ino, META_ITEM_VERITY_EXTENT, ext.logical_offset),
                        enc,
                    ),
                    GFP_KERNEL,
                )?;
            }
        }
    }

    if (cap.flags & DIRTY_HOT_PACK) != 0 {
        if let Some(ref hp) = cap.hot_pack {
            ops.push(
                CowOp::Upsert(BTreeKey::new(ino, META_ITEM_HOT_PACK, 0), hp.encode()?),
                GFP_KERNEL,
            )?;
        } else {
            ops.push(
                CowOp::Delete(BTreeKey::new(ino, META_ITEM_HOT_PACK, 0)),
                GFP_KERNEL,
            )?;
        }
    }

    Ok(())
}

/// Diff on-disk `META_ITEM_EXTENT` against `cap.extents` so unchanged extents produce zero
/// `CowOp`s and split snapshot-protected suffix extents receive an extra refcount cleanly.
fn append_extent_diff_ops(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    snap_ctx: &CowSnapCtx,
    allocator: &ExtentAllocator,
    ino: u64,
    cap: &CapturedDirtyInode,
    ops: &mut KVVec<CowOp>,
) -> Result {
    let mut old_exts: KVec<(u64, MetaExtentItem)> = KVec::new();
    if (cap.flags & DIRTY_NEW) == 0 && tree.root_block != 0 && tree.tree_height != 0 {
        let mut scan_err: Option<Error> = None;
        scan_range(
            cache,
            bdev,
            ctx,
            tree.root_block,
            tree.tree_height,
            NODE_TYPE_META,
            tree.max_gen,
            BTreeKey::new(ino, META_ITEM_EXTENT, 0),
            BTreeKey::new(ino, META_ITEM_EXTENT, u64::MAX),
            |k, val| {
                let me = match MetaExtentItem::decode(val) {
                    Ok(v) => v,
                    Err(e) => {
                        scan_err = Some(e);
                        return Ok(false);
                    }
                };
                if let Err(e) = old_exts.push((k.item_key, me), GFP_KERNEL) {
                    scan_err = Some(e.into());
                    return Ok(false);
                }
                Ok(true)
            },
        )?;
        if let Some(e) = scan_err {
            return Err(e);
        }
    }

    // Reconcile split suffix extents (`old_key != new_key` where `birth_gen <= last_snap_gen`
    // and `old` at `old_key` is removed or replaced cleanly while keeping the tail blocks).
    if snap_ctx.active_snap_count > 0 && !old_exts.is_empty() && !cap.extents.is_empty() {
        for ext in cap.extents.iter() {
            if ext.birth_gen > snap_ctx.last_snap_gen {
                continue;
            }
            let ns = ext.phys_block;
            let ne = ns + ext.phys_blocks;
            for &(old_off, ref old_e) in old_exts.iter() {
                if old_off == ext.logical_offset {
                    continue;
                }
                let os = old_e.phys_block;
                let oe = os + old_e.phys_blocks;
                let ov_s = ns.max(os);
                let ov_e = ne.min(oe);
                if ov_s < ov_e {
                    // Verify `old_off` is no longer identical in `cap.extents` (was split/replaced).
                    let old_unchanged = cap.extents.iter().any(|cur| {
                        cur.logical_offset == old_off
                            && cur.phys_block == old_e.phys_block
                            && cur.phys_blocks == old_e.phys_blocks
                    });
                    if !old_unchanged {
                        allocator.inc_ref(ov_s, ov_e - ov_s)?;
                    }
                }
            }
        }
    }

    let mut i = 0usize;
    let mut j = 0usize;
    let old = old_exts.as_slice();
    let new = cap.extents.as_slice();
    while i < old.len() && j < new.len() {
        let (ok, ref ov) = old[i];
        let ne = &new[j];
        let nk = ne.logical_offset;
        if ok < nk {
            ops.push(CowOp::Delete(BTreeKey::new(ino, META_ITEM_EXTENT, ok)), GFP_KERNEL)?;
            i += 1;
        } else if nk < ok {
            let enc = MetaExtentItem {
                logical_len: ne.logical_len,
                phys_block: ne.phys_block,
                phys_blocks: ne.phys_blocks,
                birth_gen: ne.birth_gen,
            }
            .encode()?;
            ops.push(CowOp::Upsert(BTreeKey::new(ino, META_ITEM_EXTENT, nk), enc), GFP_KERNEL)?;
            j += 1;
        } else {
            if ov.logical_len != ne.logical_len
                || ov.phys_block != ne.phys_block
                || ov.phys_blocks != ne.phys_blocks
                || ov.birth_gen != ne.birth_gen
            {
                let enc = MetaExtentItem {
                    logical_len: ne.logical_len,
                    phys_block: ne.phys_block,
                    phys_blocks: ne.phys_blocks,
                    birth_gen: ne.birth_gen,
                }
                .encode()?;
                ops.push(CowOp::Upsert(BTreeKey::new(ino, META_ITEM_EXTENT, nk), enc), GFP_KERNEL)?;
            }
            i += 1;
            j += 1;
        }
    }
    while i < old.len() {
        ops.push(
            CowOp::Delete(BTreeKey::new(ino, META_ITEM_EXTENT, old[i].0)),
            GFP_KERNEL,
        )?;
        i += 1;
    }
    while j < new.len() {
        let ne = &new[j];
        let enc = MetaExtentItem {
            logical_len: ne.logical_len,
            phys_block: ne.phys_block,
            phys_blocks: ne.phys_blocks,
            birth_gen: ne.birth_gen,
        }
        .encode()?;
        ops.push(
            CowOp::Upsert(BTreeKey::new(ino, META_ITEM_EXTENT, ne.logical_offset), enc),
            GFP_KERNEL,
        )?;
        j += 1;
    }
    Ok(())
}

/// Apply ordered `DirDelta`s incrementally against existing `META_ITEM_DIR_HASH` buckets and
/// `META_ITEM_DIR_INDEX` keys (loading only touched hash buckets from `MetaTree`).
fn append_dir_delta_ops(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
    dir_ino: u64,
    deltas: &[DirDelta],
    ops: &mut KVVec<CowOp>,
) -> Result {
    struct HashBucketWork {
        hash_key: u64,
        entries: KVec<MetaDirHashEntry>,
    }
    let mut buckets: KVec<HashBucketWork> = KVec::new();

    for delta in deltas {
        let (hash_u64, name_slice, dir_seq, is_insert, child_ino, d_type) = match delta {
            DirDelta::Insert {
                name,
                child_ino,
                d_type,
                dir_seq,
                ..
            } => (
                fnv1a_64(name.as_slice()),
                name.as_slice(),
                *dir_seq,
                true,
                *child_ino,
                *d_type,
            ),
            DirDelta::Remove {
                name, dir_seq, ..
            } => (fnv1a_64(name.as_slice()), name.as_slice(), *dir_seq, false, 0, 0),
        };
        let _ = delta;

        // Fetch bucket into `buckets` cache if not loaded yet.
        let bidx = if let Some(pos) = buckets.iter().position(|b| b.hash_key == hash_u64) {
            pos
        } else {
            let existing = if tree.root_block != 0 && tree.tree_height != 0 {
                if let Some(raw) = lookup_item(
                    cache,
                    bdev,
                    ctx,
                    tree.root_block,
                    tree.tree_height,
                    NODE_TYPE_META,
                    tree.max_gen,
                    BTreeKey::new(dir_ino, META_ITEM_DIR_HASH, hash_u64),
                )? {
                    decode_dir_hash_bucket(raw.as_slice())?
                } else {
                    KVec::new()
                }
            } else {
                KVec::new()
            };
            buckets.push(
                HashBucketWork {
                    hash_key: hash_u64,
                    entries: existing,
                },
                GFP_KERNEL,
            )?;
            buckets.len() - 1
        };

        let entries = &mut buckets[bidx].entries;
        if is_insert {
            if let Some(pos) = entries
                .iter()
                .position(|e| e.name.as_slice() == name_slice)
            {
                let old_seq = entries[pos].dir_seq;
                if old_seq != dir_seq {
                    ops.push(
                        CowOp::Delete(BTreeKey::new(dir_ino, META_ITEM_DIR_INDEX, old_seq)),
                        GFP_KERNEL,
                    )?;
                }
                entries[pos].child_ino = child_ino;
                entries[pos].d_type = d_type;
                entries[pos].dir_seq = dir_seq;
            } else {
                entries.push(
                    MetaDirHashEntry {
                        d_type,
                        child_ino,
                        dir_seq,
                        name: clone_kvec(name_slice)?,
                    },
                    GFP_KERNEL,
                )?;
            }
            ops.push(
                CowOp::Upsert(
                    BTreeKey::new(dir_ino, META_ITEM_DIR_INDEX, dir_seq),
                    encode_dir_index_item(d_type, child_ino, name_slice)?,
                ),
                GFP_KERNEL,
            )?;
        } else {
            if let Some(pos) = entries
                .iter()
                .position(|e| e.name.as_slice() == name_slice)
            {
                let seq_del = entries[pos].dir_seq;
                let _ = entries.remove(pos);
                ops.push(
                    CowOp::Delete(BTreeKey::new(dir_ino, META_ITEM_DIR_INDEX, seq_del)),
                    GFP_KERNEL,
                )?;
            }
        }
    }

    for b in buckets.iter() {
        let k = BTreeKey::new(dir_ino, META_ITEM_DIR_HASH, b.hash_key);
        if b.entries.is_empty() {
            ops.push(CowOp::Delete(k), GFP_KERNEL)?;
        } else {
            ops.push(
                CowOp::Upsert(k, encode_dir_hash_bucket(b.entries.as_slice())?),
                GFP_KERNEL,
            )?;
        }
    }
    Ok(())
}

/// Collect all crash-orphan inode numbers from `META_ITEM_ORPHAN` keys (`O(orphans)`).
pub fn collect_orphan_inos_from_tree(
    cache: &MetaCache,
    bdev: *mut bindings::block_device,
    ctx: &VerifyCtx,
    tree: MetaTreeRef,
) -> Result<KVec<u64>> {
    let mut out = KVec::new();
    let mut scan_err: Option<Error> = None;
    scan_range(
        cache,
        bdev,
        ctx,
        tree.root_block,
        tree.tree_height,
        NODE_TYPE_META,
        tree.max_gen,
        BTreeKey::new(ORPHAN_OBJ_ID, META_ITEM_ORPHAN, 0),
        BTreeKey::new(ORPHAN_OBJ_ID, META_ITEM_ORPHAN, u64::MAX),
        |k, _val| {
            if let Err(e) = out.push(k.item_key, GFP_KERNEL) {
                scan_err = Some(e.into());
                return Ok(false);
            }
            Ok(true)
        },
    )?;
    if let Some(e) = scan_err {
        return Err(e);
    }
    Ok(out)
}
