use granfs_core::btree_v3::{
    ALLOC_ITEM_AG_DESC, ALLOC_ITEM_FREE_RUN, ALLOC_ITEM_SHARED_REF, AllocAgDescItem,
    AllocSharedRefItem, BTreeKey, EXTENT_F_HOT_PACK, HOT_PACK_VERSION, INODE_FLAG_HAS_HOT_PACK,
    INODE_FLAG_INLINE, MAX_HOT_PACK_BLOCKS, META_ITEM_BLOCK_CRC, META_ITEM_DIR_HASH,
    META_ITEM_DIR_INDEX, META_ITEM_EXTENT, META_ITEM_HOT_PACK, META_ITEM_INLINE_DATA,
    META_ITEM_INODE, META_ITEM_MAX_PER_INODE, MetaDirHashEntry, MetaDirIndexItem, MetaExtentItem,
    MetaHotPackItem, MetaInodeItem, bulk_load_nodes, encode_dir_hash_bucket, fnv1a_64,
};
use granfs_core::format::{
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, NODE_TYPE_ALLOC, NODE_TYPE_META, NODE_TYPE_SNAP, ROOT_INO,
};
use granfs_core::{
    ChecksumMode, CompressionMode, FsckMode, FsckOptions, GranFs, MkfsOptions, Timestamp,
};
use granfs_io::BlockDevice;
use std::path::PathBuf;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(name: &str) -> (TempDirGuard, PathBuf) {
    let p = std::env::temp_dir().join(format!(
        "granfs_hotpack_{name}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    (TempDirGuard(p.clone()), p)
}

fn build_single_file_v3_image(
    path: &std::path::Path,
    inline_file: bool,
    inode_flags_override: u8,
    hot_pack_item: Option<(u64, Vec<u8>)>,
    shared_ref: bool,
) {
    let dev = BlockDevice::create_image(path, 16 * 1024 * 1024, true).unwrap();
    let mut sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "HPTEST".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let ts = Timestamp { sec: 100, nsec: 0 };
    let data_start = sb.data_start_block;
    let total_blocks = sb.total_blocks;
    let mut next_blk = data_start;

    let mut meta_items: Vec<(BTreeKey, Vec<u8>)> = Vec::new();
    let name = b"bin_a";
    let h = fnv1a_64(name);
    let mut dir_ents = vec![MetaDirIndexItem {
        child_ino: 2,
        d_type: 8,
        name: name.to_vec(),
    }];
    let mut hash_ents = vec![MetaDirHashEntry {
        child_ino: 2,
        d_type: 8,
        dir_seq: 0,
        name: name.to_vec(),
    }];
    if shared_ref {
        dir_ents.push(MetaDirIndexItem {
            child_ino: 3,
            d_type: 8,
            name: b"bin_b".to_vec(),
        });
        hash_ents.push(MetaDirHashEntry {
            child_ino: 3,
            d_type: 8,
            dir_seq: 1,
            name: b"bin_b".to_vec(),
        });
    }

    meta_items.push((
        BTreeKey::new(ROOT_INO, META_ITEM_INODE, 0),
        MetaInodeItem {
            mode: 0o040755,
            uid: 0,
            gid: 0,
            nlink: 2,
            rdev: 0,
            fs_flags: 0,
            size: 0,
            atime: ts,
            mtime: ts,
            ctime: ts,
            inline_flags: 0,
            dir_next_seq: dir_ents.len() as u64,
            extent_count_hint: 0,
        }
        .encode(),
    ));
    for (seq, d) in dir_ents.into_iter().enumerate() {
        meta_items.push((
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, seq as u64),
            d.encode().unwrap(),
        ));
    }
    let mut buckets: std::collections::BTreeMap<u64, Vec<MetaDirHashEntry>> =
        std::collections::BTreeMap::new();
    for he in hash_ents {
        buckets.entry(fnv1a_64(&he.name)).or_default().push(he);
    }
    let _ = h;
    for (bh, ents) in buckets {
        meta_items.push((
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_HASH, bh),
            encode_dir_hash_bucket(&ents).unwrap(),
        ));
    }

    let mut alloc_items: Vec<(BTreeKey, Vec<u8>)> = Vec::new();
    let pack_phys = next_blk;
    if inline_file {
        meta_items.push((
            BTreeKey::new(2, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: 0o100644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 16,
                atime: ts,
                mtime: ts,
                ctime: ts,
                inline_flags: INODE_FLAG_INLINE | inode_flags_override,
                dir_next_seq: 0,
                extent_count_hint: 0,
            }
            .encode(),
        ));
        meta_items.push((
            BTreeKey::new(2, META_ITEM_INLINE_DATA, 0),
            b"hello-hot-pack!!".to_vec(),
        ));
    } else {
        let blocks = 2u64;
        let payload = vec![0x42u8; (blocks as usize) * BLOCK_SIZE_USIZE];
        dev.write_blocks(pack_phys, &payload).unwrap();
        next_blk += blocks;
        let c1 = crc32c::crc32c(&payload[..BLOCK_SIZE_USIZE]).max(1);
        let c2 = crc32c::crc32c(&payload[BLOCK_SIZE_USIZE..]).max(1);
        let crc_chunk = granfs_core::btree_v3::encode_block_crc_chunk(&{
            let mut arr = [0u32; 256];
            arr[0] = c1;
            arr[1] = c2;
            arr
        })
        .unwrap();
        meta_items.push((
            BTreeKey::new(2, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: 0o100644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: blocks * BLOCK_SIZE_U64,
                atime: ts,
                mtime: ts,
                ctime: ts,
                inline_flags: inode_flags_override | granfs_core::btree_v3::INODE_FLAG_HAS_CRCS,
                dir_next_seq: 0,
                extent_count_hint: 1,
            }
            .encode(),
        ));
        meta_items.push((
            BTreeKey::new(2, META_ITEM_EXTENT, 0),
            MetaExtentItem {
                logical_len: blocks * BLOCK_SIZE_U64,
                phys_block: pack_phys,
                phys_blocks: blocks,
                birth_gen: 2,
            }
            .encode(),
        ));
        meta_items.push((BTreeKey::new(2, META_ITEM_BLOCK_CRC, 0), crc_chunk.clone()));

        if shared_ref {
            // Second inode shares the exact same pack extent (`refcount = 2`).
            meta_items.push((
                BTreeKey::new(3, META_ITEM_INODE, 0),
                MetaInodeItem {
                    mode: 0o100644,
                    uid: 0,
                    gid: 0,
                    nlink: 1,
                    rdev: 0,
                    fs_flags: 0,
                    size: blocks * BLOCK_SIZE_U64,
                    atime: ts,
                    mtime: ts,
                    ctime: ts,
                    inline_flags: inode_flags_override | granfs_core::btree_v3::INODE_FLAG_HAS_CRCS,
                    dir_next_seq: 0,
                    extent_count_hint: 1,
                }
                .encode(),
            ));
            meta_items.push((
                BTreeKey::new(3, META_ITEM_EXTENT, 0),
                MetaExtentItem {
                    logical_len: blocks * BLOCK_SIZE_U64,
                    phys_block: pack_phys,
                    phys_blocks: blocks,
                    birth_gen: 2,
                }
                .encode(),
            ));
            meta_items.push((BTreeKey::new(3, META_ITEM_BLOCK_CRC, 0), crc_chunk));
            alloc_items.push((
                BTreeKey::new(0, ALLOC_ITEM_SHARED_REF, pack_phys),
                AllocSharedRefItem {
                    len: blocks,
                    refcount: 2,
                    flags: 0,
                }
                .encode(),
            ));
        }
    }

    if let Some((item_key, bytes)) = hot_pack_item {
        meta_items.push((
            BTreeKey::new(2, META_ITEM_HOT_PACK, item_key),
            bytes.clone(),
        ));
        if shared_ref {
            meta_items.push((BTreeKey::new(3, META_ITEM_HOT_PACK, item_key), bytes));
        }
    }
    meta_items.sort_by_key(|(k, _)| *k);

    let (meta_root, meta_h, meta_nodes, snap_root, snap_h, snap_nodes) = {
        let mut alloc_blk = || -> granfs_core::FsResult<u64> {
            let b = next_blk;
            next_blk += 1;
            Ok(b)
        };
        let (mr, mh, mn) =
            bulk_load_nodes(meta_items, NODE_TYPE_META, 2, sb.uuid, &mut alloc_blk).unwrap();
        let (sr, sh, sn) =
            bulk_load_nodes(Vec::new(), NODE_TYPE_SNAP, 2, sb.uuid, &mut alloc_blk).unwrap();
        (mr, mh, mn, sr, sh, sn)
    };

    let alloc_reserve = next_blk + 1;
    let free_len = total_blocks - alloc_reserve;
    alloc_items.push((
        BTreeKey::new(0, ALLOC_ITEM_AG_DESC, 0),
        AllocAgDescItem {
            start_block: data_start,
            total_blocks: total_blocks - data_start,
        }
        .encode(),
    ));
    alloc_items.push((
        BTreeKey::new(0, ALLOC_ITEM_FREE_RUN, alloc_reserve),
        free_len.to_le_bytes().to_vec(),
    ));
    alloc_items.sort_by_key(|(k, _)| *k);
    let mut alloc_blk2 = || -> granfs_core::FsResult<u64> {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    };
    let (alloc_root, alloc_h, alloc_nodes) =
        bulk_load_nodes(alloc_items, NODE_TYPE_ALLOC, 2, sb.uuid, &mut alloc_blk2).unwrap();
    assert!(next_blk <= alloc_reserve);
    for (b, buf) in meta_nodes
        .iter()
        .chain(snap_nodes.iter())
        .chain(alloc_nodes.iter())
    {
        dev.write_blocks(*b, buf).unwrap();
    }
    let _ = pack_phys;

    sb.generation = 2;
    sb.num_alloc_groups = 1;
    sb.next_ino = if shared_ref { 4 } else { 3 };
    sb.live_inode_count = if shared_ref { 3 } else { 2 };
    sb.free_blocks_hint = free_len;
    sb.meta_root_block = meta_root;
    sb.meta_tree_height = meta_h;
    sb.alloc_root_block = alloc_root;
    sb.alloc_tree_height = alloc_h;
    sb.snap_root_block = snap_root;
    sb.snap_tree_height = snap_h;
    let sb_buf = sb.encode();
    dev.write_blocks(0, &sb_buf).unwrap();
    dev.write_blocks(1, &sb_buf).unwrap();
}

#[test]
fn hot_pack_item_codec_bounds_and_constant() {
    assert_eq!(META_ITEM_HOT_PACK, 12);
    assert_eq!(META_ITEM_MAX_PER_INODE, META_ITEM_HOT_PACK);

    let ok = MetaHotPackItem::new(42, 2048, 128);
    let enc = ok.encode();
    assert_eq!(enc.len(), 32);
    assert_eq!(MetaHotPackItem::decode(&enc, 2048, 4096).unwrap(), ok);
    assert_eq!(ok.version, HOT_PACK_VERSION);
    assert_eq!(ok.flags, EXTENT_F_HOT_PACK);

    // Reject wrong length
    assert!(MetaHotPackItem::decode(&enc[..31], 2048, 4096).is_err());

    // Reject bad version
    let mut bad = enc;
    bad[0] = 2;
    assert!(MetaHotPackItem::decode(&bad, 2048, 4096).is_err());

    // Reject bad flags
    let mut bad = enc;
    bad[1] = 0;
    assert!(MetaHotPackItem::decode(&bad, 2048, 4096).is_err());
    bad[1] = 3;
    assert!(MetaHotPackItem::decode(&bad, 2048, 4096).is_err());

    // Reject non-zero pad / reserved
    let mut bad = enc;
    bad[2] = 1;
    assert!(MetaHotPackItem::decode(&bad, 2048, 4096).is_err());
    let mut bad = enc;
    bad[24] = 1;
    assert!(MetaHotPackItem::decode(&bad, 2048, 4096).is_err());

    // Reject pack_id == 0
    let mut bad = enc;
    bad[8..16].copy_from_slice(&0u64.to_le_bytes());
    assert!(MetaHotPackItem::decode(&bad, 2048, 4096).is_err());

    // Reject pack_blocks == 0 and > MAX_HOT_PACK_BLOCKS
    let mut bad = enc;
    bad[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert!(MetaHotPackItem::decode(&bad, 2048, 16384).is_err());
    bad[4..8].copy_from_slice(&(MAX_HOT_PACK_BLOCKS + 1).to_le_bytes());
    assert!(MetaHotPackItem::decode(&bad, 2048, 16384).is_err());

    // Reject out-of-bounds physical range & overflow
    assert!(MetaHotPackItem::decode(&enc, 2049, 4096).is_err());
    assert!(MetaHotPackItem::decode(&enc, 2048, 2048 + 127).is_err());
    let mut bad = enc;
    bad[16..24].copy_from_slice(&(u64::MAX - 4).to_le_bytes());
    assert!(MetaHotPackItem::decode(&bad, 2048, u64::MAX).is_err());
}

#[test]
fn hot_pack_fsck_v3_valid_shared_refcount_and_repair() {
    let (_guard, dir) = temp_dir("fsck_valid");

    // 1. Valid hot-pack item with shared AllocTree refcount=2 passes fsck -n & scrub cleanly,
    // and preserves META_ITEM_HOT_PACK across AutoRepair!
    let img_ok = dir.join("valid_shared.img");
    let dev_probe = BlockDevice::create_image(&img_ok, 16 * 1024 * 1024, true).unwrap();
    let probe_sb = GranFs::mkfs_v3(
        dev_probe.clone(),
        MkfsOptions {
            label: "HPTEST".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    drop(dev_probe);
    let hp_ok = MetaHotPackItem::new(7, probe_sb.data_start_block, 2);
    build_single_file_v3_image(
        &img_ok,
        false,
        INODE_FLAG_HAS_HOT_PACK,
        Some((0, hp_ok.encode().to_vec())),
        true,
    );
    let dev = BlockDevice::open(&img_ok, true).unwrap();
    let rep = GranFs::fsck_with_options(
        dev,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "unexpected errors: {:?}", rep.errors);
    assert!(
        rep.repairs.is_empty(),
        "unexpected repairs: {:?}",
        rep.repairs
    );
    let dev_rw = BlockDevice::open(&img_ok, false).unwrap();
    let rep_rw = GranFs::fsck_with_options(
        dev_rw.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: false,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep_rw.errors.is_empty());
    let sb_after = GranFs::read_superblock(&dev_rw).unwrap();
    let mut dummy = std::collections::BTreeMap::new();
    let items = granfs_core::btree_v3::read_all_items_checked(
        &dev_rw,
        &sb_after,
        sb_after.meta_root_block,
        sb_after.meta_tree_height,
        NODE_TYPE_META,
        &mut dummy,
    )
    .unwrap();
    assert!(
        items.iter().any(|(k, v)| k.obj_id == 2
            && k.item_type == META_ITEM_HOT_PACK
            && v == &hp_ok.encode()),
        "valid META_ITEM_HOT_PACK must be preserved"
    );

    // 2. Corrupt OOB hot-pack item fails -n, then repairs cleanly by dropping the corrupt hint!
    let img_oob = dir.join("oob.img");
    let hp_oob = MetaHotPackItem {
        version: HOT_PACK_VERSION,
        flags: EXTENT_F_HOT_PACK,
        pad: 0,
        pack_blocks: 2,
        pack_id: 9,
        pack_phys_start: 99_999,
        reserved: 0,
    };
    build_single_file_v3_image(
        &img_oob,
        false,
        INODE_FLAG_HAS_HOT_PACK,
        Some((0, hp_oob.encode().to_vec())),
        false,
    );
    let dev_ro = BlockDevice::open(&img_oob, true).unwrap();
    let rep_bad = GranFs::fsck_with_options(
        dev_ro,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: false,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(
        !rep_bad.errors.is_empty(),
        "expected fsck -n error on OOB hot-pack item"
    );
    let dev_fix = BlockDevice::open(&img_oob, false).unwrap();
    let rep_fix = GranFs::fsck_with_options(
        dev_fix.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: false,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(
        rep_fix.errors.is_empty(),
        "repair errors: {:?}",
        rep_fix.errors
    );
    let rep_clean = GranFs::fsck_with_options(
        dev_fix,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(
        rep_clean.errors.is_empty(),
        "expected clean after repair: {:?}",
        rep_clean.errors
    );

    // 3. Inline file flagged with INODE_FLAG_HAS_HOT_PACK fails -n and repairs cleanly!
    let img_inl = dir.join("inline_bad.img");
    let mut bad_ver = hp_ok.encode();
    bad_ver[0] = 99;
    build_single_file_v3_image(
        &img_inl,
        true,
        INODE_FLAG_HAS_HOT_PACK,
        Some((0, bad_ver.to_vec())),
        false,
    );
    let dev_inl_ro = BlockDevice::open(&img_inl, true).unwrap();
    let rep_inl = GranFs::fsck_with_options(
        dev_inl_ro,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: false,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(!rep_inl.errors.is_empty());
    let dev_inl_fix = BlockDevice::open(&img_inl, false).unwrap();
    let _ = GranFs::fsck_with_options(
        dev_inl_fix.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: false,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    let rep_inl_ok = GranFs::fsck_with_options(
        dev_inl_fix,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: false,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep_inl_ok.errors.is_empty());
}
