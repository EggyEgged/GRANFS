use granfs_core::btree_v3::{
    BTreeKey, BTreeOp, META_ITEM_EXTENT, META_ITEM_INODE, MetaExtentItem, MetaInodeItem,
    NodeExpectation, apply_sorted_ops_cow, bulk_load_nodes, decode_and_verify_node, node_crc32c,
    read_all_items_checked,
};
use granfs_core::format::{
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, GBT3_MAGIC, GRANFS_VERSION_V3, NODE_TYPE_META, ROOT_INO,
};
use granfs_core::{
    ChecksumMode, CompressionMode, FsckMode, FsckOptions, GranFs, MkfsOptions, Timestamp,
};
use granfs_io::{BlockDevice, WriteSliceOp};
use std::collections::BTreeMap;
use std::path::PathBuf;

struct TempImg(PathBuf);
impl Drop for TempImg {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn temp_img(name: &str) -> (TempImg, PathBuf) {
    let p = std::env::temp_dir().join(format!("granfs_v3_{name}_{}.img", std::process::id()));
    (TempImg(p.clone()), p)
}

#[test]
fn v3_mkfs_and_clean_fsck() {
    let (_guard, path) = temp_img("mkfs");
    let dev = BlockDevice::create_image(&path, 32 * 1024 * 1024, true).unwrap();
    let sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "V3TEST".into(),
            wal_mb: 4,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();

    assert_eq!(sb.version, GRANFS_VERSION_V3);
    assert_eq!(sb.checkpoint_a_block, 0);
    assert_eq!(sb.checkpoint_b_block, 0);
    assert_eq!(sb.checkpoint_max_blocks, 0);
    assert_eq!(sb.data_start_block, 2 + sb.wal_block_count);
    assert_eq!(sb.live_inode_count, 1);
    assert_eq!(sb.meta_tree_height, 1);
    assert_eq!(sb.alloc_tree_height, 1);
    assert_eq!(sb.snap_root_block, 0);

    let rep = GranFs::fsck_with_options(dev, FsckOptions::default()).unwrap();
    assert!(rep.errors.is_empty(), "errors: {:?}", rep.errors);
    assert_eq!(rep.live_inodes, 1);
}

#[test]
fn v3_btree_multilevel_cow_ops_and_h5_checks() {
    let (_guard, path) = temp_img("btree_h5");
    let dev = BlockDevice::create_image(&path, 32 * 1024 * 1024, true).unwrap();
    let sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "BTREE".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();

    // Bulk load 3,000 items (~300 KB -> height >= 2, actually > 75 leaves -> height 2..3).
    let mut next_blk = sb.data_start_block + 100;
    let items: Vec<(BTreeKey, Vec<u8>)> = (1..=3000u64)
        .map(|i| {
            let mut val = MetaInodeItem {
                mode: libc::S_IFREG | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: i * 4096,
                atime: Timestamp::default(),
                mtime: Timestamp::default(),
                ctime: Timestamp::default(),
                inline_flags: 0,
                dir_next_seq: 0,
                extent_count_hint: 1,
            }
            .encode();
            val.extend_from_slice(&[0xABu8; 32]); // make leaves split earlier -> guaranteed multi-level
            (BTreeKey::new(i, META_ITEM_INODE, 0), val)
        })
        .collect();

    let (root1, h1, nodes1) =
        bulk_load_nodes(items.clone(), NODE_TYPE_META, 2, sb.uuid, &mut || {
            let b = next_blk;
            next_blk += 1;
            Ok(b)
        })
        .unwrap();
    assert!(h1 >= 2, "expected height >= 2, got {h1}");
    for (b, raw) in &nodes1 {
        dev.write_blocks(*b, raw).unwrap();
    }

    let mut sb2 = sb.clone();
    sb2.generation = 2;
    sb2.meta_root_block = root1;
    sb2.meta_tree_height = h1;

    // Apply sorted updates + deletes via CoW shadow-paging.
    let mut ops = Vec::new();
    for i in (100..=1500u64).step_by(2) {
        ops.push(BTreeOp::Delete(BTreeKey::new(i, META_ITEM_INODE, 0)));
    }
    for i in 3001..=3200u64 {
        ops.push(BTreeOp::Upsert(
            BTreeKey::new(i, META_ITEM_EXTENT, 0),
            MetaExtentItem {
                logical_len: 4096,
                phys_block: sb.data_start_block + 50,
                phys_blocks: 1,
                birth_gen: 3,
            }
            .encode(),
        ));
    }
    let cow_res = apply_sorted_ops_cow(&dev, &sb2, root1, h1, NODE_TYPE_META, 3, ops, &mut || {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    })
    .unwrap();
    for (b, raw) in &cow_res.written_nodes {
        dev.write_blocks(*b, raw).unwrap();
    }
    assert!(!cow_res.superseded_blocks.is_empty());

    let mut sb3 = sb2.clone();
    sb3.generation = 3;
    sb3.meta_root_block = cow_res.new_root_block;
    sb3.meta_tree_height = cow_res.new_height;

    let mut visits = BTreeMap::new();
    let final_items = read_all_items_checked(
        &dev,
        &sb3,
        sb3.meta_root_block,
        sb3.meta_tree_height,
        NODE_TYPE_META,
        &mut visits,
    )
    .unwrap();
    assert_eq!(final_items.len(), 3000 - 701 + 200);

    // H5 adversarial node validation checks on a valid node buffer.
    let (_, valid_raw) = &cow_res.written_nodes[0];
    let valid_blk = cow_res.written_nodes[0].0;
    let base_exp = NodeExpectation {
        node_type: NODE_TYPE_META,
        expected_level: valid_raw[5],
        expected_gen: Some(3),
        max_parent_gen: 3,
        self_block: valid_blk,
        uuid: sb3.uuid,
        data_start_block: sb3.data_start_block,
        total_blocks: sb3.total_blocks,
        key_lo: None,
        key_hi: None,
    };
    assert!(decode_and_verify_node(valid_raw, &base_exp).is_ok());

    // 1. Bad CRC32C
    let mut bad_crc = *valid_raw;
    bad_crc[12] ^= 0xFF;
    assert!(decode_and_verify_node(&bad_crc, &base_exp).is_err());

    // 2. Self-block misdirection (with valid CRC!)
    let mut misdir = *valid_raw;
    misdir[24..32].copy_from_slice(&(valid_blk + 1).to_le_bytes());
    let c = node_crc32c(&misdir);
    misdir[12..16].copy_from_slice(&c.to_le_bytes());
    assert!(decode_and_verify_node(&misdir, &base_exp).is_err());

    // 3. Level inversion / cycle protection
    let mut bad_lvl = *valid_raw;
    bad_lvl[5] = valid_raw[5].wrapping_add(1);
    let c = node_crc32c(&bad_lvl);
    bad_lvl[12..16].copy_from_slice(&c.to_le_bytes());
    assert!(decode_and_verify_node(&bad_lvl, &base_exp).is_err());

    // 4. Generation skew
    let mut bad_gen = *valid_raw;
    bad_gen[16..24].copy_from_slice(&99u64.to_le_bytes());
    let c = node_crc32c(&bad_gen);
    bad_gen[12..16].copy_from_slice(&c.to_le_bytes());
    assert!(decode_and_verify_node(&bad_gen, &base_exp).is_err());
    assert_eq!(&bad_gen[0..4], &GBT3_MAGIC);
}

#[test]
fn v3_fsck_wal_replay_scrub_and_offline_resize() {
    let (_guard, path) = temp_img("fsck_resize");
    let dev = BlockDevice::create_image(&path, 16 * 1024 * 1024, true).unwrap();
    let sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "GROW3".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();

    // Write a v2 GWAL frame creating file ino=2 with a 4K extent and valid block CRC32C.
    let data_blk = sb.data_start_block + 20;
    let payload_data = [0x7Eu8; BLOCK_SIZE_USIZE];
    dev.write_blocks(data_blk, &payload_data).unwrap();
    let blk_crc = crc32c::crc32c(&payload_data);

    let mut rec_buf = Vec::new();
    let mut push_rec = |r: &[u8]| {
        rec_buf.extend_from_slice(&(r.len() as u32).to_le_bytes());
        rec_buf.extend_from_slice(r);
    };

    // Tag 1: CreateInode(ino=2, reg 0644, uid=0, gid=0, nlink=1, size=4096, ts)
    let mut r1 = Vec::new();
    r1.push(1u8);
    r1.extend_from_slice(&2u64.to_le_bytes());
    r1.extend_from_slice(&(libc::S_IFREG | 0o644).to_le_bytes());
    r1.extend_from_slice(&0u32.to_le_bytes());
    r1.extend_from_slice(&0u32.to_le_bytes());
    r1.extend_from_slice(&1u32.to_le_bytes());
    r1.extend_from_slice(&4096u64.to_le_bytes());
    r1.extend_from_slice(&0i64.to_le_bytes());
    r1.extend_from_slice(&0u32.to_le_bytes());
    push_rec(&r1);

    // Tag 4: DirInsert(dir=1, "hello.bin", child=2, ts)
    let mut r4 = Vec::new();
    r4.push(4u8);
    r4.extend_from_slice(&ROOT_INO.to_le_bytes());
    r4.extend_from_slice(&(9u32).to_le_bytes());
    r4.extend_from_slice(b"hello.bin");
    r4.extend_from_slice(&2u64.to_le_bytes());
    r4.extend_from_slice(&0i64.to_le_bytes());
    r4.extend_from_slice(&0u32.to_le_bytes());
    push_rec(&r4);

    // Tag 7: AddExtent(ino=2, loff=0, llen=4096, pblk=data_blk, pblks=1, size=4096, ts)
    let mut r7 = Vec::new();
    r7.push(7u8);
    r7.extend_from_slice(&2u64.to_le_bytes());
    r7.extend_from_slice(&0u64.to_le_bytes());
    r7.extend_from_slice(&4096u64.to_le_bytes());
    r7.extend_from_slice(&data_blk.to_le_bytes());
    r7.extend_from_slice(&1u64.to_le_bytes());
    r7.extend_from_slice(&4096u64.to_le_bytes());
    r7.extend_from_slice(&0i64.to_le_bytes());
    r7.extend_from_slice(&0u32.to_le_bytes());
    push_rec(&r7);

    // Tag 14: SetBlockCrcs(ino=2, start_blk=0, count=1, [blk_crc])
    let mut r14 = Vec::new();
    r14.push(14u8);
    r14.extend_from_slice(&2u64.to_le_bytes());
    r14.extend_from_slice(&0u64.to_le_bytes());
    r14.extend_from_slice(&1u32.to_le_bytes());
    r14.extend_from_slice(&blk_crc.to_le_bytes());
    push_rec(&r14);

    let mut frame = vec![0u8; BLOCK_SIZE_USIZE];
    frame[0..4].copy_from_slice(b"GWAL");
    frame[4..8].copy_from_slice(&1u32.to_le_bytes()); // frame_blocks
    frame[8..16].copy_from_slice(&1u64.to_le_bytes()); // batch_seq
    frame[16..24].copy_from_slice(&0u64.to_le_bytes()); // prev_seq
    frame[24..32].copy_from_slice(&sb.wal_epoch.to_le_bytes()); // ring_epoch
    frame[32..48].copy_from_slice(&sb.uuid);
    frame[48..52].copy_from_slice(&(rec_buf.len() as u32).to_le_bytes());
    frame[52..56].copy_from_slice(&crc32c::crc32c(&rec_buf).to_le_bytes());
    let hcrc = crc32c::crc32c(&frame[0..56]);
    frame[56..60].copy_from_slice(&hcrc.to_le_bytes());
    frame[60..64].copy_from_slice(b"KRNL");
    frame[64..64 + rec_buf.len()].copy_from_slice(&rec_buf);
    dev.write_blocks(sb.wal_start_block, &frame).unwrap();

    // Auto-repair replays WAL into MetaTree + rebuilds AllocTree!
    let rep = GranFs::fsck_with_options(
        dev.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "errors: {:?}", rep.errors);
    assert_eq!(rep.wal_records_replayed, 4);
    assert_eq!(rep.live_inodes, 2);
    assert_eq!(rep.extents_scrubbed, 1);

    // Grow image 16 MiB -> 48 MiB and verify offline resize + clean fsck.
    drop(dev);
    let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    f.set_len(48 * 1024 * 1024).unwrap();
    drop(f);

    let dev2 = BlockDevice::open(&path, true).unwrap();
    let new_sb = GranFs::resize_offline(dev2.clone(), None).unwrap();
    assert_eq!(new_sb.total_blocks, 48 * 1024 * 1024 / BLOCK_SIZE_U64);
    assert!(new_sb.num_alloc_groups > sb.num_alloc_groups);

    let rep2 = GranFs::fsck_with_options(
        dev2,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(
        rep2.errors.is_empty(),
        "post-resize errors: {:?}",
        rep2.errors
    );
    assert_eq!(rep2.live_inodes, 2);
    assert_eq!(rep2.extents_scrubbed, 1);
}

#[test]
fn v3_100k_inode_bulk_load_and_verify() {
    let (_guard, path) = temp_img("100k");
    // 64 MiB image -> 16,384 blocks (plenty for 100K inodes in 4K leaves: ~100K * 105B ~= 2,900 blocks)
    let dev = BlockDevice::create_image(&path, 64 * 1024 * 1024, true).unwrap();
    let mut sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "100K".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();

    let mut next_blk = sb.data_start_block + 10;
    let mut items = Vec::with_capacity(100_000);
    items.push((
        BTreeKey::new(ROOT_INO, META_ITEM_INODE, 0),
        MetaInodeItem {
            mode: libc::S_IFDIR | 0o755,
            uid: 0,
            gid: 0,
            nlink: 2,
            rdev: 0,
            fs_flags: 0,
            size: 0,
            atime: Timestamp::default(),
            mtime: Timestamp::default(),
            ctime: Timestamp::default(),
            inline_flags: 0,
            dir_next_seq: 0,
            extent_count_hint: 0,
        }
        .encode(),
    ));
    for ino in 2..=100_000u64 {
        items.push((
            BTreeKey::new(ino, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFREG | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 0,
                atime: Timestamp::default(),
                mtime: Timestamp::default(),
                ctime: Timestamp::default(),
                inline_flags: 1,
                dir_next_seq: 0,
                extent_count_hint: 0,
            }
            .encode(),
        ));
    }

    let (mroot, mheight, mnodes) = bulk_load_nodes(items, NODE_TYPE_META, 2, sb.uuid, &mut || {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    })
    .unwrap();
    assert!(
        mheight >= 3,
        "expected height >= 3 for 100K inodes, got {mheight}"
    );

    let ops: Vec<WriteSliceOp<'_>> = mnodes
        .iter()
        .map(|(b, raw)| WriteSliceOp {
            offset: *b * BLOCK_SIZE_U64,
            src: &raw[..],
        })
        .collect();
    dev.write_batch_slices(&ops).unwrap();

    sb.generation = 2;
    sb.meta_root_block = mroot;
    sb.meta_tree_height = mheight;
    sb.next_ino = 100_001;
    sb.live_inode_count = 100_000;
    let raw_sb = sb.encode();
    dev.write_blocks(0, &raw_sb).unwrap();
    dev.write_blocks(1, &raw_sb).unwrap();
    dev.fdatasync().unwrap();

    let mut visits = BTreeMap::new();
    let read_back =
        read_all_items_checked(&dev, &sb, mroot, mheight, NODE_TYPE_META, &mut visits).unwrap();
    assert_eq!(read_back.len(), 100_000);
}
