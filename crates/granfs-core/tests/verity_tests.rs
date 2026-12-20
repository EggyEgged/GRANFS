use granfs_core::btree_v3::{
    ALLOC_ITEM_AG_DESC, ALLOC_ITEM_FREE_RUN, ALLOC_ITEM_SHARED_REF, AllocAgDescItem,
    AllocSharedRefItem, BTreeKey, INODE_FLAG_HAS_VERITY, INODE_FLAG_INLINE, META_ITEM_DIR_HASH,
    META_ITEM_DIR_INDEX, META_ITEM_EXTENT, META_ITEM_INLINE_DATA, META_ITEM_INODE,
    META_ITEM_VERITY_EXTENT, META_ITEM_VERITY_ROOT, MetaDirHashEntry, MetaDirIndexItem,
    MetaExtentItem, MetaInodeItem, SNAP_ITEM_LIVE, SnapLiveItem, bulk_load_nodes,
    encode_dir_hash_bucket, fnv1a_64,
};
use granfs_core::format::{
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, INODE_F_VERITY, NODE_TYPE_ALLOC, NODE_TYPE_META,
    NODE_TYPE_SNAP, ROOT_INO,
};
use granfs_core::send_recv::{
    GSND_HEADER_LEN, OfflineImageSource, encode_send_stream, recv_stream,
};
use granfs_core::verity::{
    MerkleGeometry, MetaVerityRootItem, VERITY_BLOCK_SIZE, VERITY_BLOCK_SIZE_U64, VERITY_KEY_DESC,
    VERITY_KEY_LEAF, VERITY_KEY_NODE, blake3_keyed, build_merkle_tree,
    compute_verity_root_for_file, zero_data_leaf_hash,
};
use granfs_core::wal::{WAL_FRAME_HEADER_LEN, WAL_FRAME_MAGIC};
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
        "granfs_verity_{name}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    (TempDirGuard(p.clone()), p)
}

fn ts(sec: i64) -> Timestamp {
    Timestamp { sec, nsec: 0 }
}

fn flush_nodes(dev: &BlockDevice, nodes: &[(u64, [u8; BLOCK_SIZE_USIZE])]) {
    for (b, buf) in nodes {
        dev.write_blocks(*b, buf).unwrap();
    }
}

fn make_dir_items(dir_ino: u64, entries: &[(u64, &[u8], u64, u8)]) -> Vec<(BTreeKey, Vec<u8>)> {
    let mut out = Vec::new();
    let mut buckets: std::collections::BTreeMap<u64, Vec<MetaDirHashEntry>> =
        std::collections::BTreeMap::new();
    for (seq, name, child_ino, d_type) in entries {
        out.push((
            BTreeKey::new(dir_ino, META_ITEM_DIR_INDEX, *seq),
            MetaDirIndexItem {
                child_ino: *child_ino,
                d_type: *d_type,
                name: name.to_vec(),
            }
            .encode()
            .unwrap(),
        ));
        let h = fnv1a_64(name);
        buckets.entry(h).or_default().push(MetaDirHashEntry {
            child_ino: *child_ino,
            d_type: *d_type,
            dir_seq: *seq,
            name: name.to_vec(),
        });
    }
    for (h, ents) in buckets {
        out.push((
            BTreeKey::new(dir_ino, META_ITEM_DIR_HASH, h),
            encode_dir_hash_bucket(&ents).unwrap(),
        ));
    }
    out
}

fn build_verity_test_image(
    name: &str,
    with_snapshot: bool,
) -> (
    TempDirGuard,
    PathBuf,
    granfs_core::Superblock,
    u64,
    u64,
    u64,
) {
    let (guard, dir) = temp_dir(name);
    let img = dir.join("fs.img");
    let dev = BlockDevice::create_image(&img, 32 * 1024 * 1024, true).unwrap();
    let mut sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "VERITY".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let mut next_blk = sb.data_start_block;

    // Inline verity file (ino = 2, 100 bytes)
    let inline_bytes = vec![0x5Au8; 100];
    let (inline_vr, inline_hashes) = build_merkle_tree(inline_bytes.len() as u64, |bi, buf| {
        assert_eq!(bi, 0);
        buf.fill(0);
        buf[..inline_bytes.len()].copy_from_slice(&inline_bytes);
        Ok(false)
    })
    .unwrap();
    assert!(inline_hashes.is_empty());
    assert_eq!(inline_vr.levels, 0);
    assert_eq!(inline_vr.hash_block_count, 0);

    // Multi-block verity file (ino = 3, 516 KiB = 129 blocks -> 2 levels, 3 hash blocks)
    let multi_blocks = 129usize;
    let multi_size = (multi_blocks * VERITY_BLOCK_SIZE) as u64;
    let mut multi_data = vec![0u8; multi_blocks * VERITY_BLOCK_SIZE];
    for (bi, chunk) in multi_data
        .as_chunks_mut::<VERITY_BLOCK_SIZE>()
        .0
        .iter_mut()
        .enumerate()
    {
        chunk.fill((bi as u8).wrapping_mul(17).wrapping_add(3));
        chunk[0] = (bi & 0xFF) as u8;
    }
    let multi_data_phys = next_blk;
    next_blk += multi_blocks as u64;
    dev.write_blocks(multi_data_phys, &multi_data).unwrap();

    let (multi_vr, multi_hashes) = build_merkle_tree(multi_size, |bi, buf| {
        let s = bi as usize * VERITY_BLOCK_SIZE;
        buf.copy_from_slice(&multi_data[s..s + VERITY_BLOCK_SIZE]);
        Ok(false)
    })
    .unwrap();
    assert_eq!(multi_vr.levels, 2);
    assert_eq!(multi_vr.hash_block_count, 3);
    assert_eq!(multi_hashes.len(), 3);

    let multi_hash_phys = next_blk;
    for hb in &multi_hashes {
        dev.write_blocks(next_blk, hb).unwrap();
        next_blk += 1;
    }

    sb.generation = 2;
    let mut meta_items: Vec<(BTreeKey, Vec<u8>)> = Vec::new();
    meta_items.push((
        BTreeKey::new(ROOT_INO, META_ITEM_INODE, 0),
        MetaInodeItem {
            mode: libc::S_IFDIR | 0o755,
            uid: 0,
            gid: 0,
            nlink: 2,
            rdev: 0,
            fs_flags: 0,
            size: 4096,
            atime: ts(10),
            mtime: ts(10),
            ctime: ts(10),
            inline_flags: 0,
            dir_next_seq: 3,
            extent_count_hint: 0,
        }
        .encode(),
    ));
    meta_items.extend(make_dir_items(
        ROOT_INO,
        &[
            (1, b"small.bin", 2, libc::DT_REG),
            (2, b"big.bin", 3, libc::DT_REG),
        ],
    ));

    // Inode 2: inline verity
    meta_items.push((
        BTreeKey::new(2, META_ITEM_INODE, 0),
        MetaInodeItem {
            mode: libc::S_IFREG | 0o644,
            uid: 0,
            gid: 0,
            nlink: 1,
            rdev: 0,
            fs_flags: INODE_F_VERITY,
            size: inline_bytes.len() as u64,
            atime: ts(11),
            mtime: ts(11),
            ctime: ts(11),
            inline_flags: INODE_FLAG_INLINE | INODE_FLAG_HAS_VERITY,
            dir_next_seq: 0,
            extent_count_hint: 0,
        }
        .encode(),
    ));
    meta_items.push((
        BTreeKey::new(2, META_ITEM_INLINE_DATA, 0),
        inline_bytes.clone(),
    ));
    meta_items.push((
        BTreeKey::new(2, META_ITEM_VERITY_ROOT, 0),
        inline_vr.encode().to_vec(),
    ));

    // Inode 3: multi-block verity
    meta_items.push((
        BTreeKey::new(3, META_ITEM_INODE, 0),
        MetaInodeItem {
            mode: libc::S_IFREG | 0o644,
            uid: 0,
            gid: 0,
            nlink: 1,
            rdev: 0,
            fs_flags: INODE_F_VERITY,
            size: multi_size,
            atime: ts(12),
            mtime: ts(12),
            ctime: ts(12),
            inline_flags: INODE_FLAG_HAS_VERITY,
            dir_next_seq: 0,
            extent_count_hint: 1,
        }
        .encode(),
    ));
    meta_items.push((
        BTreeKey::new(3, META_ITEM_EXTENT, 0),
        MetaExtentItem {
            logical_len: multi_size,
            phys_block: multi_data_phys,
            phys_blocks: multi_blocks as u64,
            birth_gen: 2,
        }
        .encode(),
    ));
    meta_items.push((
        BTreeKey::new(3, META_ITEM_VERITY_ROOT, 0),
        multi_vr.encode().to_vec(),
    ));
    meta_items.push((
        BTreeKey::new(3, META_ITEM_VERITY_EXTENT, 0),
        MetaExtentItem {
            logical_len: 3 * VERITY_BLOCK_SIZE_U64,
            phys_block: multi_hash_phys,
            phys_blocks: 3,
            birth_gen: 2,
        }
        .encode(),
    ));

    let (meta_root, meta_h, meta_writes) = bulk_load_nodes(
        meta_items,
        NODE_TYPE_META,
        sb.generation,
        sb.uuid,
        &mut || {
            let b = next_blk;
            next_blk += 1;
            Ok(b)
        },
    )
    .unwrap();
    flush_nodes(&dev, &meta_writes);
    sb.meta_root_block = meta_root;
    sb.meta_tree_height = meta_h;
    sb.live_inode_count = 3;
    sb.next_ino = 4;

    let mut shared_refs = Vec::new();
    if with_snapshot {
        let snap_item = SnapLiveItem {
            created_ts: ts(20),
            meta_root_block: meta_root,
            meta_tree_height: meta_h,
            name: b"s1".to_vec(),
        };
        let (sroot, sh, swrites) = bulk_load_nodes(
            vec![(
                BTreeKey::new(1, SNAP_ITEM_LIVE, 0),
                snap_item.encode().unwrap(),
            )],
            NODE_TYPE_SNAP,
            sb.generation,
            sb.uuid,
            &mut || {
                let b = next_blk;
                next_blk += 1;
                Ok(b)
            },
        )
        .unwrap();
        flush_nodes(&dev, &swrites);
        sb.snap_root_block = sroot;
        sb.snap_tree_height = sh;
        sb.active_snap_count = 1;
        // Both live MetaTree and snapshot s1 share the same leaf node(s), so the shared leaf
        // carries refcount 2 while the extents referenced inside it keep refcount 1.
        for (mb, _) in &meta_writes {
            shared_refs.push((*mb, 1, 2));
        }
    }

    // Reserve exact block for the single AllocTree leaf block right at `next_blk`.
    // `reserved_end` is the first free block after the AllocTree leaf block.
    let alloc_node_blk = next_blk;
    let first_free = alloc_node_blk + 1;
    let total_data = sb.total_blocks - sb.data_start_block;
    let num_ags = sb.num_alloc_groups.max(1);
    let ag_blocks = total_data / (num_ags as u64);
    let rem = total_data % (num_ags as u64);
    let mut ops: Vec<(BTreeKey, Vec<u8>)> = Vec::new();
    let mut free_total = 0u64;
    for ag in 0..num_ags {
        let ag_start = sb.data_start_block + (ag as u64) * ag_blocks;
        let ag_len = ag_blocks + if ag == num_ags - 1 { rem } else { 0 };
        let ag_end = ag_start + ag_len;
        let free_start = ag_start.max(first_free);
        let free_len = ag_end.saturating_sub(free_start);
        free_total += free_len;
        ops.push((
            BTreeKey::new(ag as u64, ALLOC_ITEM_AG_DESC, 0),
            AllocAgDescItem {
                start_block: ag_start,
                total_blocks: ag_len,
            }
            .encode(),
        ));
        if free_len > 0 {
            ops.push((
                BTreeKey::new(ag as u64, ALLOC_ITEM_FREE_RUN, free_start),
                free_len.to_le_bytes().to_vec(),
            ));
        }
    }
    for &(phys, len, refcount) in &shared_refs {
        let ag = ((phys - sb.data_start_block) / ag_blocks).min((num_ags - 1) as u64);
        ops.push((
            BTreeKey::new(ag, ALLOC_ITEM_SHARED_REF, phys),
            AllocSharedRefItem {
                len,
                refcount,
                flags: 0,
            }
            .encode(),
        ));
    }
    let mut cur_alloc = alloc_node_blk;
    let (alloc_root, alloc_h, alloc_writes) =
        bulk_load_nodes(ops, NODE_TYPE_ALLOC, sb.generation, sb.uuid, &mut || {
            let b = cur_alloc;
            cur_alloc += 1;
            Ok(b)
        })
        .unwrap();
    assert_eq!(alloc_writes.len(), 1, "expected 1 alloc leaf block");
    flush_nodes(&dev, &alloc_writes);
    sb.alloc_root_block = alloc_root;
    sb.alloc_tree_height = alloc_h;
    sb.free_blocks_hint = free_total;
    let alloc_end_reserve = first_free;

    let enc = sb.encode();
    dev.write_blocks(0, &enc).unwrap();
    dev.write_blocks(1, &enc).unwrap();
    (
        guard,
        img,
        sb,
        multi_data_phys,
        multi_hash_phys,
        alloc_end_reserve,
    )
}

#[test]
fn blake3_merkle_geometry_and_descriptor_validation() {
    let g0 = MerkleGeometry::compute(0).unwrap();
    assert_eq!((g0.levels, g0.total_hash_blocks), (0, 0));

    let g3584 = MerkleGeometry::compute(3584).unwrap();
    assert_eq!((g3584.levels, g3584.total_hash_blocks), (0, 0));

    let g4096 = MerkleGeometry::compute(4096).unwrap();
    assert_eq!((g4096.levels, g4096.total_hash_blocks), (0, 0));

    let g4097 = MerkleGeometry::compute(4097).unwrap();
    assert_eq!((g4097.levels, g4097.total_hash_blocks), (1, 1));

    let g512k = MerkleGeometry::compute(128 * 4096).unwrap();
    assert_eq!((g512k.levels, g512k.total_hash_blocks), (1, 1));

    let g516k = MerkleGeometry::compute(129 * 4096).unwrap();
    assert_eq!((g516k.levels, g516k.total_hash_blocks), (2, 3));
    assert_eq!(g516k.level_counts[..2], [2, 1]);
    assert_eq!(g516k.level_offsets[..2], [0, 2]);
    assert_eq!(g516k.block_and_slot_for_level(0, 0), Some((0, 0)));
    assert_eq!(g516k.block_and_slot_for_level(128, 0), Some((1, 0)));
    assert_eq!(g516k.block_and_slot_for_level(128, 1), Some((2, 1)));

    // Empty file root
    let (r0, h0) = build_merkle_tree(0, |_, _| panic!("must not read")).unwrap();
    assert_eq!(r0.merkle_root_hash, [0u8; 32]);
    assert!(h0.is_empty());

    // Sparse single-block file equals zero-filled 4K leaf hash
    let (rs, _) = build_merkle_tree(100, |_, _| Ok(true)).unwrap();
    assert_eq!(rs.merkle_root_hash, zero_data_leaf_hash());

    // 1 MiB exact parity against manual keyed blake3 calls
    let size = 1024 * 1024u64;
    let buf = vec![0xA5u8; size as usize];
    let (rm, hm) = build_merkle_tree(size, |bi, dst| {
        let s = bi as usize * VERITY_BLOCK_SIZE;
        dst.copy_from_slice(&buf[s..s + VERITY_BLOCK_SIZE]);
        Ok(false)
    })
    .unwrap();
    assert_eq!(rm.levels, 2);
    assert_eq!(hm.len(), 3); // 256 blocks -> 2 L0 + 1 L1
    let mut manual_l0_0 = [0u8; 4096];
    let leaf_h = blake3_keyed(&VERITY_KEY_LEAF, &[0xA5u8; 4096]);
    for i in 0..128 {
        manual_l0_0[i * 32..(i + 1) * 32].copy_from_slice(&leaf_h);
    }
    assert_eq!(hm[0], manual_l0_0);
    let mut manual_l1 = [0u8; 4096];
    let n0 = blake3_keyed(&VERITY_KEY_NODE, &manual_l0_0);
    manual_l1[0..32].copy_from_slice(&n0);
    manual_l1[32..64].copy_from_slice(&n0);
    assert_eq!(hm[2], manual_l1);
    assert_eq!(
        rm.merkle_root_hash,
        blake3_keyed(&VERITY_KEY_NODE, &manual_l1)
    );
    let enc = rm.encode();
    assert_eq!(rm.root_hash, blake3_keyed(&VERITY_KEY_DESC, &enc[0..56]));
    assert_eq!(MetaVerityRootItem::decode(&enc).unwrap(), rm);

    // Reject corrupt descriptor fields
    let mut bad = enc;
    bad[0] = 2; // version
    assert!(MetaVerityRootItem::decode(&bad).is_err());
    let mut bad = enc;
    bad[1] = 2; // hash_alg
    assert!(MetaVerityRootItem::decode(&bad).is_err());
    let mut bad = enc;
    bad[4] = 1; // flags
    assert!(MetaVerityRootItem::decode(&bad).is_err());
    let mut bad = enc;
    bad[24] ^= 1; // merkle_root_hash without updating self-hash
    assert!(MetaVerityRootItem::decode(&bad).is_err());
    let mut bad = enc;
    bad[8..16].copy_from_slice(&4096u64.to_le_bytes()); // geometry mismatch
    assert!(MetaVerityRootItem::decode(&bad).is_err());
}

#[test]
fn verity_fsck_v3_clean_and_scrub_tamper_detection() {
    let (_guard, img, _sb, data_phys, hash_phys, _) = build_verity_test_image("fsck_scrub", true);
    let dev = BlockDevice::open(&img, false).unwrap();

    // Clean check with --scrub (including snapshot sharing both data & verity hash blocks)
    let rep = GranFs::fsck_with_options(
        dev.clone(),
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "unexpected errors: {:?}", rep.errors);
    assert_eq!(rep.snapshots, 1);
    assert!(rep.extents_scrubbed > 0);

    // Tamper 1 bit in a data block -> scrub must detect error
    let orig_data = dev.read_blocks(data_phys + 5, 1).unwrap().to_vec();
    let mut tampered = orig_data.clone();
    tampered[123] ^= 0x01;
    dev.write_blocks(data_phys + 5, &tampered).unwrap();
    let rep_data_bad = GranFs::fsck_with_options(
        dev.clone(),
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(
        !rep_data_bad.errors.is_empty(),
        "expected scrub error on flipped data bit"
    );
    dev.write_blocks(data_phys + 5, &orig_data).unwrap();

    // Tamper 1 bit in Level-0 Merkle hash block -> scrub must detect error
    let orig_hash = dev.read_blocks(hash_phys, 1).unwrap().to_vec();
    let mut bad_hash = orig_hash.clone();
    bad_hash[10] ^= 0x80;
    dev.write_blocks(hash_phys, &bad_hash).unwrap();
    let rep_hash_bad = GranFs::fsck_with_options(
        dev.clone(),
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(
        !rep_hash_bad.errors.is_empty(),
        "expected scrub error on flipped Level-0 Merkle hash bit"
    );
    dev.write_blocks(hash_phys, &orig_hash).unwrap();

    // Confirm clean again after restoring
    let rep_restored = GranFs::fsck_with_options(
        dev,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep_restored.errors.is_empty(), "{:?}", rep_restored.errors);
}

#[test]
fn verity_wal_tag19_replay_accounts_for_hash_extents() {
    let (_guard, img, sb, _data_phys, _hash_phys, next_free) =
        build_verity_test_image("wal_tag19", false);
    let dev = BlockDevice::open(&img, false).unwrap();

    // Create a second non-verity multi-block check via WAL tag 19 replacing ino 3's verity extents
    // at an unallocated physical block; fsck replay must accept tag 19 and mark the extent allocated.
    let new_hash_phys = next_free + 10;
    let data = dev.read_blocks(sb.data_start_block, 129).unwrap().to_vec();
    let (vr, hashes) = build_merkle_tree((129 * VERITY_BLOCK_SIZE) as u64, |bi, buf| {
        let s = bi as usize * VERITY_BLOCK_SIZE;
        buf.copy_from_slice(&data[s..s + VERITY_BLOCK_SIZE]);
        Ok(false)
    })
    .unwrap();
    for (i, hb) in hashes.iter().enumerate() {
        dev.write_blocks(new_hash_phys + i as u64, hb).unwrap();
    }

    let mut payload = Vec::new();
    payload.push(19u8); // WalOp::SetVerity
    payload.extend_from_slice(&3u64.to_le_bytes()); // ino 3
    payload.extend_from_slice(&vr.encode());
    payload.extend_from_slice(&1u32.to_le_bytes()); // 1 extent
    payload.extend_from_slice(&0u64.to_le_bytes()); // logical_offset
    payload.extend_from_slice(&(3 * VERITY_BLOCK_SIZE_U64).to_le_bytes()); // logical_len
    payload.extend_from_slice(&new_hash_phys.to_le_bytes()); // phys_block
    payload.extend_from_slice(&3u64.to_le_bytes()); // phys_blocks
    payload.extend_from_slice(&99i64.to_le_bytes()); // mtime.sec
    payload.extend_from_slice(&0u32.to_le_bytes()); // mtime.nsec

    let mut rec_buf = Vec::new();
    rec_buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    rec_buf.extend_from_slice(&payload);

    let mut frame = vec![0u8; BLOCK_SIZE_USIZE];
    frame[0..4].copy_from_slice(&WAL_FRAME_MAGIC.to_le_bytes());
    frame[4..8].copy_from_slice(&1u32.to_le_bytes()); // frame_blocks
    frame[8..16].copy_from_slice(&(sb.wal_head_seq + 1).to_le_bytes()); // batch_seq
    frame[16..24].copy_from_slice(&sb.wal_head_seq.to_le_bytes()); // prev_seq
    frame[24..32].copy_from_slice(&sb.wal_epoch.to_le_bytes()); // epoch
    frame[32..48].copy_from_slice(&sb.uuid);
    frame[48..52].copy_from_slice(&(rec_buf.len() as u32).to_le_bytes());
    let pcrc = crc32c::crc32c(&rec_buf);
    frame[52..56].copy_from_slice(&pcrc.to_le_bytes());
    let hcrc = crc32c::crc32c(&frame[0..56]);
    frame[56..60].copy_from_slice(&hcrc.to_le_bytes());
    frame[60..64].copy_from_slice(b"KRNL");
    frame[WAL_FRAME_HEADER_LEN..WAL_FRAME_HEADER_LEN + rec_buf.len()].copy_from_slice(&rec_buf);
    dev.write_blocks(sb.wal_start_block, &frame).unwrap();

    let rep = GranFs::fsck_with_options(
        dev.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert_eq!(rep.wal_records_replayed, 1);
    assert!(rep.errors.is_empty(), "errors: {:?}", rep.errors);

    // Re-check read-only with scrub after replay+repair
    let rep2 = GranFs::fsck_with_options(
        dev,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(
        rep2.errors.is_empty(),
        "post-repair errors: {:?}",
        rep2.errors
    );
    let _ = BLOCK_SIZE_U64;
}

#[test]
fn verity_gsnd_send_recv_roundtrip_and_tamper_reject() {
    let (_guard, img, _sb, _data_phys, _hash_phys, _) =
        build_verity_test_image("gsnd_verity", true);
    let dev = BlockDevice::open(&img, true).unwrap();
    let mut src = OfflineImageSource::open(&dev).unwrap();
    let mut stream = Vec::new();
    let summary = encode_send_stream(&mut src, None, "s1", &mut stream).unwrap();
    assert!(summary.records_sent >= 4);

    let (_dst_guard, dst_dir) = temp_dir("gsnd_dst");
    let state_path = dst_dir.join("state.gmap");
    let mut cur = std::io::Cursor::new(&stream);
    let recv_sum = recv_stream(&mut cur, &dst_dir, Some(&state_path)).unwrap();
    assert!(recv_sum.records_applied >= 4);
    assert!(compute_verity_root_for_file(&dst_dir.join("small.bin")).is_ok());
    assert!(compute_verity_root_for_file(&dst_dir.join("big.bin")).is_ok());

    // Tamper 1 byte inside REC_EXTENT_DATA (type 2), updating record CRC + trailer CRC so only
    // REC_VERITY_ROOT verification catches the silent payload corruption.
    let mut tampered = stream.clone();
    let mut pos = GSND_HEADER_LEN;
    let mut running_crc = crc32c::crc32c(&tampered[0..GSND_HEADER_LEN]);
    let mut flipped = false;
    while pos < tampered.len() {
        let rtype = tampered[pos];
        let plen = u32::from_le_bytes(tampered[pos + 1..pos + 5].try_into().unwrap()) as usize;
        let payload_start = pos + 5;
        let payload_end = payload_start + plen;
        if rtype == 2 && !flipped {
            tampered[payload_start + 36] ^= 0x01;
            flipped = true;
            let mut rcrc = crc32c::crc32c(&tampered[pos..payload_start]);
            rcrc = crc32c::crc32c_append(rcrc, &tampered[payload_start..payload_end]);
            tampered[payload_end..payload_end + 4].copy_from_slice(&rcrc.to_le_bytes());
        }
        if rtype == 255 {
            tampered[payload_start + 8..payload_start + 12]
                .copy_from_slice(&running_crc.to_le_bytes());
            let mut rcrc = crc32c::crc32c(&tampered[pos..payload_start]);
            rcrc = crc32c::crc32c_append(rcrc, &tampered[payload_start..payload_end]);
            tampered[payload_end..payload_end + 4].copy_from_slice(&rcrc.to_le_bytes());
            break;
        }
        running_crc = crc32c::crc32c_append(running_crc, &tampered[pos..payload_end]);
        pos = payload_end + 4;
    }
    assert!(flipped);

    let (_bad_guard, bad_dir) = temp_dir("gsnd_bad");
    let bad_state = bad_dir.join("state.gmap");
    let mut bad_cur = std::io::Cursor::new(&tampered);
    let err = recv_stream(&mut bad_cur, &bad_dir, Some(&bad_state)).unwrap_err();
    assert!(
        format!("{err:?}").contains("verity root_hash mismatch"),
        "unexpected error: {err:?}"
    );
}
