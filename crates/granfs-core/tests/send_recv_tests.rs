use granfs_core::btree_v3::{
    BTreeKey, BTreeOp, INODE_FLAG_HAS_CRCS, INODE_FLAG_HAS_XATTRS, INODE_FLAG_INLINE,
    META_ITEM_BLOCK_CRC, META_ITEM_DIR_HASH, META_ITEM_DIR_INDEX, META_ITEM_EXTENT,
    META_ITEM_INLINE_DATA, META_ITEM_INODE, META_ITEM_SYMLINK_CHUNK, META_ITEM_XATTR_CHUNK,
    MetaDirHashEntry, MetaDirIndexItem, MetaExtentItem, MetaInodeItem, SNAP_ITEM_LIVE,
    SnapLiveItem, apply_sorted_ops_cow, bulk_load_nodes, encode_block_crc_chunk,
    encode_dir_hash_bucket, fnv1a_64,
};
use granfs_core::format::{BLOCK_SIZE_USIZE, NODE_TYPE_META, NODE_TYPE_SNAP, ROOT_INO};
use granfs_core::send_recv::{
    DIFF_MODIFIED, OfflineImageSource, SnapshotMetaSource, encode_send_stream, recv_stream,
    retention_select_victims,
};
use granfs_core::{ChecksumMode, CompressionMode, GranFs, MkfsOptions, Timestamp};
use granfs_io::BlockDevice;
use std::collections::BTreeMap;
use std::path::PathBuf;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(name: &str) -> (TempDirGuard, PathBuf) {
    let p = std::env::temp_dir().join(format!(
        "granfs_send_recv_{name}_{}_{}",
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
    Timestamp { sec, nsec: 123 }
}

fn encode_xattr_first(name: &[u8], val: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + name.len() + val.len());
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&(val.len() as u32).to_le_bytes());
    out.extend_from_slice(name);
    out.extend_from_slice(val);
    out
}

fn flush_nodes(dev: &BlockDevice, nodes: &[(u64, [u8; BLOCK_SIZE_USIZE])]) {
    for (b, buf) in nodes {
        dev.write_blocks(*b, buf).unwrap();
    }
}

fn write_snaptree_and_sb(
    dev: &BlockDevice,
    sb: &mut granfs_core::Superblock,
    next_alloc: &mut u64,
    snaps: &[(u64, SnapLiveItem)],
) {
    let mut ops = Vec::new();
    for (id, item) in snaps {
        ops.push((
            BTreeKey::new(*id, SNAP_ITEM_LIVE, 0),
            item.encode().unwrap(),
        ));
    }
    let (root, h, writes) =
        bulk_load_nodes(ops, NODE_TYPE_SNAP, sb.generation, sb.uuid, &mut || {
            let b = *next_alloc;
            *next_alloc += 1;
            Ok(b)
        })
        .unwrap();
    flush_nodes(dev, &writes);
    sb.snap_root_block = root;
    sb.snap_tree_height = h;
    sb.active_snap_count = snaps.len() as u32;
    let enc = sb.encode();
    dev.write_blocks(0, &enc).unwrap();
    dev.write_blocks(1, &enc).unwrap();
}

#[test]
fn gsnd_full_and_incremental_birth_gen_roundtrip() {
    let (_guard, dir) = temp_dir("roundtrip");
    let img_path = dir.join("fs.img");
    let dev = BlockDevice::create_image(&img_path, 32 * 1024 * 1024, true).unwrap();
    let mut sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "SENDTEST".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let mut next_blk = sb.data_start_block + 512;

    // Allocate data blocks for `big.bin` (4 extents x 64 KiB = 256 KiB at gen 2)
    let ext_blocks = 16u64; // 64 KiB
    let mut ext_phys = [0u64; 4];
    let mut ext_data = Vec::new();
    for i in 0..4usize {
        ext_phys[i] = next_blk;
        next_blk += ext_blocks;
        let fill = vec![0x10u8 + i as u8; ext_blocks as usize * BLOCK_SIZE_USIZE];
        dev.write_blocks(ext_phys[i], &fill).unwrap();
        ext_data.extend_from_slice(&fill);
    }
    let mut crc_arr = [0u32; 256];
    for bi in 0..64usize {
        let mut c = crc32c::crc32c(&ext_data[bi * BLOCK_SIZE_USIZE..(bi + 1) * BLOCK_SIZE_USIZE]);
        if c == 0 {
            c = 1;
        }
        crc_arr[bi] = c;
    }

    // Build snap1 at gen 2: ROOT(1), sub(2), inline.txt(3), big.bin(4), sym_a(5), doomed.txt(6)
    sb.generation = 2;
    let snap1_items = vec![
        (
            BTreeKey::new(ROOT_INO, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFDIR as u32 | 0o755,
                uid: 0,
                gid: 0,
                nlink: 3,
                rdev: 0,
                fs_flags: 0,
                size: 0,
                atime: ts(100),
                mtime: ts(100),
                ctime: ts(100),
                inline_flags: 0,
                dir_next_seq: 4,
                extent_count_hint: 0,
            }
            .encode(),
        ),
        (
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 0),
            MetaDirIndexItem {
                d_type: libc::DT_DIR,
                child_ino: 2,
                name: b"sub".to_vec(),
            }
            .encode()
            .unwrap(),
        ),
        (
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 1),
            MetaDirIndexItem {
                d_type: libc::DT_REG,
                child_ino: 4,
                name: b"big.bin".to_vec(),
            }
            .encode()
            .unwrap(),
        ),
        (
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 2),
            MetaDirIndexItem {
                d_type: libc::DT_LNK,
                child_ino: 5,
                name: b"sym_a".to_vec(),
            }
            .encode()
            .unwrap(),
        ),
        (
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 3),
            MetaDirIndexItem {
                d_type: libc::DT_REG,
                child_ino: 6,
                name: b"doomed.txt".to_vec(),
            }
            .encode()
            .unwrap(),
        ),
        (
            BTreeKey::new(2, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFDIR as u32 | 0o755,
                uid: 0,
                gid: 0,
                nlink: 2,
                rdev: 0,
                fs_flags: 0,
                size: 0,
                atime: ts(100),
                mtime: ts(100),
                ctime: ts(100),
                inline_flags: 0,
                dir_next_seq: 1,
                extent_count_hint: 0,
            }
            .encode(),
        ),
        (
            BTreeKey::new(2, META_ITEM_DIR_INDEX, 0),
            MetaDirIndexItem {
                d_type: libc::DT_REG,
                child_ino: 3,
                name: b"inline.txt".to_vec(),
            }
            .encode()
            .unwrap(),
        ),
        (
            BTreeKey::new(3, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFREG as u32 | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 11,
                atime: ts(100),
                mtime: ts(100),
                ctime: ts(100),
                inline_flags: INODE_FLAG_INLINE,
                dir_next_seq: 0,
                extent_count_hint: 0,
            }
            .encode(),
        ),
        (
            BTreeKey::new(3, META_ITEM_INLINE_DATA, 0),
            b"hello-world".to_vec(),
        ),
        (
            BTreeKey::new(4, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFREG as u32 | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 256 * 1024,
                atime: ts(100),
                mtime: ts(100),
                ctime: ts(100),
                inline_flags: INODE_FLAG_HAS_CRCS,
                dir_next_seq: 0,
                extent_count_hint: 4,
            }
            .encode(),
        ),
        (
            BTreeKey::new(4, META_ITEM_EXTENT, 0),
            MetaExtentItem {
                logical_len: 64 * 1024,
                phys_block: ext_phys[0],
                phys_blocks: 16,
                birth_gen: 2,
            }
            .encode(),
        ),
        (
            BTreeKey::new(4, META_ITEM_EXTENT, 64 * 1024),
            MetaExtentItem {
                logical_len: 64 * 1024,
                phys_block: ext_phys[1],
                phys_blocks: 16,
                birth_gen: 2,
            }
            .encode(),
        ),
        (
            BTreeKey::new(4, META_ITEM_EXTENT, 128 * 1024),
            MetaExtentItem {
                logical_len: 64 * 1024,
                phys_block: ext_phys[2],
                phys_blocks: 16,
                birth_gen: 2,
            }
            .encode(),
        ),
        (
            BTreeKey::new(4, META_ITEM_EXTENT, 192 * 1024),
            MetaExtentItem {
                logical_len: 64 * 1024,
                phys_block: ext_phys[3],
                phys_blocks: 16,
                birth_gen: 2,
            }
            .encode(),
        ),
        (
            BTreeKey::new(4, META_ITEM_BLOCK_CRC, 0),
            encode_block_crc_chunk(&crc_arr).unwrap(),
        ),
        (
            BTreeKey::new(5, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFLNK as u32 | 0o777,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 14,
                atime: ts(100),
                mtime: ts(100),
                ctime: ts(100),
                inline_flags: 0,
                dir_next_seq: 0,
                extent_count_hint: 0,
            }
            .encode(),
        ),
        (
            BTreeKey::new(5, META_ITEM_SYMLINK_CHUNK, 0),
            b"sub/inline.txt".to_vec(),
        ),
        (
            BTreeKey::new(6, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFREG as u32 | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 6,
                atime: ts(100),
                mtime: ts(100),
                ctime: ts(100),
                inline_flags: INODE_FLAG_INLINE | INODE_FLAG_HAS_XATTRS,
                dir_next_seq: 0,
                extent_count_hint: 0,
            }
            .encode(),
        ),
        (
            BTreeKey::new(6, META_ITEM_INLINE_DATA, 0),
            b"bye-v1".to_vec(),
        ),
        (
            BTreeKey::new(6, META_ITEM_XATTR_CHUNK, 0),
            encode_xattr_first(b"user.note", b"v1"),
        ),
    ];

    let (r1, h1, writes1) = bulk_load_nodes(snap1_items, NODE_TYPE_META, 2, sb.uuid, &mut || {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    })
    .unwrap();
    flush_nodes(&dev, &writes1);

    // Mutate to snap2 (gen 3):
    // - Update ONLY 3rd extent of big.bin ([128K..192K), birth_gen = 3)
    // - Shrink 2nd extent of big.bin so [64K+8K .. 128K) becomes a punched sparse hole!
    // - Rename dir `sub` -> `sub_renamed` in ROOT
    // - Delete doomed.txt (ino 6)
    // - Add new_after.txt (ino 7)
    sb.generation = 3;
    let new_ext3_phys = next_blk;
    next_blk += 16;
    let ext3_new_bytes = vec![0x99u8; 64 * 1024];
    dev.write_blocks(new_ext3_phys, &ext3_new_bytes).unwrap();
    for bi in 32..48usize {
        let c = crc32c::crc32c(
            &ext3_new_bytes[(bi - 32) * BLOCK_SIZE_USIZE..(bi - 31) * BLOCK_SIZE_USIZE],
        );
        crc_arr[bi] = if c == 0 { 1 } else { c };
    }
    for bi in 18..32usize {
        crc_arr[bi] = 0; // hole
    }

    let delta_ops = vec![
        BTreeOp::Upsert(
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 0),
            MetaDirIndexItem {
                d_type: libc::DT_DIR,
                child_ino: 2,
                name: b"sub_renamed".to_vec(),
            }
            .encode()
            .unwrap(),
        ),
        BTreeOp::Delete(BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 3)),
        BTreeOp::Upsert(
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 4),
            MetaDirIndexItem {
                d_type: libc::DT_REG,
                child_ino: 7,
                name: b"new_after.txt".to_vec(),
            }
            .encode()
            .unwrap(),
        ),
        BTreeOp::Upsert(
            BTreeKey::new(4, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFREG as u32 | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 256 * 1024,
                atime: ts(100),
                mtime: ts(200),
                ctime: ts(200),
                inline_flags: INODE_FLAG_HAS_CRCS,
                dir_next_seq: 0,
                extent_count_hint: 4,
            }
            .encode(),
        ),
        BTreeOp::Upsert(
            BTreeKey::new(4, META_ITEM_EXTENT, 64 * 1024),
            MetaExtentItem {
                logical_len: 8192,
                phys_block: ext_phys[1],
                phys_blocks: 2,
                birth_gen: 2, // keep gen 2 prefix untouched; hole starts at 64K+8K
            }
            .encode(),
        ),
        BTreeOp::Upsert(
            BTreeKey::new(4, META_ITEM_EXTENT, 128 * 1024),
            MetaExtentItem {
                logical_len: 64 * 1024,
                phys_block: new_ext3_phys,
                phys_blocks: 16,
                birth_gen: 3, // NEW birth_gen!
            }
            .encode(),
        ),
        BTreeOp::Upsert(
            BTreeKey::new(4, META_ITEM_BLOCK_CRC, 0),
            encode_block_crc_chunk(&crc_arr).unwrap(),
        ),
        BTreeOp::Delete(BTreeKey::new(6, META_ITEM_INODE, 0)),
        BTreeOp::Delete(BTreeKey::new(6, META_ITEM_INLINE_DATA, 0)),
        BTreeOp::Delete(BTreeKey::new(6, META_ITEM_XATTR_CHUNK, 0)),
        BTreeOp::Upsert(
            BTreeKey::new(7, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFREG as u32 | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 9,
                atime: ts(200),
                mtime: ts(200),
                ctime: ts(200),
                inline_flags: INODE_FLAG_INLINE | INODE_FLAG_HAS_XATTRS,
                dir_next_seq: 0,
                extent_count_hint: 0,
            }
            .encode(),
        ),
        BTreeOp::Upsert(
            BTreeKey::new(7, META_ITEM_INLINE_DATA, 0),
            b"delta-v2!".to_vec(),
        ),
        BTreeOp::Upsert(
            BTreeKey::new(7, META_ITEM_XATTR_CHUNK, 0),
            encode_xattr_first(b"user.tag", b"v2"),
        ),
    ];

    let cow_res =
        apply_sorted_ops_cow(&dev, &sb, r1, h1, NODE_TYPE_META, 3, delta_ops, &mut || {
            let b = next_blk;
            next_blk += 1;
            Ok(b)
        })
        .unwrap();
    flush_nodes(&dev, &cow_res.written_nodes);

    sb.meta_root_block = cow_res.new_root_block;
    sb.meta_tree_height = cow_res.new_height;
    write_snaptree_and_sb(
        &dev,
        &mut sb,
        &mut next_blk,
        &[
            (
                1,
                SnapLiveItem {
                    created_ts: ts(100),
                    meta_root_block: r1,
                    meta_tree_height: h1,
                    name: b"snap1".to_vec(),
                },
            ),
            (
                2,
                SnapLiveItem {
                    created_ts: ts(200),
                    meta_root_block: cow_res.new_root_block,
                    meta_tree_height: cow_res.new_height,
                    name: b"snap2".to_vec(),
                },
            ),
        ],
    );

    // 1. Full send snap1 -> recv_dir
    let mut src = OfflineImageSource::open(&dev).unwrap();
    let mut full_stream = Vec::new();
    let full_sum = encode_send_stream(&mut src, None, "snap1", &mut full_stream).unwrap();
    assert!(full_sum.data_bytes_sent >= 256 * 1024);

    let dst_dir = dir.join("recv_target");
    let state_path = dir.join("out_of_tree.gmap");
    recv_stream(&mut full_stream.as_slice(), &dst_dir, Some(&state_path)).unwrap();

    assert_eq!(
        std::fs::read(dst_dir.join("sub/inline.txt")).unwrap(),
        b"hello-world"
    );
    assert_eq!(std::fs::read(dst_dir.join("big.bin")).unwrap(), ext_data);
    assert_eq!(
        std::fs::read_link(dst_dir.join("sym_a")).unwrap(),
        PathBuf::from("sub/inline.txt")
    );
    assert!(dst_dir.join("doomed.txt").exists());
    assert!(state_path.exists());

    // 2. Incremental send snap1 -> snap2 (must skip 3 unmodified 64K extents via birth_gen!)
    let mut inc_stream = Vec::new();
    let inc_sum = encode_send_stream(&mut src, Some("snap1"), "snap2", &mut inc_stream).unwrap();
    assert!(
        inc_sum.data_bytes_sent < 70 * 1024,
        "birth_gen filter must skip unchanged 192K of extents; sent {} bytes",
        inc_sum.data_bytes_sent
    );

    recv_stream(&mut inc_stream.as_slice(), &dst_dir, Some(&state_path)).unwrap();
    assert!(!dst_dir.join("sub").exists());
    assert!(!dst_dir.join("doomed.txt").exists());
    assert_eq!(
        std::fs::read(dst_dir.join("sub_renamed/inline.txt")).unwrap(),
        b"hello-world"
    );
    assert_eq!(
        std::fs::read(dst_dir.join("new_after.txt")).unwrap(),
        b"delta-v2!"
    );

    // Verify sparse hole [64K+8K .. 128K) and updated extent [128K .. 192K)
    let got_big = std::fs::read(dst_dir.join("big.bin")).unwrap();
    assert_eq!(got_big.len(), 256 * 1024);
    assert!(got_big[..64 * 1024].iter().all(|&b| b == 0x10));
    assert!(
        got_big[64 * 1024..64 * 1024 + 8192]
            .iter()
            .all(|&b| b == 0x11)
    );
    assert!(
        got_big[64 * 1024 + 8192..128 * 1024]
            .iter()
            .all(|&b| b == 0)
    );
    assert!(got_big[128 * 1024..192 * 1024].iter().all(|&b| b == 0x99));
    assert!(got_big[192 * 1024..].iter().all(|&b| b == 0x13));

    // Verify xattr on new_after.txt
    let cpath =
        std::ffi::CString::new(dst_dir.join("new_after.txt").to_string_lossy().as_bytes()).unwrap();
    let mut xbuf = [0u8; 16];
    let xlen = unsafe {
        libc::lgetxattr(
            cpath.as_ptr(),
            c"user.tag".as_ptr(),
            xbuf.as_mut_ptr().cast(),
            xbuf.len(),
        )
    };
    assert_eq!(xlen, 2);
    assert_eq!(&xbuf[..2], b"v2");
}

#[test]
fn gsnd_corrupt_header_record_trailer_and_data_crc_rejection() {
    let (_guard, dir) = temp_dir("corrupt");
    let img_path = dir.join("fs.img");
    let dev = BlockDevice::create_image(&img_path, 16 * 1024 * 1024, true).unwrap();
    let mut sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "CRCTEST".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let mut next_blk = sb.data_start_block + 256;
    let pblk = next_blk;
    next_blk += 1;
    let blk_data = vec![0xA5u8; BLOCK_SIZE_USIZE];
    dev.write_blocks(pblk, &blk_data).unwrap();
    let mut crc_arr = [0u32; 256];
    crc_arr[0] = crc32c::crc32c(&blk_data);

    sb.generation = 2;
    let items = vec![
        (
            BTreeKey::new(ROOT_INO, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFDIR as u32 | 0o755,
                uid: 0,
                gid: 0,
                nlink: 2,
                rdev: 0,
                fs_flags: 0,
                size: 0,
                atime: ts(10),
                mtime: ts(10),
                ctime: ts(10),
                inline_flags: 0,
                dir_next_seq: 1,
                extent_count_hint: 0,
            }
            .encode(),
        ),
        (
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 0),
            MetaDirIndexItem {
                d_type: libc::DT_REG,
                child_ino: 2,
                name: b"file.bin".to_vec(),
            }
            .encode()
            .unwrap(),
        ),
        (
            BTreeKey::new(2, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFREG as u32 | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 4096,
                atime: ts(10),
                mtime: ts(10),
                ctime: ts(10),
                inline_flags: INODE_FLAG_HAS_CRCS,
                dir_next_seq: 0,
                extent_count_hint: 1,
            }
            .encode(),
        ),
        (
            BTreeKey::new(2, META_ITEM_EXTENT, 0),
            MetaExtentItem {
                logical_len: 4096,
                phys_block: pblk,
                phys_blocks: 1,
                birth_gen: 2,
            }
            .encode(),
        ),
        (
            BTreeKey::new(2, META_ITEM_BLOCK_CRC, 0),
            encode_block_crc_chunk(&crc_arr).unwrap(),
        ),
    ];
    let (r, h, w) = bulk_load_nodes(items, NODE_TYPE_META, 2, sb.uuid, &mut || {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    })
    .unwrap();
    flush_nodes(&dev, &w);
    sb.meta_root_block = r;
    sb.meta_tree_height = h;
    write_snaptree_and_sb(
        &dev,
        &mut sb,
        &mut next_blk,
        &[(
            1,
            SnapLiveItem {
                created_ts: ts(10),
                meta_root_block: r,
                meta_tree_height: h,
                name: b"s1".to_vec(),
            },
        )],
    );

    let mut src = OfflineImageSource::open(&dev).unwrap();
    let mut good = Vec::new();
    encode_send_stream(&mut src, None, "s1", &mut good).unwrap();

    // 1. Corrupt header CRC/bytes
    let mut bad_hdr = good.clone();
    bad_hdr[20] ^= 0xFF;
    let d1 = dir.join("d1");
    assert!(recv_stream(&mut bad_hdr.as_slice(), &d1, Some(&dir.join("m1.gmap"))).is_err());

    // 2. Corrupt middle record byte -> target dir remains completely empty!
    let mut bad_rec = good.clone();
    bad_rec[90] ^= 0x55;
    let d2 = dir.join("d2");
    assert!(recv_stream(&mut bad_rec.as_slice(), &d2, Some(&dir.join("m2.gmap"))).is_err());
    assert_eq!(std::fs::read_dir(&d2).unwrap().count(), 0);

    // 3. Corrupt trailer byte
    let mut bad_tail = good.clone();
    let last = bad_tail.len() - 6;
    bad_tail[last] ^= 0x01;
    let d3 = dir.join("d3");
    assert!(recv_stream(&mut bad_tail.as_slice(), &d3, Some(&dir.join("m3.gmap"))).is_err());
    assert_eq!(std::fs::read_dir(&d3).unwrap().count(), 0);

    // 4. Truncated before REC_END
    let trunc = &good[..good.len() - 21];
    let d4 = dir.join("d4");
    assert!(recv_stream(&mut &trunc[..], &d4, Some(&dir.join("m4.gmap"))).is_err());
    assert_eq!(std::fs::read_dir(&d4).unwrap().count(), 0);

    // 5. Corrupt underlying data block on disk -> encode_send_stream rejects via CRC32C!
    let mut bad_blk = blk_data;
    bad_blk[512] ^= 0x01;
    dev.write_blocks(pblk, &bad_blk).unwrap();
    let mut sink = Vec::new();
    assert!(encode_send_stream(&mut src, None, "s1", &mut sink).is_err());
}

#[test]
fn gsnd_path_traversal_rejection() {
    let (_guard, dir) = temp_dir("traversal");
    for bad_name in [b"../evil".as_slice(), b"a/b".as_slice(), b"..".as_slice()] {
        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(b"GSND");
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        hdr[48..56].copy_from_slice(&1u64.to_le_bytes());
        hdr[56..64].copy_from_slice(&2u64.to_le_bytes());
        let mut hcrc = crc32c::crc32c(&hdr[0..12]);
        hcrc = crc32c::crc32c_append(hcrc, &hdr[16..64]);
        hdr[12..16].copy_from_slice(&hcrc.to_le_bytes());

        let mut payload = Vec::new();
        payload.extend_from_slice(&ROOT_INO.to_le_bytes());
        payload.extend_from_slice(&99u64.to_le_bytes());
        payload.push(libc::DT_REG);
        payload.extend_from_slice(&(bad_name.len() as u16).to_le_bytes());
        payload.extend_from_slice(bad_name);

        let mut rh = [0u8; 5];
        rh[0] = 7; // REC_DIR_LINK
        rh[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        let rcrc = crc32c::crc32c_append(crc32c::crc32c(&rh), &payload);

        let mut running = crc32c::crc32c(&hdr);
        running = crc32c::crc32c_append(running, &rh);
        running = crc32c::crc32c_append(running, &payload);

        let mut endp = Vec::new();
        endp.extend_from_slice(&1u64.to_le_bytes());
        endp.extend_from_slice(&running.to_le_bytes());
        let mut erh = [0u8; 5];
        erh[0] = 255;
        erh[1..5].copy_from_slice(&12u32.to_le_bytes());
        let ercrc = crc32c::crc32c_append(crc32c::crc32c(&erh), &endp);

        let mut stream = Vec::new();
        stream.extend_from_slice(&hdr);
        stream.extend_from_slice(&rh);
        stream.extend_from_slice(&payload);
        stream.extend_from_slice(&rcrc.to_le_bytes());
        stream.extend_from_slice(&erh);
        stream.extend_from_slice(&endp);
        stream.extend_from_slice(&ercrc.to_le_bytes());

        let dst = dir.join("out");
        assert!(
            recv_stream(&mut stream.as_slice(), &dst, Some(&dir.join("t.gmap"))).is_err(),
            "path traversal {:?} must be rejected",
            String::from_utf8_lossy(bad_name)
        );
    }
}

#[test]
fn child_gen_subtree_pruning_proof_nodes_visited_much_less_than_total() {
    let (_guard, dir) = temp_dir("prune");
    let img_path = dir.join("large.img");
    let dev = BlockDevice::create_image(&img_path, 32 * 1024 * 1024, true).unwrap();
    let mut sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "PRUNE".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let mut next_blk = sb.data_start_block + 256;

    sb.generation = 2;
    let n_inodes = 3000u64;
    let mut items = Vec::with_capacity(n_inodes as usize * 3);
    items.push((
        BTreeKey::new(ROOT_INO, META_ITEM_INODE, 0),
        MetaInodeItem {
            mode: libc::S_IFDIR as u32 | 0o755,
            uid: 0,
            gid: 0,
            nlink: 2,
            rdev: 0,
            fs_flags: 0,
            size: 0,
            atime: ts(10),
            mtime: ts(10),
            ctime: ts(10),
            inline_flags: 0,
            dir_next_seq: n_inodes,
            extent_count_hint: 0,
        }
        .encode(),
    ));
    let mut hash_map: BTreeMap<u64, Vec<MetaDirHashEntry>> = BTreeMap::new();
    for i in 2..=(n_inodes + 1) {
        let fname = format!("file_{i:05}.dat");
        items.push((
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, i),
            MetaDirIndexItem {
                d_type: libc::DT_REG,
                child_ino: i,
                name: fname.as_bytes().to_vec(),
            }
            .encode()
            .unwrap(),
        ));
        hash_map
            .entry(fnv1a_64(fname.as_bytes()))
            .or_default()
            .push(MetaDirHashEntry {
                child_ino: i,
                d_type: libc::DT_REG,
                dir_seq: i,
                name: fname.into_bytes(),
            });
        items.push((
            BTreeKey::new(i, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: libc::S_IFREG as u32 | 0o644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 16,
                atime: ts(10),
                mtime: ts(10),
                ctime: ts(10),
                inline_flags: INODE_FLAG_INLINE,
                dir_next_seq: 0,
                extent_count_hint: 0,
            }
            .encode(),
        ));
        items.push((BTreeKey::new(i, META_ITEM_INLINE_DATA, 0), vec![0x42u8; 16]));
    }
    for (h, ents) in hash_map {
        items.push((
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_HASH, h),
            encode_dir_hash_bucket(&ents).unwrap(),
        ));
    }
    let (r1, h1, writes1) = bulk_load_nodes(items, NODE_TYPE_META, 2, sb.uuid, &mut || {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    })
    .unwrap();
    assert!(h1 >= 2, "expected multilevel B+tree (got height {h1})");
    flush_nodes(&dev, &writes1);

    // Update JUST 1 single inode out of 3,000 in generation 3
    sb.generation = 3;
    let cow_res = apply_sorted_ops_cow(
        &dev,
        &sb,
        r1,
        h1,
        NODE_TYPE_META,
        3,
        vec![BTreeOp::Upsert(
            BTreeKey::new(1500, META_ITEM_INLINE_DATA, 0),
            vec![0x77u8; 16],
        )],
        &mut || {
            let b = next_blk;
            next_blk += 1;
            Ok(b)
        },
    )
    .unwrap();
    flush_nodes(&dev, &cow_res.written_nodes);
    sb.meta_root_block = cow_res.new_root_block;
    sb.meta_tree_height = cow_res.new_height;

    write_snaptree_and_sb(
        &dev,
        &mut sb,
        &mut next_blk,
        &[
            (
                1,
                SnapLiveItem {
                    created_ts: ts(10),
                    meta_root_block: r1,
                    meta_tree_height: h1,
                    name: b"base".to_vec(),
                },
            ),
            (
                2,
                SnapLiveItem {
                    created_ts: ts(20),
                    meta_root_block: cow_res.new_root_block,
                    meta_tree_height: cow_res.new_height,
                    name: b"tgt".to_vec(),
                },
            ),
        ],
    );

    let mut src = OfflineImageSource::open(&dev).unwrap();
    let total_nodes = src.total_meta_nodes(2).unwrap();
    let (diff, stats) = src.diff_inodes(Some(1), 2).unwrap();
    assert_eq!(diff.len(), 1);
    assert_eq!(diff[0].ino, 1500);
    assert_eq!(diff[0].kind, DIFF_MODIFIED);
    assert!(
        stats.nodes_pruned >= 10,
        "expected heavy pruning, got {}",
        stats.nodes_pruned
    );
    assert!(
        stats.nodes_visited * 5 < total_nodes,
        "sublinear proof failed: visited={} vs total={}",
        stats.nodes_visited,
        total_nodes
    );
}

#[test]
fn logarithmic_retention_buckets_12_5m_24_1h_7_1d() {
    let mut snaps = Vec::new();
    let mut id = 1u64;
    for i in 0..20 {
        snaps.push((format!("auto-5m-{i:02}"), ts(1000 + i), id));
        id += 1;
    }
    for i in 0..30 {
        snaps.push((format!("auto-1h-{i:02}"), ts(2000 + i), id));
        id += 1;
    }
    for i in 0..12 {
        snaps.push((format!("auto-1d-{i:02}"), ts(3000 + i), id));
        id += 1;
    }
    for i in 0..5 {
        snaps.push((format!("manual-{i}"), ts(100 + i), id));
        id += 1;
    }

    let victims = retention_select_victims(&snaps);
    assert_eq!(victims.len(), 8 + 6 + 5);
    for i in 0..8 {
        assert!(victims.contains(&format!("auto-5m-{i:02}")));
    }
    for i in 0..6 {
        assert!(victims.contains(&format!("auto-1h-{i:02}")));
    }
    for i in 0..5 {
        assert!(victims.contains(&format!("auto-1d-{i:02}")));
    }
    for i in 0..5 {
        assert!(!victims.contains(&format!("manual-{i}")));
    }
}
