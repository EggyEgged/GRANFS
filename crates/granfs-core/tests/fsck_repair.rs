use granfs_core::format::{
    BinWriter, ChecksumMode, CompressionMode, Superblock, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE,
    ROOT_INO,
};
use granfs_core::wal::{build_frame, WAL_FRAME_HEADER_LEN};
use granfs_core::{FsckMode, FsckOptions, GranFs, MkfsOptions, MountOptions, SyncMode};
use granfs_io::{align_up, BlockDevice, WriteSliceOp};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_img(tag: &str) -> PathBuf {
    let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "granfs_fsck_repair_{tag}_{}_{n}.img",
        std::process::id()
    ))
}

struct TestVol {
    path: PathBuf,
    dev: Arc<BlockDevice>,
}

impl Drop for TestVol {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn new_vol(tag: &str, size_mb: u64, compress: CompressionMode) -> TestVol {
    let path = temp_img(tag);
    let dev = BlockDevice::create_image(&path, size_mb * 1024 * 1024, true).expect("create_image");
    GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "FSCKTST".into(),
            wal_mb: 4,
            compression: compress,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .expect("mkfs");
    TestVol { path, dev }
}

fn append_wal_rec(payload: &mut Vec<u8>, rec: &[u8]) {
    payload.extend_from_slice(&(rec.len() as u32).to_le_bytes());
    payload.extend_from_slice(rec);
}

fn write_gkc2_checkpoint_and_sb(
    dev: &BlockDevice,
    sb: &mut Superblock,
    raw_cp: &[u8],
    wal_head_seq: u64,
    wal_epoch: u64,
    next_ino: u64,
) {
    let compressed = lz4_flex::block::compress(raw_cp);
    let total_len = 32 + compressed.len();
    let aligned_len = align_up(total_len, BLOCK_SIZE_USIZE);
    let target_block = sb.inactive_checkpoint_block();
    let new_gen = sb.generation + 1;
    let csum = crc32c::crc32c(&compressed);

    let mut buf = dev.alloc_buf(aligned_len);
    buf[0..4].copy_from_slice(b"GKC2");
    buf[4..8].copy_from_slice(&csum.to_le_bytes());
    buf[8..16].copy_from_slice(&new_gen.to_le_bytes());
    buf[16..24].copy_from_slice(&(raw_cp.len() as u64).to_le_bytes());
    buf[24..32].copy_from_slice(&(compressed.len() as u64).to_le_bytes());
    buf[32..32 + compressed.len()].copy_from_slice(&compressed);
    dev.write_aligned(target_block * BLOCK_SIZE_U64, &buf)
        .unwrap();
    dev.fdatasync().unwrap();

    sb.generation = new_gen;
    sb.wal_head_seq = wal_head_seq;
    sb.wal_epoch = wal_epoch;
    sb.next_ino = next_ino;
    if sb.active_checkpoint == 0 {
        sb.active_checkpoint = 1;
        sb.checkpoint_b_bytes = total_len as u64;
    } else {
        sb.active_checkpoint = 0;
        sb.checkpoint_a_bytes = total_len as u64;
    }
    let sb_raw = sb.encode();
    let mut sb_buf = dev.alloc_buf(BLOCK_SIZE_USIZE);
    sb_buf.copy_from_slice(&sb_raw);
    dev.write_batch_slices(&[
        WriteSliceOp {
            offset: 0,
            src: &sb_buf[..],
        },
        WriteSliceOp {
            offset: BLOCK_SIZE_U64,
            src: &sb_buf[..],
        },
    ])
    .unwrap();
    dev.fdatasync().unwrap();
}

#[allow(clippy::too_many_arguments)]
fn encode_gkc2_inode(
    w: &mut BinWriter,
    ino: u64,
    mode: u32,
    nlink: u32,
    size: u64,
    is_inline: bool,
    inline_data: &[u8],
    extents: &[(u64, u64, u64, u64)],
    block_crcs: &[u32],
    entries: &[(&[u8], u64, u8)],
    symlink: &[u8],
    xattrs: &[(&[u8], &[u8])],
) {
    w.write_u64(ino);
    w.write_u32(mode);
    w.write_u32(0); // uid
    w.write_u32(0); // gid
    w.write_u32(nlink);
    w.write_u32(0); // rdev
    w.write_u32(0); // fs_flags
    w.write_u64(size);
    for _ in 0..3 {
        w.write_i64(100);
        w.write_u32(0);
    }
    w.write_u8(u8::from(is_inline));
    w.write_len_prefixed(inline_data);
    w.write_u32(extents.len() as u32);
    for &(lo, ll, pb, pbs) in extents {
        w.write_u64(lo);
        w.write_u64(ll);
        w.write_u64(pb);
        w.write_u64(pbs);
    }
    w.write_u32(block_crcs.len() as u32);
    for &c in block_crcs {
        w.write_u32(c);
    }
    w.write_u32(entries.len() as u32);
    for &(name, child, dt) in entries {
        w.write_len_prefixed(name);
        w.write_u64(child);
        w.write_u8(dt);
    }
    w.write_len_prefixed(symlink);
    w.write_u32(xattrs.len() as u32);
    for &(k, v) in xattrs {
        w.write_len_prefixed(k);
        w.write_len_prefixed(v);
    }
}

#[test]
fn check_only_mode_never_writes_even_when_corrupt() {
    let v = new_vol("check_zero_writes", 16, CompressionMode::Off);
    let fs = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();
    let f = fs.create_file(ROOT_INO, b"hello.txt", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, b"hello world").unwrap();
    fs.unmount().unwrap();
    drop(fs);

    // Corrupt primary superblock (block 0)
    let bad = vec![0xAAu8; BLOCK_SIZE_USIZE];
    v.dev.write_all_at(0, &bad).unwrap();
    v.dev.fdatasync().unwrap();

    v.dev.start_trace();
    let rep = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    let trace = v.dev.take_trace();
    assert!(trace.is_empty(), "CheckOnly performed I/O trace: {trace:?}");
    assert!(!rep.errors.is_empty(), "expected primary SB error");
    assert!(rep.repairs.is_empty());
}

#[test]
fn superblock_primary_and_mirror_recovery() {
    let v = new_vol("sb_recover", 16, CompressionMode::Off);
    let fs = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();
    let f = fs.create_file(ROOT_INO, b"data.bin", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &vec![0x33u8; 8192]).unwrap();
    fs.unmount().unwrap();
    drop(fs);

    // 1. Corrupt primary SB (block 0) -> repair -> verify both SBs restored
    v.dev.write_all_at(0, &[0u8; 64]).unwrap();
    let rep = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "unexpected errors: {:?}", rep.errors);
    assert!(!rep.repairs.is_empty());
    assert_eq!(
        v.dev.read_blocks(0, 1).unwrap()[..],
        v.dev.read_blocks(1, 1).unwrap()[..]
    );

    // 2. Corrupt mirror SB (block 1) -> repair -> verify clean
    v.dev
        .write_all_at(BLOCK_SIZE_U64 + 12, &[0xFFu8; 16])
        .unwrap();
    let rep2 = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: false,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep2.errors.is_empty());
    assert!(!rep2.repairs.is_empty());

    let clean = GranFs::fsck(v.dev.clone(), true).unwrap();
    assert!(clean.errors.is_empty(), "{:?}", clean.errors);
    assert!(clean.repairs.is_empty(), "{:?}", clean.repairs);
}

#[test]
fn userspace_wal_torn_tail_truncation_and_orphan_reap() {
    let v = new_vol("wal_orphan", 16, CompressionMode::Off);
    let fs = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();
    let keep = fs.create_file(ROOT_INO, b"keep.txt", 0o644, 0, 0).unwrap();
    fs.write(keep.ino, 0, b"keep_payload").unwrap();
    fs.fsync(keep.ino).unwrap();

    // Unlinked tmpfile orphan (nlink == 0)
    let tmp = fs.tmpfile(0o600, 0, 0).unwrap();
    fs.write(tmp.ino, 0, &vec![0x77u8; 16384]).unwrap();
    fs.fsync(tmp.ino).unwrap();
    drop(fs); // simulate crash without unmount

    let sb = GranFs::read_superblock(&v.dev).unwrap();
    // Inject a torn GWAL frame with valid header magic + UUID and corrupt payload CRC at tail
    let mut tail_block = None;
    for b in 0..sb.wal_block_count {
        let raw = v.dev.read_blocks(sb.wal_start_block + b, 1).unwrap();
        if &raw[0..4] != b"GWAL" {
            tail_block = Some(b);
            break;
        }
    }
    let tb = tail_block.expect("free wal block");
    let mut forged = build_frame(
        &sb.uuid,
        sb.wal_epoch + 1,
        sb.wal_head_seq + 10,
        sb.wal_head_seq + 11,
        &[1, 2, 3, 4],
    );
    // Corrupt payload byte so payload CRC fails
    forged[WAL_FRAME_HEADER_LEN] ^= 0xFF;
    v.dev
        .write_all_at((sb.wal_start_block + tb) * BLOCK_SIZE_U64, &forged)
        .unwrap();
    v.dev.fdatasync().unwrap();

    // CheckOnly reports the torn WAL frame
    let chk = GranFs::fsck(v.dev.clone(), false).unwrap();
    assert!(!chk.errors.is_empty());

    // AutoRepair truncates torn WAL tail AND reaps tmpfile orphan
    let rep = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "errors: {:?}", rep.errors);
    assert!(rep.repairs.iter().any(|r| r.contains("orphan")));
    assert!(rep.repairs.iter().any(|r| r.contains("WAL")));

    // Post-repair check is 100% clean and mount recovers keep.txt with 0 orphans left
    let clean = GranFs::fsck(v.dev.clone(), true).unwrap();
    assert!(clean.errors.is_empty(), "{:?}", clean.errors);
    let fs2 = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();
    assert_eq!(fs2.stats.orphans_reaped.load(Ordering::Relaxed), 0);
    let got = fs2.lookup(ROOT_INO, b"keep.txt").unwrap();
    assert_eq!(fs2.read(got.ino, 0, 64).unwrap(), b"keep_payload");
    fs2.unmount().unwrap();
}

#[test]
fn userspace_graph_lost_found_cycle_nlink_and_cow_collision_repair() {
    let v = new_vol("graph_cow", 16, CompressionMode::Off);
    let fs = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();

    let d1 = fs.mkdir(ROOT_INO, b"d1", 0o755, 0, 0).unwrap();
    let d2 = fs.mkdir(d1.ino, b"d2", 0o755, 0, 0).unwrap();
    let inside = fs.create_file(d2.ino, b"nested.txt", 0o644, 0, 0).unwrap();
    fs.write(inside.ino, 0, b"nested_ok").unwrap();

    let orphan_parent = fs.mkdir(ROOT_INO, b"lost_dir", 0o755, 0, 0).unwrap();
    let lost_file = fs
        .create_file(ROOT_INO, b"lost_file.bin", 0o644, 0, 0)
        .unwrap();
    fs.write(lost_file.ino, 0, &vec![0x11u8; 8192]).unwrap();

    // Valid CoW reflink pair (must survive fsck repair untouched!)
    let cow_src = fs
        .create_file(ROOT_INO, b"cow_src.bin", 0o644, 0, 0)
        .unwrap();
    let cow_data = vec![0x44u8; 8192];
    fs.write(cow_src.ino, 0, &cow_data).unwrap();
    let cow_dst = fs
        .create_file(ROOT_INO, b"cow_dst.bin", 0o644, 0, 0)
        .unwrap();
    fs.copy_file_range(cow_src.ino, 0, cow_dst.ino, 0, cow_data.len() as u64)
        .unwrap();

    // Conflicting physical block collision target
    let legit = fs.create_file(ROOT_INO, b"legit.bin", 0o644, 0, 0).unwrap();
    let legit_data = vec![0x99u8; 4096];
    fs.write(legit.ino, 0, &legit_data).unwrap();
    let thief = fs.create_file(ROOT_INO, b"thief.bin", 0o644, 0, 0).unwrap();
    fs.write(thief.ino, 0, &vec![0x22u8; 4096]).unwrap();

    fs.unmount().unwrap();
    drop(fs);

    // Mutate checkpoint directly to inject:
    // - directory cycle (d2 -> d1)
    // - dangling dirent (ROOT -> "ghost" -> 99999)
    // - invalid dirent name ("bad/name")
    // - disconnected dir (remove "lost_dir" from ROOT, leaving lost_dir with nlink=2)
    // - disconnected file (remove "lost_file.bin" from ROOT, leaving lost_file with nlink=1)
    // - wrong nlink on ROOT (set nlink = 99)
    // - OOB extent on thief + conflicting physical extent pointing at legit's block with wrong CRC
    let mut sb = GranFs::read_superblock(&v.dev).unwrap();
    let mut cp = granfs_core::checkpoint::load_checkpoint(&v.dev, &sb).unwrap();

    let legit_ext = cp
        .inodes
        .iter()
        .find(|i| i.ino == legit.ino)
        .and_then(|i| match &i.kind {
            granfs_core::inode::InodeKind::Regular(granfs_core::inode::FileContent::Extents(m)) => {
                m.values().next().cloned()
            }
            _ => None,
        })
        .unwrap();

    for inode in &mut cp.inodes {
        if inode.ino == ROOT_INO {
            inode.nlink = 99;
            if let granfs_core::inode::InodeKind::Directory(d) = &mut inode.kind {
                d.remove(b"lost_dir");
                d.remove(b"lost_file.bin");
                d.insert(b"ghost", 99_999);
                d.insert(b"bad/name", inside.ino);
            }
        } else if inode.ino == d2.ino {
            if let granfs_core::inode::InodeKind::Directory(d) = &mut inode.kind {
                d.insert(b"cycle_back", d1.ino);
            }
        } else if inode.ino == thief.ino {
            if let granfs_core::inode::InodeKind::Regular(
                granfs_core::inode::FileContent::Extents(m),
            ) = &mut inode.kind
            {
                // Point logical 0 at legit's phys_block with thief's wrong CRC, plus OOB extent at 4096
                let mut steal = legit_ext.clone();
                steal.block_crcs = vec![0xDEAD_BEEF];
                m.insert(0, steal);
                m.insert(
                    4096,
                    granfs_core::inode::Extent {
                        logical_offset: 4096,
                        logical_len: 4096,
                        phys_block: sb.total_blocks + 500,
                        phys_blocks: 1,
                        stored_len: 4096,
                        compressed: false,
                        extent_checksum: 0,
                        block_crcs: vec![1],
                    },
                );
            }
        }
    }
    let (seq, ep) = (sb.wal_head_seq, sb.wal_epoch);
    granfs_core::checkpoint::write_checkpoint(&v.dev, &mut sb, &cp, seq, ep).unwrap();

    let rep = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "errors: {:?}", rep.errors);
    assert!(rep.repairs.len() >= 6, "repairs: {:?}", rep.repairs);

    let clean = GranFs::fsck(v.dev.clone(), true).unwrap();
    assert!(
        clean.errors.is_empty(),
        "post-repair errors: {:?}",
        clean.errors
    );

    // Mount and verify repaired filesystem contents
    let fs2 = GranFs::mount(
        v.dev.clone(),
        MountOptions {
            sync_mode: SyncMode::Strict,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fs2.read(cow_src.ino, 0, cow_data.len()).unwrap(), cow_data);
    assert_eq!(fs2.read(cow_dst.ino, 0, cow_data.len()).unwrap(), cow_data);
    assert_eq!(fs2.read(legit.ino, 0, 4096).unwrap(), legit_data);

    let lf = fs2.lookup(ROOT_INO, b"lost+found").unwrap();
    let rec_file = fs2
        .lookup(lf.ino, format!("ino_{}", lost_file.ino).as_bytes())
        .unwrap();
    assert_eq!(fs2.read(rec_file.ino, 0, 8192).unwrap(), vec![0x11u8; 8192]);
    let rec_dir = fs2
        .lookup(lf.ino, format!("ino_{}", orphan_parent.ino).as_bytes())
        .unwrap();
    assert_eq!(rec_dir.ino, orphan_parent.ino);
    assert!(fs2.lookup(ROOT_INO, b"ghost").is_err());
    fs2.unmount().unwrap();
}

#[test]
fn kernel_gkc2_volume_full_repair_and_snapshot_preservation() {
    let v = new_vol("kernel_gkc2", 16, CompressionMode::Off);
    let mut sb = GranFs::read_superblock(&v.dev).unwrap();

    let blk_a = sb.data_start_block + 10;
    let data_a = vec![0x5Au8; BLOCK_SIZE_USIZE];
    let crc_a = {
        let c = crc32c::crc32c(&data_a);
        if c == 0 {
            1
        } else {
            c
        }
    };
    v.dev.write_all_at(blk_a * BLOCK_SIZE_U64, &data_a).unwrap();

    let blk_cow = sb.data_start_block + 11;
    let data_cow = vec![0x6Bu8; BLOCK_SIZE_USIZE];
    let crc_cow = {
        let c = crc32c::crc32c(&data_cow);
        if c == 0 {
            1
        } else {
            c
        }
    };
    v.dev
        .write_all_at(blk_cow * BLOCK_SIZE_U64, &data_cow)
        .unwrap();
    v.dev.fdatasync().unwrap();

    // Build a genuine GKC2 checkpoint with:
    // - root (ino=1) with stale nlink=99, dangling dirent "dangling", valid "file_a", "cow1", "cow2"
    // - file_a (ino=2): valid extent blk_a + extra OOB extent + xattr
    // - cow1 (ino=3) & cow2 (ino=4): CoW reflink sharing blk_cow
    // - unlinked orphan (ino=5): nlink=0
    // - disconnected valid inline file (ino=6): nlink=1
    // - 1 snapshot (id=1, "snap1")
    let mut w = BinWriter::with_capacity(4096);
    w.write_u64(7); // next_ino
    w.write_u32(6); // inode_count
    encode_gkc2_inode(
        &mut w,
        ROOT_INO,
        libc::S_IFDIR | 0o755,
        99, // wrong nlink
        0,
        false,
        &[],
        &[],
        &[],
        &[
            (b"file_a", 2, libc::DT_REG as u8),
            (b"cow1", 3, libc::DT_REG as u8),
            (b"cow2", 4, libc::DT_REG as u8),
            (b"dangling", 999, libc::DT_REG as u8),
        ],
        &[],
        &[],
    );
    encode_gkc2_inode(
        &mut w,
        2,
        libc::S_IFREG | 0o644,
        1,
        4096,
        false,
        &[],
        &[
            (0, 4096, blk_a, 1),
            (4096, 4096, sb.total_blocks + 42, 1), // OOB extent
        ],
        &[crc_a],
        &[],
        &[],
        &[(b"user.test", b"ok")],
    );
    encode_gkc2_inode(
        &mut w,
        3,
        libc::S_IFREG | 0o644,
        1,
        4096,
        false,
        &[],
        &[(0, 4096, blk_cow, 1)],
        &[crc_cow],
        &[],
        &[],
        &[],
    );
    encode_gkc2_inode(
        &mut w,
        4,
        libc::S_IFREG | 0o644,
        1,
        4096,
        false,
        &[],
        &[(0, 4096, blk_cow, 1)],
        &[crc_cow],
        &[],
        &[],
        &[],
    );
    encode_gkc2_inode(
        &mut w,
        5,
        libc::S_IFREG | 0o600,
        0, // crash orphan
        10,
        true,
        b"orphan_dat",
        &[],
        &[],
        &[],
        &[],
        &[],
    );
    encode_gkc2_inode(
        &mut w,
        6,
        libc::S_IFREG | 0o644,
        1, // disconnected valid file
        8,
        true,
        b"lost_pay",
        &[],
        &[],
        &[],
        &[],
        &[],
    );
    // Snapshot id=1 "snap1" with 1 entry (ino=2)
    w.write_u32(1);
    w.write_u64(1);
    w.write_len_prefixed(b"snap1");
    w.write_u32(1);
    w.write_u64(2);
    w.write_u32(libc::S_IFREG | 0o644);
    w.write_u32(0);
    w.write_u32(0);
    w.write_u32(0);
    w.write_u64(4096);
    w.write_u8(0);
    w.write_len_prefixed(&[]);
    w.write_u32(1);
    w.write_u64(0);
    w.write_u64(4096);
    w.write_u64(blk_a);
    w.write_u64(1);
    w.write_u32(0);
    w.write_len_prefixed(&[]);

    let raw_cp = w.into_vec();
    let ep = sb.wal_epoch;
    write_gkc2_checkpoint_and_sb(&v.dev, &mut sb, &raw_cp, 0, ep, 7);

    // Also append a valid kernel WAL frame (CreateInode ino=7 + DirInsert ROOT/"wal_ok"->7)
    // followed by a corrupt torn kernel WAL frame!
    let mut rec1 = Vec::new();
    rec1.push(1); // CreateInode
    rec1.extend_from_slice(&7u64.to_le_bytes());
    rec1.extend_from_slice(&(libc::S_IFREG | 0o644).to_le_bytes());
    rec1.extend_from_slice(&0u32.to_le_bytes());
    rec1.extend_from_slice(&0u32.to_le_bytes());
    rec1.extend_from_slice(&1u32.to_le_bytes());
    rec1.extend_from_slice(&0u64.to_le_bytes());
    rec1.extend_from_slice(&100i64.to_le_bytes());
    rec1.extend_from_slice(&0u32.to_le_bytes());

    let mut rec2 = Vec::new();
    rec2.push(4); // DirInsert
    rec2.extend_from_slice(&ROOT_INO.to_le_bytes());
    rec2.extend_from_slice(&6u32.to_le_bytes());
    rec2.extend_from_slice(b"wal_ok");
    rec2.extend_from_slice(&7u64.to_le_bytes());
    rec2.extend_from_slice(&100i64.to_le_bytes());
    rec2.extend_from_slice(&0u32.to_le_bytes());

    let mut p1 = Vec::new();
    append_wal_rec(&mut p1, &rec1);
    append_wal_rec(&mut p1, &rec2);
    let mut f1 = build_frame(&sb.uuid, sb.wal_epoch, 0, 1, &p1);
    f1[60..64].copy_from_slice(b"KRNL");
    // Recompute header CRC (bytes 56..60) over 0..56 (note KRNL is at 60..64, outside header CRC!)
    v.dev
        .write_all_at(sb.wal_start_block * BLOCK_SIZE_U64, &f1)
        .unwrap();

    // Corrupt torn WAL frame at wal block 1
    let mut f2 = build_frame(&sb.uuid, sb.wal_epoch, 1, 2, &[9, 9, 9]);
    f2[60..64].copy_from_slice(b"KRNL");
    f2[WAL_FRAME_HEADER_LEN] ^= 0xFF; // break payload CRC
    v.dev
        .write_all_at((sb.wal_start_block + 1) * BLOCK_SIZE_U64, &f2)
        .unwrap();
    v.dev.fdatasync().unwrap();

    assert!(granfs_core::kernel_fsck::is_kernel_volume(&v.dev, &sb).unwrap());

    let rep = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "errors: {:?}", rep.errors);
    assert_eq!(rep.wal_records_replayed, 2);
    assert_eq!(rep.snapshots, 1);
    // Live inodes: root(1), file_a(2), cow1(3), cow2(4), ino6_lost(6), wal_ok(7), lost+found(8) = 7
    assert_eq!(rep.live_inodes, 7);
    assert_eq!(rep.total_extents, 3); // 1 on file_a + 1 on cow1 + 1 on cow2
    assert_eq!(rep.extents_scrubbed, 3);

    // Verify checkpoint written back is GKC2 and subsequent scrub check is CLEAN (0 errors, 0 repairs)
    let sb_after = GranFs::read_superblock(&v.dev).unwrap();
    let (cp_blk, _) = sb_after.active_checkpoint_location();
    assert_eq!(&v.dev.read_blocks(cp_blk, 1).unwrap()[0..4], b"GKC2");

    let clean = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(clean.errors.is_empty(), "clean errors: {:?}", clean.errors);
    assert_eq!(clean.snapshots, 1);
    assert_eq!(clean.live_inodes, 7);
    assert_eq!(clean.extents_scrubbed, 3);
}

#[test]
fn scrub_bitrot_preserves_data_by_default_and_clears_with_zero_corrupt() {
    let v = new_vol("bitrot_policy", 16, CompressionMode::Off);
    let fs = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();
    let f = fs
        .create_file(ROOT_INO, b"victim.bin", 0o644, 0, 0)
        .unwrap();
    fs.write(f.ino, 0, &vec![0x5Au8; 8192]).unwrap();
    fs.unmount().unwrap();
    drop(fs);

    let sb = GranFs::read_superblock(&v.dev).unwrap();
    let mut victim_blk = None;
    for blk in sb.data_start_block..sb.total_blocks {
        let b = v.dev.read_blocks(blk, 1).unwrap();
        if b[0] == 0x5A && b[1] == 0x5A {
            victim_blk = Some(blk);
            break;
        }
    }
    let blk = victim_blk.expect("locate victim block");
    v.dev
        .write_all_at(blk * BLOCK_SIZE_U64 + 10, &[0x00])
        .unwrap();
    v.dev.fdatasync().unwrap();

    // Under -y --scrub (NO --zero-corrupt): reports bit-rot error and preserves bytes on disk
    let rep_y = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::YesRepair,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert_eq!(rep_y.errors.len(), 1);
    assert_eq!(v.dev.read_blocks(blk, 1).unwrap()[0], 0x5A);

    // Under -y --scrub --zero-corrupt: clears corrupt extent
    let rep_zero = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::YesRepair,
            scrub_data: true,
            zero_corrupt_data: true,
        },
    )
    .unwrap();
    assert!(rep_zero.errors.is_empty());
    assert!(!rep_zero.repairs.is_empty());

    let clean = GranFs::fsck_with_options(
        v.dev.clone(),
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(clean.errors.is_empty());
}
