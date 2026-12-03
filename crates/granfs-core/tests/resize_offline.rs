use granfs_core::format::{
    BinWriter, ChecksumMode, CompressionMode, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, ROOT_INO,
};
use granfs_core::{FsError, FsckMode, FsckOptions, GranFs, MkfsOptions, MountOptions};
use granfs_io::{align_up, BlockDevice, WriteSliceOp};
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_img(tag: &str) -> PathBuf {
    let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "granfs_resize_offline_{tag}_{}_{n}.img",
        std::process::id()
    ))
}

fn extend_image(path: &PathBuf, new_bytes: u64) {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    f.set_len(new_bytes).unwrap();
    f.sync_all().unwrap();
}

#[test]
fn offline_resize_fresh_mkfs_and_idempotent_noop() {
    let path = temp_img("fresh");
    let dev = BlockDevice::create_image(&path, 16 * 1024 * 1024, true).unwrap();
    let sb0 = GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "RSZFRESH".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    drop(dev);

    // Idempotent no-op at current size
    let dev_same = BlockDevice::open(&path, true).unwrap();
    let sb_same = GranFs::resize_offline(dev_same.clone(), Some(sb0.total_blocks)).unwrap();
    assert_eq!(sb_same.generation, sb0.generation);
    assert_eq!(sb_same.total_blocks, sb0.total_blocks);
    drop(dev_same);

    // Extend backing file 16 MiB -> 48 MiB and resize offline
    extend_image(&path, 48 * 1024 * 1024);
    let dev2 = BlockDevice::open(&path, true).unwrap();
    let sb2 = GranFs::resize_offline(dev2.clone(), None).unwrap();
    assert_eq!(sb2.total_blocks, (48 * 1024 * 1024) / BLOCK_SIZE_U64);
    assert_eq!(sb2.generation, sb0.generation + 1);
    assert!(sb2.num_alloc_groups > sb0.num_alloc_groups);
    assert!(sb2.num_alloc_groups <= 64);

    let rep = GranFs::fsck(dev2.clone(), true).unwrap();
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);

    // Mount, write data, unmount, verify
    let fs = GranFs::mount(dev2.clone(), MountOptions::default()).unwrap();
    assert!(fs.statfs().blocks > (40 * 1024 * 1024) / BLOCK_SIZE_U64);
    let f = fs.create_file(ROOT_INO, b"big.bin", 0o644, 0, 0).unwrap();
    let payload = vec![0xA5u8; 20 * 1024 * 1024];
    fs.write(f.ino, 0, &payload).unwrap();
    assert_eq!(fs.read(f.ino, 0, payload.len()).unwrap(), payload);
    fs.unmount().unwrap();
    drop(fs);

    let rep2 = GranFs::fsck(dev2, true).unwrap();
    assert!(rep2.errors.is_empty(), "{:?}", rep2.errors);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn offline_resize_preserves_uncheckpointed_wal_and_rejects_shrink_or_oversize() {
    let path = temp_img("wal_preserve");
    let dev = BlockDevice::create_image(&path, 16 * 1024 * 1024, true).unwrap();
    GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "RSZWAL".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();

    let fs = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
    let f = fs
        .create_file(ROOT_INO, b"wal_file.bin", 0o644, 0, 0)
        .unwrap();
    let msg = vec![0x7Eu8; 16384];
    fs.write(f.ino, 0, &msg).unwrap();
    fs.fsync(f.ino).unwrap();
    drop(fs); // Crash with uncheckpointed WAL frames!
    drop(dev);

    // Reject shrink and oversize before extending
    let dev_ro = BlockDevice::open(&path, true).unwrap();
    let sb_cur = GranFs::read_superblock(&dev_ro).unwrap();
    assert!(matches!(
        GranFs::resize_offline(dev_ro.clone(), Some(sb_cur.total_blocks - 10)),
        Err(FsError::InvalidArg(_))
    ));
    assert!(matches!(
        GranFs::resize_offline(dev_ro.clone(), Some(sb_cur.total_blocks + 10)),
        Err(FsError::InvalidArg(_))
    ));
    drop(dev_ro);

    // Extend to 512 MiB and resize offline -> must clamp AGs at 64 & keep WAL intact
    extend_image(&path, 512 * 1024 * 1024);
    let dev2 = BlockDevice::open(&path, true).unwrap();
    let sb2 = GranFs::resize_offline(dev2.clone(), None).unwrap();
    assert_eq!(sb2.num_alloc_groups, 64);
    assert_eq!(sb2.wal_head_seq, sb_cur.wal_head_seq);
    assert_eq!(sb2.wal_epoch, sb_cur.wal_epoch);

    let fs2 = GranFs::mount(dev2.clone(), MountOptions::default()).unwrap();
    let f2 = fs2.lookup(ROOT_INO, b"wal_file.bin").unwrap();
    assert_eq!(fs2.read(f2.ino, 0, msg.len()).unwrap(), msg);
    fs2.unmount().unwrap();
    drop(fs2);

    let rep = GranFs::fsck(dev2, true).unwrap();
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn offline_resize_kernel_gkc2_volume() {
    let path = temp_img("gkc2");
    let dev = BlockDevice::create_image(&path, 16 * 1024 * 1024, true).unwrap();
    let mut sb = GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "RSZGKC2".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();

    // Write a minimal valid GKC2 checkpoint with root inode (ino=1)
    let mut w = BinWriter::with_capacity(512);
    w.write_u64(2); // next_ino
    w.write_u32(1); // inode_count
    w.write_u64(ROOT_INO);
    w.write_u32(libc::S_IFDIR | 0o755);
    w.write_u32(0);
    w.write_u32(0);
    w.write_u32(2);
    w.write_u32(0);
    w.write_u32(0);
    w.write_u64(0);
    for _ in 0..3 {
        w.write_i64(0);
        w.write_u32(0);
    }
    w.write_u8(0);
    w.write_len_prefixed(&[]);
    w.write_u32(0);
    w.write_u32(0);
    w.write_u32(0);
    w.write_len_prefixed(&[]);
    w.write_u32(0);
    w.write_u32(0); // snapshots

    let raw = w.into_vec();
    let comp = lz4_flex::block::compress(&raw);
    let total_len = 32 + comp.len();
    let aligned = align_up(total_len, BLOCK_SIZE_USIZE);
    let mut buf = dev.alloc_buf(aligned);
    buf[0..4].copy_from_slice(b"GKC2");
    buf[4..8].copy_from_slice(&crc32c::crc32c(&comp).to_le_bytes());
    let gen2 = sb.generation + 1;
    buf[8..16].copy_from_slice(&gen2.to_le_bytes());
    buf[16..24].copy_from_slice(&(raw.len() as u64).to_le_bytes());
    buf[24..32].copy_from_slice(&(comp.len() as u64).to_le_bytes());
    buf[32..32 + comp.len()].copy_from_slice(&comp);
    dev.write_aligned(sb.inactive_checkpoint_block() * BLOCK_SIZE_U64, &buf)
        .unwrap();
    dev.fdatasync().unwrap();

    sb.generation = gen2;
    sb.active_checkpoint = if sb.active_checkpoint == 0 { 1 } else { 0 };
    if sb.active_checkpoint == 0 {
        sb.checkpoint_a_bytes = total_len as u64;
    } else {
        sb.checkpoint_b_bytes = total_len as u64;
    }
    let sb_bytes = sb.encode();
    let mut sb_buf = dev.alloc_buf(BLOCK_SIZE_USIZE);
    sb_buf.copy_from_slice(&sb_bytes);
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
    drop(dev);

    extend_image(&path, 64 * 1024 * 1024);
    let dev2 = BlockDevice::open(&path, true).unwrap();
    let sb2 = GranFs::resize_offline(dev2.clone(), None).unwrap();
    assert_eq!(sb2.total_blocks, (64 * 1024 * 1024) / BLOCK_SIZE_U64);
    assert_eq!(sb2.generation, gen2 + 1);
    let (cp_blk, _) = sb2.active_checkpoint_location();
    assert_eq!(&dev2.read_blocks(cp_blk, 1).unwrap()[0..4], b"GKC2");

    let rep = GranFs::fsck_with_options(
        dev2,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    let _ = std::fs::remove_file(&path);
}
