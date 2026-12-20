//! Phase-2 hardening regression tests: untrusted images (H5), lock ordering and directory cycles
//! (H6), open-unlinked lifetime and orphan reaping (H7, incl. the write-vs-unlink extent leak),
//! and the snapshot id space (M7). The FUSE-level checks (H8 and live mounts) are in
//! `crates/granfs-fuse/tests/`.

use granfs_core::allocator::ExtentAllocator;
use granfs_core::checkpoint::{CheckpointData, write_checkpoint};
use granfs_core::compress::decompress_extent;
use granfs_core::inode::{Extent, FileContent, Inode, InodeKind};
use granfs_core::{
    ChecksumMode, CompressionMode, FsError, GranFs, MAX_REAL_INO, MAX_SNAPSHOT_ID, MkfsOptions,
    MountOptions, ROOT_INO, SetAttrReq, Superblock,
};
use granfs_io::{BlockDevice, IoError};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------

struct Img(PathBuf);
impl Drop for Img {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Vol {
    _img: Img,
    dev: Arc<BlockDevice>,
    fs: Arc<GranFs>,
}

fn new_dev(
    name: &str,
    mb: u64,
    wal_mb: u64,
    comp: CompressionMode,
    groups: u32,
) -> (Img, Arc<BlockDevice>) {
    let path = std::env::temp_dir().join(format!("granfs_p2_{}_{}.img", name, std::process::id()));
    let img = Img(path.clone());
    let dev = BlockDevice::create_image(&path, mb * 1024 * 1024, true).expect("create image");
    GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "P2".into(),
            wal_mb,
            compression: comp,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: groups,
        },
    )
    .expect("mkfs");
    (img, dev)
}

fn vol(name: &str, mb: u64, wal_mb: u64) -> Vol {
    let (img, dev) = new_dev(name, mb, wal_mb, CompressionMode::Off, 4);
    let fs = GranFs::mount(dev.clone(), MountOptions::default()).expect("mount");
    Vol { _img: img, dev, fs }
}

impl Vol {
    /// Power loss: drop everything in memory, mount the image again.
    fn crash(self) -> Vol {
        let Vol { _img, dev, fs } = self;
        drop(fs);
        let fs = GranFs::mount(dev.clone(), MountOptions::default()).expect("remount after crash");
        Vol { _img, dev, fs }
    }
}

fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n)
        .map(|i| (((i / 7) as u8).wrapping_mul(3)).wrapping_add(seed))
        .collect()
}

fn run_with_timeout<T: Send + 'static, F: FnOnce() -> T + Send + 'static>(
    secs: u64,
    f: F,
) -> Option<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(secs)).ok()
}

// ---------------------------------------------------------------------------------------------
// H5: crafted / corrupt images never panic, hang, over-allocate or touch metadata
// ---------------------------------------------------------------------------------------------

/// Mount `dev` on another thread; a hang or panic fails the test. Returns the error and how long
/// it took, and asserts the mount did not modify the first blocks of the image.
fn mount_must_fail_fast(dev: &Arc<BlockDevice>, what: &str) -> FsError {
    let before = dev.read_blocks(0, 2).unwrap().to_vec();
    let d = dev.clone();
    let t = Instant::now();
    let res = run_with_timeout(10, move || {
        GranFs::mount(d, MountOptions::default()).map(|_| ())
    });
    let elapsed = t.elapsed();
    let res = res.unwrap_or_else(|| panic!("{what}: mount hung (>10s)"));
    let err = res.expect_err(&format!("{what}: crafted image mounted"));
    assert!(elapsed < Duration::from_secs(1), "{what}: took {elapsed:?}");
    assert!(
        matches!(err, FsError::Corrupt(_)),
        "{what}: expected a clean Corrupt error, got {err:?}"
    );
    assert_eq!(
        dev.read_blocks(0, 2).unwrap().to_vec(),
        before,
        "{what}: mount touched the superblocks"
    );
    err
}

fn write_sb(dev: &BlockDevice, sb: &Superblock) {
    let b = sb.encode();
    dev.write_blocks(0, &b).unwrap();
    dev.write_blocks(1, &b).unwrap();
    dev.fdatasync().unwrap();
}

fn fresh_sb(dev: &BlockDevice) -> Superblock {
    GranFs::read_superblock(dev).unwrap()
}

#[test]
fn h5_superblock_geometry_is_validated() {
    #[allow(clippy::type_complexity)]
    let cases: Vec<(&str, Box<dyn Fn(&mut Superblock)>)> = vec![
        (
            "wal_block_count = 2^36",
            Box::new(|s| s.wal_block_count = 1 << 36),
        ),
        ("wal_block_count = 0", Box::new(|s| s.wal_block_count = 0)),
        (
            "checkpoint_a_bytes = 2^40",
            Box::new(|s| s.checkpoint_a_bytes = 1 << 40),
        ),
        (
            "checkpoint_b_bytes = 2^40",
            Box::new(|s| s.checkpoint_b_bytes = 1 << 40),
        ),
        (
            "checkpoint_max_blocks = 2^40",
            Box::new(|s| s.checkpoint_max_blocks = 1 << 40),
        ),
        (
            "total_blocks beyond device",
            Box::new(|s| s.total_blocks += 1_000_000),
        ),
        (
            "data_start inside wal",
            Box::new(|s| s.data_start_block = s.wal_start_block + 4),
        ),
        (
            "data_start beyond total",
            Box::new(|s| s.data_start_block = s.total_blocks),
        ),
        (
            "wal overlaps checkpoint A",
            Box::new(|s| s.checkpoint_a_block = s.wal_start_block + 1),
        ),
        (
            "wal over the superblocks",
            Box::new(|s| s.wal_start_block = 0),
        ),
        (
            "wal_start overflow",
            Box::new(|s| s.wal_start_block = u64::MAX - 3),
        ),
        (
            "active_checkpoint = 7",
            Box::new(|s| s.active_checkpoint = 7),
        ),
        ("num_alloc_groups = 0", Box::new(|s| s.num_alloc_groups = 0)),
    ];
    for (what, mutate) in cases {
        let (_img, dev) = new_dev("h5sb", 64, 1, CompressionMode::Off, 4);
        let mut sb = fresh_sb(&dev);
        mutate(&mut sb);
        sb.generation += 1;
        write_sb(&dev, &sb);
        mount_must_fail_fast(&dev, what);
    }
}

/// Build a checkpoint slot by hand (valid CRCs everywhere) and point the superblock at it.
fn forge_checkpoint(dev: &BlockDevice, raw_len_hdr: u64, comp: &[u8], comp_len_hdr: u64) {
    forge_checkpoint_gen(dev, raw_len_hdr, comp, comp_len_hdr, 0)
}

/// Like `forge_checkpoint`, but the header's generation is off by `gen_skew` from the superblock's.
fn forge_checkpoint_gen(
    dev: &BlockDevice,
    raw_len_hdr: u64,
    comp: &[u8],
    comp_len_hdr: u64,
    gen_skew: u64,
) {
    let mut sb = fresh_sb(dev);
    let blk = sb.inactive_checkpoint_block();
    sb.generation += 1;
    let mut buf = vec![0u8; 4096];
    buf[0..4].copy_from_slice(b"GCKP");
    buf[4..8].copy_from_slice(&crc32c::crc32c(comp).to_le_bytes());
    buf[8..16].copy_from_slice(&(sb.generation + gen_skew).to_le_bytes());
    buf[16..24].copy_from_slice(&raw_len_hdr.to_le_bytes());
    buf[24..32].copy_from_slice(&comp_len_hdr.to_le_bytes());
    buf[32..32 + comp.len()].copy_from_slice(comp);
    dev.write_blocks(blk, &buf).unwrap();
    if sb.active_checkpoint == 0 {
        sb.active_checkpoint = 1;
        sb.checkpoint_b_bytes = 4096;
    } else {
        sb.active_checkpoint = 0;
        sb.checkpoint_a_bytes = 4096;
    }
    write_sb(dev, &sb);
}

#[test]
fn h5_checkpoint_length_fields_are_bounded() {
    // uncompressed_len = 2^44 with a perfectly valid tiny payload
    {
        let (_img, dev) = new_dev("h5cp1", 64, 1, CompressionMode::Off, 4);
        let comp = lz4_flex::block::compress(&[0u8; 16]);
        forge_checkpoint(&dev, 1 << 44, &comp, comp.len() as u64);
        mount_must_fail_fast(&dev, "uncompressed_len = 2^44");
    }
    // compressed_len near u64::MAX (the old `HEADER + len` addition overflowed)
    {
        let (_img, dev) = new_dev("h5cp2", 64, 1, CompressionMode::Off, 4);
        forge_checkpoint(&dev, 16, &[], u64::MAX - 8);
        mount_must_fail_fast(&dev, "compressed_len = u64::MAX - 8");
    }
    // inode_count = 0xFFFFFFFF with an otherwise tiny payload
    {
        let (_img, dev) = new_dev("h5cp3", 64, 1, CompressionMode::Off, 4);
        let mut raw = Vec::new();
        raw.extend(2u64.to_le_bytes());
        raw.extend(0xFFFF_FFFFu32.to_le_bytes());
        let comp = lz4_flex::block::compress(&raw);
        forge_checkpoint(&dev, raw.len() as u64, &comp, comp.len() as u64);
        mount_must_fail_fast(&dev, "inode_count = 0xFFFFFFFF");
    }
    // a well-formed checkpoint that does not belong to this superblock generation (stale slot)
    {
        let (_img, dev) = new_dev("h5cp5", 64, 1, CompressionMode::Off, 4);
        let mut raw = Vec::new();
        raw.extend(2u64.to_le_bytes());
        raw.extend(0u32.to_le_bytes());
        raw.extend(0u32.to_le_bytes());
        let comp = lz4_flex::block::compress(&raw);
        forge_checkpoint_gen(&dev, raw.len() as u64, &comp, comp.len() as u64, 3);
        mount_must_fail_fast(&dev, "checkpoint generation mismatch");
    }
    // expansion factor beyond what LZ4 can produce
    {
        let (_img, dev) = new_dev("h5cp4", 64, 1, CompressionMode::Off, 4);
        let comp = lz4_flex::block::compress(&[0u8; 16]);
        forge_checkpoint(&dev, 1 << 29, &comp, comp.len() as u64);
        mount_must_fail_fast(&dev, "implausible expansion ratio");
    }
}

fn file_inode(ino: u64, e: Extent) -> Inode {
    let mut i = Inode::new_regular(ino, 0o644, 0, 0, 1);
    let mut m = BTreeMap::new();
    m.insert(e.logical_offset, e);
    i.kind = InodeKind::Regular(FileContent::Extents(m));
    i.size = 4096;
    i
}

fn ext(phys_block: u64, phys_blocks: u32, compressed: bool, stored_len: u32) -> Extent {
    Extent {
        logical_offset: 0,
        logical_len: 4096 * phys_blocks.min(256),
        phys_block,
        phys_blocks,
        stored_len,
        compressed,
        extent_checksum: 0,
        block_crcs: Vec::new(),
    }
}

/// Image whose checkpoint holds `/f` with the given extent.
fn image_with_extent(name: &str, make: impl Fn(&Superblock) -> Extent) -> (Img, Arc<BlockDevice>) {
    let (img, dev) = new_dev(name, 64, 1, CompressionMode::Off, 16);
    let mut sb = fresh_sb(&dev);
    let mut root = Inode::new_dir(1, 1, 0o755, 0, 0, 1);
    if let InodeKind::Directory(d) = &mut root.kind {
        d.insert(b"f", 2);
    }
    let f = file_inode(2, make(&sb));
    let epoch = sb.wal_epoch;
    write_checkpoint(
        &dev,
        &mut sb,
        &CheckpointData {
            next_ino: 3,
            inodes: vec![root, f],
            snapshots: vec![],
        },
        0,
        epoch,
    )
    .unwrap();
    (img, dev)
}

#[test]
fn h5_extents_outside_the_data_area_are_rejected_without_hanging() {
    // extent reaching past the end of the device (used to spin forever in the allocator)
    for blocks in [17_000u32, 100_000_000, u32::MAX] {
        let (_i, dev) =
            image_with_extent("h5e1", |sb| ext(sb.data_start_block, blocks, false, 4096));
        mount_must_fail_fast(&dev, &format!("extent of {blocks} blocks past device end"));
    }
    // starts before the data area: inside the WAL / checkpoint region
    let (_i, dev) = image_with_extent("h5e2", |sb| ext(sb.wal_start_block + 3, 2, false, 8192));
    mount_must_fail_fast(&dev, "extent inside the WAL");
    // block number so large that block * 4096 would wrap around
    let (_i, dev) = image_with_extent("h5e3", |_| ext(1 << 52, 1, false, 4096));
    mount_must_fail_fast(
        &dev,
        "extent at block 2^52 (offset multiplication overflow)",
    );
    let (_i, dev) = image_with_extent("h5e4", |_| ext(u64::MAX - 1, 4, false, 4096));
    mount_must_fail_fast(&dev, "extent whose end overflows u64");
}

#[test]
fn h5_extent_at_block_zero_cannot_steal_the_superblock() {
    let (_i, dev) = image_with_extent("h5e5", |_| ext(0, 2, false, 8192));
    let before = dev.read_blocks(0, 2).unwrap().to_vec();
    mount_must_fail_fast(&dev, "extent at block 0");
    assert_eq!(dev.read_blocks(0, 2).unwrap().to_vec(), before);
    // and a fresh mount of a healthy copy never hands those blocks out
    let (_i2, dev2) = new_dev("h5e5b", 64, 1, CompressionMode::Off, 16);
    let fs = GranFs::mount(dev2.clone(), MountOptions::default()).unwrap();
    let f = fs.create_file(ROOT_INO, b"x", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &vec![0xEEu8; 1 << 20]).unwrap();
    let sb0 = dev2.read_blocks(0, 1).unwrap();
    assert_eq!(&sb0[..8], b"GRANFS01");
}

#[test]
fn h5_inconsistent_extent_sizes_are_rejected() {
    // compressed extent claiming more stored bytes than it has blocks (old: slice-OOB panic on read)
    let (_i, dev) = image_with_extent("h5s1", |sb| ext(sb.data_start_block, 1, true, 1 << 20));
    mount_must_fail_fast(&dev, "stored_len > physical size");
    // logical_len larger than the physical blocks
    let (_i, dev) = image_with_extent("h5s2", |sb| {
        let mut e = ext(sb.data_start_block, 1, false, 4096);
        e.logical_len = 1 << 20;
        e
    });
    mount_must_fail_fast(&dev, "logical_len > physical size");
    // empty extent
    let (_i, dev) = image_with_extent("h5s3", |sb| ext(sb.data_start_block, 0, false, 0));
    mount_must_fail_fast(&dev, "zero-block extent");
    // compressed logical length beyond the 1 MiB cap (decompression bomb)
    let (_i, dev) = image_with_extent("h5s4", |sb| {
        let mut e = ext(sb.data_start_block, 4, true, 4096);
        e.logical_len = 64 << 20;
        e
    });
    mount_must_fail_fast(&dev, "compressed extent claiming 64 MiB");
}

#[test]
fn h5_decompression_output_is_exactly_the_expected_size() {
    // A payload that expands to far more than the extent allows is refused, not allocated.
    let bomb = lz4_flex::block::compress(&vec![0u8; 8 << 20]);
    assert!(bomb.len() < 100_000);
    assert!(decompress_extent(&bomb, 4096).is_err());
    // A payload shorter than the claimed logical length is corrupt too (no later slice panic).
    let small = lz4_flex::block::compress(&[7u8; 4096]);
    assert!(decompress_extent(&small, 8192).is_err());
    assert_eq!(decompress_extent(&small, 4096).unwrap(), vec![7u8; 4096]);
}

#[test]
fn h5_device_block_arithmetic_is_checked() {
    let (_img, dev) = new_dev("h5dev", 16, 1, CompressionMode::Off, 4);
    let before = dev.read_blocks(0, 1).unwrap().to_vec();
    // 2^52 * 4096 wraps to 0 in u64: must not silently read/write block 0
    for blk in [1u64 << 52, (1u64 << 52) + 1, u64::MAX / 4096 + 1, u64::MAX] {
        assert!(
            matches!(dev.read_blocks(blk, 1), Err(IoError::OutOfBounds { .. })),
            "read {blk}"
        );
        assert!(
            matches!(
                dev.write_blocks(blk, &[0xAAu8; 4096]),
                Err(IoError::OutOfBounds { .. })
            ),
            "write {blk}"
        );
    }
    // absurd counts fail before any allocation
    let t = Instant::now();
    assert!(dev.read_blocks(0, usize::MAX / 2).is_err());
    assert!(dev.read_blocks(0, 1 << 40).is_err());
    assert!(t.elapsed() < Duration::from_secs(1));
    assert_eq!(dev.read_blocks(0, 1).unwrap().to_vec(), before);
}

#[test]
fn h5_allocator_rejects_out_of_range_and_stays_fast_on_huge_runs() {
    // A 2^40-block "device": registering a gigantic valid extent must be O(runs), not O(blocks).
    let a = ExtentAllocator::new(1000, 1 << 40, 16);
    let t = Instant::now();
    a.register_existing_extent(5_000, 1 << 38).unwrap();
    a.register_existing_extent(5_000, 1 << 38).unwrap(); // shared
    assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
    assert_eq!(a.free_blocks(), (1u64 << 40) - 1000 - (1u64 << 38));

    // Out-of-range operations fail cleanly and change nothing.
    let free = a.free_blocks();
    for (blk, n) in [
        (0u64, 4u64),
        (999, 2),
        ((1u64 << 40) - 1, 2),
        (1 << 40, 1),
        (u64::MAX - 1, 8),
    ] {
        assert!(a.inc_ref(blk, n).is_err(), "inc_ref {blk}+{n}");
        assert!(a.register_existing_extent(blk, n).is_err());
        assert!(a.dec_ref(blk, n).is_err());
        assert!(a.dec_ref_deferred(blk, n, 1).is_err());
        assert!(!a.is_exclusive(blk, n));
    }
    assert_eq!(a.free_blocks(), free);
}

// ---------------------------------------------------------------------------------------------
// H6: one global lock order; directory moves can never form a cycle
// ---------------------------------------------------------------------------------------------

fn errno(r: Result<(), FsError>) -> i32 {
    r.expect_err("expected an error").to_errno()
}

#[test]
fn h6_rename_into_descendant_is_einval() {
    let v = vol("h6a", 16, 1);
    let fs = &v.fs;
    let a = fs.mkdir(ROOT_INO, b"a", 0o755, 0, 0).unwrap();
    let b = fs.mkdir(a.ino, b"b", 0o755, 0, 0).unwrap();
    let c = fs.mkdir(b.ino, b"c", 0o755, 0, 0).unwrap();
    assert_eq!(
        errno(fs.rename(ROOT_INO, b"a", b.ino, b"x", 0)),
        libc::EINVAL
    );
    assert_eq!(
        errno(fs.rename(ROOT_INO, b"a", c.ino, b"x", 0)),
        libc::EINVAL
    );
    // RENAME_EXCHANGE of a directory with something inside it is the same cycle
    assert_eq!(
        errno(fs.rename(ROOT_INO, b"a", b.ino, b"c", 2)),
        libc::EINVAL
    );
    // nothing moved
    let a2 = fs.lookup(ROOT_INO, b"a").unwrap();
    assert_eq!(a2.ino, a.ino);
    assert_eq!(fs.lookup(a.ino, b"b").unwrap().ino, b.ino);
    assert_eq!(fs.lookup(b.ino, b"c").unwrap().ino, c.ino);
    // a legal move still works, and then the old descendant relation is gone
    fs.rename(b.ino, b"c", ROOT_INO, b"c2", 0).unwrap();
    fs.rename(
        ROOT_INO,
        b"a",
        fs.lookup(ROOT_INO, b"c2").unwrap().ino,
        b"a",
        0,
    )
    .unwrap();
}

#[test]
fn h6_rename_directory_onto_itself_does_not_hang() {
    let v = vol("h6b", 16, 1);
    let fs = v.fs.clone();
    let a = fs.mkdir(ROOT_INO, b"a", 0o755, 0, 0).unwrap();
    let r = run_with_timeout(5, {
        let fs = fs.clone();
        move || {
            fs.rename(ROOT_INO, b"a", a.ino, b"x", 0)
                .map_err(|e| e.to_errno())
        }
    });
    assert_eq!(r.expect("rename(/a -> /a/x) hung"), Err(libc::EINVAL));
    // the filesystem is still fully usable afterwards (the old bug wedged every later mutation)
    let ok = run_with_timeout(5, move || {
        fs.create_file(ROOT_INO, b"after", 0o644, 0, 0).is_ok() && fs.checkpoint().is_ok()
    });
    assert_eq!(ok, Some(true));
}

#[test]
fn h6_concurrent_unlink_and_rename_over_never_deadlock() {
    // ino(child) < ino(dir): the old unlink locked child->parent while rename locked parent->child.
    let v = vol("h6c", 32, 2);
    let fs = &v.fs;
    let trials = 300;
    let mut dirs = Vec::new();
    for i in 0..trials {
        fs.create_file(ROOT_INO, format!("f{i}").as_bytes(), 0o644, 0, 0)
            .unwrap();
    }
    for i in 0..trials {
        let d = fs
            .mkdir(ROOT_INO, format!("d{i}").as_bytes(), 0o755, 0, 0)
            .unwrap();
        dirs.push(d.ino);
        fs.rename(ROOT_INO, format!("f{i}").as_bytes(), d.ino, b"f", 0)
            .unwrap();
        fs.create_file(ROOT_INO, format!("g{i}").as_bytes(), 0o644, 0, 0)
            .unwrap();
    }
    for (i, &d) in dirs.iter().enumerate() {
        let bar = Arc::new(Barrier::new(2));
        let (tx, rx) = mpsc::channel();
        let (fa, ba, txa) = (fs.clone(), bar.clone(), tx.clone());
        std::thread::spawn(move || {
            ba.wait();
            let _ = fa.unlink(d, b"f");
            let _ = txa.send(());
        });
        let (fb, bb, txb) = (fs.clone(), bar.clone(), tx.clone());
        let g = format!("g{i}");
        std::thread::spawn(move || {
            bb.wait();
            let _ = fb.rename(ROOT_INO, g.as_bytes(), d, b"f", 0);
            let _ = txb.send(());
        });
        for _ in 0..2 {
            rx.recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("deadlock on trial {i}"));
        }
    }
}

#[test]
fn h6_concurrent_directory_moves_never_create_a_cycle() {
    let v = vol("h6d", 16, 2);
    let fs = v.fs.clone();
    let a = fs.mkdir(ROOT_INO, b"a", 0o755, 0, 0).unwrap();
    let b = fs.mkdir(ROOT_INO, b"b", 0o755, 0, 0).unwrap();
    let (ai, bi) = (a.ino, b.ino);
    let t1 = {
        let fs = fs.clone();
        std::thread::spawn(move || {
            for _ in 0..600 {
                let _ = fs.rename(ROOT_INO, b"a", bi, b"a", 0);
                let _ = fs.rename(bi, b"a", ROOT_INO, b"a", 0);
            }
        })
    };
    let t2 = {
        let fs = fs.clone();
        std::thread::spawn(move || {
            for _ in 0..600 {
                let _ = fs.rename(ROOT_INO, b"b", ai, b"b", 0);
                let _ = fs.rename(ai, b"b", ROOT_INO, b"b", 0);
            }
        })
    };
    let done = run_with_timeout(60, move || {
        t1.join().unwrap();
        t2.join().unwrap();
    });
    assert!(done.is_some(), "directory moves deadlocked");
    // Both directories must still be reachable from the root (a cycle would detach them).
    let mut seen = vec![false; 2];
    let mut stack = vec![ROOT_INO];
    let mut visited = std::collections::HashSet::new();
    while let Some(d) = stack.pop() {
        assert!(visited.insert(d), "directory {d} reachable twice: cycle");
        for e in fs.readdir(d, 0, false, 1000).unwrap() {
            if e.name == b"." || e.name == b".." || e.d_type != libc::DT_DIR as u32 {
                continue;
            }
            if e.ino == ai {
                seen[0] = true;
            }
            if e.ino == bi {
                seen[1] = true;
            }
            stack.push(e.ino);
        }
    }
    assert!(
        seen[0] && seen[1],
        "a directory became unreachable (cycle created): {seen:?}"
    );
}

#[test]
fn h6_disjoint_lock_sets_cannot_still_create_a_cycle() {
    // Tree per trial:   pA/A/E        pC/C/B
    // T1 moves A under B, T2 moves C under E. The two moves lock disjoint inode sets (neither
    // touches the other's directories), yet together they would make A <-> C a cycle. Only a
    // global ancestry-check+move critical section prevents that.
    let v = vol("h6e", 32, 2);
    let fs = &v.fs;
    let mut both = 0;
    for t in 0..400 {
        let mk = |parent: u64, n: &str| fs.mkdir(parent, n.as_bytes(), 0o755, 0, 0).unwrap().ino;
        let (pa, pc) = (
            mk(ROOT_INO, &format!("pa{t}")),
            mk(ROOT_INO, &format!("pc{t}")),
        );
        let a = mk(pa, "A");
        let e = mk(a, "E");
        let c = mk(pc, "C");
        let b = mk(c, "B");
        let bar = Arc::new(Barrier::new(2));
        let (f1, b1) = (fs.clone(), bar.clone());
        let t1 = std::thread::spawn(move || {
            b1.wait();
            f1.rename(pa, b"A", b, b"A", 0)
        });
        let (f2, b2) = (fs.clone(), bar.clone());
        let t2 = std::thread::spawn(move || {
            b2.wait();
            f2.rename(pc, b"C", e, b"C", 0)
        });
        let (r1, r2) = (t1.join().unwrap(), t2.join().unwrap());
        if r1.is_ok() && r2.is_ok() {
            both += 1;
        }
    }
    assert_eq!(both, 0, "{both} trials created a directory cycle");
}

// ---------------------------------------------------------------------------------------------
// H7: open-unlinked files, lookup counts, orphan reaping, write-vs-unlink
// ---------------------------------------------------------------------------------------------

#[test]
fn h7_open_unlinked_file_stays_fully_usable_until_release() {
    let v = vol("h7a", 16, 1);
    let fs = &v.fs;
    fs.checkpoint().unwrap();
    let baseline = fs.statfs().bfree;
    let f = fs.create_file(ROOT_INO, b"victim", 0o644, 0, 0).unwrap();
    let data = pattern(65536, 4);
    fs.write(f.ino, 0, &data).unwrap();
    fs.open_inode(f.ino).unwrap();
    fs.unlink(ROOT_INO, b"victim").unwrap();

    // the name is gone, the file is not
    assert!(matches!(
        fs.lookup(ROOT_INO, b"victim"),
        Err(FsError::NotFound)
    ));
    let a = fs.getattr(f.ino).unwrap();
    assert_eq!((a.nlink, a.size), (0, 65536));
    assert_eq!(fs.read(f.ino, 0, 65536).unwrap(), data);
    fs.write(f.ino, 65536, b"appended after unlink").unwrap();
    assert_eq!(fs.getattr(f.ino).unwrap().size, 65536 + 21);
    fs.setattr(
        f.ino,
        SetAttrReq {
            size: Some(8192),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fs.read(f.ino, 0, 65536).unwrap(), &data[..8192]);
    fs.fsync(f.ino).unwrap();
    assert!(
        fs.statfs().bfree < baseline,
        "blocks must stay allocated while the file is open"
    );

    // last close destroys it and gives every block back
    fs.release_inode(f.ino).unwrap();
    assert!(matches!(fs.getattr(f.ino), Err(FsError::NotFound)));
    assert!(matches!(fs.read(f.ino, 0, 10), Err(FsError::NotFound)));
    fs.fsync(f.ino).unwrap();
    assert_eq!(
        fs.statfs().bfree,
        baseline,
        "blocks leaked after the last release"
    );
    assert_eq!(fs.statfs().files, 1);
}

#[test]
fn h7_lookup_counts_keep_the_inode_until_forget_and_never_underflow() {
    let v = vol("h7b", 16, 1);
    let fs = &v.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &pattern(8192, 1)).unwrap();
    fs.pin_lookup(f.ino, 3); // kernel saw it three times
    fs.unlink(ROOT_INO, b"f").unwrap();
    assert_eq!(fs.getattr(f.ino).unwrap().nlink, 0);
    fs.forget(f.ino, 2).unwrap();
    assert!(fs.getattr(f.ino).is_ok(), "still one reference");
    fs.forget(f.ino, 1).unwrap();
    assert!(matches!(fs.getattr(f.ino), Err(FsError::NotFound)));
    // extra / bogus forgets are harmless
    fs.forget(f.ino, 5).unwrap();
    fs.forget(999_999, 1).unwrap();
    let g = fs.create_file(ROOT_INO, b"g", 0o644, 0, 0).unwrap();
    fs.forget(g.ino, 100).unwrap(); // pinned count was 0: must not underflow or destroy a linked file
    assert!(fs.getattr(g.ino).is_ok());
}

#[test]
fn h7_rename_over_and_rmdir_keep_pinned_inodes_alive() {
    let v = vol("h7c", 16, 1);
    let fs = &v.fs;
    let a = fs.create_file(ROOT_INO, b"a", 0o644, 0, 0).unwrap();
    let b = fs.create_file(ROOT_INO, b"b", 0o644, 0, 0).unwrap();
    fs.write(b.ino, 0, b"old b").unwrap();
    fs.open_inode(b.ino).unwrap();
    fs.rename(ROOT_INO, b"a", ROOT_INO, b"b", 0).unwrap(); // replaces b, which is still open
    assert_eq!(fs.lookup(ROOT_INO, b"b").unwrap().ino, a.ino);
    assert_eq!(fs.read(b.ino, 0, 16).unwrap(), b"old b");
    fs.release_inode(b.ino).unwrap();
    assert!(matches!(fs.getattr(b.ino), Err(FsError::NotFound)));

    let d = fs.mkdir(ROOT_INO, b"d", 0o755, 0, 0).unwrap();
    fs.pin_lookup(d.ino, 1);
    fs.rmdir(ROOT_INO, b"d").unwrap();
    assert!(matches!(fs.lookup(ROOT_INO, b"d"), Err(FsError::NotFound)));
    assert_eq!(fs.getattr(d.ino).unwrap().nlink, 0);
    fs.forget(d.ino, 1).unwrap();
    assert!(matches!(fs.getattr(d.ino), Err(FsError::NotFound)));
}

#[test]
fn h7_crash_reaps_tmpfile_and_open_unlinked_inodes_without_leaking_blocks() {
    let v = vol("h7d", 16, 1);
    v.fs.checkpoint().unwrap();
    let baseline = v.fs.statfs().bfree;
    // an O_TMPFILE with data
    let t = v.fs.tmpfile(0o600, 0, 0).unwrap();
    v.fs.write(t.ino, 0, &pattern(100_000, 9)).unwrap();
    // an open file that was unlinked
    let f = v.fs.create_file(ROOT_INO, b"gone", 0o644, 0, 0).unwrap();
    v.fs.write(f.ino, 0, &pattern(50_000, 3)).unwrap();
    v.fs.open_inode(f.ino).unwrap();
    v.fs.unlink(ROOT_INO, b"gone").unwrap();
    // a normal file that must survive
    let keep = v.fs.create_file(ROOT_INO, b"keep", 0o644, 0, 0).unwrap();
    v.fs.write(keep.ino, 0, b"survivor").unwrap();
    v.fs.fsync(keep.ino).unwrap();
    let with_keep = baseline; // `keep` is inline: no data blocks

    let v = v.crash(); // power loss with both orphans still "open"
    assert_eq!(
        v.fs.stats
            .orphans_reaped
            .load(std::sync::atomic::Ordering::Relaxed),
        2
    );
    assert!(matches!(v.fs.getattr(t.ino), Err(FsError::NotFound)));
    assert!(matches!(v.fs.getattr(f.ino), Err(FsError::NotFound)));
    assert_eq!(
        v.fs.read(v.fs.lookup(ROOT_INO, b"keep").unwrap().ino, 0, 16)
            .unwrap(),
        b"survivor"
    );
    assert_eq!(
        v.fs.statfs().bfree,
        with_keep,
        "orphan blocks leaked across the crash"
    );

    // the cleanup itself is durable: another crash finds nothing left to do
    let v = v.crash();
    assert_eq!(
        v.fs.stats
            .orphans_reaped
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert_eq!(v.fs.statfs().bfree, with_keep);
    assert_eq!(v.fs.statfs().files, 2); // root + keep
    // and a clean unmount/mount cycle keeps it that way
    v.fs.unmount().unwrap();
    let fs2 = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();
    assert_eq!(fs2.statfs().bfree, with_keep);
}

#[test]
fn h7_clean_unmount_reclaims_remaining_orphans() {
    let v = vol("h7e", 16, 1);
    v.fs.checkpoint().unwrap();
    let baseline = v.fs.statfs().bfree;
    let t = v.fs.tmpfile(0o600, 0, 0).unwrap();
    v.fs.write(t.ino, 0, &pattern(70_000, 5)).unwrap();
    v.fs.open_inode(t.ino).unwrap();
    v.fs.unmount().unwrap();
    let fs2 = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();
    assert_eq!(
        fs2.stats
            .orphans_reaped
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "unmount should have reclaimed it"
    );
    assert_eq!(fs2.statfs().bfree, baseline);
    assert!(matches!(fs2.getattr(t.ino), Err(FsError::NotFound)));
}

#[test]
fn h7_fsck_does_not_reap_or_write() {
    let v = vol("h7f", 16, 1);
    let t = v.fs.tmpfile(0o600, 0, 0).unwrap();
    v.fs.write(t.ino, 0, &pattern(20_000, 5)).unwrap();
    v.fs.fsync(t.ino).unwrap();
    let Vol { _img, dev, fs } = v;
    drop(fs);
    let snapshot_before: Vec<u8> = dev.read_blocks(0, 4096).unwrap().to_vec();
    let rep = GranFs::fsck(dev.clone(), true).unwrap();
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    assert_eq!(
        dev.read_blocks(0, 4096).unwrap().to_vec(),
        snapshot_before,
        "fsck modified the image"
    );
}

#[test]
fn h7_concurrent_write_and_unlink_leak_no_blocks() {
    let v = vol("h7g", 64, 4);
    let fs = &v.fs;
    fs.checkpoint().unwrap();
    let baseline = fs.statfs().bfree;
    let iters = 400;
    for i in 0..iters {
        let name = format!("w{i}");
        let f = fs
            .create_file(ROOT_INO, name.as_bytes(), 0o644, 0, 0)
            .unwrap();
        let bar = Arc::new(Barrier::new(2));
        let (fw, bw, ino) = (fs.clone(), bar.clone(), f.ino);
        let w = std::thread::spawn(move || {
            bw.wait();
            for k in 0..3 {
                let _ = fw.write(ino, k * (256 << 10), &vec![0x5Au8; 256 << 10]);
            }
        });
        let (fu, bu) = (fs.clone(), bar.clone());
        let u = std::thread::spawn(move || {
            bu.wait();
            let _ = fu.unlink(ROOT_INO, name.as_bytes());
        });
        w.join().unwrap();
        u.join().unwrap();
    }
    fs.fsync(1).unwrap();
    fs.checkpoint().unwrap();
    assert_eq!(
        fs.statfs().bfree,
        baseline,
        "extents leaked by write racing unlink"
    );
    assert_eq!(fs.statfs().files, 1);
}

#[test]
fn h7_concurrent_write_unlink_and_final_release_reclaim_everything() {
    let v = vol("h7h", 64, 4);
    let fs = &v.fs;
    fs.checkpoint().unwrap();
    let baseline = fs.statfs().bfree;
    for i in 0..150 {
        let name = format!("o{i}");
        let f = fs
            .create_file(ROOT_INO, name.as_bytes(), 0o644, 0, 0)
            .unwrap();
        fs.open_inode(f.ino).unwrap();
        let bar = Arc::new(Barrier::new(3));
        let mut hs = Vec::new();
        for t in 0..2u64 {
            let (fw, bw, ino) = (fs.clone(), bar.clone(), f.ino);
            hs.push(std::thread::spawn(move || {
                bw.wait();
                for k in 0..3 {
                    let _ = fw.write(ino, (t * 3 + k) * (128 << 10), &vec![0x77u8; 128 << 10]);
                }
            }));
        }
        let (fu, bu) = (fs.clone(), bar.clone());
        hs.push(std::thread::spawn(move || {
            bu.wait();
            let _ = fu.unlink(ROOT_INO, name.as_bytes());
        }));
        for h in hs {
            h.join().unwrap();
        }
        assert!(fs.getattr(f.ino).is_ok(), "open file vanished");
        fs.release_inode(f.ino).unwrap();
        assert!(matches!(fs.getattr(f.ino), Err(FsError::NotFound)));
    }
    fs.fsync(1).unwrap();
    assert_eq!(fs.statfs().bfree, baseline);
}

// ---------------------------------------------------------------------------------------------
// M7: snapshot id space
// ---------------------------------------------------------------------------------------------

#[test]
fn m7_snapshot_ids_past_8192_do_not_collide() {
    let v = vol("m7a", 64, 4);
    let fs = &v.fs;
    fs.create_snapshot("s1").unwrap(); // id 1, taken on an empty tree
    let m = fs.create_file(ROOT_INO, b"marker", 0o644, 0, 0).unwrap();
    fs.write(m.ino, 0, b"only in later snapshots").unwrap();
    for i in 2..=8200 {
        fs.create_snapshot(&format!("s{i}")).unwrap();
    }
    let snaps = fs
        .lookup(fs.lookup(ROOT_INO, b".granfs").unwrap().ino, b"snapshots")
        .unwrap();
    let s1 = fs.lookup(snaps.ino, b"s1").unwrap();
    let s8193 = fs.lookup(snaps.ino, b"s8193").unwrap(); // 8193 & 0x1FFF == 1: collided with s1 before
    assert_ne!(s1.ino, s8193.ino, "snapshot 8193 aliases snapshot 1");
    assert!(
        fs.lookup(s1.ino, b"marker").is_err(),
        "s1 predates the marker file"
    );
    let marker = fs
        .lookup(s8193.ino, b"marker")
        .expect("s8193 must see the marker file");
    assert_eq!(
        fs.read(marker.ino, 0, 64).unwrap(),
        b"only in later snapshots"
    );
    // every snapshot root is distinct
    let mut roots = std::collections::HashSet::new();
    for i in [1, 2, 4096, 8191, 8192, 8193, 8194, 8200] {
        let r = fs.lookup(snaps.ino, format!("s{i}").as_bytes()).unwrap();
        assert!(
            roots.insert(r.ino),
            "s{i} collides with an earlier snapshot"
        );
    }
}

#[test]
fn m7_snapshot_id_space_is_capped_not_wrapped() {
    let v = vol("m7b", 16, 1);
    let fs = &v.fs;
    fs.create_snapshot("first").unwrap();
    fs.debug_set_next_snapshot_id(MAX_SNAPSHOT_ID);
    let id = fs.create_snapshot("last").unwrap();
    assert_eq!(id, MAX_SNAPSHOT_ID);
    let r = fs.create_snapshot("one-too-many");
    assert!(matches!(r, Err(FsError::NoSpace)), "{r:?}");
    assert!(matches!(
        fs.create_snapshot("another"),
        Err(FsError::NoSpace)
    ));
    assert_eq!(fs.list_snapshots().len(), 2);
    // the two existing snapshots still resolve to different trees
    let snaps = fs
        .lookup(fs.lookup(ROOT_INO, b".granfs").unwrap().ino, b"snapshots")
        .unwrap();
    assert_ne!(
        fs.lookup(snaps.ino, b"first").unwrap().ino,
        fs.lookup(snaps.ino, b"last").unwrap().ino
    );
    // inode numbers beyond what a snapshot view can encode are never handed out
    #[allow(clippy::assertions_on_constants)]
    const _: () = assert!(MAX_REAL_INO < (1u64 << 60));
    fs.debug_set_next_inode(MAX_REAL_INO);
    let last = fs
        .create_file(ROOT_INO, b"last-inode", 0o644, 0, 0)
        .unwrap();
    assert_eq!(last.ino, MAX_REAL_INO);
    let r = fs.create_file(ROOT_INO, b"too-many-inodes", 0o644, 0, 0);
    assert!(matches!(r, Err(FsError::NoSpace)), "{r:?}");
    assert!(matches!(
        fs.mkdir(ROOT_INO, b"d", 0o755, 0, 0),
        Err(FsError::NoSpace)
    ));
}

// WAL records that carry identifiers the volume cannot represent are refused at replay time
// instead of overflowing (`ino + 1`) or installing an unaddressable inode / snapshot.
#[test]
fn h5_wal_record_with_out_of_range_ids_is_rejected() {
    use granfs_core::format::{BLOCK_SIZE_USIZE, BinWriter};
    use granfs_core::wal::{WAL_FRAME_HEADER_LEN, WalRecord, build_frame, parse_frame_header};

    for (what, rec) in [
        (
            "CreateInode with ino = u64::MAX",
            WalRecord::CreateInode {
                inode: Inode::new_regular(u64::MAX, 0o644, 0, 0, 1),
            },
        ),
        (
            "CreateInode with ino = 2^40",
            WalRecord::CreateInode {
                inode: Inode::new_regular(MAX_REAL_INO + 1, 0o644, 0, 0, 1),
            },
        ),
        (
            "CreateSnapshot with id = u64::MAX",
            WalRecord::CreateSnapshot {
                id: u64::MAX,
                name: "x".into(),
                created_at: Default::default(),
            },
        ),
    ] {
        let v = vol("h5wal", 16, 0);
        let f = v.fs.create_file(ROOT_INO, b"legit", 0o644, 0, 0).unwrap();
        v.fs.fsync(f.ino).unwrap();
        let Vol { _img, dev, fs } = v;
        let sb = fs.superblock();
        drop(fs);
        // find the newest real frame and chain a hostile one onto it (correct uuid/epoch/prev_seq)
        let raw = dev
            .read_blocks(sb.wal_start_block, sb.wal_block_count as usize)
            .unwrap();
        let (mut best, mut at) = (None, 0usize);
        let mut i = 0usize;
        while i < sb.wal_block_count as usize {
            match parse_frame_header(
                &raw[i * BLOCK_SIZE_USIZE..i * BLOCK_SIZE_USIZE + WAL_FRAME_HEADER_LEN],
            ) {
                Some(h) if h.uuid == sb.uuid => {
                    if best.is_none_or(|b: granfs_core::wal::FrameHeader| h.batch_seq > b.batch_seq)
                    {
                        best = Some(h);
                        at = i;
                    }
                    i += h.frame_blocks as usize;
                }
                _ => i += 1,
            }
        }
        let newest = best.expect("a frame");
        let mut w = BinWriter::with_capacity(256);
        rec.encode(&mut w);
        let mut payload = (w.as_slice().len() as u32).to_le_bytes().to_vec();
        payload.extend_from_slice(w.as_slice());
        let frame = build_frame(
            &sb.uuid,
            newest.epoch,
            newest.batch_seq,
            newest.batch_seq + 1,
            &payload,
        );
        dev.write_blocks(
            sb.wal_start_block + (at as u64 + newest.frame_blocks as u64),
            &frame,
        )
        .unwrap();
        dev.fdatasync().unwrap();
        mount_must_fail_fast(&dev, what);
        drop(_img);
    }
}

#[test]
fn h1_out_of_order_deferred_free_reaps_accurately_under_contention() {
    let alloc = Arc::new(ExtentAllocator::new(100, 1100, 8));
    let initial_free = alloc.free_blocks();

    // Queue out-of-order sequences across multiple AGs and verify monotonic reaping.
    let mut blks = Vec::new();
    for hint in 0u64..64 {
        blks.push(alloc.alloc_contiguous(hint, 1).unwrap());
    }
    let seqs = [50u64, 10, 80, 20, 100, 5, 65, 30];
    for (i, &b) in blks.iter().enumerate() {
        alloc.dec_ref_deferred(b, 1, seqs[i % seqs.len()]).unwrap();
    }
    assert_eq!(alloc.deferred_blocks(), 64);
    assert!(alloc.release_deferred(4).is_empty());

    let r1 = alloc.release_deferred(20);
    assert_eq!(r1.len(), 24); // seqs {5, 10, 20} -> 3 * 8 = 24 blocks
    assert_eq!(alloc.deferred_blocks(), 40);

    // Concurrent out-of-order defers and reaps must never lose blocks or leak deferred_blocks.
    let barrier = Arc::new(Barrier::new(5));
    let mut handles = Vec::new();
    for t in 0..4u64 {
        let a = Arc::clone(&alloc);
        let br = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            br.wait();
            for step in 0..200u64 {
                if let Ok(b) = a.alloc_contiguous(t + step, 1) {
                    let seq = 200 + ((step * 37 + t) % 50);
                    a.dec_ref_deferred(b, 1, seq).unwrap();
                }
            }
        }));
    }
    barrier.wait();
    for seq_probe in [50u64, 100, 210, 230, 245] {
        let _ = alloc.release_deferred(seq_probe);
        std::thread::yield_now();
    }
    for h in handles {
        h.join().unwrap();
    }
    let _ = alloc.release_deferred(u64::MAX);
    assert_eq!(alloc.deferred_blocks(), 0);
    assert_eq!(alloc.free_blocks(), initial_free);
}

#[test]
fn h2_parallel_aligned_cow_writes_and_concurrent_truncates_preserve_integrity() {
    let v = vol("p_cow", 32, 4);
    let attr = v.fs.create_file(ROOT_INO, b"hot.bin", 0o644, 0, 0).unwrap();
    let ino = attr.ino;
    let init_buf = vec![0xA5u8; 256 * 1024];
    v.fs.write(ino, 0, &init_buf).unwrap();
    v.fs.fsync(ino).unwrap();

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(6));
    let mut handles = Vec::new();

    // 4 concurrent aligned CoW writers across overlapping 4 KiB blocks.
    for w_id in 0..4u8 {
        let fs = Arc::clone(&v.fs);
        let br = Arc::clone(&barrier);
        let st = Arc::clone(&stop);
        handles.push(std::thread::spawn(move || {
            br.wait();
            let buf = vec![w_id.wrapping_add(1); 4096];
            for step in 0..300usize {
                if st.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let off = ((step * 13 + w_id as usize) % 64) as u64 * 4096;
                fs.write(ino, off, &buf).unwrap();
            }
        }));
    }

    // 1 concurrent reader validating zero torn CRC errors or torn half-block states.
    {
        let fs = Arc::clone(&v.fs);
        let br = Arc::clone(&barrier);
        let st = Arc::clone(&stop);
        handles.push(std::thread::spawn(move || {
            br.wait();
            while !st.load(std::sync::atomic::Ordering::Relaxed) {
                let off = 4096u64 * 3;
                let data = fs.read(ino, off, 4096).unwrap();
                if data.len() == 4096 {
                    let first = data[0];
                    assert!(
                        data.iter().all(|&b| b == first),
                        "observed mixed bytes inside a single 4 KiB block"
                    );
                }
            }
        }));
    }

    // Main thread briefly races a truncate-to-inline + re-extend to exercise fallback path.
    barrier.wait();
    std::thread::sleep(Duration::from_millis(10));
    v.fs.setattr(
        ino,
        SetAttrReq {
            size: Some(512),
            ..Default::default()
        },
    )
    .unwrap();
    v.fs.write(ino, 0, &vec![0x5Au8; 16384]).unwrap();
    stop.store(true, std::sync::atomic::Ordering::Release);

    for h in handles {
        if let Err(e) = h.join() {
            std::panic::resume_unwind(e);
        }
    }

    v.fs.unmount().unwrap();
    let Vol { _img, dev, fs } = v;
    drop(fs);
    let report = GranFs::fsck(dev, true).unwrap();
    assert!(report.errors.is_empty(), "fsck errors: {:?}", report.errors);
}
