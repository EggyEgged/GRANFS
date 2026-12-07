//! Phase-1 data-integrity / crash-safety regression tests (audit findings C1-C3, H1-H4, M1-M6, M8).
//!
//! Each test is named after the finding it guards (`c1_*`, `h2_*`, ...). A "crash" in these tests is
//! simulated by dropping the `GranFs` without calling `unmount()` and mounting the same device
//! again: everything that was only in memory (pending WAL records, deferred state) is lost exactly
//! as in a power cut, while everything already written to the image survives.

use granfs_core::format::{BLOCK_SIZE_USIZE, BinWriter};
use granfs_core::inode::Inode;
use granfs_core::wal::{
    WAL_FRAME_HEADER_LEN, WalManager, WalRecord, build_frame, parse_frame_header, recover_records,
};
use granfs_core::{
    ChecksumMode, CompressionMode, FsError, GranFs, MkfsOptions, MountOptions, ROOT_INO,
    SetAttrReq, SyncMode, Timestamp,
};
use granfs_io::{BlockDevice, IoTraceEvent};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier};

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

fn vol_opts(name: &str, mb: u64, wal_mb: u64, comp: CompressionMode, groups: u32) -> Vol {
    let path = std::env::temp_dir().join(format!("granfs_p1_{}_{}.img", name, std::process::id()));
    let img = Img(path.clone());
    let dev = BlockDevice::create_image(&path, mb * 1024 * 1024, true).expect("create image");
    GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "P1".into(),
            wal_mb,
            compression: comp,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: groups,
        },
    )
    .expect("mkfs");
    let fs = GranFs::mount(dev.clone(), MountOptions::default()).expect("mount");
    Vol { _img: img, dev, fs }
}

fn vol(name: &str, mb: u64, wal_mb: u64, comp: CompressionMode) -> Vol {
    vol_opts(name, mb, wal_mb, comp, 4)
}

impl Vol {
    /// Simulated power loss: drop all in-memory state without unmounting, then mount again.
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

fn compressible(n: usize) -> Vec<u8> {
    (0..n).map(|i| b"ABCDEFGH"[(i / 512) % 8]).collect()
}

fn rnd(state: &mut u64, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            (*state >> 24) as u8
        })
        .collect()
}

fn exists(fs: &GranFs, name: &str) -> bool {
    fs.lookup(ROOT_INO, name.as_bytes()).is_ok()
}

// ---------------------------------------------------------------------------------------------
// C1: a failed WAL flush must never discard records, and fsync must stay truthful
// ---------------------------------------------------------------------------------------------

#[test]
fn c1_failed_wal_flush_keeps_records_and_fsync_keeps_failing() {
    let path = std::env::temp_dir().join(format!("granfs_p1_c1_{}.img", std::process::id()));
    let _img = Img(path.clone());
    let dev = BlockDevice::create_image(&path, 16 << 20, true).unwrap();
    let uuid = [7u8; 16];
    let (wal_start, wal_blocks) = (2u64, 128u64);
    let wal = WalManager::new(
        dev.clone(),
        uuid,
        1,
        wal_start,
        wal_blocks,
        0,
        0,
        Vec::new(),
        SyncMode::Strict,
    );

    let rec = WalRecord::SetXattr {
        ino: 1,
        name: b"user.x".to_vec(),
        value: vec![0xAB; 60_000],
        ctime: Timestamp::default(),
    };
    // Fill the ring with frames that no checkpoint covers.
    let mut last_ok = 0;
    let mut failing_seq = 0;
    for _ in 0..64 {
        let seq = wal.buffer(&rec);
        match wal.flush_batch(false) {
            Ok(()) => last_ok = seq,
            Err(FsError::NoSpace) => {
                failing_seq = seq;
                break;
            }
            Err(e) => panic!("unexpected {e}"),
        }
    }
    assert!(failing_seq > 0, "ring never filled up");

    // The record could not be written. fsync must fail -- and keep failing, not "succeed" the
    // second time because the record silently vanished from the staging buffer.
    assert!(wal.sync_to(failing_seq).is_err());
    assert!(
        wal.sync_to(failing_seq).is_err(),
        "second fsync reported success although the record was never written"
    );
    assert!(wal.durable_seq() < failing_seq);

    // Once a checkpoint reclaims ring space the very same record gets written and is recoverable.
    wal.mark_checkpointed(last_ok);
    wal.sync_to(failing_seq)
        .expect("sync after space was reclaimed");
    let rec_out = recover_records(&dev, &uuid, wal_start, wal_blocks, last_ok, 1).unwrap();
    assert_eq!(
        rec_out.records.len(),
        1,
        "the record that failed to flush was lost"
    );
    assert_eq!(rec_out.max_seq, failing_seq);
}

// ---------------------------------------------------------------------------------------------
// C2: checkpoint overflow is not silent; the WAL never wraps over un-checkpointed frames
// ---------------------------------------------------------------------------------------------

#[test]
fn c2_wal_ring_never_wraps_over_uncheckpointed_frames() {
    let path = std::env::temp_dir().join(format!("granfs_p1_c2w_{}.img", std::process::id()));
    let _img = Img(path.clone());
    let dev = BlockDevice::create_image(&path, 16 << 20, true).unwrap();
    let uuid = [9u8; 16];
    let (wal_start, wal_blocks) = (2u64, 128u64);
    let wal = WalManager::new(
        dev.clone(),
        uuid,
        1,
        wal_start,
        wal_blocks,
        0,
        0,
        Vec::new(),
        SyncMode::Strict,
    );
    let rec = WalRecord::SetXattr {
        ino: 1,
        name: b"user.x".to_vec(),
        value: vec![0xCD; 60_000],
        ctime: Timestamp::default(),
    };
    let mut written = 0;
    // Keep appending; once the ring is full the writer must be refused, not wrap.
    for _ in 0..40 {
        wal.buffer(&rec);
        match wal.flush_batch(true) {
            Ok(()) => written += 1,
            Err(FsError::NoSpace) => break,
            Err(e) => panic!("{e}"),
        }
    }
    assert!(
        written >= 4 && written < 40,
        "ring never reported full ({written})"
    );
    // Everything written before the refusal is still intact and replayable from the checkpoint head.
    let r = recover_records(&dev, &uuid, wal_start, wal_blocks, 0, 1).unwrap();
    assert_eq!(
        r.records.len(),
        written,
        "an un-checkpointed frame was overwritten"
    );
}

#[test]
fn c2_checkpoint_overflow_never_loses_acknowledged_data() {
    let v = vol("c2", 8, 0, CompressionMode::Off);
    let fs = v.fs.clone();
    let sb = fs.superblock();
    assert_eq!(sb.checkpoint_max_blocks, 256);

    // Incompressible 3.5 KiB inline files until a checkpoint no longer fits its 1 MiB slot.
    let mut st = 0x1234_5678_9abc_def1u64;
    let mut n = 0;
    loop {
        let f = fs
            .create_file(ROOT_INO, format!("big{n}").as_bytes(), 0o644, 0, 0)
            .unwrap();
        fs.write(f.ino, 0, &rnd(&mut st, 3584)).unwrap();
        n += 1;
        if n % 20 == 0 && fs.checkpoint().is_err() {
            break;
        }
        assert!(n < 2000, "checkpoint never overflowed");
    }
    // The failure is latched: the very next space-consuming mutation is refused up front.
    assert!(
        matches!(
            fs.create_file(ROOT_INO, b"refused", 0o644, 0, 0),
            Err(FsError::NoSpace)
        ),
        "mutation accepted although the last checkpoint failed"
    );
    assert!(!exists(&fs, "refused"));

    // From here on every acknowledged (create + fsync both Ok) file must survive a crash, and the
    // filesystem must say no instead of silently overwriting its own un-checkpointed WAL.
    let mut acked = Vec::new();
    let mut refused = 0;
    for i in 0..400 {
        let name = format!("late{i}");
        match fs.create_file(ROOT_INO, name.as_bytes(), 0o644, 0, 0) {
            Ok(f) => match fs.fsync(f.ino) {
                Ok(()) => acked.push(name),
                Err(_) => refused += 1,
            },
            Err(_) => refused += 1,
        }
    }
    assert!(refused > 0, "overflowing filesystem kept accepting writes");
    assert!(
        fs.unmount().is_err(),
        "unmount must report that the final checkpoint failed"
    );

    let v = v.crash();
    for name in &acked {
        assert!(exists(&v.fs, name), "acknowledged file {name} lost");
    }
    for i in 0..n {
        assert!(exists(&v.fs, &format!("big{i}")), "big{i} lost");
    }
}

// ---------------------------------------------------------------------------------------------
// C3: truncate / punch through LZ4-compressed extents must preserve the surviving data
// ---------------------------------------------------------------------------------------------

#[test]
fn c3_truncate_compressed_extent_preserves_prefix() {
    let v = vol("c3a", 32, 4, CompressionMode::AlwaysLz4);
    let fs = &v.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    let data = compressible(131072);
    fs.write(f.ino, 0, &data).unwrap();
    assert!(fs.stats.extents_compressed.load(Ordering::Relaxed) > 0);

    // aligned cut
    fs.setattr(
        f.ino,
        SetAttrReq {
            size: Some(65536),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fs.read(f.ino, 0, 65536).unwrap(), &data[..65536]);
    // unaligned cut inside a block, then re-extend: the tail must read as zeros
    fs.setattr(
        f.ino,
        SetAttrReq {
            size: Some(40000),
            ..Default::default()
        },
    )
    .unwrap();
    fs.setattr(
        f.ino,
        SetAttrReq {
            size: Some(70000),
            ..Default::default()
        },
    )
    .unwrap();
    let got = fs.read(f.ino, 0, 70000).unwrap();
    assert_eq!(&got[..40000], &data[..40000]);
    assert!(got[40000..].iter().all(|&b| b == 0));

    // and it must all survive a crash
    fs.fsync(f.ino).unwrap();
    let v = v.crash();
    let f2 = v.fs.lookup(ROOT_INO, b"f").unwrap();
    let got = v.fs.read(f2.ino, 0, 70000).unwrap();
    assert_eq!(&got[..40000], &data[..40000]);
}

#[test]
fn c3_punch_hole_in_compressed_extent_preserves_neighbours() {
    let v = vol("c3b", 32, 4, CompressionMode::AlwaysLz4);
    let fs = &v.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    let data = compressible(131072);
    fs.write(f.ino, 0, &data).unwrap();
    fs.fallocate(
        f.ino,
        libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
        65536,
        4096,
    )
    .unwrap();
    let got = fs.read(f.ino, 0, data.len()).unwrap();
    for i in 0..data.len() {
        let want = if (65536..69632).contains(&i) {
            0
        } else {
            data[i]
        };
        assert_eq!(got[i], want, "byte {i}");
    }
}

// ---------------------------------------------------------------------------------------------
// H1: blocks freed by an operation are not reused until that operation is durable
// ---------------------------------------------------------------------------------------------

#[test]
fn h1_freed_block_not_reused_before_durable() {
    let mut v = vol("h1", 16, 1, CompressionMode::Off);
    let fs = v.fs.clone();
    let a = fs.create_file(ROOT_INO, b"A", 0o644, 0, 0).unwrap();
    let orig = pattern(65536, 1);
    fs.write(a.ino, 0, &orig).unwrap();
    fs.fsync(a.ino).unwrap();
    fs.checkpoint().unwrap(); // A is durable in the checkpoint
    fs.write(a.ino, 100, b"x").unwrap(); // CoW of block 0; the old block 0 is released (not yet durable)
    // Another file in the same allocation group tries to grab space and overwrite it.
    let mut k = 0;
    let b = loop {
        let c = fs
            .create_file(ROOT_INO, format!("B{k}").as_bytes(), 0o644, 0, 0)
            .unwrap();
        if c.ino % 4 == a.ino % 4 {
            break c;
        }
        k += 1;
    };
    fs.write(b.ino, 0, &vec![0xEEu8; 4096]).unwrap();
    drop(fs);
    v.fs = GranFs::mount(v.dev.clone(), MountOptions::default()).unwrap();
    let a2 = v.fs.lookup(ROOT_INO, b"A").unwrap();
    assert_eq!(
        v.fs.read(a2.ino, 0, 65536)
            .expect("durable file A became unreadable"),
        orig
    );
}

#[test]
fn h1_deferred_blocks_are_reclaimed_once_durable() {
    let v = vol("h1b", 16, 1, CompressionMode::Off);
    let fs = &v.fs;
    let a = fs.create_file(ROOT_INO, b"A", 0o644, 0, 0).unwrap();
    fs.write(a.ino, 0, &pattern(65536, 1)).unwrap();
    fs.fsync(a.ino).unwrap();
    fs.checkpoint().unwrap();
    let before = fs.statfs().bfree;
    fs.write(a.ino, 100, b"x").unwrap(); // +1 new block, old block quarantined
    assert_eq!(fs.statfs().bfree, before - 1);
    fs.fsync(a.ino).unwrap(); // frame durable -> old block released
    assert_eq!(
        fs.statfs().bfree,
        before,
        "freed block never came back (leak)"
    );
}

// ---------------------------------------------------------------------------------------------
// H2: overwrites are copy-on-write: no torn blocks after a crash, no spurious EIO for readers
// ---------------------------------------------------------------------------------------------

#[test]
fn h2_overwrite_is_crash_atomic() {
    let v = vol("h2a", 16, 1, CompressionMode::Off);
    let fs = &v.fs;
    let a = fs.create_file(ROOT_INO, b"A", 0o644, 0, 0).unwrap();
    let orig = pattern(16384, 2);
    fs.write(a.ino, 0, &orig).unwrap();
    fs.fsync(a.ino).unwrap();
    fs.checkpoint().unwrap();
    fs.write(a.ino, 4096, &vec![0x5Cu8; 4096]).unwrap(); // aligned overwrite, never fsynced
    let v = v.crash();
    let a2 = v.fs.lookup(ROOT_INO, b"A").unwrap();
    let got =
        v.fs.read(a2.ino, 0, 16384)
            .expect("block unreadable after crash");
    assert_eq!(
        got, orig,
        "un-fsynced overwrite must leave the old data intact"
    );
}

#[test]
fn h2_concurrent_read_during_overwrite_never_fails() {
    let v = vol("h2b", 16, 1, CompressionMode::Off);
    let fs = v.fs.clone();
    let a = fs.create_file(ROOT_INO, b"A", 0o644, 0, 0).unwrap();
    fs.write(a.ino, 0, &vec![0u8; 4096]).unwrap();
    let fs_w = fs.clone();
    let ino = a.ino;
    let w = std::thread::spawn(move || {
        for i in 0..4000u32 {
            fs_w.write(ino, 0, &vec![(i % 251) as u8; 4096]).unwrap();
        }
    });
    let mut errs = 0;
    let mut reads = 0u32;
    while !w.is_finished() {
        reads += 1;
        match fs.read(ino, 0, 4096) {
            Ok(b) => assert!(b.iter().all(|&x| x == b[0]), "torn block observed"),
            Err(_) => errs += 1,
        }
    }
    w.join().unwrap();
    assert_eq!(errs, 0, "{errs}/{reads} reads failed during overwrite");
}

// ---------------------------------------------------------------------------------------------
// H3: ENOSPC mid-operation leaves the inode untouched
// ---------------------------------------------------------------------------------------------

#[test]
fn h3_enospc_truncate_leaves_inode_untouched() {
    let v = vol("h3", 8, 1, CompressionMode::Off);
    let fs = &v.fs;
    let filler = fs.create_file(ROOT_INO, b"filler", 0o644, 0, 0).unwrap();
    let blk = vec![0x77u8; 4096];
    let mut off = 0u64;
    loop {
        match fs.write(filler.ino, off, &blk) {
            Ok(_) => off += 4096,
            Err(FsError::NoSpace) => break,
            Err(e) => panic!("{e}"),
        }
    }
    assert_eq!(fs.statfs().bfree, 0);
    let vic = fs.create_file(ROOT_INO, b"victim", 0o644, 0, 0).unwrap();
    fs.write(vic.ino, 0, b"IMPORTANT DATA").unwrap();
    let before = fs.getattr(vic.ino).unwrap();

    // pure truncate
    let r = fs.setattr(
        vic.ino,
        SetAttrReq {
            size: Some(1 << 20),
            ..Default::default()
        },
    );
    assert!(matches!(r, Err(FsError::NoSpace)), "{r:?}");
    // chmod + truncate in one call: neither may take effect
    let r = fs.setattr(
        vic.ino,
        SetAttrReq {
            mode: Some(0o600),
            uid: Some(42),
            size: Some(1 << 20),
            ..Default::default()
        },
    );
    assert!(matches!(r, Err(FsError::NoSpace)), "{r:?}");

    let after = fs.getattr(vic.ino).unwrap();
    assert_eq!(after.size, 14);
    assert_eq!(after.mode, before.mode);
    assert_eq!(after.uid, before.uid);
    assert_eq!(after.mtime, before.mtime);
    assert_eq!(fs.read(vic.ino, 0, 64).unwrap(), b"IMPORTANT DATA");
}

// ---------------------------------------------------------------------------------------------
// H4: reflink copy_file_range never touches destination bytes outside the requested range
// ---------------------------------------------------------------------------------------------

#[test]
fn h4_copy_file_range_does_not_clobber_destination_tail() {
    let v = vol("h4a", 32, 4, CompressionMode::Off);
    let fs = &v.fs;
    let s = fs.create_file(ROOT_INO, b"src", 0o644, 0, 0).unwrap();
    let d = fs.create_file(ROOT_INO, b"dst", 0o644, 0, 0).unwrap();
    fs.write(s.ino, 0, &vec![0x11u8; 5000]).unwrap();
    fs.write(d.ino, 0, &vec![0xAAu8; 8192]).unwrap();
    assert_eq!(fs.copy_file_range(s.ino, 0, d.ino, 0, 5000).unwrap(), 5000);
    let got = fs.read(d.ino, 0, 8192).unwrap();
    assert!(got[..5000].iter().all(|&b| b == 0x11));
    assert!(
        got[5000..].iter().all(|&b| b == 0xAA),
        "destination bytes beyond the range were clobbered"
    );
    assert!(
        fs.stats.reflinks.load(Ordering::Relaxed) >= 1,
        "aligned middle should still be reflinked"
    );
}

#[test]
fn h4_aligned_copy_file_range_is_still_o1_and_isolated() {
    let v = vol("h4b", 32, 4, CompressionMode::Off);
    let fs = &v.fs;
    let s = fs.create_file(ROOT_INO, b"src", 0o644, 0, 0).unwrap();
    let d = fs.create_file(ROOT_INO, b"dst", 0o644, 0, 0).unwrap();
    let sdata = pattern(8192, 3);
    fs.write(s.ino, 0, &sdata).unwrap();
    fs.write(d.ino, 0, &vec![0xAAu8; 12288]).unwrap();
    let free_before = fs.statfs().bfree;
    assert_eq!(fs.copy_file_range(s.ino, 0, d.ino, 0, 8192).unwrap(), 8192);
    assert!(
        fs.statfs().bfree >= free_before,
        "reflink must not consume space"
    );
    let got = fs.read(d.ino, 0, 12288).unwrap();
    assert_eq!(&got[..8192], &sdata[..]);
    assert!(got[8192..].iter().all(|&b| b == 0xAA));
    // CoW isolation
    fs.write(d.ino, 0, b"mutated").unwrap();
    assert_eq!(fs.read(s.ino, 0, 8192).unwrap(), sdata);
}

// ---------------------------------------------------------------------------------------------
// M1: concurrent writers to disjoint parts of one block must not lose updates
// ---------------------------------------------------------------------------------------------

#[test]
fn m1_concurrent_subblock_writes_do_not_lose_updates() {
    let v = vol("m1", 32, 2, CompressionMode::Off);
    let fs = &v.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &vec![0u8; 8192]).unwrap();
    let mut lost = 0;
    let iters = 300;
    for _ in 0..iters {
        let bar = Arc::new(Barrier::new(2));
        let ino = f.ino;
        let (f1, b1) = (fs.clone(), bar.clone());
        let t1 = std::thread::spawn(move || {
            b1.wait();
            f1.write(ino, 0, &vec![0xAAu8; 2048]).unwrap();
        });
        let (f2, b2) = (fs.clone(), bar.clone());
        let t2 = std::thread::spawn(move || {
            b2.wait();
            f2.write(ino, 2048, &vec![0xBBu8; 2048]).unwrap();
        });
        t1.join().unwrap();
        t2.join().unwrap();
        let got = fs.read(ino, 0, 4096).unwrap();
        if !(got[..2048].iter().all(|&b| b == 0xAA) && got[2048..].iter().all(|&b| b == 0xBB)) {
            lost += 1;
        }
        fs.write(ino, 0, &vec![0u8; 4096]).unwrap();
    }
    assert_eq!(lost, 0, "lost updates in {lost}/{iters} trials");
}

#[test]
fn m1_sequential_subblock_writes_sanity() {
    let v = vol("m1b", 32, 2, CompressionMode::Off);
    let fs = &v.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &vec![0u8; 8192]).unwrap();
    fs.write(f.ino, 0, &vec![0xAAu8; 2048]).unwrap();
    fs.write(f.ino, 2048, &vec![0xBBu8; 2048]).unwrap();
    let got = fs.read(f.ino, 0, 4096).unwrap();
    assert!(got[..2048].iter().all(|&b| b == 0xAA) && got[2048..].iter().all(|&b| b == 0xBB));
}

// ---------------------------------------------------------------------------------------------
// M2: failed multi-extent writes must not leak blocks
// ---------------------------------------------------------------------------------------------

#[test]
fn m2_enospc_write_does_not_leak_blocks() {
    let v = vol("m2", 8, 1, CompressionMode::Off);
    let fs = &v.fs;
    let big = fs.create_file(ROOT_INO, b"filler", 0o644, 0, 0).unwrap();
    let blk = vec![0x77u8; 1 << 20];
    let mut off = 0u64;
    while fs.statfs().bfree > 700 {
        match fs.write(big.ino, off, &blk) {
            Ok(_) => off += blk.len() as u64,
            Err(_) => break,
        }
    }
    let mut off2 = off;
    while fs.statfs().bfree > 300 {
        fs.write(big.ino, off2, &vec![1u8; 4096]).unwrap();
        off2 += 4096;
    }
    let before = fs.statfs().bfree;
    let f = fs.create_file(ROOT_INO, b"w", 0o644, 0, 0).unwrap();
    for _ in 0..3 {
        assert!(fs.write(f.ino, 0, &vec![9u8; 2 << 20]).is_err());
    }
    assert_eq!(fs.statfs().bfree, before, "failed writes leaked blocks");
    assert_eq!(
        fs.getattr(f.ino).unwrap().size,
        0,
        "failed write changed the file"
    );
}

// ---------------------------------------------------------------------------------------------
// M3: PUNCH_HOLE | KEEP_SIZE never changes the file size
// ---------------------------------------------------------------------------------------------

#[test]
fn m3_punch_hole_keep_size_past_eof_does_not_extend() {
    let v = vol("m3", 16, 1, CompressionMode::Off);
    let fs = &v.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &vec![0x42u8; 8192]).unwrap();
    let mode = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
    fs.fallocate(f.ino, mode, 4196, 1 << 20).unwrap();
    assert_eq!(fs.getattr(f.ino).unwrap().size, 8192);
    let got = fs.read(f.ino, 0, 8192).unwrap();
    assert!(got[..4196].iter().all(|&b| b == 0x42));
    assert!(got[4196..].iter().all(|&b| b == 0));
    // completely beyond EOF: no-op
    fs.fallocate(f.ino, mode, 1 << 20, 4096).unwrap();
    assert_eq!(fs.getattr(f.ino).unwrap().size, 8192);
}

#[test]
fn m3_punch_hole_keep_size_in_unaligned_last_block_does_not_extend() {
    let v = vol("m3c", 16, 1, CompressionMode::Off);
    let fs = &v.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &vec![0x42u8; 6000]).unwrap(); // size 6000: last block is partial
    let mode = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
    fs.fallocate(f.ino, mode, 4196, 1 << 20).unwrap();
    assert_eq!(
        fs.getattr(f.ino).unwrap().size,
        6000,
        "zeroing the partial block grew the file"
    );
    let got = fs.read(f.ino, 0, 8192).unwrap();
    assert_eq!(got.len(), 6000);
    assert!(got[..4196].iter().all(|&b| b == 0x42));
    assert!(got[4196..].iter().all(|&b| b == 0));
}

#[test]
fn m3_zero_range_without_keep_size_extends_with_zeros() {
    let v = vol("m3b", 16, 1, CompressionMode::Off);
    let fs = &v.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &vec![0x42u8; 8192]).unwrap();
    fs.fallocate(f.ino, libc::FALLOC_FL_ZERO_RANGE, 6000, 20000)
        .unwrap();
    assert_eq!(fs.getattr(f.ino).unwrap().size, 26000);
    let got = fs.read(f.ino, 0, 26000).unwrap();
    assert!(got[..6000].iter().all(|&b| b == 0x42));
    assert!(got[6000..].iter().all(|&b| b == 0));
}

// ---------------------------------------------------------------------------------------------
// M4 / M5: WAL frames are authenticated to the volume and replayed as a strict prefix
// ---------------------------------------------------------------------------------------------

/// Parsed view of the WAL ring: `(start_block, FrameHeader)` for every valid frame of this volume.
fn ring_frames(v: &Vol) -> Vec<(u64, granfs_core::wal::FrameHeader)> {
    let sb = v.fs.superblock();
    let raw = v
        .dev
        .read_blocks(sb.wal_start_block, sb.wal_block_count as usize)
        .unwrap();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < sb.wal_block_count as usize {
        let b = &raw[i * BLOCK_SIZE_USIZE..];
        match parse_frame_header(&b[..WAL_FRAME_HEADER_LEN]) {
            Some(h) if h.uuid == sb.uuid && h.frame_blocks > 0 => {
                out.push((i as u64, h));
                i += h.frame_blocks as usize;
            }
            _ => i += 1,
        }
    }
    out.sort_by_key(|(_, h)| h.batch_seq);
    out
}

fn forged_payload() -> Vec<u8> {
    let mut inode = Inode::new_regular(9999, 0o4755, 0, 0, 1);
    inode.size = 0;
    let recs = [
        WalRecord::CreateInode { inode },
        WalRecord::DirInsert {
            dir_ino: ROOT_INO,
            name: b"pwned".to_vec(),
            child_ino: 9999,
            dir_mtime: Timestamp::default(),
        },
    ];
    let mut payload = Vec::new();
    for r in &recs {
        let mut w = BinWriter::with_capacity(128);
        r.encode(&mut w);
        payload.extend_from_slice(&(w.as_slice().len() as u32).to_le_bytes());
        payload.extend_from_slice(w.as_slice());
    }
    payload
}

/// Drop the mounted fs, write a forged frame right after the newest real frame, remount and say
/// whether the forged records were applied.
fn forge_and_check(
    name: &str,
    uuid: impl Fn([u8; 16]) -> [u8; 16],
    epoch: impl Fn(u64) -> u64,
    prev: impl Fn(u64) -> u64,
) -> bool {
    let v = vol(name, 16, 0, CompressionMode::Off);
    let f = v.fs.create_file(ROOT_INO, b"legit", 0o644, 0, 0).unwrap();
    v.fs.fsync(f.ino).unwrap();
    let v = v.crash();
    // The ring still holds the real frame; put the forged one right behind it.
    let frames = ring_frames(&v);
    let (start, newest) = *frames.last().expect("no frame in ring");
    let sb = v.fs.superblock();
    let end = (start + newest.frame_blocks as u64) % sb.wal_block_count;
    assert!(end + 1 < sb.wal_block_count);
    let frame = build_frame(
        &uuid(sb.uuid),
        epoch(newest.epoch),
        prev(newest.batch_seq),
        newest.batch_seq + 1,
        &forged_payload(),
    );
    let Vol { _img, dev, fs } = v;
    drop(fs);
    dev.write_blocks(sb.wal_start_block + end, &frame).unwrap();
    dev.fdatasync().unwrap();
    let v = Vol {
        _img,
        dev: dev.clone(),
        fs: GranFs::mount(dev, MountOptions::default()).unwrap(),
    };
    assert!(exists(&v.fs, "legit"));
    exists(&v.fs, "pwned")
}

#[test]
fn m4_forged_frame_with_wrong_volume_uuid_is_ignored() {
    assert!(!forge_and_check("m4a", |_| [0x5A; 16], |e| e, |p| p));
}

#[test]
fn m4_forged_frame_with_stale_epoch_is_ignored() {
    // epoch 0 is below the volume's minimum epoch
    assert!(!forge_and_check("m4b", |u| u, |_| 0, |p| p));
}

#[test]
fn m4_forged_frame_breaking_the_prev_seq_chain_is_ignored() {
    assert!(!forge_and_check("m4c", |u| u, |e| e, |p| p + 5));
}

#[test]
fn m4_harness_control_a_correctly_chained_frame_is_applied() {
    // Sanity check that the forging harness really produces replayable frames: only a frame that
    // matches uuid, epoch and chain is accepted. (Frames are authenticated to the volume, not MACed.)
    assert!(forge_and_check("m4d", |u| u, |e| e, |p| p));
}

#[test]
fn m4_frame_embedded_in_inline_file_data_is_inert() {
    let v = vol("m4e", 16, 0, CompressionMode::Off);
    // An attacker with write access knows the frame *format* but not the volume uuid.
    let frame = build_frame(&[0u8; 16], 2, 1, 1 << 40, &forged_payload());
    let content = &frame[..frame.len().min(3000)];
    let f = v.fs.create_file(ROOT_INO, b"payload", 0o644, 0, 0).unwrap();
    v.fs.write(f.ino, 0, content).unwrap();
    v.fs.fsync(f.ino).unwrap();
    let v = v.crash();
    assert!(!exists(&v.fs, "pwned"));
    let f2 = v.fs.lookup(ROOT_INO, b"payload").unwrap();
    assert_eq!(v.fs.read(f2.ino, 0, content.len()).unwrap(), content);
}

#[test]
fn m5_replay_stops_at_first_missing_frame() {
    let v = vol("m5", 16, 0, CompressionMode::Off);
    for i in 0..3 {
        let f =
            v.fs.create_file(ROOT_INO, format!("f{i}").as_bytes(), 0o644, 0, 0)
                .unwrap();
        v.fs.fsync(f.ino).unwrap();
    }
    let sb = v.fs.superblock();
    let frames = ring_frames(&v);
    assert_eq!(frames.len(), 3, "expected one frame per fsync");
    // Tear the middle frame; the third is intact.
    let (mid_start, _) = frames[1];
    let Vol { _img, dev, fs } = v;
    drop(fs);
    dev.write_blocks(sb.wal_start_block + mid_start, &vec![0u8; BLOCK_SIZE_USIZE])
        .unwrap();
    dev.fdatasync().unwrap();
    let v = Vol {
        _img,
        dev: dev.clone(),
        fs: GranFs::mount(dev, MountOptions::default()).unwrap(),
    };
    assert!(exists(&v.fs, "f0"));
    assert!(!exists(&v.fs, "f1"));
    assert!(
        !exists(&v.fs, "f2"),
        "replay skipped a gap and applied a later frame"
    );
}

#[test]
fn m5_intact_log_replays_completely() {
    let v = vol("m5b", 16, 0, CompressionMode::Off);
    for i in 0..5 {
        let f =
            v.fs.create_file(ROOT_INO, format!("f{i}").as_bytes(), 0o644, 0, 0)
                .unwrap();
        v.fs.write(f.ino, 0, format!("data{i}").as_bytes()).unwrap();
        v.fs.fsync(f.ino).unwrap();
    }
    let v = v.crash();
    for i in 0..5 {
        let f = v.fs.lookup(ROOT_INO, format!("f{i}").as_bytes()).unwrap();
        assert_eq!(
            v.fs.read(f.ino, 0, 16).unwrap(),
            format!("data{i}").as_bytes()
        );
    }
    // and a second crash right after (replay is repeatable, new epoch chains correctly)
    let f = v.fs.create_file(ROOT_INO, b"after", 0o644, 0, 0).unwrap();
    v.fs.fsync(f.ino).unwrap();
    let v = v.crash();
    assert!(exists(&v.fs, "after"));
    assert!(exists(&v.fs, "f4"));
}

// ---------------------------------------------------------------------------------------------
// M6: data is made durable before any WAL frame that references it (data=ordered)
// ---------------------------------------------------------------------------------------------

#[test]
fn m6_data_barrier_precedes_wal_frames() {
    let v = vol("m6", 16, 0, CompressionMode::Off);
    let fs = &v.fs;
    let sb = fs.superblock();
    let wal = (sb.wal_start_block * 4096)..((sb.wal_start_block + sb.wal_block_count) * 4096);
    let data_from = sb.data_start_block * 4096;

    v.dev.start_trace();
    // Mix of fsync-driven flushes and size-driven auto-flushes (tiny ring => small flush limit).
    for i in 0..120 {
        let f = fs
            .create_file(ROOT_INO, format!("f{i}").as_bytes(), 0o644, 0, 0)
            .unwrap();
        fs.write(f.ino, 0, &pattern(8192, i as u8)).unwrap();
        if i % 17 == 0 {
            fs.fsync(f.ino).unwrap();
        }
    }
    fs.fsync(1).unwrap();
    let trace = v.dev.take_trace();

    let mut dirty = false;
    let (mut wal_writes, mut data_writes, mut syncs) = (0, 0, 0);
    for ev in &trace {
        match *ev {
            IoTraceEvent::Write { offset, .. } if offset >= data_from => {
                data_writes += 1;
                dirty = true;
            }
            IoTraceEvent::Write { offset, .. } if wal.contains(&offset) => {
                wal_writes += 1;
                assert!(
                    !dirty,
                    "WAL frame written while data blocks were not yet flushed"
                );
            }
            IoTraceEvent::Fdatasync => {
                syncs += 1;
                dirty = false;
            }
            _ => {}
        }
    }
    assert!(
        wal_writes > 1 && data_writes > 100 && syncs > 1,
        "trace too thin: {wal_writes}/{data_writes}/{syncs}"
    );
}

// ---------------------------------------------------------------------------------------------
// M8: compact snapshot records; restore is durable and rolls back cleanly
// ---------------------------------------------------------------------------------------------

#[test]
fn m8_snapshot_of_large_fs_fits_tiny_wal_and_survives_crash() {
    let v = vol("m8a", 64, 1, CompressionMode::Off); // 1 MiB WAL ring
    let fs = &v.fs;
    for i in 0..13000 {
        fs.create_file(ROOT_INO, format!("pad{i:06}").as_bytes(), 0o644, 0, 0)
            .unwrap();
    }
    fs.checkpoint().unwrap();
    let p = fs.create_file(ROOT_INO, b"precious", 0o644, 0, 0).unwrap();
    fs.write(p.ino, 0, b"committed data").unwrap();
    fs.create_snapshot("big").expect("snapshot");
    let after = fs
        .create_file(ROOT_INO, b"after_snap", 0o644, 0, 0)
        .unwrap();
    fs.fsync(after.ino)
        .expect("fsync must succeed: the snapshot record is compact");
    let v = v.crash();
    let p2 =
        v.fs.lookup(ROOT_INO, b"precious")
            .expect("fsynced file lost");
    assert_eq!(v.fs.read(p2.ino, 0, 64).unwrap(), b"committed data");
    // the snapshot itself was rebuilt from the log
    let snap_dir =
        v.fs.lookup(v.fs.lookup(ROOT_INO, b".granfs").unwrap().ino, b"snapshots")
            .unwrap();
    let snap_root = v.fs.lookup(snap_dir.ino, b"big").expect("snapshot lost");
    assert!(v.fs.lookup(snap_root.ino, b"pad012999").is_ok());
    assert!(v.fs.lookup(snap_root.ino, b"precious").is_ok());
    assert!(
        v.fs.lookup(snap_root.ino, b"after_snap").is_err(),
        "snapshot must predate 'after_snap'"
    );
    assert!(exists(&v.fs, "after_snap"));
}

#[test]
fn m8_restore_snapshot_is_durable_across_crash() {
    let v = vol("m8b", 16, 1, CompressionMode::Off);
    let fs = &v.fs;
    for n in ["a", "b"] {
        let f = fs.create_file(ROOT_INO, n.as_bytes(), 0o644, 0, 0).unwrap();
        fs.write(f.ino, 0, format!("orig-{n}").as_bytes()).unwrap();
    }
    fs.create_snapshot("s").unwrap();
    fs.unlink(ROOT_INO, b"a").unwrap();
    let c = fs.create_file(ROOT_INO, b"c", 0o644, 0, 0).unwrap();
    fs.write(c.ino, 0, b"new").unwrap();
    let b = fs.lookup(ROOT_INO, b"b").unwrap();
    fs.write(b.ino, 0, b"changed").unwrap();
    fs.restore_snapshot("s").unwrap();
    let v = v.crash();
    let a = v.fs.lookup(ROOT_INO, b"a").expect("restored file missing");
    assert_eq!(v.fs.read(a.ino, 0, 16).unwrap(), b"orig-a");
    let b = v.fs.lookup(ROOT_INO, b"b").unwrap();
    assert_eq!(v.fs.read(b.ino, 0, 16).unwrap(), b"orig-b");
    assert!(!exists(&v.fs, "c"));
    assert_eq!(v.fs.list_snapshots().len(), 1);
}

#[test]
fn m8_restore_snapshot_rolls_back_when_checkpoint_does_not_fit() {
    let v = vol("m8c", 8, 0, CompressionMode::Off); // 1 MiB checkpoint slots
    let fs = &v.fs;
    let mut st = 0x9e37_79b9_7f4a_7c15u64;
    let n = 200; // ~700 KiB of incompressible inline data: fits once, not twice
    for i in 0..n {
        let f = fs
            .create_file(ROOT_INO, format!("big{i}").as_bytes(), 0o644, 0, 0)
            .unwrap();
        fs.write(f.ino, 0, &rnd(&mut st, 3584)).unwrap();
    }
    fs.create_snapshot("s").unwrap();
    for i in 0..n {
        fs.unlink(ROOT_INO, format!("big{i}").as_bytes()).unwrap();
    }
    let keep = fs.create_file(ROOT_INO, b"keep", 0o644, 0, 0).unwrap();
    fs.write(keep.ino, 0, b"survivor").unwrap();
    fs.checkpoint()
        .expect("live(small) + snapshot(big) must fit");
    let free_before = fs.statfs().bfree;

    // live(big) + snapshot(big) does not fit in 1 MiB
    let r = fs.restore_snapshot("s");
    assert!(matches!(r, Err(FsError::NoSpace)), "{r:?}");

    // in-memory state is exactly what it was before the call
    assert!(
        !exists(fs, "big0"),
        "failed restore left the restored tree in memory"
    );
    assert_eq!(
        fs.read(fs.lookup(ROOT_INO, b"keep").unwrap().ino, 0, 16)
            .unwrap(),
        b"survivor"
    );
    assert_eq!(fs.list_snapshots().len(), 1);
    assert_eq!(fs.statfs().bfree, free_before);

    // and it stays usable + durable once the (now fitting) checkpoint succeeds again
    fs.checkpoint().unwrap();
    fs.create_file(ROOT_INO, b"after", 0o644, 0, 0).unwrap();
    fs.fsync(1).unwrap();
    let v = v.crash();
    assert!(exists(&v.fs, "keep"));
    assert!(exists(&v.fs, "after"));
    assert!(!exists(&v.fs, "big0"));
}
