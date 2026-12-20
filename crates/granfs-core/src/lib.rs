pub mod allocator;
pub mod btree_v3;
pub mod checkpoint;
pub mod checksum;
pub mod compress;
pub mod error;
pub mod format;
pub mod fs;
pub mod fsck_common;
pub mod fsck_v3;
pub mod inode;
pub mod kernel_fsck;
pub mod send_recv;
pub mod verity;
pub mod wal;

pub use error::{FsError, FsResult};
pub use format::{
    BLOCK_SIZE, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, ChecksumMode, CompressionMode, GRANFS_MAGIC,
    GRANFS_VERSION, GRANFS_VERSION_V3, INLINE_MAX_SIZE, ROOT_INO, Superblock, SyncMode,
};
pub use fs::{
    DirEntryInfo, FsStats, GranFs, MAX_REAL_INO, MAX_SNAPSHOT_ID, MkfsOptions, MountOptions,
    PosixLock, SetAttrReq, StatFsInfo,
};
pub use fsck_common::{FsckMode, FsckOptions, FsckReport};
pub use inode::{FileAttr, Timestamp};

#[cfg(test)]
mod tests {
    use super::*;
    use granfs_io::BlockDevice;
    use std::path::PathBuf;

    fn temp_img(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("granfs_core_{}_{}.img", name, std::process::id()))
    }

    #[test]
    fn test_inline_promotion_cow_reflink_snapshot_and_crash_recovery() {
        let path = temp_img("full_lifecycle");
        let dev = BlockDevice::create_image(&path, 64 * 1024 * 1024, true).expect("create img");
        GranFs::mkfs(
            dev.clone(),
            MkfsOptions {
                label: "GRANOLA".into(),
                wal_mb: 8,
                compression: CompressionMode::AdaptiveLz4,
                checksum: ChecksumMode::Crc32c,
                alloc_groups: 4,
            },
        )
        .expect("mkfs");

        let fs = GranFs::mount(dev.clone(), MountOptions::default()).expect("mount");

        // 1. Inline small file test (<= 3.5 KiB)
        let f1 = fs
            .create_file(ROOT_INO, b"small.txt", 0o644, 1000, 1000)
            .unwrap();
        let small_msg = b"Hello from Granola Filesystem (GRANFS)!";
        fs.write(f1.ino, 0, small_msg).unwrap();
        assert_eq!(fs.read(f1.ino, 0, 1024).unwrap(), small_msg);
        assert_eq!(
            fs.stats
                .inline_writes
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );

        // 2. Large compressible file promotion (> 3.5 KiB -> LZ4 compressed extents)
        let f2 = fs
            .create_file(ROOT_INO, b"big.log", 0o644, 1000, 1000)
            .unwrap();
        let mut compressible = Vec::with_capacity(256 * 1024);
        for i in 0..8192 {
            compressible.extend_from_slice(format!("GRANFS log entry #{i:06}\n").as_bytes());
        }
        fs.write(f2.ino, 0, &compressible).unwrap();
        assert_eq!(
            fs.read(f2.ino, 0, compressible.len()).unwrap(),
            compressible
        );
        assert!(
            fs.stats
                .extents_compressed
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0
        );

        // 3. O(1) CoW Reflink test + CoW mutation isolation
        let f3 = fs
            .create_file(ROOT_INO, b"big_clone.log", 0o644, 1000, 1000)
            .unwrap();
        let free_before = fs.statfs().bfree;
        let copied = fs
            .copy_file_range(f2.ino, 0, f3.ino, 0, compressible.len() as u64)
            .unwrap();
        assert_eq!(copied as usize, compressible.len());
        let free_after = fs.statfs().bfree;
        assert_eq!(
            free_before, free_after,
            "reflink should consume 0 extra blocks!"
        );

        // Mutate clone and verify original is untouched!
        fs.write(f3.ino, 0, b"MUTATED_CLONE_HEADER!").unwrap();
        assert_eq!(fs.read(f2.ino, 0, 21).unwrap(), &compressible[..21]);
        assert_eq!(fs.read(f3.ino, 0, 21).unwrap(), b"MUTATED_CLONE_HEADER!");

        // 4. Snapshot test + mutation + restore
        fs.create_snapshot("snap1").unwrap();
        fs.write(f1.ino, 0, b"OVERWRITTEN_AFTER_SNAP").unwrap();
        let snap_root = fs
            .lookup(
                fs.lookup(fs.lookup(ROOT_INO, b".granfs").unwrap().ino, b"snapshots")
                    .unwrap()
                    .ino,
                b"snap1",
            )
            .unwrap();
        let snap_f1 = fs.lookup(snap_root.ino, b"small.txt").unwrap();
        assert_eq!(fs.read(snap_f1.ino, 0, 1024).unwrap(), small_msg);

        // 5. Simulated sudden crash (fsync WAL, then drop WITHOUT calling unmount/checkpoint!)
        fs.fsync(f1.ino).unwrap();
        drop(fs);

        // 6. Remount -> WAL crash recovery must restore all committed files & snapshots!
        let fs2 = GranFs::mount(dev.clone(), MountOptions::default()).expect("remount after crash");
        assert!(
            fs2.stats
                .wal_replayed_records
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0
        );
        let recovered_f2 = fs2.lookup(ROOT_INO, b"big.log").unwrap();
        assert_eq!(
            fs2.read(recovered_f2.ino, 0, compressible.len()).unwrap(),
            compressible
        );
        // Restore snapshot and confirm small.txt reverts to pre-snapshot content!
        fs2.restore_snapshot("snap1").unwrap();
        let restored_f1 = fs2.lookup(ROOT_INO, b"small.txt").unwrap();
        assert_eq!(fs2.read(restored_f1.ino, 0, 1024).unwrap(), small_msg);

        fs2.unmount().unwrap();
        drop(fs2);

        // 7. fsck with full data scrub!
        let report = GranFs::fsck(dev.clone(), true).expect("fsck");
        assert!(report.errors.is_empty(), "fsck errors: {:?}", report.errors);
        assert!(report.extents_scrubbed > 0);

        drop(dev);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_bitrot_detection_crc32c() {
        let path = temp_img("bitrot");
        let dev = BlockDevice::create_image(&path, 32 * 1024 * 1024, true).expect("create img");
        GranFs::mkfs(
            dev.clone(),
            MkfsOptions {
                compression: CompressionMode::Off,
                wal_mb: 4,
                ..Default::default()
            },
        )
        .unwrap();

        let fs = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
        let f = fs
            .create_file(ROOT_INO, b"victim.bin", 0o644, 0, 0)
            .unwrap();
        let data = vec![0x5Au8; 16384];
        fs.write(f.ino, 0, &data).unwrap();
        fs.unmount().unwrap();
        drop(fs);

        // Corrupt a single byte in the first allocated data block on disk!
        let sb = GranFs::read_superblock(&dev).unwrap();
        let mut corrupted = false;
        for blk in sb.data_start_block..sb.total_blocks {
            let buf = dev.read_blocks(blk, 1).unwrap();
            if buf[0] == 0x5A && buf[1] == 0x5A {
                dev.write_all_at(blk * BLOCK_SIZE_U64 + 100, &[0xFF])
                    .unwrap();
                corrupted = true;
                break;
            }
        }
        assert!(corrupted, "failed to locate data block to corrupt");

        let fs2 = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
        let f2 = fs2.lookup(ROOT_INO, b"victim.bin").unwrap();
        let res = fs2.read(f2.ino, 0, 16384);
        assert!(
            matches!(res, Err(FsError::Corrupt(_))),
            "expected CRC32C bit-rot detection error, got: {:?}",
            res
        );

        drop(fs2);
        drop(dev);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_bitrot_detection_blake3_compressed() {
        let path = temp_img("bitrot_b3");
        let dev = BlockDevice::create_image(&path, 32 * 1024 * 1024, true).expect("create img");
        GranFs::mkfs(
            dev.clone(),
            MkfsOptions {
                compression: CompressionMode::AlwaysLz4,
                checksum: ChecksumMode::Blake3,
                wal_mb: 4,
                ..Default::default()
            },
        )
        .unwrap();

        let fs = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
        let f = fs
            .create_file(ROOT_INO, b"comp_b3.bin", 0o644, 0, 0)
            .unwrap();
        let data = vec![0x3Cu8; 32768];
        fs.write(f.ino, 0, &data).unwrap();
        assert_eq!(fs.read(f.ino, 0, 32768).unwrap(), data);
        fs.unmount().unwrap();
        drop(fs);

        let sb = GranFs::read_superblock(&dev).unwrap();
        let mut phys = None;
        let fs_chk = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
        let report = GranFs::fsck(dev.clone(), true).unwrap();
        assert!(report.errors.is_empty());
        assert!(report.extents_scrubbed > 0);
        // Locate first non-zero block in data area (the compressed extent)
        for blk in sb.data_start_block..sb.total_blocks {
            let buf = dev.read_blocks(blk, 1).unwrap();
            if buf.iter().any(|&b| b != 0) {
                phys = Some(blk);
                break;
            }
        }
        drop(fs_chk);
        let blk = phys.expect("failed to locate compressed data block");
        let mut byte = [0u8; 1];
        dev.read_exact_at(blk * BLOCK_SIZE_U64 + 8, &mut byte)
            .unwrap();
        dev.write_all_at(blk * BLOCK_SIZE_U64 + 8, &[byte[0] ^ 0xFF])
            .unwrap();

        let fs2 = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
        let f2 = fs2.lookup(ROOT_INO, b"comp_b3.bin").unwrap();
        let res = fs2.read(f2.ino, 0, 32768);
        assert!(
            matches!(res, Err(FsError::Corrupt(_))),
            "expected BLAKE3 bit-rot detection error, got: {res:?}"
        );

        drop(fs2);
        drop(dev);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_read_into_plan_spill_and_sparse_gaps() {
        let path = temp_img("read_spill");
        let dev = BlockDevice::create_image(&path, 32 * 1024 * 1024, true).expect("create img");
        GranFs::mkfs(
            dev.clone(),
            MkfsOptions {
                compression: CompressionMode::Off,
                wal_mb: 4,
                ..Default::default()
            },
        )
        .unwrap();

        let fs = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
        let f = fs.create_file(ROOT_INO, b"spill.bin", 0o644, 0, 0).unwrap();

        // Create > 8 disjoint 4K extents separated by 4K sparse holes (total > 64 KiB)
        // AND a > 258-block (1.05 MiB) contiguous extent to test CRC spill too!
        for i in 0..12u64 {
            let blk = vec![(i + 1) as u8; 4096];
            fs.write(f.ino, i * 8192, &blk).unwrap();
        }
        let mut big = vec![0u8; 12 * 8192];
        let n = fs.read_into(f.ino, 0, &mut big).unwrap();
        assert_eq!(n, 11 * 8192 + 4096);
        for i in 0..12usize {
            assert!(
                big[i * 8192..i * 8192 + 4096]
                    .iter()
                    .all(|&b| b == (i + 1) as u8)
            );
            if i < 11 {
                assert!(big[i * 8192 + 4096..(i + 1) * 8192].iter().all(|&b| b == 0));
            }
        }

        // Write > 1 MiB (260 blocks = 1,064,960 bytes) at offset 2 MiB and read in one read_into
        let huge_off = 2 * 1024 * 1024u64;
        let huge_len = 260 * 4096usize;
        let huge_data: Vec<u8> = (0..huge_len).map(|i| (i * 13 + 7) as u8).collect();
        fs.write(f.ino, huge_off, &huge_data).unwrap();
        let mut huge_out = granfs_io::AlignedBuf::new_unpooled(huge_len);
        assert_eq!(
            fs.read_into(f.ino, huge_off, &mut huge_out).unwrap(),
            huge_len
        );
        assert_eq!(&huge_out[..], &huge_data[..]);

        fs.unmount().unwrap();
        drop(fs);
        drop(dev);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_concurrent_wal_checkpoint_stress() {
        let path = temp_img("ckpt_stress");
        let dev = BlockDevice::create_image(&path, 64 * 1024 * 1024, true).expect("create img");
        GranFs::mkfs(
            dev.clone(),
            MkfsOptions {
                wal_mb: 2, // Small 2 MiB WAL forces multiple live auto-checkpoints under contention!
                compression: CompressionMode::Off,
                ..Default::default()
            },
        )
        .unwrap();

        let fs = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
        let payload = vec![0x42u8; 2048];
        let mut handles = Vec::new();
        for t in 0..8 {
            let fs_c = std::sync::Arc::clone(&fs);
            let p_c = payload.clone();
            handles.push(std::thread::spawn(move || {
                let d = fs_c
                    .mkdir(ROOT_INO, format!("d{t}").as_bytes(), 0o755, 0, 0)
                    .unwrap();
                for i in 0..800 {
                    let f = fs_c
                        .create_file(d.ino, format!("f{i}").as_bytes(), 0o644, 0, 0)
                        .unwrap();
                    fs_c.write(f.ino, 0, &p_c).unwrap();
                    if i % 80 == 79 {
                        fs_c.fsync(f.ino).unwrap();
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let ckpts = fs
            .stats
            .checkpoints
            .load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            ckpts >= 2,
            "expected >= 2 automatic live checkpoints, got ckpts={ckpts}"
        );
        fs.unmount().unwrap();
        drop(fs);

        let report = GranFs::fsck(dev.clone(), false).unwrap();
        assert!(report.errors.is_empty());
        assert_eq!(report.live_inodes, 1 + 8 + 8 * 800);

        drop(dev);
        let _ = std::fs::remove_file(&path);
    }
}
