use granfs_core::format::{ChecksumMode, CompressionMode, ROOT_INO};
use granfs_core::{GranFs, MkfsOptions, MountOptions};
use granfs_io::BlockDevice;
use std::process::Command;

#[test]
fn fsck_cli_exit_codes_0_1_4_8() {
    let bin = env!("CARGO_BIN_EXE_fsck-granfs");
    let path = std::env::temp_dir().join(format!("granfs_cli_fsck_{}.img", std::process::id()));
    let dev = BlockDevice::create_image(&path, 16 * 1024 * 1024, true).unwrap();
    GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "CLIFSCK".into(),
            wal_mb: 4,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let fs = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
    let f = fs.create_file(ROOT_INO, b"ok.txt", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, b"ok").unwrap();
    fs.unmount().unwrap();
    drop(fs);

    // Exit 0 on clean
    let st0 = Command::new(bin).args(["-a"]).arg(&path).status().unwrap();
    assert_eq!(st0.code(), Some(0));

    // Corrupt primary SB -> exit 4 on -n, exit 1 on -a, then exit 0 on -a
    dev.write_all_at(0, &[0xCCu8; 64]).unwrap();
    dev.fdatasync().unwrap();
    drop(dev);

    let st4 = Command::new(bin).args(["-n"]).arg(&path).status().unwrap();
    assert_eq!(st4.code(), Some(4));

    let st1 = Command::new(bin).args(["-a"]).arg(&path).status().unwrap();
    assert_eq!(st1.code(), Some(1));

    let st0_after = Command::new(bin).args(["-a"]).arg(&path).status().unwrap();
    assert_eq!(st0_after.code(), Some(0));

    // Exit 8 on conflicting flags or missing path
    let st8 = Command::new(bin)
        .args(["-n", "-a"])
        .arg(&path)
        .status()
        .unwrap();
    assert_eq!(st8.code(), Some(8));

    let st8_missing = Command::new(bin)
        .args(["-n", "/tmp/nonexistent_granfs_fsck_device.img"])
        .status()
        .unwrap();
    assert_eq!(st8_missing.code(), Some(8));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn granfs_cli_offline_resize_smoke() {
    let granfs_bin = env!("CARGO_BIN_EXE_granfs");
    let fsck_bin = env!("CARGO_BIN_EXE_fsck-granfs");
    let path = std::env::temp_dir().join(format!("granfs_cli_resize_{}.img", std::process::id()));
    let dev = BlockDevice::create_image(&path, 16 * 1024 * 1024, true).unwrap();
    GranFs::mkfs(
        dev,
        MkfsOptions {
            label: "CLIRSZ".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();

    // Grow backing image from 16 MiB to 32 MiB and run `granfs resize <img_path> 32M`
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    f.set_len(32 * 1024 * 1024).unwrap();
    f.sync_all().unwrap();
    drop(f);

    let st_rsz = Command::new(granfs_bin)
        .args(["resize"])
        .arg(&path)
        .arg("32M")
        .status()
        .unwrap();
    assert!(st_rsz.success());

    let st_chk = Command::new(fsck_bin)
        .args(["-n"])
        .arg(&path)
        .status()
        .unwrap();
    assert_eq!(st_chk.code(), Some(0));

    let _ = std::fs::remove_file(&path);
}
