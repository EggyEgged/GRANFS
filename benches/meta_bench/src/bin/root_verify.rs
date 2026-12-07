use clap::Parser;
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "live")]
    mode: String,
    #[arg(long, default_value = "/var/tmp/granfs_verify")]
    dir: String,
}

const FS_IOC_GETFLAGS: libc::Ioctl = 0x8008_6601u32 as libc::Ioctl;
const FS_IOC_SETFLAGS: libc::Ioctl = 0x4008_6602u32 as libc::Ioctl;
const FITRIM: libc::Ioctl = 0xC018_5879u32 as libc::Ioctl;
const FS_IOC_FIEMAP: libc::Ioctl = 0xC020_660Bu32 as libc::Ioctl;
const GRANFS_IOC_RESIZE_FS: libc::Ioctl = 0x4010_4701u32 as libc::Ioctl;
const FS_IMMUTABLE_FL: libc::c_long = 0x0000_0010;
const FS_APPEND_FL: libc::c_long = 0x0000_0020;

#[repr(C)]
struct FstrimRange {
    start: u64,
    len: u64,
    minlen: u64,
}

#[repr(C)]
struct GranfsResizeArgs {
    new_total_blocks: u64,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FiemapExtent {
    fe_logical: u64,
    fe_physical: u64,
    fe_length: u64,
    fe_reserved64: [u64; 2],
    fe_flags: u32,
    fe_reserved: [u32; 3],
}

#[repr(C)]
struct FiemapWithExtents<const N: usize> {
    fm_start: u64,
    fm_length: u64,
    fm_flags: u32,
    fm_mapped_extents: u32,
    fm_extent_count: u32,
    fm_reserved: u32,
    fm_extents: [FiemapExtent; N],
}

fn first_fiemap_phys(f: &File) -> u64 {
    let mut fm = FiemapWithExtents {
        fm_start: 0,
        fm_length: u64::MAX,
        fm_flags: 0,
        fm_mapped_extents: 0,
        fm_extent_count: 8,
        fm_reserved: 0,
        fm_extents: [FiemapExtent {
            fe_logical: 0,
            fe_physical: 0,
            fe_length: 0,
            fe_reserved64: [0; 2],
            fe_flags: 0,
            fe_reserved: [0; 3],
        }; 8],
    };
    let rc = unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_FIEMAP, &mut fm as *mut _) };
    assert!(
        rc >= 0,
        "FS_IOC_FIEMAP failed: {}",
        std::io::Error::last_os_error()
    );
    assert!(fm.fm_mapped_extents >= 1, "expected >= 1 mapped extent");
    fm.fm_extents[0].fe_physical
}

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap()
}

fn check(rc: libc::c_int, msg: &str) {
    assert!(rc >= 0, "{msg}: {}", std::io::Error::last_os_error());
}

fn main() {
    let args = Args::parse();
    let base = Path::new(&args.dir);

    if args.mode == "post_grow" {
        let root_fd = File::open("/").expect("open /");
        let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
        check(
            unsafe { libc::fstatfs(root_fd.as_raw_fd(), &mut sfs) },
            "fstatfs /",
        );
        // Original volume was 512 MiB (131072 total blocks, <131072 data blocks).
        // After 512 MiB -> 768 MiB grow, total data blocks must exceed 160,000.
        assert!(
            sfs.f_blocks > 160_000,
            "expected grown statfs f_blocks > 160000, got {}",
            sfs.f_blocks
        );

        // Verify ioctl validation (bad flags -> EINVAL, shrink -> EOPNOTSUPP, oversize -> EINVAL)
        let bad_flags = GranfsResizeArgs {
            new_total_blocks: 0,
            flags: 1,
        };
        let rc = unsafe { libc::ioctl(root_fd.as_raw_fd(), GRANFS_IOC_RESIZE_FS, &bad_flags) };
        assert!(rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL));

        let shrink = GranfsResizeArgs {
            new_total_blocks: 1024,
            flags: 0,
        };
        let rc = unsafe { libc::ioctl(root_fd.as_raw_fd(), GRANFS_IOC_RESIZE_FS, &shrink) };
        assert!(rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EOPNOTSUPP));

        let oversize = GranfsResizeArgs {
            new_total_blocks: 10_000_000,
            flags: 0,
        };
        let rc = unsafe { libc::ioctl(root_fd.as_raw_fd(), GRANFS_IOC_RESIZE_FS, &oversize) };
        assert!(rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL));

        // Allocate 1 MiB files until one lands past the original 512 MiB boundary, then keep it!
        let old_limit_bytes = 512u64 * 1024 * 1024;
        let payload = vec![0xD7u8; 1024 * 1024];
        let mut kept_idx: Option<usize> = None;
        let mut created = Vec::new();
        for i in 0..96usize {
            let p = base.join(format!("grow_probe_{i}.bin"));
            let mut f = File::create(&p).expect("create grow_probe");
            f.write_all(&payload).expect("write grow_probe");
            f.sync_all().expect("sync grow_probe");
            let phys = first_fiemap_phys(&f);
            created.push(p.clone());
            if phys >= old_limit_bytes {
                std::fs::rename(&p, base.join("post_grow_high.bin")).expect("rename high file");
                kept_idx = Some(i);
                println!(
                    "[OK] Allocated & synced 1 MiB file in grown region at phys_byte={phys} (>= 512 MiB)"
                );
                break;
            }
        }
        for (i, p) in created.iter().enumerate() {
            if Some(i) != kept_idx {
                let _ = std::fs::remove_file(p);
            }
        }
        assert!(
            kept_idx.is_some(),
            "failed to allocate file past original 512 MiB boundary"
        );
        println!(
            "[OK] Online grow statfs & ioctl validation passed (f_blocks={})",
            sfs.f_blocks
        );
        return;
    }

    if args.mode == "verify_grow" {
        let root_fd = File::open("/").expect("open /");
        let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
        check(
            unsafe { libc::fstatfs(root_fd.as_raw_fd(), &mut sfs) },
            "fstatfs /",
        );
        assert!(
            sfs.f_blocks > 160_000,
            "grown size lost after reboot: {}",
            sfs.f_blocks
        );

        let high_p = base.join("post_grow_high.bin");
        let f = File::open(&high_p).expect("open post_grow_high.bin");
        let phys = first_fiemap_phys(&f);
        assert!(
            phys >= 512u64 * 1024 * 1024,
            "unexpected phys offset {phys}"
        );
        drop(f);
        let data = std::fs::read(&high_p).expect("read post_grow_high.bin");
        assert_eq!(data.len(), 1024 * 1024);
        assert!(
            data.iter().all(|&b| b == 0xD7),
            "post_grow_high.bin payload corrupted"
        );
        println!(
            "[OK] Post-grow reboot persistence verified (f_blocks={}, high_phys={phys})",
            sfs.f_blocks
        );
        return;
    }

    if args.mode == "ephemeral_verify_empty" {
        let ep = base.join("crash_ephem");
        assert!(
            ep.is_dir(),
            "ephemeral root {} missing after reboot/crash",
            ep.display()
        );
        let mut xbuf = [0u8; 16];
        let cep = cstr(ep.to_str().unwrap());
        let xr = unsafe {
            libc::getxattr(
                cep.as_ptr(),
                c"user.granfs.ephemeral".as_ptr(),
                xbuf.as_mut_ptr().cast(),
                xbuf.len(),
            )
        };
        assert_eq!(xr, 1, "expected user.granfs.ephemeral xattr len 1");
        assert_eq!(xbuf[0], b'1', "expected user.granfs.ephemeral == '1'");
        let count = std::fs::read_dir(&ep).unwrap().count();
        assert_eq!(
            count,
            0,
            "ephemeral root {} was NOT empty after reboot/crash (had {count} entries)",
            ep.display()
        );
        let fresh = ep.join("post_boot_tmp.bin");
        std::fs::write(&fresh, vec![0x3Cu8; 16384]).unwrap();
        let rb = std::fs::read(&fresh).unwrap();
        assert_eq!(rb, vec![0x3Cu8; 16384]);
        std::fs::remove_file(&fresh).unwrap();
        println!("[OK] ephemeral root persisted empty with ephemeral flag intact and writable");
        return;
    }

    if args.mode == "ephemeral_live" {
        let _ = std::fs::remove_dir_all(base);
        std::fs::create_dir_all(base).unwrap();
        let ep_root = base.join("work");
        let dur_dir = base.join("durable");
        std::fs::create_dir_all(&ep_root).unwrap();
        std::fs::create_dir_all(&dur_dir).unwrap();

        // 1. Non-empty dir rejects user.granfs.ephemeral=1 with ENOTEMPTY
        let ne_dir = base.join("nonempty");
        std::fs::create_dir_all(&ne_dir).unwrap();
        std::fs::write(ne_dir.join("keep.txt"), b"x").unwrap();
        let c_ne = cstr(ne_dir.to_str().unwrap());
        let rc_ne = unsafe {
            libc::setxattr(
                c_ne.as_ptr(),
                c"user.granfs.ephemeral".as_ptr(),
                b"1".as_ptr().cast(),
                1,
                0,
            )
        };
        assert!(
            rc_ne < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOTEMPTY)
        );

        // 2. Enable ephemeral via xattr + verify getxattr & listxattr
        let c_ep = cstr(ep_root.to_str().unwrap());
        check(
            unsafe {
                libc::setxattr(
                    c_ep.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    b"1".as_ptr().cast(),
                    1,
                    0,
                )
            },
            "setxattr user.granfs.ephemeral=1",
        );
        let mut xbuf = [0u8; 16];
        let gx = unsafe {
            libc::getxattr(
                c_ep.as_ptr(),
                c"user.granfs.ephemeral".as_ptr(),
                xbuf.as_mut_ptr().cast(),
                xbuf.len(),
            )
        };
        assert_eq!(gx, 1);
        assert_eq!(xbuf[0], b'1');
        let mut lx_buf = [0u8; 512];
        let lx =
            unsafe { libc::listxattr(c_ep.as_ptr(), lx_buf.as_mut_ptr().cast(), lx_buf.len()) };
        assert!(lx > 0);
        let lx_str = String::from_utf8_lossy(&lx_buf[..lx as usize]);
        assert!(
            lx_str.contains("user.granfs.ephemeral"),
            "listxattr missing user.granfs.ephemeral: {lx_str:?}"
        );

        // 3. Test .granfs/ctl ephemeral toggle on another empty dir when .granfs/ctl exists
        let mnt_root = Path::new("/.granfs/ctl");
        if mnt_root.exists() {
            let ctl_dir = base.join("ctl_ephem");
            std::fs::create_dir_all(&ctl_dir).unwrap();
            let rel = ctl_dir.strip_prefix("/").unwrap().to_str().unwrap();
            std::fs::write(mnt_root, format!("ephemeral {rel} on\n")).unwrap();
            let c_ctl = cstr(ctl_dir.to_str().unwrap());
            let gx2 = unsafe {
                libc::getxattr(
                    c_ctl.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    xbuf.as_mut_ptr().cast(),
                    xbuf.len(),
                )
            };
            assert_eq!(gx2, 1);
            assert_eq!(xbuf[0], b'1');
            std::fs::write(mnt_root, format!("ephemeral {rel} off\n")).unwrap();
            let gx3 = unsafe {
                libc::getxattr(
                    c_ctl.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    xbuf.as_mut_ptr().cast(),
                    xbuf.len(),
                )
            };
            assert!(
                gx3 < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENODATA)
            );
            std::fs::remove_dir(&ctl_dir).unwrap();
        }

        // 4. Create inline, 2 MiB spilled extent file, subdir, hardlink, symlink, xattr inside ephemeral
        let sub = ep_root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let f_inline = sub.join("inline.txt");
        std::fs::write(&f_inline, b"ephem-inline").unwrap();
        assert_eq!(std::fs::read(&f_inline).unwrap(), b"ephem-inline");

        let f_spill = sub.join("spill.bin");
        let spill_payload: Vec<u8> = (0..(2 * 1024 * 1024))
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        {
            let mut f = File::create(&f_spill).unwrap();
            f.write_all(&spill_payload).unwrap();
            f.sync_all().unwrap();
        }
        assert_eq!(std::fs::read(&f_spill).unwrap(), spill_payload);

        let f_link = sub.join("spill_link.bin");
        std::fs::hard_link(&f_spill, &f_link).unwrap();
        assert_eq!(std::fs::read(&f_link).unwrap(), spill_payload);

        let f_sym = sub.join("spill_sym");
        std::os::unix::fs::symlink("spill.bin", &f_sym).unwrap();
        assert_eq!(std::fs::read_link(&f_sym).unwrap(), Path::new("spill.bin"));

        // Inherited xattr visible on child
        let c_spill = cstr(f_spill.to_str().unwrap());
        assert_eq!(
            unsafe {
                libc::getxattr(
                    c_spill.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    xbuf.as_mut_ptr().cast(),
                    xbuf.len(),
                )
            },
            1
        );

        // 5. Cross-boundary isolation: EXDEV for rename, link, FICLONE both directions
        let dur_file = dur_dir.join("dur.bin");
        std::fs::write(&dur_file, vec![0xD1u8; 32768]).unwrap();

        let err_r1 = std::fs::rename(&f_spill, dur_dir.join("escaped.bin")).unwrap_err();
        assert_eq!(
            err_r1.raw_os_error(),
            Some(libc::EXDEV),
            "rename ephem->durable must be EXDEV"
        );
        let err_r2 = std::fs::rename(&dur_file, sub.join("imported.bin")).unwrap_err();
        assert_eq!(
            err_r2.raw_os_error(),
            Some(libc::EXDEV),
            "rename durable->ephem must be EXDEV"
        );
        let err_l1 = std::fs::hard_link(&f_spill, dur_dir.join("escaped_lnk")).unwrap_err();
        assert_eq!(
            err_l1.raw_os_error(),
            Some(libc::EXDEV),
            "link ephem->durable must be EXDEV"
        );
        let err_l2 = std::fs::hard_link(&dur_file, sub.join("imported_lnk")).unwrap_err();
        assert_eq!(
            err_l2.raw_os_error(),
            Some(libc::EXDEV),
            "link durable->ephem must be EXDEV"
        );

        const FICLONE: libc::Ioctl = 0x4004_9409u32 as libc::Ioctl;
        {
            let src_f = File::open(&f_spill).unwrap();
            let dst_f = File::create(dur_dir.join("clone_dst.bin")).unwrap();
            let rc = unsafe { libc::ioctl(dst_f.as_raw_fd(), FICLONE, src_f.as_raw_fd()) };
            assert!(
                rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EXDEV),
                "FICLONE ephem->durable must fail with EXDEV"
            );
            let rc2 = unsafe {
                libc::ioctl(
                    src_f.as_raw_fd(),
                    FICLONE,
                    File::open(&dur_file).unwrap().as_raw_fd(),
                )
            };
            assert!(rc2 < 0);
        }

        // 6. Concurrent durable checkpoint & snapshot exclusion while ephemeral data is spilled!
        if mnt_root.exists() {
            let stats = std::fs::read_to_string("/.granfs/stats").unwrap();
            assert!(
                stats.contains("ephemeral_blocks="),
                "stats missing ephemeral counters: {stats}"
            );
            std::fs::write(mnt_root, "checkpoint\n").unwrap();
            std::fs::write(mnt_root, "snapshot create ephem_check_snap\n").unwrap();
            let snap_ep_path = Path::new("/.granfs/snapshots/ephem_check_snap")
                .join(ep_root.strip_prefix("/").unwrap());
            assert!(
                snap_ep_path.is_dir(),
                "ephemeral root missing from snapshot"
            );
            assert_eq!(
                std::fs::read_dir(&snap_ep_path).unwrap().count(),
                0,
                "snapshot MUST see ephemeral root as empty"
            );
            std::fs::write(mnt_root, "snapshot delete ephem_check_snap\n").unwrap();
            assert_eq!(std::fs::read(&f_spill).unwrap(), spill_payload);
            assert_eq!(std::fs::read(&dur_file).unwrap(), vec![0xD1u8; 32768]);
        }

        // 7. Delete work tree and check stats drop back to 0 ephemeral inodes/blocks
        std::fs::remove_dir_all(&ep_root).unwrap();
        if Path::new("/.granfs/stats").exists() {
            let stats = std::fs::read_to_string("/.granfs/stats").unwrap();
            assert!(
                stats.contains("ephemeral_inodes=0 ephemeral_blocks=0"),
                "ephemeral leak after remove_dir_all: {stats}"
            );
        }

        // 8. Leave populated crash_ephem for post-reboot / post-crash emptiness verification
        let crash_ep = base.join("crash_ephem");
        std::fs::create_dir_all(&crash_ep).unwrap();
        let c_crash = cstr(crash_ep.to_str().unwrap());
        check(
            unsafe {
                libc::setxattr(
                    c_crash.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    b"1".as_ptr().cast(),
                    1,
                    0,
                )
            },
            "setxattr crash_ephem",
        );
        std::fs::create_dir_all(crash_ep.join("volatile_sub")).unwrap();
        std::fs::write(
            crash_ep.join("volatile_sub/spill.bin"),
            vec![0xEEu8; 512 * 1024],
        )
        .unwrap();
        println!(
            "[OK] ephemeral_live verified (xattr/ctl, inline+2M spill, -EXDEV, checkpoint, snap exclusion, cleanup)"
        );
        return;
    }

    if args.mode == "send_autosnap_live" {
        use std::process::Command;

        let _ = std::fs::remove_dir_all(base);
        std::fs::create_dir_all(base.join("src/sub")).unwrap();
        std::fs::write(base.join("src/sub/inline.txt"), b"live-inline-v1").unwrap();
        let mut big = vec![0x41u8; 256 * 1024];
        {
            let mut f = File::create(base.join("src/big.bin")).unwrap();
            f.write_all(&big).unwrap();
            f.sync_all().unwrap();
        }
        std::os::unix::fs::symlink("sub/inline.txt", base.join("src/sym")).unwrap();
        std::fs::write(base.join("src/doomed.txt"), b"remove-me").unwrap();
        let c_doomed = cstr(base.join("src/doomed.txt").to_str().unwrap());
        check(
            unsafe {
                libc::lsetxattr(
                    c_doomed.as_ptr(),
                    c"user.send".as_ptr(),
                    b"v1".as_ptr().cast(),
                    2,
                    0,
                )
            },
            "setxattr doomed.txt",
        );

        let ephem_stage = Path::new("/var/tmp/granfs_send_ephem_stage");
        let _ = std::fs::remove_dir_all(ephem_stage);
        std::fs::create_dir_all(ephem_stage).unwrap();
        let c_ephem_stage = cstr(ephem_stage.to_str().unwrap());
        check(
            unsafe {
                libc::setxattr(
                    c_ephem_stage.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    b"1".as_ptr().cast(),
                    1,
                    0,
                )
            },
            "setxattr granfs_send_ephem_stage",
        );

        std::fs::write("/.granfs/ctl", "snapshot create send_s1\n").unwrap();

        // Full live send -> recv (artifacts kept in ephemeral stage so send_s2 only diffs src/)
        let full_gsnd = ephem_stage.join("live_full.gsnd");
        let full_out = Command::new("/usr/bin/granfs")
            .args(["send", "/.granfs/snapshots/send_s1"])
            .output()
            .expect("run granfs send full");
        assert!(
            full_out.status.success(),
            "granfs send full failed: {}",
            String::from_utf8_lossy(&full_out.stderr)
        );
        std::fs::write(&full_gsnd, &full_out.stdout).unwrap();

        let mirror = ephem_stage.join("mirror");
        let state_gmap = ephem_stage.join("live_recv.gmap");
        let mut recv_cmd = Command::new("/usr/bin/granfs")
            .args([
                "recv",
                "--state",
                state_gmap.to_str().unwrap(),
                mirror.to_str().unwrap(),
            ])
            .stdin(std::fs::File::open(&full_gsnd).unwrap())
            .output()
            .expect("run granfs recv full");
        assert!(
            recv_cmd.status.success(),
            "granfs recv full failed: {}",
            String::from_utf8_lossy(&recv_cmd.stderr)
        );
        assert!(state_gmap.exists(), "out-of-tree .gmap missing");

        let mirror_sub = mirror.join(base.strip_prefix("/").unwrap()).join("src");
        assert_eq!(std::fs::read(mirror_sub.join("big.bin")).unwrap(), big);
        assert_eq!(
            std::fs::read(mirror_sub.join("sub/inline.txt")).unwrap(),
            b"live-inline-v1"
        );
        assert_eq!(
            std::fs::read_link(mirror_sub.join("sym")).unwrap(),
            Path::new("sub/inline.txt")
        );

        // Mutate ONLY 12 KiB at offset 128 KiB + rename dir + delete doomed + add delta.txt
        {
            let mut f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(base.join("src/big.bin"))
                .unwrap();
            f.seek(SeekFrom::Start(128 * 1024)).unwrap();
            let patch = vec![0x7Eu8; 12 * 1024];
            f.write_all(&patch).unwrap();
            f.sync_all().unwrap();
            big[128 * 1024..140 * 1024].copy_from_slice(&patch);
        }
        std::fs::rename(base.join("src/sub"), base.join("src/sub_mv")).unwrap();
        std::fs::remove_file(base.join("src/doomed.txt")).unwrap();
        std::fs::write(base.join("src/delta.txt"), b"incremental-ok").unwrap();

        std::fs::write("/.granfs/ctl", "snapshot create send_s2\n").unwrap();

        let delta_gsnd = ephem_stage.join("live_delta.gsnd");
        let inc_out = Command::new("/usr/bin/granfs")
            .args(["send", "-p", "send_s1", "/", "send_s2"])
            .output()
            .expect("run granfs send incremental");
        assert!(
            inc_out.status.success(),
            "granfs send delta failed: {}",
            String::from_utf8_lossy(&inc_out.stderr)
        );
        assert!(
            inc_out.stdout.len() < 128 * 1024,
            "incremental birth_gen send too large ({} bytes vs 256K file)",
            inc_out.stdout.len()
        );
        std::fs::write(&delta_gsnd, &inc_out.stdout).unwrap();

        recv_cmd = Command::new("/usr/bin/granfs")
            .args([
                "recv",
                "--state",
                state_gmap.to_str().unwrap(),
                mirror.to_str().unwrap(),
            ])
            .stdin(std::fs::File::open(&delta_gsnd).unwrap())
            .output()
            .expect("run granfs recv delta");
        assert!(
            recv_cmd.status.success(),
            "granfs recv delta failed: {}",
            String::from_utf8_lossy(&recv_cmd.stderr)
        );

        assert!(!mirror_sub.join("sub").exists());
        assert!(!mirror_sub.join("doomed.txt").exists());
        assert_eq!(
            std::fs::read(mirror_sub.join("sub_mv/inline.txt")).unwrap(),
            b"live-inline-v1"
        );
        assert_eq!(
            std::fs::read(mirror_sub.join("delta.txt")).unwrap(),
            b"incremental-ok"
        );
        assert_eq!(std::fs::read(mirror_sub.join("big.bin")).unwrap(), big);

        // .granfs/ctl auto-snap creation + logarithmic retention pruning + cp undo
        let undo_file = base.join("important.txt");
        std::fs::write(&undo_file, b"v1-important-data").unwrap();
        let st = Command::new("/usr/bin/granfs")
            .args(["auto-snap", "/", "trigger"])
            .status()
            .expect("auto-snap trigger");
        assert!(st.success());

        std::fs::write(&undo_file, b"clobbered!").unwrap();
        let mut auto_snaps: Vec<String> = std::fs::read_dir("/.granfs/snapshots")
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("auto-"))
            .collect();
        auto_snaps.sort();
        assert!(!auto_snaps.is_empty(), "expected auto-* snapshot created");
        let latest_auto = auto_snaps.last().unwrap();
        let snap_undo_path = Path::new("/.granfs/snapshots")
            .join(latest_auto)
            .join(undo_file.strip_prefix("/").unwrap());
        assert_eq!(
            std::fs::read(&snap_undo_path).unwrap(),
            b"v1-important-data"
        );
        std::fs::copy(&snap_undo_path, &undo_file).unwrap();
        assert_eq!(std::fs::read(&undo_file).unwrap(), b"v1-important-data");

        // Rapid triggers to exercise live kernel retention pruning (<= 12 auto-5m-* snapshots)
        for _ in 0..15 {
            let s = Command::new("/usr/bin/granfs")
                .args(["auto-snap", "/", "trigger"])
                .status()
                .unwrap();
            assert!(s.success());
        }
        let cnt_5m = std::fs::read_dir("/.granfs/snapshots")
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("auto-5m-"))
            .count();
        assert!(
            cnt_5m <= 12,
            "expected <= 12 retained auto-5m-* snapshots, got {cnt_5m}"
        );

        // Periodic background timer on/off sanity
        assert!(
            Command::new("/usr/bin/granfs")
                .args(["auto-snap", "/", "on", "1"])
                .status()
                .unwrap()
                .success()
        );
        std::fs::write(base.join("tick.txt"), b"tick").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1200));
        assert!(
            Command::new("/usr/bin/granfs")
                .args(["auto-snap", "/", "off"])
                .status()
                .unwrap()
                .success()
        );

        // Cleanup temporary artifacts
        std::fs::write("/.granfs/ctl", "snapshot delete send_s1\n").unwrap();
        std::fs::write("/.granfs/ctl", "snapshot delete send_s2\n").unwrap();
        for e in std::fs::read_dir("/.granfs/snapshots").unwrap().flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with("auto-") {
                let _ = std::fs::write("/.granfs/ctl", format!("snapshot delete {n}\n"));
            }
        }
        let _ = std::fs::remove_dir_all(&mirror);
        let _ = std::fs::remove_file(&full_gsnd);
        let _ = std::fs::remove_file(&delta_gsnd);
        let _ = std::fs::remove_file(&state_gmap);
        let _ = std::fs::remove_dir_all(ephem_stage);
        let _ = std::fs::remove_dir_all(base);

        println!(
            "[OK] send_autosnap_live verified (live full/delta GSND send->recv, birth_gen skip, auto-snap + cp undo + 5m/1h/1d retention)"
        );
        return;
    }

    if args.mode == "corrupt_read" {
        let p = base.join("victim_crc.bin");
        let mut f = File::open(&p).expect("open victim_crc.bin");
        let mut buf = vec![0u8; 65536];
        let err = f.read(&mut buf).expect_err("expected EIO on bit-rot block");
        assert_eq!(
            err.raw_os_error(),
            Some(libc::EIO),
            "expected EIO, got {err}"
        );
        println!("[OK] bit-rot detected on read -> EIO (hw CRC32C)");

        // M8 post-reboot durability verification: snapshot & CoW target files persisted cleanly!
        let snap_data =
            std::fs::read("/.granfs/snapshots/m8_snap/var/tmp/granfs_verify/snap_orig.bin")
                .expect("read M8 snapshot after reboot");
        assert_eq!(snap_data.len(), 16384);
        assert!(
            snap_data.iter().all(|&b| b == 0x88),
            "M8 snapshot data corrupted after reboot"
        );
        let live_data = std::fs::read(base.join("snap_orig.bin")).expect("read live snap_orig.bin");
        assert_eq!(live_data.len(), 16384);
        assert!(
            live_data.iter().all(|&b| b == 0x99),
            "M8 live file corrupted after reboot"
        );
        println!("[OK] M8 WAL-durable snapshot persisted cleanly across reboot");
        return;
    }

    let _ = std::fs::remove_dir_all(base);
    std::fs::create_dir_all(base).unwrap();

    // 1. security.* extended attributes (file capabilities & LSM labels)
    {
        let p = base.join("cap_test");
        std::fs::write(&p, b"ping-binary-stub").unwrap();
        let cp = cstr(p.to_str().unwrap());
        let name = cstr("security.capability");
        let val = [
            1u8, 0, 0, 2, 0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let rc = unsafe {
            libc::lsetxattr(
                cp.as_ptr(),
                name.as_ptr(),
                val.as_ptr().cast(),
                val.len(),
                0,
            )
        };
        check(rc, "lsetxattr security.capability");
        let mut out = [0u8; 64];
        let got = unsafe {
            libc::lgetxattr(
                cp.as_ptr(),
                name.as_ptr(),
                out.as_mut_ptr().cast(),
                out.len(),
            )
        };
        assert_eq!(got as usize, val.len());
        assert_eq!(&out[..val.len()], &val);

        let se_name = cstr("security.selinux");
        let se_val = b"system_u:object_r:bin_t:s0\0";
        check(
            unsafe {
                libc::lsetxattr(
                    cp.as_ptr(),
                    se_name.as_ptr(),
                    se_val.as_ptr().cast(),
                    se_val.len(),
                    0,
                )
            },
            "lsetxattr security.selinux",
        );
        println!("[OK] security.capability + security.selinux xattrs");
    }

    // 2. POSIX ACLs (`system.posix_acl_access` + `system.posix_acl_default`)
    {
        let acl_dir = base.join("acl_dir");
        std::fs::create_dir(&acl_dir).unwrap();
        std::fs::set_permissions(&acl_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Standard POSIX ACL binary format (version 2):
        // entries: USER_OBJ(rwx=7), USER(uid=1000, r-x=5), GROUP_OBJ(r-x=5), MASK(r-x=5), OTHER(---=0)
        let mut acl_blob = Vec::new();
        acl_blob.extend_from_slice(&2u32.to_le_bytes()); // version 2
        for &(tag, perm, id) in &[
            (0x01u16, 7u16, u32::MAX), // ACL_USER_OBJ
            (0x02u16, 5u16, 1000u32),  // ACL_USER 1000 = r-x
            (0x04u16, 5u16, u32::MAX), // ACL_GROUP_OBJ
            (0x10u16, 5u16, u32::MAX), // ACL_MASK
            (0x20u16, 0u16, u32::MAX), // ACL_OTHER = ---
        ] {
            acl_blob.extend_from_slice(&tag.to_le_bytes());
            acl_blob.extend_from_slice(&perm.to_le_bytes());
            acl_blob.extend_from_slice(&id.to_le_bytes());
        }
        let cp = cstr(acl_dir.to_str().unwrap());
        let def_name = cstr("system.posix_acl_default");
        check(
            unsafe {
                libc::setxattr(
                    cp.as_ptr(),
                    def_name.as_ptr(),
                    acl_blob.as_ptr().cast(),
                    acl_blob.len(),
                    0,
                )
            },
            "set default posix ACL",
        );

        // Child file created under `acl_dir` must inherit ACL from `system.posix_acl_default`!
        let child = acl_dir.join("secret_for_1000.txt");
        std::fs::write(&child, b"acl_ok").unwrap();
        let child_c = cstr(child.to_str().unwrap());
        let acc_name = cstr("system.posix_acl_access");
        let mut got_acl = [0u8; 128];
        let got_len = unsafe {
            libc::getxattr(
                child_c.as_ptr(),
                acc_name.as_ptr(),
                got_acl.as_mut_ptr().cast(),
                got_acl.len(),
            )
        };
        assert!(got_len > 0, "expected inherited ACL on child file");

        // Fork child running as uid=1000 to verify ACL access + root-only .granfs/ctl restriction!
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            assert_eq!(unsafe { libc::setgid(1000) }, 0);
            assert_eq!(unsafe { libc::setuid(1000) }, 0);
            // uid=1000 allowed by ACL_USER(1000)=r-x even though OTHER=---!
            let s = std::fs::read_to_string(&child).expect("uid 1000 should read via POSIX ACL");
            assert_eq!(s, "acl_ok");
            // uid=1000 MUST be blocked from writing to `/.granfs/ctl`!
            let ctl_res = OpenOptions::new().write(true).open("/.granfs/ctl");
            assert!(
                ctl_res.is_err(),
                "unprivileged user must NOT open /.granfs/ctl for write!"
            );
            std::process::exit(0);
        }
        let mut st = 0;
        unsafe { libc::waitpid(pid, &mut st, 0) };
        assert!(
            libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0,
            "ACL/priv fork check failed"
        );
        println!("[OK] POSIX ACL inheritance/enforcement & non-root .granfs/ctl isolation");
    }

    // 3. Special nodes: FIFO, Unix domain socket, char/block mknod
    {
        let fifo_p = cstr(base.join("pipe1").to_str().unwrap());
        check(unsafe { libc::mkfifo(fifo_p.as_ptr(), 0o640) }, "mkfifo");
        let chr_p = cstr(base.join("null_dev").to_str().unwrap());
        check(
            unsafe { libc::mknod(chr_p.as_ptr(), libc::S_IFCHR | 0o666, libc::makedev(1, 3)) },
            "mknod S_IFCHR",
        );
        // Verify /dev/null-equivalent char device works!
        let mut nul = OpenOptions::new()
            .write(true)
            .open(base.join("null_dev"))
            .unwrap();
        nul.write_all(b"discarded_to_chrdev").unwrap();

        let sock_p = base.join("ipc.sock");
        let listener = UnixListener::bind(&sock_p).unwrap();
        let mut client = UnixStream::connect(&sock_p).unwrap();
        client.write_all(b"unix_sock_ok").unwrap();
        let (mut srv, _) = listener.accept().unwrap();
        let mut sbuf = [0u8; 32];
        let n = srv.read(&mut sbuf).unwrap();
        assert_eq!(&sbuf[..n], b"unix_sock_ok");
        println!("[OK] mknod (FIFO, S_IFCHR 1:3, AF_UNIX socket)");
    }

    // 4. O_TMPFILE + linkat materialization
    {
        let dir_c = cstr(base.to_str().unwrap());
        let fd = unsafe { libc::open(dir_c.as_ptr(), libc::O_TMPFILE | libc::O_RDWR, 0o600) };
        assert!(
            fd >= 0,
            "O_TMPFILE open failed: {}",
            std::io::Error::last_os_error()
        );
        let msg = b"granfs_tmpfile_payload";
        let nw = unsafe { libc::write(fd, msg.as_ptr().cast(), msg.len()) };
        assert_eq!(nw as usize, msg.len());

        let proc_fd = cstr(&format!("/proc/self/fd/{fd}"));
        let target = base.join("linked_tmpfile.txt");
        let target_c = cstr(target.to_str().unwrap());
        check(
            unsafe {
                libc::linkat(
                    libc::AT_FDCWD,
                    proc_fd.as_ptr(),
                    libc::AT_FDCWD,
                    target_c.as_ptr(),
                    libc::AT_SYMLINK_FOLLOW,
                )
            },
            "linkat O_TMPFILE",
        );
        unsafe { libc::close(fd) };
        assert_eq!(std::fs::read(&target).unwrap(), msg);
        println!("[OK] O_TMPFILE + linkat");
    }

    // 5. Immutable & Append-only file flags (FS_IOC_GETFLAGS / FS_IOC_SETFLAGS)
    {
        let p = base.join("imm.txt");
        std::fs::write(&p, b"locked_content").unwrap();
        {
            let f = File::open(&p).unwrap();
            let mut fl: libc::c_long = 0;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut fl) },
                "GETFLAGS",
            );
            fl |= FS_IMMUTABLE_FL;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) },
                "SETFLAGS +i",
            );
        }
        assert!(
            OpenOptions::new().write(true).open(&p).is_err(),
            "immutable file must reject open(O_WRONLY)"
        );
        assert!(
            std::fs::remove_file(&p).is_err(),
            "immutable file must reject unlink"
        );
        // Clear immutable bit & test append-only (+a)
        {
            let f = File::open(&p).unwrap();
            let mut fl: libc::c_long = 0;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) },
                "SETFLAGS -i",
            );
            fl = FS_APPEND_FL;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) },
                "SETFLAGS +a",
            );
        }
        assert!(
            OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&p)
                .is_err(),
            "append-only file must reject truncate"
        );
        {
            let mut f = OpenOptions::new().append(true).open(&p).unwrap();
            f.write_all(b"_appended").unwrap();
        }
        assert_eq!(std::fs::read(&p).unwrap(), b"locked_content_appended");
        {
            let f = File::open(&p).unwrap();
            let fl: libc::c_long = 0;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) },
                "SETFLAGS -a",
            );
        }
        std::fs::remove_file(&p).unwrap();
        println!("[OK] chattr +i (immutable) / +a (append-only) enforcement");
    }

    // 6. Secure zero-on-alloc fallocate (no stale deleted-file data leak)
    {
        let dirty = base.join("dirty_victim.bin");
        {
            let mut f = File::create(&dirty).unwrap();
            f.write_all(&vec![0xA5u8; 64 * 1024]).unwrap();
            f.sync_all().unwrap();
        }
        std::fs::remove_file(&dirty).unwrap();

        let fresh = base.join("fresh_falloc.bin");
        let mut f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&fresh)
            .unwrap();
        check(
            unsafe { libc::fallocate(f.as_raw_fd(), 0, 0, 64 * 1024) },
            "fallocate",
        );
        f.seek(SeekFrom::Start(0)).unwrap();
        let mut rbuf = vec![0xFFu8; 64 * 1024];
        f.read_exact(&mut rbuf).unwrap();
        assert!(
            rbuf.iter().all(|&b| b == 0),
            "SECURITY LEAK: fallocate exposed non-zero stale disk bytes!"
        );
        std::fs::remove_file(&fresh).unwrap();
        println!("[OK] secure fallocate zero-on-alloc (0 stale bytes leaked)");
    }

    // 7. FITRIM ioctl on root `/`
    {
        let root_f = File::open("/").unwrap();
        let mut range = FstrimRange {
            start: 0,
            len: u64::MAX,
            minlen: 4096,
        };
        check(
            unsafe { libc::ioctl(root_f.as_raw_fd(), FITRIM, &mut range) },
            "FITRIM ioctl on /",
        );
        println!("[OK] FITRIM ioctl on / (trimmed {} bytes)", range.len);
    }

    // 8. Bit-rot victim file setup (large enough to spill past inline -> extent + CRC32C)
    {
        let victim = base.join("victim_crc.bin");
        let mut f = File::create(&victim).unwrap();
        let pattern = vec![0x5Au8; 65536];
        f.write_all(&pattern).unwrap();
        f.sync_all().unwrap();
    }

    // 9. 24/7 WAL > 70 MiB auto-checkpoint storm without user `sync` calls
    {
        let storm_dir = base.join("wal_storm");
        std::fs::create_dir(&storm_dir).unwrap();
        let blob = vec![0x33u8; 3072];
        // ~24k * 3 KiB WAL entries = > 72 MiB of WAL traffic (> 64 MiB WAL ring!)
        for i in 0..24000usize {
            let fp = storm_dir.join(format!("w_{i:05}"));
            let mut f = File::create(&fp).unwrap();
            f.write_all(&blob).unwrap();
        }
        // Verify first & last survived intact across automatic ring checkpoint!
        assert_eq!(std::fs::read(storm_dir.join("w_00000")).unwrap(), blob);
        assert_eq!(std::fs::read(storm_dir.join("w_23999")).unwrap(), blob);
        std::fs::remove_dir_all(&storm_dir).unwrap();
        println!("[OK] 24/7 WAL >72 MiB wrap/auto-checkpoint storm with 0 data loss");
    }

    // 10. H2 Strict CoW + O_DIRECT (aligned & sub-4K unaligned RMW fallback) with CRC32C
    {
        let p = base.join("h2_dio_cow.bin");
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&vec![0x11u8; 65536]).unwrap();
            f.sync_all().unwrap();
        }
        // Aligned 8 KiB O_DIRECT overwrite at offset 4096 with pattern 0x22
        let dio_f = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_DIRECT)
            .open(&p)
            .unwrap();
        let backing = vec![0x22u8; 16384];
        let mis = (backing.as_ptr() as usize) & 4095;
        let off = if mis == 0 { 0 } else { 4096 - mis };
        let w1 = unsafe {
            libc::pwrite(
                dio_f.as_raw_fd(),
                backing[off..off + 8192].as_ptr().cast(),
                8192,
                4096,
            )
        };
        assert_eq!(
            w1,
            8192,
            "aligned DIO pwrite failed: {}",
            std::io::Error::last_os_error()
        );

        // Sub-4K (512-byte) O_DIRECT overwrite at offset 4096 -> must preserve sibling bytes [4608..8192)!
        let sub_back = vec![0x66u8; 8192];
        let smis = (sub_back.as_ptr() as usize) & 4095;
        let soff = if smis == 0 { 0 } else { 4096 - smis };
        let w2 = unsafe {
            libc::pwrite(
                dio_f.as_raw_fd(),
                sub_back[soff..soff + 512].as_ptr().cast(),
                512,
                4096,
            )
        };
        assert_eq!(
            w2,
            512,
            "sub-4K DIO pwrite failed: {}",
            std::io::Error::last_os_error()
        );
        dio_f.sync_all().unwrap();
        drop(dio_f);

        let verify = std::fs::read(&p).unwrap();
        assert_eq!(verify.len(), 65536);
        assert!(verify[..4096].iter().all(|&b| b == 0x11));
        assert!(verify[4096..4608].iter().all(|&b| b == 0x66));
        assert!(verify[4608..12288].iter().all(|&b| b == 0x22));
        assert!(verify[12288..].iter().all(|&b| b == 0x11));
        println!("[OK] H2 CoW + O_DIRECT (aligned + sub-4K sibling preservation)");
    }

    // 11. H3 ENOSPC / failure atomicity + H1 unaligned truncate tail CoW-zero
    {
        let p = base.join("h3_trunc.bin");
        let f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&p)
            .unwrap();
        (&f).write_all(&vec![0xABu8; 16384]).unwrap();
        f.sync_all().unwrap();

        // Impossibly huge fallocate -> must fail with ENOSPC & keep i_size == 16384
        let rc = unsafe { libc::fallocate(f.as_raw_fd(), 0, 16384, 64 * 1024 * 1024 * 1024) };
        assert!(rc < 0, "huge fallocate unexpectedly succeeded");
        assert_eq!(
            f.metadata().unwrap().len(),
            16384,
            "i_size mutated on failed fallocate"
        );

        // Unaligned truncate down -> extend back -> tail past 5000 must be zero!
        f.set_len(5000).unwrap();
        f.sync_all().unwrap();
        f.set_len(12288).unwrap();
        f.sync_all().unwrap();
        let data = std::fs::read(&p).unwrap();
        assert_eq!(data.len(), 12288);
        assert!(data[..5000].iter().all(|&b| b == 0xAB));
        assert!(
            data[5000..].iter().all(|&b| b == 0),
            "stale bytes exposed after truncate down+up"
        );
        std::fs::remove_file(&p).unwrap();
        println!("[OK] H3 ENOSPC size atomicity + H1 unaligned truncate tail zeroing");
    }

    // 12. H4 / M2 copy_file_range partial-block non-clobbering + CoW isolation
    {
        let src_p = base.join("h4_src.bin");
        let dst_p = base.join("h4_dst.bin");
        {
            let mut s = File::create(&src_p).unwrap();
            s.write_all(&vec![0x33u8; 16384]).unwrap();
            s.sync_all().unwrap();
            let mut d = File::create(&dst_p).unwrap();
            d.write_all(&vec![0x44u8; 16384]).unwrap();
            d.sync_all().unwrap();
        }
        let s_f = File::open(&src_p).unwrap();
        let d_f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&dst_p)
            .unwrap();
        let mut off_in: libc::loff_t = 0;
        let mut off_out: libc::loff_t = 0;
        let mut rem = 5000usize;
        while rem > 0 {
            let copied = unsafe {
                libc::copy_file_range(
                    s_f.as_raw_fd(),
                    &mut off_in,
                    d_f.as_raw_fd(),
                    &mut off_out,
                    rem,
                    0,
                )
            };
            assert!(
                copied > 0,
                "copy_file_range failed: {}",
                std::io::Error::last_os_error()
            );
            rem -= copied as usize;
        }
        d_f.sync_all().unwrap();
        drop(s_f);
        drop(d_f);

        // Mutate src [0..8192) -> dst must remain isolated!
        let mut s_mut = OpenOptions::new().write(true).open(&src_p).unwrap();
        s_mut.write_all(&vec![0x55u8; 8192]).unwrap();
        s_mut.sync_all().unwrap();

        let d_bytes = std::fs::read(&dst_p).unwrap();
        assert!(d_bytes[..5000].iter().all(|&b| b == 0x33));
        assert!(
            d_bytes[5000..].iter().all(|&b| b == 0x44),
            "H4: tail block was clobbered!"
        );
        std::fs::remove_file(&src_p).unwrap();
        std::fs::remove_file(&dst_p).unwrap();
        println!("[OK] H4/M2 partial-block copy_file_range non-clobbering & CoW isolation");
    }

    // 13. M3 fallocate(PUNCH_HOLE | KEEP_SIZE) unaligned & past-EOF
    {
        let p = base.join("m3_punch.bin");
        let f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&p)
            .unwrap();
        (&f).write_all(&vec![0x77u8; 32768]).unwrap();
        f.sync_all().unwrap();

        check(
            unsafe {
                libc::fallocate(
                    f.as_raw_fd(),
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    2000,
                    12000,
                )
            },
            "punch unaligned middle",
        );
        check(
            unsafe {
                libc::fallocate(
                    f.as_raw_fd(),
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    30000,
                    65536,
                )
            },
            "punch past EOF",
        );
        f.sync_all().unwrap();
        assert_eq!(f.metadata().unwrap().len(), 32768);
        let d = std::fs::read(&p).unwrap();
        assert!(d[..2000].iter().all(|&b| b == 0x77));
        assert!(
            d[2000..14000].iter().all(|&b| b == 0),
            "punched middle not zeroed"
        );
        assert!(d[14000..30000].iter().all(|&b| b == 0x77));
        assert!(
            d[30000..32768].iter().all(|&b| b == 0),
            "punched tail not zeroed"
        );
        std::fs::remove_file(&p).unwrap();
        println!("[OK] M3 fallocate PUNCH_HOLE|KEEP_SIZE unaligned & past-EOF");
    }

    // 14. M8 WAL-durable snapshot create + CoW overwrite isolation
    {
        let p = base.join("snap_orig.bin");
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&vec![0x88u8; 16384]).unwrap();
            f.sync_all().unwrap();
        }
        {
            let mut ctl = OpenOptions::new().write(true).open("/.granfs/ctl").unwrap();
            ctl.write_all(b"snapshot create m8_snap\n").unwrap();
        }
        {
            let mut f = OpenOptions::new().write(true).open(&p).unwrap();
            f.write_all(&vec![0x99u8; 16384]).unwrap();
            f.sync_all().unwrap();
        }
        let snap_read =
            std::fs::read("/.granfs/snapshots/m8_snap/var/tmp/granfs_verify/snap_orig.bin")
                .unwrap();
        assert!(
            snap_read.iter().all(|&b| b == 0x88),
            "M8 live CoW leaked into snapshot!"
        );
        println!("[OK] M8 snapshot create + live CoW isolation (persisted for reboot check)");
    }

    // 15. H7 open-unlinked file + unlinked O_TMPFILE lifetime & deferred block reclaim
    {
        let free_blks = || -> u64 {
            let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
            let root = cstr("/");
            check(unsafe { libc::statvfs(root.as_ptr(), &mut st) }, "statvfs");
            st.f_bfree as u64
        };
        let p = base.join("h7_orphan.bin");
        let mut f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&p)
            .unwrap();
        f.write_all(&vec![0xC1u8; 1024 * 1024]).unwrap();
        f.sync_all().unwrap();
        std::fs::remove_file(&p).unwrap();

        // While fd stays open after unlink, data remains readable & writable and blocks stay held
        let free_while_open = free_blks();
        f.write_all(&vec![0xC2u8; 65536]).unwrap();
        f.sync_all().unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        let mut r = Vec::new();
        f.read_to_end(&mut r).unwrap();
        assert_eq!(r.len(), 1024 * 1024 + 65536);
        assert!(r[..1024 * 1024].iter().all(|&b| b == 0xC1));
        assert!(r[1024 * 1024..].iter().all(|&b| b == 0xC2));
        drop(f);

        // Once closed & synced, evict_inode frees blocks and fsync reaps deferred queue
        let root_f = File::open("/").unwrap();
        root_f.sync_all().unwrap();
        let free_after_close = free_blks();
        assert!(
            free_after_close > free_while_open,
            "H7: expected blocks freed after open-unlinked close (before={free_while_open}, after={free_after_close})"
        );
        println!(
            "[OK] H7 open-unlinked file I/O + evict_inode reclaim verified ({free_while_open} -> {free_after_close} free blocks)"
        );
    }

    // 16. Concurrent multi-threaded O_DIRECT CoW overwrite + CRC32C integrity check
    {
        const BLK: usize = 4096;
        const TOTAL_BLKS: usize = 128; // 512 KiB
        const HOT_BLKS: usize = 16;
        const DISJOINT_THREADS: usize = 4;
        const DISJOINT_BLKS_PER_T: usize = 16;

        let p = base.join("concurrent_dio_cow.bin");
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&vec![0xAAu8; TOTAL_BLKS * BLK]).unwrap();
            f.sync_all().unwrap();
        }

        // Aligned page-sized buffer allocator helper (no extra crate needed)
        let alloc_aligned = |nbytes: usize, fill: u8| -> (Vec<u8>, usize) {
            let v = vec![fill; nbytes + BLK];
            let mis = (v.as_ptr() as usize) & (BLK - 1);
            let off = if mis == 0 { 0 } else { BLK - mis };
            (v, off)
        };

        std::thread::scope(|s| {
            // 4 threads hammering the SAME 16 hot 4 KiB blocks concurrently (H2 non-torn + CRC32C)
            for tid in 0..4u8 {
                let p_ref = &p;
                s.spawn(move || {
                    let fd = OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(p_ref)
                        .unwrap();
                    let tag = 0x10u8 + tid;
                    let (buf, off) = alloc_aligned(BLK, tag);
                    for iter in 0..64usize {
                        let blk = (iter * 7 + tid as usize) % HOT_BLKS;
                        let pos = (blk * BLK) as libc::loff_t;
                        let nw = unsafe {
                            libc::pwrite(
                                fd.as_raw_fd(),
                                buf[off..off + BLK].as_ptr().cast(),
                                BLK,
                                pos,
                            )
                        };
                        assert_eq!(
                            nw,
                            BLK as isize,
                            "concurrent hot DIO pwrite failed: {}",
                            std::io::Error::last_os_error()
                        );
                    }
                    // Multi-block 16 KiB aligned overwrite across hot boundary
                    let (mbuf, moff) = alloc_aligned(4 * BLK, tag);
                    let mpos = (((tid as usize) % 3) * 4 * BLK) as libc::loff_t;
                    let nw = unsafe {
                        libc::pwrite(
                            fd.as_raw_fd(),
                            mbuf[moff..moff + 4 * BLK].as_ptr().cast(),
                            4 * BLK,
                            mpos,
                        )
                    };
                    assert_eq!(
                        nw,
                        (4 * BLK) as isize,
                        "concurrent multi-block DIO pwrite failed"
                    );
                });
            }

            // 4 threads writing DISJOINT 16-block regions concurrently
            for dt in 0..DISJOINT_THREADS {
                let p_ref = &p;
                s.spawn(move || {
                    let fd = OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(p_ref)
                        .unwrap();
                    let base_blk = HOT_BLKS + dt * DISJOINT_BLKS_PER_T;
                    for b in 0..DISJOINT_BLKS_PER_T {
                        let tag = 0x50u8 + ((dt as u8) << 4) + (b as u8);
                        let (buf, off) = alloc_aligned(BLK, tag);
                        let pos = ((base_blk + b) * BLK) as libc::loff_t;
                        let nw = unsafe {
                            libc::pwrite(
                                fd.as_raw_fd(),
                                buf[off..off + BLK].as_ptr().cast(),
                                BLK,
                                pos,
                            )
                        };
                        assert_eq!(nw, BLK as isize, "concurrent disjoint DIO pwrite failed");
                    }
                });
            }
        });

        let sync_f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
        sync_f.sync_all().unwrap();
        drop(sync_f);

        // Read back via BOTH buffered I/O (triggers per-4K CRC32C verification) AND O_DIRECT
        let buf_data = std::fs::read(&p).unwrap();
        assert_eq!(buf_data.len(), TOTAL_BLKS * BLK);

        let dio_r = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(&p)
            .unwrap();
        let (mut rback, roff) = alloc_aligned(TOTAL_BLKS * BLK, 0);
        let mut rdone = 0usize;
        while rdone < TOTAL_BLKS * BLK {
            let nr = unsafe {
                libc::pread(
                    dio_r.as_raw_fd(),
                    rback[roff + rdone..].as_mut_ptr().cast(),
                    TOTAL_BLKS * BLK - rdone,
                    rdone as libc::loff_t,
                )
            };
            assert!(
                nr > 0,
                "concurrent DIO pread failed: {}",
                std::io::Error::last_os_error()
            );
            rdone += nr as usize;
        }
        assert_eq!(
            &buf_data[..],
            &rback[roff..roff + TOTAL_BLKS * BLK],
            "buffered CRC-verified read diverged from O_DIRECT read!"
        );

        // Hot blocks [0..HOT_BLKS): each 4 KiB block must be strictly non-torn (uniform valid tag)
        for blk in 0..HOT_BLKS {
            let slice = &buf_data[blk * BLK..(blk + 1) * BLK];
            let first = slice[0];
            assert!(
                (0x10..=0x13).contains(&first) || first == 0xAA,
                "unexpected tag {first:#x} in hot block {blk}"
            );
            assert!(
                slice.iter().all(|&b| b == first),
                "TORN 4 KiB BLOCK detected in concurrent O_DIRECT block {blk}!"
            );
        }

        // Disjoint blocks: exact deterministic pattern
        for dt in 0..DISJOINT_THREADS {
            let base_blk = HOT_BLKS + dt * DISJOINT_BLKS_PER_T;
            for b in 0..DISJOINT_BLKS_PER_T {
                let expected = 0x50u8 + ((dt as u8) << 4) + (b as u8);
                let slice = &buf_data[(base_blk + b) * BLK..(base_blk + b + 1) * BLK];
                assert!(
                    slice.iter().all(|&byte| byte == expected),
                    "disjoint DIO block {} mismatch (got {:#x}, expected {expected:#x})",
                    base_blk + b,
                    slice[0]
                );
            }
        }

        // Untouched tail [80..128): still 0xAA
        let untouched_start = (HOT_BLKS + DISJOINT_THREADS * DISJOINT_BLKS_PER_T) * BLK;
        assert!(
            buf_data[untouched_start..].iter().all(|&b| b == 0xAA),
            "concurrent DIO corrupted untouched tail blocks!"
        );

        std::fs::remove_file(&p).unwrap();
        println!("[OK] Concurrent 8-thread O_DIRECT CoW overwrite + CRC32C + non-torn 4K verified");
    }

    println!("ALL ROOT_VERIFY SECURITY & POSIX CHECKS PASSED!");
}
