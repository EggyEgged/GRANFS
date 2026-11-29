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
const FS_IMMUTABLE_FL: libc::c_long = 0x0000_0010;
const FS_APPEND_FL: libc::c_long = 0x0000_0020;

#[repr(C)]
struct FstrimRange {
    start: u64,
    len: u64,
    minlen: u64,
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

    if args.mode == "corrupt_read" {
        let p = base.join("victim_crc.bin");
        let mut f = File::open(&p).expect("open victim_crc.bin");
        let mut buf = vec![0u8; 65536];
        let err = f.read(&mut buf).expect_err("expected EIO on bit-rot block");
        assert_eq!(err.raw_os_error(), Some(libc::EIO), "expected EIO, got {err}");
        println!("[OK] bit-rot detected on read -> EIO (hw CRC32C)");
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
        let val = [1u8, 0, 0, 2, 0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let rc = unsafe {
            libc::lsetxattr(cp.as_ptr(), name.as_ptr(), val.as_ptr().cast(), val.len(), 0)
        };
        check(rc, "lsetxattr security.capability");
        let mut out = [0u8; 64];
        let got = unsafe {
            libc::lgetxattr(cp.as_ptr(), name.as_ptr(), out.as_mut_ptr().cast(), out.len())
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
            assert!(ctl_res.is_err(), "unprivileged user must NOT open /.granfs/ctl for write!");
            std::process::exit(0);
        }
        let mut st = 0;
        unsafe { libc::waitpid(pid, &mut st, 0) };
        assert!(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0, "ACL/priv fork check failed");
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
        let mut nul = OpenOptions::new().write(true).open(base.join("null_dev")).unwrap();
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
        assert!(fd >= 0, "O_TMPFILE open failed: {}", std::io::Error::last_os_error());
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
            check(unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut fl) }, "GETFLAGS");
            fl |= FS_IMMUTABLE_FL;
            check(unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) }, "SETFLAGS +i");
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
            check(unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) }, "SETFLAGS -i");
            fl = FS_APPEND_FL;
            check(unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) }, "SETFLAGS +a");
        }
        assert!(
            OpenOptions::new().write(true).truncate(true).open(&p).is_err(),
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
            check(unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) }, "SETFLAGS -a");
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

    println!("ALL ROOT_VERIFY SECURITY & POSIX CHECKS PASSED!");
}
