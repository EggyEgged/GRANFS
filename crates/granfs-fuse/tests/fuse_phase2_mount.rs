//! End-to-end checks on a REAL FUSE mount (the kernel's FUSE client in front of this server):
//! `O_TRUNC` (H8), open-unlinked files (H7), rename/unlink concurrency (H6) and unmount/remount
//! cleanliness. Runs unprivileged through `fusermount3`; skips (with a message) only when
//! `/dev/fuse` or a mount helper is not available on the host.

use granfs_core::{
    ChecksumMode, CompressionMode, GranFs, MkfsOptions, MountOptions, ROOT_INO, SetAttrReq,
};
use granfs_fuse::mount::MountConfig;
use granfs_fuse::{GranFsServer, ServerConfig, TransportMode};
use granfs_io::BlockDevice;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// `None` => FUSE cannot be used on this host (reason printed).
fn fuse_unavailable() -> Option<String> {
    if OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/fuse")
        .is_err()
    {
        return Some("/dev/fuse is not available or not accessible".into());
    }
    let helper = [
        "/usr/bin/fusermount3",
        "/usr/bin/fusermount",
        "/bin/fusermount3",
        "/bin/fusermount",
    ]
    .iter()
    .any(|p| Path::new(p).exists());
    if !helper && unsafe { libc::geteuid() } != 0 {
        return Some("no fusermount helper and not running as root".into());
    }
    None
}

struct Mounted {
    mp: PathBuf,
    img: PathBuf,
    dev: Arc<BlockDevice>,
    /// The server's own view of the volume: lets tests check what the *server* holds, not just
    /// what the kernel's caches claim (they differ exactly when a request was mishandled).
    core: Option<Arc<GranFs>>,
    server: Option<std::thread::JoinHandle<std::io::Result<()>>>,
}

impl Mounted {
    /// Create an image, make the root directory writable for the current user, mount it.
    fn start(name: &str) -> Option<Mounted> {
        if let Some(why) = fuse_unavailable() {
            eprintln!("SKIPPED {name}: {why}");
            return None;
        }
        let base =
            std::env::temp_dir().join(format!("granfs_live_{}_{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let img = base.join("vol.img");
        let mp = base.join("mnt");
        fs::create_dir_all(&mp).unwrap();

        let dev = BlockDevice::create_image(&img, 64 << 20, true).unwrap();
        GranFs::mkfs(
            dev.clone(),
            MkfsOptions {
                label: "LIVE".into(),
                wal_mb: 2,
                compression: CompressionMode::Off,
                checksum: ChecksumMode::Crc32c,
                alloc_groups: 4,
            },
        )
        .unwrap();
        {
            // The root inode is owned by uid 0; hand it to the test user so an unprivileged
            // mount (default_permissions) can create files.
            let fs = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
            fs.setattr(
                ROOT_INO,
                SetAttrReq {
                    uid: Some(unsafe { libc::geteuid() }),
                    gid: Some(unsafe { libc::getegid() }),
                    mode: Some(0o755),
                    ..Default::default()
                },
            )
            .unwrap();
            fs.unmount().unwrap();
        }
        let m = Mounted {
            mp,
            img,
            dev,
            core: None,
            server: None,
        };
        m.serve()
    }

    fn serve(mut self) -> Option<Mounted> {
        let fs = GranFs::mount(self.dev.clone(), MountOptions::default()).unwrap();
        self.core = Some(fs.clone());
        let mp = self.mp.clone();
        let cfg = ServerConfig {
            mount: MountConfig {
                fs_name: "granfs-live-test".into(),
                allow_other: false,
                default_permissions: true,
                max_read: 1 << 20,
            },
            transport: TransportMode::DevFuse, // enable_uring is off on many hosts
            threads: 4,
        };
        let shutdown = Arc::new(AtomicBool::new(false));
        self.server = Some(std::thread::spawn(move || {
            GranFsServer::serve(fs, mp, cfg, shutdown)
        }));

        // wait until the mountpoint is a different filesystem than its parent
        let parent_dev = fs::metadata(self.mp.parent().unwrap()).unwrap().dev();
        let t = Instant::now();
        loop {
            if fs::metadata(&self.mp)
                .map(|m| m.dev() != parent_dev)
                .unwrap_or(false)
            {
                return Some(self);
            }
            if self.server.as_ref().unwrap().is_finished() {
                let r = self.server.take().unwrap().join().unwrap();
                panic!("FUSE server exited before the mount became ready: {r:?}");
            }
            assert!(
                t.elapsed() < Duration::from_secs(15),
                "mount did not become ready"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Unmount and wait for the server (which performs the final clean unmount of the core).
    fn stop(&mut self) {
        for helper in ["fusermount3", "fusermount"] {
            if Command::new(helper)
                .args(["-uz", self.mp.to_str().unwrap()])
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
            {
                break;
            }
        }
        if let Some(h) = self.server.take() {
            let t = Instant::now();
            while !h.is_finished() {
                assert!(
                    t.elapsed() < Duration::from_secs(30),
                    "FUSE server did not shut down"
                );
                std::thread::sleep(Duration::from_millis(50));
            }
            h.join().unwrap().expect("server returned an error");
        }
    }

    fn cleanup(mut self) {
        self.stop();
        let _ = fs::remove_dir_all(self.img.parent().unwrap());
    }
}

/// If a test fails (panics) before `stop()`, still detach the mount so it cannot outlive the test.
impl Drop for Mounted {
    fn drop(&mut self) {
        if let Some(h) = self.server.take() {
            for helper in ["fusermount3", "fusermount"] {
                if Command::new(helper)
                    .args(["-uz", self.mp.to_str().unwrap()])
                    .stderr(std::process::Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false)
                {
                    break;
                }
            }
            let t = Instant::now();
            while !h.is_finished() && t.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = fs::remove_dir_all(self.img.parent().unwrap());
        }
    }
}

fn bfree(mp: &Path) -> u64 {
    let c = std::ffi::CString::new(mp.to_str().unwrap()).unwrap();
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    assert_eq!(unsafe { libc::statvfs(c.as_ptr(), &mut st) }, 0);
    st.f_bfree as u64
}

fn wait_until(what: &str, secs: u64, mut cond: impl FnMut() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(
            t.elapsed() < Duration::from_secs(secs),
            "timed out waiting for: {what}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn live_h8_o_trunc_is_honoured_on_a_real_mount() {
    let Some(m) = Mounted::start("trunc") else {
        return;
    };
    let core = m.core.clone().unwrap();
    let f = m.mp.join("f");
    // What the *server* currently stores for `f` (the kernel may serve size/data from its caches).
    let server_view = |wait_for: Option<u64>| -> (u64, Vec<u8>) {
        let t = Instant::now();
        loop {
            let ino = core.lookup(ROOT_INO, b"f").unwrap().ino;
            let size = core.getattr(ino).unwrap().size;
            if wait_for.is_none_or(|w| w == size) || t.elapsed() > Duration::from_secs(5) {
                return (size, core.read(ino, 0, 1 << 20).unwrap());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    };

    // echo "hello world" > f && echo "hi" > f
    fs::write(&f, "hello world\n").unwrap();
    assert_eq!(fs::read(&f).unwrap(), b"hello world\n");
    fs::write(&f, "hi\n").unwrap();
    OpenOptions::new()
        .write(true)
        .open(&f)
        .unwrap()
        .sync_all()
        .unwrap();
    let content = fs::read(&f).unwrap();
    let size = fs::metadata(&f).unwrap().len();
    let (srv_size, srv_content) = server_view(Some(3));
    println!(
        "[live H8] kernel view: content={content:?} size={size}; server view: content={srv_content:?} size={srv_size}"
    );
    assert_eq!(content, b"hi\n");
    assert_eq!(size, 3);
    assert_eq!(
        (srv_size, srv_content.as_slice()),
        (3, &b"hi\n"[..]),
        "server kept the old bytes: O_TRUNC never reached it"
    );

    // larger, extent-backed file truncated by open(O_TRUNC) alone (no write at all)
    fs::write(&f, vec![b'x'; 200_000]).unwrap();
    OpenOptions::new()
        .write(true)
        .open(&f)
        .unwrap()
        .sync_all()
        .unwrap();
    assert_eq!(server_view(Some(200_000)).0, 200_000);
    drop(
        OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&f)
            .unwrap(),
    );
    assert_eq!(fs::metadata(&f).unwrap().len(), 0);
    assert!(fs::read(&f).unwrap().is_empty());
    assert_eq!(
        server_view(Some(0)).0,
        0,
        "open(O_TRUNC) did not truncate the file on the server"
    );

    // opening WITHOUT O_TRUNC leaves the data alone
    fs::write(&f, vec![b'k'; 10_000]).unwrap();
    OpenOptions::new()
        .write(true)
        .open(&f)
        .unwrap()
        .sync_all()
        .unwrap();
    drop(OpenOptions::new().read(true).write(true).open(&f).unwrap());
    assert_eq!(fs::read(&f).unwrap(), vec![b'k'; 10_000]);
    assert_eq!(server_view(Some(10_000)).1, vec![b'k'; 10_000]);

    // O_TRUNC through a raw open(2), the way a C program does it
    let c = std::ffi::CString::new(f.to_str().unwrap()).unwrap();
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_WRONLY | libc::O_TRUNC) };
    assert!(fd >= 0);
    assert_eq!(unsafe { libc::write(fd, b"new".as_ptr().cast(), 3) }, 3);
    assert_eq!(unsafe { libc::fsync(fd) }, 0);
    unsafe { libc::close(fd) };
    assert_eq!(fs::read(&f).unwrap(), b"new");
    assert_eq!(server_view(Some(3)).1, b"new");
    m.cleanup();
}

#[test]
fn live_h7_open_unlinked_file_keeps_working_and_frees_its_blocks() {
    let Some(mut m) = Mounted::start("unlinked") else {
        return;
    };
    let dir = m.mp.join("d");
    fs::create_dir(&dir).unwrap();
    File::create(dir.join("sync_anchor"))
        .unwrap()
        .sync_all()
        .unwrap();
    let baseline = bfree(&m.mp);

    let path = dir.join("victim");
    let data: Vec<u8> = (0..65536u32).map(|i| (i / 7) as u8).collect();
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .unwrap();
    f.write_all(&data).unwrap();
    f.sync_all().unwrap();

    fs::remove_file(&path).unwrap();
    let stat_err = fs::metadata(&path).unwrap_err();
    println!(
        "[live H7] stat(path) after unlink -> {:?}",
        stat_err.raw_os_error()
    );
    assert_eq!(stat_err.raw_os_error(), Some(libc::ENOENT));

    // everything still works through the descriptor
    let fst = f.metadata().unwrap();
    println!(
        "[live H7] fstat after unlink: size={} nlink={}",
        fst.len(),
        fst.nlink()
    );
    assert_eq!((fst.len(), fst.nlink()), (65536, 0));
    let mut back = vec![0u8; 65536];
    f.seek(SeekFrom::Start(0)).unwrap();
    f.read_exact(&mut back).unwrap();
    assert_eq!(back, data, "data lost after unlink");
    f.seek(SeekFrom::End(0)).unwrap();
    f.write_all(b"written after unlink").unwrap();
    f.sync_all().unwrap();
    assert_eq!(f.metadata().unwrap().len(), 65536 + 20);
    f.set_len(8192).unwrap(); // ftruncate
    f.sync_all().unwrap();
    assert_eq!(f.metadata().unwrap().len(), 8192);
    let mut head = vec![0u8; 8192];
    f.seek(SeekFrom::Start(0)).unwrap();
    f.read_exact(&mut head).unwrap();
    assert_eq!(head, &data[..8192]);
    // the unlinked file is still charged against the volume
    assert!(
        bfree(&m.mp) < baseline,
        "blocks freed while the file was still open"
    );

    // close -> the kernel forgets the inode -> blocks come back
    drop(f);
    File::create(dir.join("sync_anchor"))
        .unwrap()
        .sync_all()
        .unwrap(); // push the WAL
    let mp = m.mp.clone();
    wait_until("blocks of the closed unlinked file to be freed", 15, || {
        let _ = File::open(mp.join("d/sync_anchor")).and_then(|f| f.sync_all());
        bfree(&mp) == baseline
    });
    println!(
        "[live H7] bfree baseline={baseline} after close={}",
        bfree(&m.mp)
    );
    assert_eq!(bfree(&m.mp), baseline);
    m.stop();
    let _ = fs::remove_dir_all(m.img.parent().unwrap());
}

// NOTE: on a real mount the kernel's VFS already takes the directory locks of every path operation
// (and rejects moving a directory below itself with EINVAL before the server sees it), so the
// server-side ordering/ancestry bugs of H6 cannot be told apart here -- they are verified at the
// `GranFs` API in `audit_phase2_hardening.rs`. This test is the end-to-end "no hang, no cycle, tree
// still walkable" smoke check under heavy concurrent rename/unlink/create traffic.
#[test]
fn live_h6_concurrent_rename_and_unlink_never_hang() {
    let Some(m) = Mounted::start("h6") else {
        return;
    };
    let mp = m.mp.clone();
    // deterministic EINVAL from the kernel+server stack for a directory moved below itself
    fs::create_dir_all(mp.join("a/b")).unwrap();
    let e = fs::rename(mp.join("a"), mp.join("a/b/x")).unwrap_err();
    println!("[live H6] rename(a, a/b/x) -> errno {:?}", e.raw_os_error());
    assert_eq!(e.raw_os_error(), Some(libc::EINVAL));

    for i in 0..4 {
        fs::create_dir_all(mp.join(format!("d{i}"))).unwrap();
        for j in 0..6 {
            File::create(mp.join(format!("d{i}/f{j}"))).unwrap();
        }
    }
    let progress = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs = Vec::new();
    for t in 0..6u64 {
        let (mp, progress, stop) = (mp.clone(), progress.clone(), stop.clone());
        hs.push(std::thread::spawn(move || {
            let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (t + 1);
            let mut rnd = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % n
            };
            while !stop.load(Ordering::Relaxed) {
                let (a, b) = (rnd(4), rnd(4));
                let (fa, fb) = (rnd(6), rnd(6));
                let src = mp.join(format!("d{a}/f{fa}"));
                let dst = mp.join(format!("d{b}/f{fb}"));
                match rnd(5) {
                    0 | 1 => {
                        let _ = fs::rename(&src, &dst);
                    }
                    2 => {
                        let _ = fs::remove_file(&src);
                    }
                    3 => {
                        let _ = File::create(&src);
                    }
                    _ => {
                        // directory moves in both directions between the d* directories
                        let _ = fs::rename(mp.join(format!("d{a}")), mp.join(format!("d{b}/m{a}")));
                        let _ = fs::rename(mp.join(format!("d{b}/m{a}")), mp.join(format!("d{a}")));
                    }
                }
                progress.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    // run for a few seconds, requiring continuous progress (a deadlock stalls the counter)
    let start = Instant::now();
    let mut last = (0u64, Instant::now());
    while start.elapsed() < Duration::from_secs(4) {
        std::thread::sleep(Duration::from_millis(200));
        let p = progress.load(Ordering::Relaxed);
        if p != last.0 {
            last = (p, Instant::now());
        }
        assert!(
            last.1.elapsed() < Duration::from_secs(10),
            "no progress for 10s: filesystem hung at {p} ops"
        );
    }
    stop.store(true, Ordering::Relaxed);
    let t = Instant::now();
    for h in hs {
        while !h.is_finished() {
            assert!(
                t.elapsed() < Duration::from_secs(20),
                "worker hung after stop"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        h.join().unwrap();
    }
    println!(
        "[live H6] {} concurrent rename/unlink/create ops completed, no hang",
        progress.load(Ordering::Relaxed)
    );
    assert!(progress.load(Ordering::Relaxed) > 100);
    // the tree is still walkable
    fn walk(p: &Path, depth: usize) {
        assert!(depth < 12, "directory cycle suspected at {p:?}");
        for e in fs::read_dir(p).unwrap().flatten() {
            if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                walk(&e.path(), depth + 1);
            }
        }
    }
    walk(&mp, 0);
    m.cleanup();
}

#[test]
fn live_unmount_remount_is_clean_and_leaks_nothing() {
    let Some(mut m) = Mounted::start("remount") else {
        return;
    };
    let baseline = bfree(&m.mp);

    // a mix of everything: data, deletions, an open-unlinked file at unmount time
    for i in 0..20 {
        fs::write(m.mp.join(format!("f{i}")), vec![i as u8; 10_000 + i * 700]).unwrap();
    }
    for i in (0..20).step_by(2) {
        fs::remove_file(m.mp.join(format!("f{i}"))).unwrap();
    }
    fs::create_dir(m.mp.join("sub")).unwrap();
    fs::write(m.mp.join("sub/x"), vec![9u8; 123_456]).unwrap();
    fs::rename(m.mp.join("sub/x"), m.mp.join("moved")).unwrap();
    fs::remove_dir(m.mp.join("sub")).unwrap();
    let mut held = File::create(m.mp.join("held")).unwrap();
    held.write_all(&vec![5u8; 300_000]).unwrap();
    held.sync_all().unwrap();
    fs::remove_file(m.mp.join("held")).unwrap(); // still open: its blocks must be reclaimed at unmount
    assert_eq!(held.metadata().unwrap().len(), 300_000);
    fs::write(m.mp.join("tail"), b"end").unwrap();
    for f in fs::read_dir(&m.mp).unwrap().flatten() {
        let _ = File::open(f.path()).and_then(|f| f.sync_all());
    }
    drop(held);
    m.stop(); // lazy unmount; server performs the clean core unmount on DESTROY

    // remount the core directly and inspect
    let fs2 = GranFs::mount(m.dev.clone(), MountOptions::default()).unwrap();
    let st = fs2.statfs();
    let orphans = fs2.stats.orphans_reaped.load(Ordering::Relaxed);
    println!(
        "[live remount] bfree now={} (empty volume baseline={baseline}), orphans reaped at mount={orphans}",
        st.bfree
    );
    assert_eq!(orphans, 0, "clean unmount left orphans behind");
    let rep = GranFs::fsck(m.dev.clone(), true).unwrap();
    assert!(rep.errors.is_empty(), "fsck: {:?}", rep.errors);
    // expected data blocks: the surviving files only
    let expect: u64 = (1..20)
        .step_by(2)
        .map(|i| ((10_000 + i * 700) as u64).div_ceil(4096))
        .sum::<u64>()
        + 123_456u64.div_ceil(4096);
    assert_eq!(
        baseline - st.bfree,
        expect,
        "leaked or missing blocks after remount"
    );
    assert_eq!(
        fs2.read(fs2.lookup(ROOT_INO, b"tail").unwrap().ino, 0, 8)
            .unwrap(),
        b"end"
    );
    assert!(fs2.lookup(ROOT_INO, b"held").is_err());
    drop(fs2);
    let _ = fs::remove_dir_all(m.img.parent().unwrap());
}

#[test]
fn live_posix_locks_release_on_close_under_no_open_and_no_flush() {
    use std::os::fd::AsRawFd;
    let Some(m) = Mounted::start("locks") else {
        return;
    };
    let p = m.mp.join("locked.bin");
    fs::write(&p, b"lock-payload").unwrap();

    // Open two independent file descriptions (different open file descriptors via open(2))
    let f1 = OpenOptions::new().read(true).write(true).open(&p).unwrap();
    let f2 = OpenOptions::new().read(true).write(true).open(&p).unwrap();

    let mut lk1 = libc::flock {
        l_type: libc::F_WRLCK as i16,
        l_whence: libc::SEEK_SET as i16,
        l_start: 0,
        l_len: 12,
        l_pid: 0,
    };
    assert_eq!(
        unsafe { libc::fcntl(f1.as_raw_fd(), libc::F_SETLK, &mut lk1) },
        0
    );

    // Note: POSIX fcntl locks are per-(process, inode) in Linux VFS unless OFD locks are used,
    // OR we test from a child process / F_OFD_SETLK? Wait: FUSE routes POSIX locks by `owner`,
    // which for fcntl is `current->files` (same process) vs child process (different `files`).
    // Let's fork a child process to test true cross-owner lock conflict and close-release!
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0);
    if pid == 0 {
        let f_child = OpenOptions::new().read(true).write(true).open(&p).unwrap();
        let mut probe = libc::flock {
            l_type: libc::F_WRLCK as i16,
            l_whence: libc::SEEK_SET as i16,
            l_start: 0,
            l_len: 12,
            l_pid: 0,
        };
        let rc = unsafe { libc::fcntl(f_child.as_raw_fd(), libc::F_SETLK, &mut probe) };
        // Must fail with EAGAIN/EACCES while parent holds the lock
        let code = if rc < 0 { 0 } else { 1 };
        unsafe { libc::_exit(code) };
    }
    let mut status = 0i32;
    assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "child acquired conflicting POSIX lock!"
    );

    // Close f1 in parent -> kernel sends FUSE_SETLK(F_UNLCK) even with no_open + no_flush
    drop(f1);
    drop(f2);

    let pid2 = unsafe { libc::fork() };
    assert!(pid2 >= 0);
    if pid2 == 0 {
        let f_child = OpenOptions::new().read(true).write(true).open(&p).unwrap();
        let mut probe = libc::flock {
            l_type: libc::F_WRLCK as i16,
            l_whence: libc::SEEK_SET as i16,
            l_start: 0,
            l_len: 12,
            l_pid: 0,
        };
        let rc = unsafe { libc::fcntl(f_child.as_raw_fd(), libc::F_SETLK, &mut probe) };
        unsafe { libc::_exit(if rc == 0 { 0 } else { 1 }) };
    }
    let mut status2 = 0i32;
    assert_eq!(unsafe { libc::waitpid(pid2, &mut status2, 0) }, pid2);
    assert!(
        libc::WIFEXITED(status2) && libc::WEXITSTATUS(status2) == 0,
        "lock was not released on close!"
    );

    m.cleanup();
}
