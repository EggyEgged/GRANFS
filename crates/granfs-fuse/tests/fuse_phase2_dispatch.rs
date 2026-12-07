//! Dispatch-level tests for the Phase-2 FUSE changes: `O_TRUNC` under `FUSE_ATOMIC_O_TRUNC` (H8)
//! and the lookup/open reference counting that keeps unlinked files alive (H7).
//! These drive `dispatch_request` directly with hand-built FUSE requests, no mount needed.

use granfs_core::{
    ChecksumMode, CompressionMode, FsError, GranFs, MkfsOptions, MountOptions, ROOT_INO,
};
use granfs_fuse::abi::*;
use granfs_fuse::dispatch::{NegotiatedCaps, ReplyBuf, dispatch_request, handle_init};
use granfs_io::BlockDevice;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

struct Env {
    fs: Arc<GranFs>,
    path: std::path::PathBuf,
    shutdown: AtomicBool,
    caps: NegotiatedCaps,
}
impl Drop for Env {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn env(name: &str) -> Env {
    let path = std::env::temp_dir().join(format!(
        "granfs_fuse_p2_{}_{}.img",
        name,
        std::process::id()
    ));
    let dev = BlockDevice::create_image(&path, 32 << 20, true).unwrap();
    GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "T".into(),
            wal_mb: 1,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    Env {
        fs: GranFs::mount(dev, MountOptions::default()).unwrap(),
        path,
        shutdown: AtomicBool::new(false),
        caps: NegotiatedCaps {
            use_uring: false,
            no_open: false,
            no_opendir: false,
            writeback_cache: true,
            max_pages: 256,
            max_write: 1 << 20,
        },
    }
}

/// Send one request (dev-fuse layout: fixed struct + trailing payload in one buffer).
fn call(e: &Env, opcode: u32, nodeid: u64, body: &[u8]) -> (i32, Vec<u8>) {
    let hdr = FuseInHeader {
        len: (std::mem::size_of::<FuseInHeader>() + body.len()) as u32,
        opcode,
        unique: 1,
        nodeid,
        uid: 0,
        gid: 0,
        pid: 1,
        total_extlen: 0,
        padding: 0,
    };
    let mut buf = vec![0u8; 1 << 20];
    let mut reply = ReplyBuf::new(&mut buf);
    dispatch_request(
        &e.fs,
        &e.caps,
        &e.shutdown,
        &hdr,
        body,
        &[],
        false,
        &mut reply,
    );
    let (err, n) = (reply.error, reply.body_len);
    (err, buf[..n].to_vec())
}

fn open(e: &Env, ino: u64, flags: i32) -> i32 {
    let body = FuseOpenIn {
        flags: flags as u32,
        open_flags: 0,
    };
    call(e, FUSE_OPEN, ino, as_bytes(&body)).0
}

#[test]
fn h8_open_with_o_trunc_truncates_the_file() {
    let e = env("trunc");
    let fs = &e.fs;
    // regular (extent-backed) file
    let big = fs.create_file(ROOT_INO, b"big", 0o644, 0, 0).unwrap();
    fs.write(big.ino, 0, &vec![b'x'; 20_000]).unwrap();
    // small (inline) file
    let small = fs.create_file(ROOT_INO, b"small", 0o644, 0, 0).unwrap();
    fs.write(small.ino, 0, b"hello world\n").unwrap();
    // control file opened WITHOUT O_TRUNC
    let keep = fs.create_file(ROOT_INO, b"keep", 0o644, 0, 0).unwrap();
    fs.write(keep.ino, 0, &vec![b'k'; 9_000]).unwrap();

    assert_eq!(open(&e, big.ino, libc::O_WRONLY | libc::O_TRUNC), 0);
    assert_eq!(
        fs.getattr(big.ino).unwrap().size,
        0,
        "O_TRUNC ignored on an extent file"
    );
    assert_eq!(open(&e, small.ino, libc::O_RDWR | libc::O_TRUNC), 0);
    assert_eq!(
        fs.getattr(small.ino).unwrap().size,
        0,
        "O_TRUNC ignored on an inline file"
    );
    assert!(fs.read(small.ino, 0, 64).unwrap().is_empty());

    // the `echo hello > f; echo hi > f` sequence at the protocol level
    fs.write(small.ino, 0, b"hi\n").unwrap();
    assert_eq!(fs.read(small.ino, 0, 64).unwrap(), b"hi\n");

    assert_eq!(open(&e, keep.ino, libc::O_RDWR), 0);
    assert_eq!(open(&e, keep.ino, libc::O_RDONLY), 0);
    assert_eq!(
        fs.getattr(keep.ino).unwrap().size,
        9_000,
        "non-truncating open changed the file"
    );
    assert_eq!(fs.read(keep.ino, 0, 9_000).unwrap(), vec![b'k'; 9_000]);
}

#[test]
fn h8_open_of_a_directory_or_missing_inode_with_o_trunc_fails_cleanly() {
    let e = env("trunc2");
    let d = e.fs.mkdir(ROOT_INO, b"d", 0o755, 0, 0).unwrap();
    assert_ne!(open(&e, d.ino, libc::O_RDWR | libc::O_TRUNC), 0);
    assert_ne!(open(&e, 424242, libc::O_RDWR | libc::O_TRUNC), 0);
}

fn lookup(e: &Env, parent: u64, name: &str) -> Option<u64> {
    let mut body = name.as_bytes().to_vec();
    body.push(0);
    let (err, out) = call(e, FUSE_LOOKUP, parent, &body);
    assert_eq!(err, 0);
    let eo: FuseEntryOut = read_struct(&out).unwrap();
    (eo.nodeid != 0).then_some(eo.nodeid)
}

#[test]
fn h7_lookup_open_forget_release_keep_and_then_destroy_an_unlinked_file() {
    let e = env("pins");
    let fs = &e.fs;
    let f = fs.create_file(ROOT_INO, b"f", 0o644, 0, 0).unwrap();
    fs.write(f.ino, 0, &vec![7u8; 30_000]).unwrap();

    // The kernel looks it up twice and opens it once.
    assert_eq!(lookup(&e, ROOT_INO, "f"), Some(f.ino));
    assert_eq!(lookup(&e, ROOT_INO, "f"), Some(f.ino));
    assert_eq!(open(&e, f.ino, libc::O_RDWR), 0);

    // unlink(f): name gone, file alive.
    let (err, _) = call(&e, FUSE_UNLINK, ROOT_INO, b"f\0");
    assert_eq!(err, 0);
    assert_eq!(lookup(&e, ROOT_INO, "f"), None);
    assert_eq!(fs.read(f.ino, 0, 30_000).unwrap(), vec![7u8; 30_000]);

    // RELEASE and one FORGET are not enough ...
    assert_eq!(call(&e, FUSE_RELEASE, f.ino, &[0u8; 24]).0, 0);
    let forget1 = FuseForgetIn { nlookup: 1 };
    call(&e, FUSE_FORGET, f.ino, as_bytes(&forget1));
    assert!(fs.getattr(f.ino).is_ok());
    // ... the second FORGET drops the last reference.
    call(&e, FUSE_FORGET, f.ino, as_bytes(&forget1));
    assert!(matches!(fs.getattr(f.ino), Err(FsError::NotFound)));
}

#[test]
fn h7_batch_forget_releases_every_listed_inode_and_ignores_garbage() {
    let e = env("batch");
    let fs = &e.fs;
    let mut inos = Vec::new();
    for i in 0..5 {
        let name = format!("f{i}");
        let f = fs
            .create_file(ROOT_INO, name.as_bytes(), 0o644, 0, 0)
            .unwrap();
        assert_eq!(lookup(&e, ROOT_INO, &name), Some(f.ino));
        inos.push(f.ino);
        let mut n = name.into_bytes();
        n.push(0);
        call(&e, FUSE_UNLINK, ROOT_INO, &n);
    }
    assert!(
        inos.iter().all(|&i| fs.getattr(i).is_ok()),
        "kernel still references them"
    );

    let mut body = Vec::new();
    body.extend_from_slice(as_bytes(&FuseBatchForgetIn {
        count: inos.len() as u32 + 2,
        dummy: 0,
    }));
    for &i in &inos {
        body.extend_from_slice(as_bytes(&FuseForgetOne {
            nodeid: i,
            nlookup: 1,
        }));
    }
    // a bogus trailing record and a count that over-claims must be tolerated
    body.extend_from_slice(as_bytes(&FuseForgetOne {
        nodeid: 9_999_999,
        nlookup: 3,
    }));
    call(&e, FUSE_BATCH_FORGET, 0, &body);
    assert!(
        inos.iter()
            .all(|&i| matches!(fs.getattr(i), Err(FsError::NotFound)))
    );
}

#[test]
fn h7_create_and_tmpfile_take_references() {
    let e = env("create");
    let fs = &e.fs;
    // FUSE_CREATE: new file, looked up + opened
    let mut body = Vec::new();
    body.extend_from_slice(as_bytes(&FuseCreateIn {
        flags: libc::O_RDWR as u32,
        mode: 0o644,
        umask: 0,
        open_flags: 0,
    }));
    body.extend_from_slice(b"made\0");
    let (err, out) = call(&e, FUSE_CREATE, ROOT_INO, &body);
    assert_eq!(err, 0);
    let entry: FuseEntryOut = read_struct(&out).unwrap();
    let ino = entry.nodeid;
    fs.write(ino, 0, &vec![1u8; 10_000]).unwrap();
    call(&e, FUSE_UNLINK, ROOT_INO, b"made\0");
    assert!(fs.getattr(ino).is_ok(), "still open and looked up");
    call(&e, FUSE_RELEASE, ino, &[0u8; 24]);
    assert!(fs.getattr(ino).is_ok(), "kernel lookup reference remains");
    call(&e, FUSE_FORGET, ino, as_bytes(&FuseForgetIn { nlookup: 1 }));
    assert!(matches!(fs.getattr(ino), Err(FsError::NotFound)));
}

#[test]
fn init_preserves_parallel_dio_open_and_enables_no_opendir() {
    let mut buf = vec![0u8; 4096];

    // Modern Linux kernel supporting FUSE_NO_OPEN_SUPPORT + FUSE_NO_OPENDIR_SUPPORT:
    // GRANFS must NOT negotiate FUSE_NO_OPEN_SUPPORT so O_DIRECT opens can return
    // FOPEN_DIRECT_IO | FOPEN_PARALLEL_DIRECT_WRITES, while keeping FUSE_NO_OPENDIR_SUPPORT
    // and FUSE_ATOMIC_O_TRUNC enabled.
    let modern_flags = FUSE_ASYNC_READ
        | FUSE_POSIX_LOCKS
        | FUSE_ATOMIC_O_TRUNC
        | FUSE_WRITEBACK_CACHE
        | FUSE_NO_OPEN_SUPPORT
        | FUSE_NO_OPENDIR_SUPPORT
        | FUSE_INIT_EXT;
    let init_in = FuseInitIn {
        major: FUSE_KERNEL_VERSION,
        minor: FUSE_KERNEL_MINOR_VERSION,
        max_readahead: 4 << 20,
        flags: modern_flags as u32,
        flags2: (modern_flags >> 32) as u32,
        unused: [0; 11],
    };
    let (err, n) = {
        let mut reply = ReplyBuf::new(&mut buf);
        let caps = handle_init(as_bytes(&init_in), false, &mut reply);
        assert!(!caps.no_open);
        assert!(caps.no_opendir);
        (reply.error, reply.body_len)
    };
    assert_eq!(err, 0);
    let out: FuseInitOut = read_struct(&buf[..n]).unwrap();
    let enabled = (out.flags as u64) | ((out.flags2 as u64) << 32);
    assert_eq!(enabled & FUSE_NO_OPEN_SUPPORT, 0);
    assert_ne!(enabled & FUSE_NO_OPENDIR_SUPPORT, 0);
    assert_ne!(enabled & FUSE_ATOMIC_O_TRUNC, 0);
    assert_eq!(enabled & FUSE_POSIX_LOCKS, 0);

    // O_DIRECT open returns FOPEN_DIRECT_IO | FOPEN_PARALLEL_DIRECT_WRITES when !caps.no_open
    let e = env("odirect");
    let attr = e.fs.create_file(ROOT_INO, b"dio", 0o644, 0, 0).unwrap();
    let (open_err, open_bytes) = call(
        &e,
        FUSE_OPEN,
        attr.ino,
        as_bytes(&FuseOpenIn {
            flags: (libc::O_RDWR | libc::O_DIRECT) as u32,
            open_flags: 0,
        }),
    );
    assert_eq!(open_err, 0);
    let open_out: FuseOpenOut = read_struct(&open_bytes).unwrap();
    assert_ne!(open_out.open_flags & FOPEN_DIRECT_IO, 0);
    assert_ne!(open_out.open_flags & FOPEN_PARALLEL_DIRECT_WRITES, 0);
}

#[test]
fn h7_no_open_create_and_flush_reclaim_on_forget_without_release() {
    let mut e = env("no_open");
    e.caps.no_open = true;
    e.caps.no_opendir = true;
    let fs = &e.fs;

    // OPEN and FLUSH return -ENOSYS so kernel enables fc->no_open and fc->no_flush
    assert_eq!(open(&e, ROOT_INO, libc::O_RDONLY), -libc::ENOSYS);
    assert_eq!(call(&e, FUSE_FLUSH, ROOT_INO, &[0u8; 24]).0, -libc::ENOSYS);

    // CREATE takes only a lookup pin when no_open is active (no FUSE_RELEASE will ever arrive)
    let mut body = Vec::new();
    body.extend_from_slice(as_bytes(&FuseCreateIn {
        flags: libc::O_RDWR as u32,
        mode: 0o644,
        umask: 0,
        open_flags: 0,
    }));
    body.extend_from_slice(b"noopen_file\0");
    let (err, out) = call(&e, FUSE_CREATE, ROOT_INO, &body);
    assert_eq!(err, 0);
    let entry: FuseEntryOut = read_struct(&out).unwrap();
    let ino = entry.nodeid;
    fs.write(ino, 0, &vec![3u8; 8192]).unwrap();

    // Unlink while lookup pin is active -> stays alive
    assert_eq!(call(&e, FUSE_UNLINK, ROOT_INO, b"noopen_file\0").0, 0);
    assert_eq!(fs.read(ino, 0, 8192).unwrap(), vec![3u8; 8192]);

    // Single FORGET (without FUSE_RELEASE!) reclaims the inode immediately
    call(&e, FUSE_FORGET, ino, as_bytes(&FuseForgetIn { nlookup: 1 }));
    assert!(matches!(fs.getattr(ino), Err(FsError::NotFound)));
}
