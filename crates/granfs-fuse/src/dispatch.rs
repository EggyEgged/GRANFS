use crate::abi::*;
use granfs_core::{FileAttr, GranFs, PosixLock, SetAttrReq, Timestamp};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// High cache TTLs for single-host local filesystem (3600s positive, 60s negative).
const ENTRY_TTL_SECS: u64 = 3600;
const ATTR_TTL_SECS: u64 = 3600;
const NEG_ENTRY_TTL_SECS: u64 = 60;

/// Max pages per FUSE request (256 pages = 1 MiB I/O transfers!).
pub const GRANFS_MAX_PAGES: u16 = 256;
pub const GRANFS_MAX_WRITE: u32 = (GRANFS_MAX_PAGES as u32) * 4096;
pub const GRANFS_MAX_READAHEAD: u32 = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct NegotiatedCaps {
    pub use_uring: bool,
    pub no_open: bool,
    pub no_opendir: bool,
    pub writeback_cache: bool,
    pub max_pages: u16,
    pub max_write: u32,
}

/// Reply sink writing directly into either a `/dev/fuse` reply buffer or a `FUSE_OVER_IO_URING` payload buffer.
pub struct ReplyBuf<'a> {
    pub error: i32,
    pub body: &'a mut [u8],
    pub body_len: usize,
    pub no_reply: bool,
}

impl<'a> ReplyBuf<'a> {
    #[inline]
    pub fn new(body: &'a mut [u8]) -> Self {
        Self {
            error: 0,
            body,
            body_len: 0,
            no_reply: false,
        }
    }

    #[inline]
    pub fn err(&mut self, errno: i32) {
        self.error = -errno.abs();
        self.body_len = 0;
    }

    #[inline]
    pub fn ok_empty(&mut self) {
        self.error = 0;
        self.body_len = 0;
    }

    #[inline]
    pub fn ok_struct<T: Copy>(&mut self, val: &T) {
        let bytes = as_bytes(val);
        self.body[..bytes.len()].copy_from_slice(bytes);
        self.body_len = bytes.len();
        self.error = 0;
    }

    #[inline]
    pub fn ok_two_structs<A: Copy, B: Copy>(&mut self, a: &A, b: &B) {
        let ab = as_bytes(a);
        let bb = as_bytes(b);
        self.body[..ab.len()].copy_from_slice(ab);
        self.body[ab.len()..ab.len() + bb.len()].copy_from_slice(bb);
        self.body_len = ab.len() + bb.len();
        self.error = 0;
    }

    #[inline]
    pub fn ok_bytes(&mut self, data: &[u8]) {
        let n = data.len().min(self.body.len());
        self.body[..n].copy_from_slice(&data[..n]);
        self.body_len = n;
        self.error = 0;
    }
}

#[inline]
fn to_fuse_attr(a: &FileAttr) -> FuseAttr {
    FuseAttr {
        ino: a.ino,
        size: a.size,
        blocks: a.blocks,
        atime: a.atime.sec.max(0) as u64,
        mtime: a.mtime.sec.max(0) as u64,
        ctime: a.ctime.sec.max(0) as u64,
        atimensec: a.atime.nsec,
        mtimensec: a.mtime.nsec,
        ctimensec: a.ctime.nsec,
        mode: a.mode,
        nlink: a.nlink,
        uid: a.uid,
        gid: a.gid,
        rdev: a.rdev,
        blksize: a.blksize,
        flags: 0,
    }
}

#[inline]
fn to_entry_out(a: &FileAttr) -> FuseEntryOut {
    FuseEntryOut {
        nodeid: a.ino,
        generation: a.generation,
        entry_valid: ENTRY_TTL_SECS,
        attr_valid: ATTR_TTL_SECS,
        entry_valid_nsec: 0,
        attr_valid_nsec: 0,
        attr: to_fuse_attr(a),
    }
}

#[inline]
fn to_attr_out(a: &FileAttr) -> FuseAttrOut {
    FuseAttrOut {
        attr_valid: ATTR_TTL_SECS,
        attr_valid_nsec: 0,
        dummy: 0,
        attr: to_fuse_attr(a),
    }
}

#[inline]
fn to_statx_out(a: &FileAttr) -> FuseStatxOut {
    const STATX_BASIC_STATS: u32 = 0x07ff;
    const STATX_BTIME: u32 = 0x0800;
    FuseStatxOut {
        attr_valid: ATTR_TTL_SECS,
        attr_valid_nsec: 0,
        flags: 0,
        spare: [0; 2],
        stat: FuseStatx {
            mask: STATX_BASIC_STATS | STATX_BTIME,
            blksize: a.blksize,
            attributes: 0,
            nlink: a.nlink,
            uid: a.uid,
            gid: a.gid,
            mode: a.mode as u16,
            spare0: [0; 1],
            ino: a.ino,
            size: a.size,
            blocks: a.blocks,
            attributes_mask: 0,
            atime: FuseSxTime {
                tv_sec: a.atime.sec,
                tv_nsec: a.atime.nsec,
                reserved: 0,
            },
            btime: FuseSxTime {
                tv_sec: a.btime.sec,
                tv_nsec: a.btime.nsec,
                reserved: 0,
            },
            ctime: FuseSxTime {
                tv_sec: a.ctime.sec,
                tv_nsec: a.ctime.nsec,
                reserved: 0,
            },
            mtime: FuseSxTime {
                tv_sec: a.mtime.sec,
                tv_nsec: a.mtime.nsec,
                reserved: 0,
            },
            rdev_major: libc::major(a.rdev as libc::dev_t),
            rdev_minor: libc::minor(a.rdev as libc::dev_t),
            dev_major: 0,
            dev_minor: 0,
            spare2: [0; 14],
        },
    }
}

#[inline]
fn cstr_slice(buf: &[u8]) -> &[u8] {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    &buf[..end]
}

#[inline]
fn two_cstrs(buf: &[u8]) -> Option<(&[u8], &[u8])> {
    let first_nul = buf.iter().position(|&b| b == 0)?;
    let first = &buf[..first_nul];
    let rest = &buf[first_nul + 1..];
    let second = cstr_slice(rest);
    Some((first, second))
}

/// Negotiate `FUSE_INIT` capabilities with the Linux 6.18 kernel.
pub fn handle_init(
    in_arg: &[u8],
    allow_uring: bool,
    reply: &mut ReplyBuf<'_>,
) -> NegotiatedCaps {
    let init_in = read_struct::<FuseInitIn>(in_arg).unwrap_or_default();
    let kernel_caps: u64 = (init_in.flags as u64) | ((init_in.flags2 as u64) << 32);
    let kernel_no_open = (kernel_caps & FUSE_NO_OPEN_SUPPORT) != 0;

    let mut desired: u64 = FUSE_ASYNC_READ
        | FUSE_BIG_WRITES
        | FUSE_DO_READDIRPLUS
        | FUSE_READDIRPLUS_AUTO
        | FUSE_ASYNC_DIO
        | FUSE_WRITEBACK_CACHE
        | FUSE_PARALLEL_DIROPS
        | FUSE_MAX_PAGES
        | FUSE_CACHE_SYMLINKS
        | FUSE_EXPLICIT_INVAL_DATA
        | FUSE_NO_OPEN_SUPPORT
        | FUSE_NO_OPENDIR_SUPPORT
        | FUSE_INIT_EXT;

    // CRITICAL (H8) & POSIX/flock lock safety:
    // 1. Linux `fuse_setattr()` skips `FUSE_SETATTR(size=0)` whenever `fc->atomic_o_trunc` is
    //    set, even if `fc->no_open` bypasses `FUSE_OPEN`.
    // 2. With `FUSE_NO_OPEN_SUPPORT` (`FUSE_RELEASE` suppressed) and `FUSE_FLUSH -> -ENOSYS`
    //    (`fc->no_flush`), delegating locks to userspace via `FUSE_POSIX_LOCKS` / `FUSE_FLOCK_LOCKS`
    //    would prevent close-time unlock notifications; letting Linux VFS handle POSIX/flock locks
    //    natively in-kernel (`fc->no_lock=1, fc->no_flock=1`) is faster and 100% close-safe.
    if !kernel_no_open {
        desired |= FUSE_ATOMIC_O_TRUNC | FUSE_POSIX_LOCKS | FUSE_FLOCK_LOCKS;
    }

    if allow_uring {
        desired |= FUSE_OVER_IO_URING;
    }

    let enabled = kernel_caps & desired;
    let out = FuseInitOut {
        major: FUSE_KERNEL_VERSION,
        minor: init_in.minor.min(FUSE_KERNEL_MINOR_VERSION),
        max_readahead: init_in.max_readahead.min(GRANFS_MAX_READAHEAD),
        flags: enabled as u32,
        max_background: 256,
        congestion_threshold: 192,
        max_write: GRANFS_MAX_WRITE,
        time_gran: 1,
        max_pages: GRANFS_MAX_PAGES,
        map_alignment: 0,
        flags2: (enabled >> 32) as u32,
        max_stack_depth: 0,
        request_timeout: 0,
        unused: [0; 11],
    };
    reply.ok_struct(&out);

    NegotiatedCaps {
        use_uring: (enabled & FUSE_OVER_IO_URING) != 0,
        no_open: (enabled & FUSE_NO_OPEN_SUPPORT) != 0,
        no_opendir: (enabled & FUSE_NO_OPENDIR_SUPPORT) != 0,
        writeback_cache: (enabled & FUSE_WRITEBACK_CACHE) != 0,
        max_pages: GRANFS_MAX_PAGES,
        max_write: GRANFS_MAX_WRITE,
    }
}

/// Core opcode dispatcher shared by BOTH `/dev/fuse` and `FUSE_OVER_IO_URING` transports!
///
/// - `hdr`: decoded `FuseInHeader`.
/// - `op_in`: fixed per-opcode header bytes (in `/dev/fuse`, starts right after `FuseInHeader`; in `io_uring`, `req_header.op_in`).
/// - `payload`: variable payload bytes (filenames, write buffers, xattr name+val; in `/dev/fuse`, slice right after fixed struct!).
/// - `split_mode`: `true` for `io_uring` (where `op_in` and `payload` live in separate ring slots), `false` for `/dev/fuse` (where `op_in` is a contiguous buffer containing both fixed struct and trailing payload!).
pub fn dispatch_request(
    fs: &Arc<GranFs>,
    caps: &NegotiatedCaps,
    shutdown: &AtomicBool,
    hdr: &FuseInHeader,
    op_in: &[u8],
    payload: &[u8],
    split_mode: bool,
    reply: &mut ReplyBuf<'_>,
) {
    // Helper: get trailing payload after a fixed struct of size `fixed_sz`.
    let trailing = |fixed_sz: usize| -> &[u8] {
        if split_mode {
            payload
        } else if op_in.len() > fixed_sz {
            &op_in[fixed_sz..]
        } else {
            &[]
        }
    };

    // Helper: get pure name payload for ops without a fixed struct (LOOKUP, UNLINK, RMDIR, SYMLINK, REMOVEXATTR).
    let name_buf = || -> &[u8] {
        if split_mode {
            if !payload.is_empty() {
                payload
            } else {
                op_in
            }
        } else {
            op_in
        }
    };

    match hdr.opcode {
        FUSE_LOOKUP => {
            let name = cstr_slice(name_buf());
            match fs.lookup(hdr.nodeid, name) {
                Ok(attr) => {
                    // The kernel now holds a reference to this inode until it sends FORGET.
                    fs.pin_lookup(attr.ino, 1);
                    reply.ok_struct(&to_entry_out(&attr));
                }
                Err(granfs_core::FsError::NotFound) => {
                    // Negative dentry caching! Saves repeated kernel->user lookups for missing files!
                    let neg = FuseEntryOut {
                        nodeid: 0,
                        generation: 0,
                        entry_valid: NEG_ENTRY_TTL_SECS,
                        attr_valid: 0,
                        entry_valid_nsec: 0,
                        attr_valid_nsec: 0,
                        attr: FuseAttr::default(),
                    };
                    reply.ok_struct(&neg);
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_FORGET => {
            if let Some(arg) = read_struct::<FuseForgetIn>(op_in) {
                let _ = fs.forget(hdr.nodeid, arg.nlookup);
            }
            reply.no_reply = true;
        }

        FUSE_BATCH_FORGET => {
            if let Some(arg) = read_struct::<FuseBatchForgetIn>(op_in) {
                let body = trailing(std::mem::size_of::<FuseBatchForgetIn>());
                let rec = std::mem::size_of::<FuseForgetOne>();
                for chunk in body.chunks_exact(rec).take(arg.count as usize) {
                    if let Some(one) = read_struct::<FuseForgetOne>(chunk) {
                        let _ = fs.forget(one.nodeid, one.nlookup);
                    }
                }
            }
            reply.no_reply = true;
        }

        FUSE_GETATTR => match fs.getattr(hdr.nodeid) {
            Ok(attr) => reply.ok_struct(&to_attr_out(&attr)),
            Err(e) => reply.err(e.to_errno()),
        },

        FUSE_STATX => match fs.getattr(hdr.nodeid) {
            Ok(attr) => reply.ok_struct(&to_statx_out(&attr)),
            Err(e) => reply.err(e.to_errno()),
        },

        FUSE_SETATTR => {
            let Some(arg) = read_struct::<FuseSetattrIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let now = Timestamp::now();
            let req = SetAttrReq {
                mode: if (arg.valid & FATTR_MODE) != 0 {
                    Some(arg.mode)
                } else {
                    None
                },
                uid: if (arg.valid & FATTR_UID) != 0 {
                    Some(arg.uid)
                } else {
                    None
                },
                gid: if (arg.valid & FATTR_GID) != 0 {
                    Some(arg.gid)
                } else {
                    None
                },
                size: if (arg.valid & FATTR_SIZE) != 0 {
                    Some(arg.size)
                } else {
                    None
                },
                atime: if (arg.valid & FATTR_ATIME_NOW) != 0 {
                    Some(now)
                } else if (arg.valid & FATTR_ATIME) != 0 {
                    Some(Timestamp {
                        sec: arg.atime as i64,
                        nsec: arg.atimensec,
                    })
                } else {
                    None
                },
                mtime: if (arg.valid & FATTR_MTIME_NOW) != 0 {
                    Some(now)
                } else if (arg.valid & FATTR_MTIME) != 0 {
                    Some(Timestamp {
                        sec: arg.mtime as i64,
                        nsec: arg.mtimensec,
                    })
                } else {
                    None
                },
                ctime: if (arg.valid & FATTR_CTIME) != 0 {
                    Some(Timestamp {
                        sec: arg.ctime as i64,
                        nsec: arg.ctimensec,
                    })
                } else {
                    None
                },
            };
            match fs.setattr(hdr.nodeid, req) {
                Ok(attr) => reply.ok_struct(&to_attr_out(&attr)),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_OPEN => {
            if caps.no_open {
                // Signals kernel to permanently bypass OPEN & RELEASE messages (zero-roundtrip opens!).
                reply.err(libc::ENOSYS);
                return;
            }
            let open_in = read_struct::<FuseOpenIn>(op_in).unwrap_or_default();
            // FUSE_ATOMIC_O_TRUNC is negotiated: the kernel no longer sends a separate
            // SETATTR(size=0) for `open(O_TRUNC)`, so the truncation must happen here, before the
            // open is acknowledged.
            if (open_in.flags & libc::O_TRUNC as u32) != 0 {
                let req = SetAttrReq {
                    size: Some(0),
                    ..Default::default()
                };
                if let Err(e) = fs.setattr(hdr.nodeid, req) {
                    reply.err(e.to_errno());
                    return;
                }
            }
            if let Err(e) = fs.open_inode(hdr.nodeid) {
                reply.err(e.to_errno());
                return;
            }
            let mut open_flags = FOPEN_KEEP_CACHE | FOPEN_NOFLUSH | FOPEN_PARALLEL_DIRECT_WRITES;
            if (open_in.flags & libc::O_DIRECT as u32) != 0 {
                open_flags = FOPEN_DIRECT_IO | FOPEN_PARALLEL_DIRECT_WRITES;
            }
            let out = FuseOpenOut {
                fh: hdr.nodeid,
                open_flags,
                backing_id: 0,
            };
            reply.ok_struct(&out);
        }

        FUSE_OPENDIR => {
            if caps.no_opendir {
                reply.err(libc::ENOSYS);
                return;
            }
            let out = FuseOpenOut {
                fh: hdr.nodeid,
                open_flags: FOPEN_KEEP_CACHE | FOPEN_CACHE_DIR,
                backing_id: 0,
            };
            reply.ok_struct(&out);
        }

        FUSE_CREATE => {
            let Some(arg) = read_struct::<FuseCreateIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let name = cstr_slice(trailing(std::mem::size_of::<FuseCreateIn>()));
            let mode = arg.mode & !arg.umask;
            match fs.create_file(hdr.nodeid, name, mode, hdr.uid, hdr.gid) {
                Ok(attr) => {
                    fs.pin_lookup(attr.ino, 1);
                    if !caps.no_open {
                        // With FUSE_NO_OPEN_SUPPORT, kernel fuse_file_put() skips FUSE_RELEASE
                        // even for CREATE/TMPFILE once fc->no_open=1; lookup pins keep it alive.
                        let _ = fs.open_inode(attr.ino);
                    }
                    let entry = to_entry_out(&attr);
                    let mut open_flags =
                        FOPEN_KEEP_CACHE | FOPEN_NOFLUSH | FOPEN_PARALLEL_DIRECT_WRITES;
                    if (arg.flags & libc::O_DIRECT as u32) != 0 {
                        open_flags = FOPEN_DIRECT_IO | FOPEN_PARALLEL_DIRECT_WRITES;
                    }
                    let open = FuseOpenOut {
                        fh: attr.ino,
                        open_flags,
                        backing_id: 0,
                    };
                    reply.ok_two_structs(&entry, &open);
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_TMPFILE => {
            let Some(arg) = read_struct::<FuseCreateIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let mode = arg.mode & !arg.umask;
            match fs.tmpfile(mode, hdr.uid, hdr.gid) {
                Ok(attr) => {
                    fs.pin_lookup(attr.ino, 1);
                    if !caps.no_open {
                        let _ = fs.open_inode(attr.ino);
                    }
                    let entry = to_entry_out(&attr);
                    let open = FuseOpenOut {
                        fh: attr.ino,
                        open_flags: FOPEN_KEEP_CACHE | FOPEN_NOFLUSH | FOPEN_PARALLEL_DIRECT_WRITES,
                        backing_id: 0,
                    };
                    reply.ok_two_structs(&entry, &open);
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_MKNOD => {
            let Some(arg) = read_struct::<FuseMknodIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let name = cstr_slice(trailing(std::mem::size_of::<FuseMknodIn>()));
            let mode = (arg.mode & libc::S_IFMT) | ((arg.mode & 0o7777) & !arg.umask);
            match fs.mknod(hdr.nodeid, name, mode, arg.rdev, hdr.uid, hdr.gid) {
                Ok(attr) => {
                    fs.pin_lookup(attr.ino, 1);
                    reply.ok_struct(&to_entry_out(&attr));
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_MKDIR => {
            let Some(arg) = read_struct::<FuseMkdirIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let name = cstr_slice(trailing(std::mem::size_of::<FuseMkdirIn>()));
            let mode = arg.mode & !arg.umask;
            match fs.mkdir(hdr.nodeid, name, mode, hdr.uid, hdr.gid) {
                Ok(attr) => {
                    fs.pin_lookup(attr.ino, 1);
                    reply.ok_struct(&to_entry_out(&attr));
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_SYMLINK => {
            let Some((name, target)) = two_cstrs(name_buf()) else {
                reply.err(libc::EINVAL);
                return;
            };
            match fs.symlink(hdr.nodeid, name, target, hdr.uid, hdr.gid) {
                Ok(attr) => {
                    fs.pin_lookup(attr.ino, 1);
                    reply.ok_struct(&to_entry_out(&attr));
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_READLINK => match fs.readlink(hdr.nodeid) {
            Ok(target) => reply.ok_bytes(&target),
            Err(e) => reply.err(e.to_errno()),
        },

        FUSE_LINK => {
            let Some(arg) = read_struct::<FuseLinkIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let newname = cstr_slice(trailing(std::mem::size_of::<FuseLinkIn>()));
            match fs.link(arg.oldnodeid, hdr.nodeid, newname) {
                Ok(attr) => {
                    fs.pin_lookup(attr.ino, 1);
                    reply.ok_struct(&to_entry_out(&attr));
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_UNLINK => {
            let name = cstr_slice(name_buf());
            match fs.unlink(hdr.nodeid, name) {
                Ok(()) => reply.ok_empty(),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_RMDIR => {
            let name = cstr_slice(name_buf());
            match fs.rmdir(hdr.nodeid, name) {
                Ok(()) => reply.ok_empty(),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_RENAME => {
            let Some(arg) = read_struct::<FuseRenameIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let Some((oldname, newname)) = two_cstrs(trailing(std::mem::size_of::<FuseRenameIn>()))
            else {
                reply.err(libc::EINVAL);
                return;
            };
            match fs.rename(hdr.nodeid, oldname, arg.newdir, newname, 0) {
                Ok(()) => reply.ok_empty(),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_RENAME2 => {
            let Some(arg) = read_struct::<FuseRename2In>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let Some((oldname, newname)) =
                two_cstrs(trailing(std::mem::size_of::<FuseRename2In>()))
            else {
                reply.err(libc::EINVAL);
                return;
            };
            match fs.rename(hdr.nodeid, oldname, arg.newdir, newname, arg.flags) {
                Ok(()) => reply.ok_empty(),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_READ => {
            let Some(arg) = read_struct::<FuseReadIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let req_sz = (arg.size as usize).min(reply.body.len());
            match fs.read_into(hdr.nodeid, arg.offset, &mut reply.body[..req_sz]) {
                Ok(n) => {
                    reply.body_len = n;
                    reply.error = 0;
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_WRITE => {
            let Some(arg) = read_struct::<FuseWriteIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let raw_data = trailing(std::mem::size_of::<FuseWriteIn>());
            let data_len = (arg.size as usize).min(raw_data.len());
            match fs.write(hdr.nodeid, arg.offset, &raw_data[..data_len]) {
                Ok(written) => {
                    let out = FuseWriteOut {
                        size: written as u32,
                        padding: 0,
                    };
                    reply.ok_struct(&out);
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_READDIR | FUSE_READDIRPLUS => {
            let Some(arg) = read_struct::<FuseReadIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let plus = hdr.opcode == FUSE_READDIRPLUS;
            let max_bytes = (arg.size as usize).min(reply.body.len());
            let max_entries = (max_bytes / 32).clamp(16, 4096);
            match fs.readdir(hdr.nodeid, arg.offset, plus, max_entries) {
                Ok(entries) => {
                    let mut pos = 0usize;
                    for ent in entries {
                        if plus {
                            let rec_sz =
                                dirent_align(std::mem::size_of::<FuseDirentPlus>() + ent.name.len());
                            if pos + rec_sz > max_bytes {
                                break;
                            }
                            let entry_out = ent
                                .attr
                                .as_ref()
                                .map(to_entry_out)
                                .unwrap_or_default();
                            if ent.attr.is_some() {
                                // Every entry the kernel instantiates from READDIRPLUS counts as a lookup.
                                fs.pin_lookup(ent.ino, 1);
                            }
                            let dp = FuseDirentPlus {
                                entry_out,
                                dirent: FuseDirent {
                                    ino: ent.ino,
                                    off: ent.offset,
                                    namelen: ent.name.len() as u32,
                                    typ: ent.d_type,
                                },
                            };
                            let hdr_bytes = as_bytes(&dp);
                            reply.body[pos..pos + hdr_bytes.len()].copy_from_slice(hdr_bytes);
                            let name_off = pos + hdr_bytes.len();
                            reply.body[name_off..name_off + ent.name.len()]
                                .copy_from_slice(&ent.name);
                            reply.body[name_off + ent.name.len()..pos + rec_sz].fill(0);
                            pos += rec_sz;
                        } else {
                            let rec_sz =
                                dirent_align(std::mem::size_of::<FuseDirent>() + ent.name.len());
                            if pos + rec_sz > max_bytes {
                                break;
                            }
                            let d = FuseDirent {
                                ino: ent.ino,
                                off: ent.offset,
                                namelen: ent.name.len() as u32,
                                typ: ent.d_type,
                            };
                            let hdr_bytes = as_bytes(&d);
                            reply.body[pos..pos + hdr_bytes.len()].copy_from_slice(hdr_bytes);
                            let name_off = pos + hdr_bytes.len();
                            reply.body[name_off..name_off + ent.name.len()]
                                .copy_from_slice(&ent.name);
                            reply.body[name_off + ent.name.len()..pos + rec_sz].fill(0);
                            pos += rec_sz;
                        }
                    }
                    reply.body_len = pos;
                    reply.error = 0;
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_RELEASE => {
            // Matches the open count taken by OPEN/CREATE/TMPFILE when `no_open` is off;
            // reclaims an unlinked file when this was the last reference.
            if !caps.no_open {
                let _ = fs.release_inode(hdr.nodeid);
            }
            reply.ok_empty();
        }

        FUSE_FLUSH => {
            // Signals Linux kernel to set `fc->no_flush = 1`, eliminating per-close FLUSH round trips.
            reply.err(libc::ENOSYS);
        }

        FUSE_RELEASEDIR | FUSE_ACCESS => {
            reply.ok_empty();
        }

        FUSE_FSYNC | FUSE_FSYNCDIR => match fs.fsync(hdr.nodeid) {
            Ok(()) => reply.ok_empty(),
            Err(e) => reply.err(e.to_errno()),
        },

        FUSE_SYNCFS => match fs.syncfs() {
            Ok(()) => reply.ok_empty(),
            Err(e) => reply.err(e.to_errno()),
        },

        FUSE_STATFS => {
            let st = fs.statfs();
            let out = FuseStatfsOut {
                st: FuseKstatfs {
                    blocks: st.blocks,
                    bfree: st.bfree,
                    bavail: st.bavail,
                    files: st.files,
                    ffree: st.ffree,
                    bsize: st.bsize,
                    namelen: st.namelen,
                    frsize: st.frsize,
                    padding: 0,
                    spare: [0; 6],
                },
            };
            reply.ok_struct(&out);
        }

        FUSE_FALLOCATE => {
            let Some(arg) = read_struct::<FuseFallocateIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            match fs.fallocate(hdr.nodeid, arg.mode as i32, arg.offset, arg.length) {
                Ok(()) => reply.ok_empty(),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_LSEEK => {
            let Some(arg) = read_struct::<FuseLseekIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            match fs.lseek(hdr.nodeid, arg.offset, arg.whence) {
                Ok(off) => reply.ok_struct(&FuseLseekOut { offset: off }),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_COPY_FILE_RANGE | FUSE_COPY_FILE_RANGE_64 => {
            let Some(arg) = read_struct::<FuseCopyFileRangeIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            match fs.copy_file_range(hdr.nodeid, arg.off_in, arg.nodeid_out, arg.off_out, arg.len) {
                Ok(copied) => {
                    if hdr.opcode == FUSE_COPY_FILE_RANGE_64 {
                        reply.ok_struct(&FuseCopyFileRangeOut {
                            bytes_copied: copied,
                        });
                    } else {
                        reply.ok_struct(&FuseWriteOut {
                            size: copied.min(u32::MAX as u64) as u32,
                            padding: 0,
                        });
                    }
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_SETXATTR => {
            // Note: without FUSE_SETXATTR_EXT, kernel sends 8-byte FuseSetxattrIn (size, flags).
            let fixed_sz = 8usize;
            if op_in.len() < fixed_sz {
                reply.err(libc::EINVAL);
                return;
            }
            let val_size = u32::from_le_bytes(op_in[0..4].try_into().unwrap()) as usize;
            let flags = u32::from_le_bytes(op_in[4..8].try_into().unwrap());
            let rest = trailing(fixed_sz);
            let Some(nul) = rest.iter().position(|&b| b == 0) else {
                reply.err(libc::EINVAL);
                return;
            };
            let name = &rest[..nul];
            let val_start = nul + 1;
            if val_start + val_size > rest.len() {
                reply.err(libc::EINVAL);
                return;
            }
            let val = &rest[val_start..val_start + val_size];
            match fs.setxattr(hdr.nodeid, name, val, flags) {
                Ok(()) => reply.ok_empty(),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_GETXATTR => {
            let Some(arg) = read_struct::<FuseGetxattrIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let name = cstr_slice(trailing(std::mem::size_of::<FuseGetxattrIn>()));
            match fs.getxattr(hdr.nodeid, name) {
                Ok(val) => {
                    if arg.size == 0 {
                        reply.ok_struct(&FuseGetxattrOut {
                            size: val.len() as u32,
                            padding: 0,
                        });
                    } else if val.len() > arg.size as usize {
                        reply.err(libc::ERANGE);
                    } else {
                        reply.ok_bytes(&val);
                    }
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_LISTXATTR => {
            let Some(arg) = read_struct::<FuseGetxattrIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            match fs.listxattr(hdr.nodeid) {
                Ok(list) => {
                    if arg.size == 0 {
                        reply.ok_struct(&FuseGetxattrOut {
                            size: list.len() as u32,
                            padding: 0,
                        });
                    } else if list.len() > arg.size as usize {
                        reply.err(libc::ERANGE);
                    } else {
                        reply.ok_bytes(&list);
                    }
                }
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_REMOVEXATTR => {
            let name = cstr_slice(name_buf());
            match fs.removexattr(hdr.nodeid, name) {
                Ok(()) => reply.ok_empty(),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_GETLK => {
            let Some(arg) = read_struct::<FuseLkIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            let res = fs.getlk(
                hdr.nodeid,
                PosixLock {
                    owner: arg.owner,
                    start: arg.lk.start,
                    end: arg.lk.end,
                    typ: arg.lk.typ,
                    pid: arg.lk.pid,
                },
            );
            reply.ok_struct(&FuseLkOut {
                lk: FuseFileLock {
                    start: res.start,
                    end: res.end,
                    typ: res.typ,
                    pid: res.pid,
                },
            });
        }

        FUSE_SETLK | FUSE_SETLKW => {
            let Some(arg) = read_struct::<FuseLkIn>(op_in) else {
                reply.err(libc::EINVAL);
                return;
            };
            match fs.setlk(
                hdr.nodeid,
                PosixLock {
                    owner: arg.owner,
                    start: arg.lk.start,
                    end: arg.lk.end,
                    typ: arg.lk.typ,
                    pid: arg.lk.pid,
                },
            ) {
                Ok(()) => reply.ok_empty(),
                Err(e) => reply.err(e.to_errno()),
            }
        }

        FUSE_DESTROY => {
            let _ = fs.unmount();
            shutdown.store(true, Ordering::SeqCst);
            reply.ok_empty();
        }

        FUSE_INTERRUPT => {
            reply.no_reply = true;
        }

        _ => {
            reply.err(libc::ENOSYS);
        }
    }
}
