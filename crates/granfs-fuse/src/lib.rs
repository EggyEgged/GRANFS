pub mod abi;
pub mod dev_transport;
pub mod dispatch;
pub mod mount;
pub mod uring_transport;

use crate::abi::*;
use crate::dispatch::{NegotiatedCaps, ReplyBuf, handle_init};
use crate::mount::{FuseMount, MountConfig};
use granfs_core::GranFs;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportMode {
    Auto,
    Uring,
    DevFuse,
}

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub mount: MountConfig,
    pub transport: TransportMode,
    pub threads: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            mount: MountConfig::default(),
            transport: TransportMode::Auto,
            threads,
        }
    }
}

pub struct GranFsServer;

impl GranFsServer {
    /// Mount `fs` at `mountpoint`, perform FUSE 7.45 INIT negotiation, and serve requests
    /// over `FUSE_OVER_IO_URING` (or multi-threaded `/dev/fuse` fallback) until unmounted or `shutdown` is set.
    pub fn serve(
        fs: Arc<GranFs>,
        mountpoint: impl AsRef<Path>,
        cfg: ServerConfig,
        shutdown: Arc<AtomicBool>,
    ) -> io::Result<()> {
        let fuse_mount = FuseMount::mount(mountpoint, &cfg.mount)?;
        let dev_fd = fuse_mount.dev_fd;

        // Step 1: Read initial `FUSE_INIT` message directly from `/dev/fuse`.
        let allow_uring = matches!(cfg.transport, TransportMode::Auto | TransportMode::Uring);
        let caps = perform_init_handshake(dev_fd, allow_uring)?;

        eprintln!(
            "[GRANFS] Mounted at {} | transport={} | writeback={} | no_open={} | max_write={} KiB | workers={}",
            fuse_mount.mountpoint.display(),
            if caps.use_uring {
                "FUSE_OVER_IO_URING"
            } else {
                "/dev/fuse-clone"
            },
            caps.writeback_cache,
            caps.no_open,
            caps.max_write / 1024,
            cfg.threads
        );

        // Step 2: Serve requests using negotiated transport.
        let result = if caps.use_uring {
            uring_transport::run_uring_transport(
                dev_fd,
                Arc::clone(&fs),
                caps,
                Arc::clone(&shutdown),
            )
        } else {
            dev_transport::run_dev_transport(
                dev_fd,
                Arc::clone(&fs),
                caps,
                cfg.threads,
                Arc::clone(&shutdown),
            )
        };

        // Step 3: Clean final checkpoint & flush before unmounting.
        shutdown.store(true, Ordering::SeqCst);
        let _ = fs.unmount();
        drop(fuse_mount);
        result
    }
}

fn perform_init_handshake(dev_fd: i32, allow_uring: bool) -> io::Result<NegotiatedCaps> {
    let mut req_buf = vec![0u8; 64 * 1024];
    let mut rep_buf = vec![0u8; 4096];
    let in_hdr_len = std::mem::size_of::<FuseInHeader>();
    let out_hdr_len = std::mem::size_of::<FuseOutHeader>();

    loop {
        let n = unsafe {
            libc::read(
                dev_fd,
                req_buf.as_mut_ptr() as *mut libc::c_void,
                req_buf.len(),
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        let n = n as usize;
        if n < in_hdr_len {
            return Err(io::Error::other("short FUSE_INIT read"));
        }
        let hdr = read_struct::<FuseInHeader>(&req_buf[..in_hdr_len])
            .ok_or_else(|| io::Error::other("invalid FUSE_INIT header"))?;
        if hdr.opcode != FUSE_INIT {
            return Err(io::Error::other(format!(
                "expected FUSE_INIT (26), got opcode {}",
                hdr.opcode
            )));
        }

        let mut reply = ReplyBuf::new(&mut rep_buf[out_hdr_len..]);
        let caps = handle_init(&req_buf[in_hdr_len..n], allow_uring, &mut reply);

        let total_len = (out_hdr_len + reply.body_len) as u32;
        let out_hdr = FuseOutHeader {
            len: total_len,
            error: reply.error,
            unique: hdr.unique,
        };
        rep_buf[..out_hdr_len].copy_from_slice(as_bytes(&out_hdr));

        let wn = unsafe {
            libc::write(
                dev_fd,
                rep_buf.as_ptr() as *const libc::c_void,
                total_len as usize,
            )
        };
        if wn < 0 {
            return Err(io::Error::last_os_error());
        }
        return Ok(caps);
    }
}
