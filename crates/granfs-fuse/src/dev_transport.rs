use crate::abi::*;
use crate::dispatch::{GRANFS_MAX_WRITE, NegotiatedCaps, ReplyBuf, dispatch_request};
use granfs_core::GranFs;
use granfs_io::{ALIGNMENT, AlignedBuf, AlignedSlabPool};
use std::ffi::CString;
use std::io;
use std::os::fd::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

const REQ_BUF_LEN: usize = (GRANFS_MAX_WRITE as usize) + 64 * 1024;
const OUT_HDR_LEN: usize = std::mem::size_of::<FuseOutHeader>();
const IN_HDR_LEN: usize = std::mem::size_of::<FuseInHeader>();
const WRITE_IN_LEN: usize = std::mem::size_of::<FuseWriteIn>();

/// Offset of `FuseOutHeader` inside a 4 KiB-aligned reply slab so that the reply body at
/// `REPLY_BODY_OFF` (4096) is guaranteed 4 KiB page-aligned for zero-copy `O_DIRECT` reads.
pub const REPLY_HDR_OFF: usize = ALIGNMENT - OUT_HDR_LEN;
pub const REPLY_BODY_OFF: usize = ALIGNMENT;
/// Offset of `FuseInHeader` inside a 4 KiB-aligned request slab so that `FUSE_WRITE` data
/// (`FuseInHeader` + `FuseWriteIn` = 80 bytes) starts at offset 4096 for zero-copy `O_DIRECT` writes.
pub const REQ_START_OFF: usize = ALIGNMENT - (IN_HDR_LEN + WRITE_IN_LEN);

const _: () = assert!(OUT_HDR_LEN == 16 && OUT_HDR_LEN <= ALIGNMENT);
const _: () = assert!(IN_HDR_LEN + WRITE_IN_LEN <= ALIGNMENT);

/// Reusable pool of 4 KiB-aligned `/dev/fuse` reply/request slabs.
pub struct AlignedReplyPool {
    slab_pool: Arc<AlignedSlabPool>,
}

impl AlignedReplyPool {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            slab_pool: AlignedSlabPool::new(),
        })
    }

    pub fn acquire_reply(&self) -> AlignedReplyBuf {
        AlignedReplyBuf::new(&self.slab_pool)
    }

    pub fn acquire_req(&self) -> AlignedReqBuf {
        AlignedReqBuf::new(&self.slab_pool)
    }
}

/// 4 KiB-aligned `/dev/fuse` reply buffer whose body slice starts at a 4 KiB page boundary
/// immediately following the 16-byte `FuseOutHeader` at offset `4096 - 16 = 4080`.
pub struct AlignedReplyBuf {
    buf: AlignedBuf,
}

impl AlignedReplyBuf {
    pub fn new(pool: &Arc<AlignedSlabPool>) -> Self {
        let buf = pool.acquire(REPLY_BODY_OFF + REQ_BUF_LEN);
        debug_assert_eq!((unsafe { buf.as_ptr().add(REPLY_BODY_OFF) } as usize) % ALIGNMENT, 0);
        Self { buf }
    }

    #[inline]
    pub fn body_mut(&mut self) -> &mut [u8] {
        &mut self.buf[REPLY_BODY_OFF..]
    }

    /// Encode `FuseOutHeader` at `[4080..4096)` and return the contiguous `[4080..4096 + body_len)`
    /// frame ready for a single `libc::write` to `/dev/fuse`.
    #[inline]
    pub fn finish(&mut self, error: i32, unique: u64, body_len: usize) -> &[u8] {
        let clamped_len = body_len.min(self.buf.len() - REPLY_BODY_OFF);
        let total_len = (OUT_HDR_LEN + clamped_len) as u32;
        let out_hdr = FuseOutHeader {
            len: total_len,
            error,
            unique,
        };
        self.buf[REPLY_HDR_OFF..REPLY_BODY_OFF].copy_from_slice(as_bytes(&out_hdr));
        &self.buf[REPLY_HDR_OFF..REPLY_BODY_OFF + clamped_len]
    }
}

/// 4 KiB-aligned `/dev/fuse` request buffer whose `FUSE_WRITE` payload starts at offset 4096.
pub struct AlignedReqBuf {
    buf: AlignedBuf,
}

impl AlignedReqBuf {
    pub fn new(pool: &Arc<AlignedSlabPool>) -> Self {
        Self {
            buf: pool.acquire(ALIGNMENT + REQ_BUF_LEN),
        }
    }

    #[inline]
    pub fn rx_mut(&mut self) -> &mut [u8] {
        &mut self.buf[REQ_START_OFF..REQ_START_OFF + REQ_BUF_LEN]
    }

    #[inline]
    pub fn rx_slice(&self, n: usize) -> &[u8] {
        &self.buf[REQ_START_OFF..REQ_START_OFF + n]
    }
}

/// Clone `/dev/fuse` fd via `FUSE_DEV_IOC_CLONE` so each worker thread has its own non-contending fd.
fn clone_fuse_fd(master_fd: RawFd) -> io::Result<RawFd> {
    let dev_path = CString::new("/dev/fuse").unwrap();
    let cloned = unsafe { libc::open(dev_path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
    if cloned < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut master_u32 = master_fd as u32;
    if unsafe { libc::ioctl(cloned, FUSE_DEV_IOC_CLONE as _, &mut master_u32) } < 0 {
        let err = io::Error::last_os_error();
        unsafe { libc::close(cloned) };
        return Err(err);
    }
    Ok(cloned)
}

/// Multi-threaded `/dev/fuse` transport with per-thread cloned fds and 4 KiB-aligned zero-copy slabs.
pub fn run_dev_transport(
    dev_fd: RawFd,
    fs: Arc<GranFs>,
    caps: NegotiatedCaps,
    num_threads: usize,
    shutdown: Arc<AtomicBool>,
) -> io::Result<()> {
    let workers = num_threads.max(1);
    let reply_pool = AlignedReplyPool::new();
    let mut handles = Vec::with_capacity(workers);

    for tid in 0..workers {
        let worker_fd = if tid == 0 {
            dev_fd
        } else {
            clone_fuse_fd(dev_fd).unwrap_or(dev_fd)
        };
        let own_fd = worker_fd != dev_fd;
        let fs_c = Arc::clone(&fs);
        let shutdown_c = Arc::clone(&shutdown);
        let pool_c = Arc::clone(&reply_pool);

        let handle = thread::Builder::new()
            .name(format!("granfs-dev-{tid}"))
            .spawn(move || {
                let mut req_buf = pool_c.acquire_req();
                let mut rep_buf = pool_c.acquire_reply();

                while !shutdown_c.load(Ordering::Relaxed) {
                    let rx = req_buf.rx_mut();
                    let n = unsafe {
                        libc::read(
                            worker_fd,
                            rx.as_mut_ptr() as *mut libc::c_void,
                            rx.len(),
                        )
                    };
                    if n < 0 {
                        let errno = io::Error::last_os_error().raw_os_error().unwrap_or(0);
                        match errno {
                            libc::EINTR | libc::EAGAIN | libc::ENOENT => continue,
                            libc::ENODEV | libc::ECONNABORTED => break,
                            _ => continue,
                        }
                    }
                    let n = n as usize;
                    if n < IN_HDR_LEN {
                        continue;
                    }

                    let req = req_buf.rx_slice(n);
                    let Some(hdr) = read_struct::<FuseInHeader>(&req[..IN_HDR_LEN]) else {
                        continue;
                    };
                    let body = &req[IN_HDR_LEN..];

                    let (reply_err, reply_len, no_reply) = {
                        let mut reply = ReplyBuf::new(rep_buf.body_mut());
                        dispatch_request(
                            &fs_c,
                            &caps,
                            &shutdown_c,
                            &hdr,
                            body,
                            &[],
                            false,
                            &mut reply,
                        );
                        (reply.error, reply.body_len, reply.no_reply)
                    };

                    if no_reply {
                        continue;
                    }

                    let frame = rep_buf.finish(reply_err, hdr.unique, reply_len);
                    let _ = unsafe {
                        libc::write(
                            worker_fd,
                            frame.as_ptr() as *const libc::c_void,
                            frame.len(),
                        )
                    };
                }

                if own_fd {
                    unsafe { libc::close(worker_fd) };
                }
            })?;
        handles.push(handle);
    }

    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_reply_and_req_buffers_align_payloads_to_4k() {
        let pool = AlignedReplyPool::new();
        let mut rep = pool.acquire_reply();
        let body = rep.body_mut();
        assert_eq!((body.as_ptr() as usize) % ALIGNMENT, 0);
        body[..8].copy_from_slice(b"GRANFS!!");

        let frame = rep.finish(-libc::EIO * 0, 0x1234_5678_9ABC_DEF0, 8);
        assert_eq!(frame.len(), OUT_HDR_LEN + 8);
        let hdr = read_struct::<FuseOutHeader>(&frame[..OUT_HDR_LEN]).unwrap();
        assert_eq!(hdr.len, (OUT_HDR_LEN + 8) as u32);
        assert_eq!(hdr.error, 0);
        assert_eq!(hdr.unique, 0x1234_5678_9ABC_DEF0);
        assert_eq!(&frame[OUT_HDR_LEN..], b"GRANFS!!");

        let mut req = pool.acquire_req();
        let rx_ptr = req.rx_mut().as_ptr() as usize;
        assert_eq!((rx_ptr + IN_HDR_LEN + WRITE_IN_LEN) % ALIGNMENT, 0);
    }
}
