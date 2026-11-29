use crate::abi::*;
use crate::dispatch::{GRANFS_MAX_WRITE, NegotiatedCaps, ReplyBuf, dispatch_request};
use granfs_core::GranFs;
use std::ffi::CString;
use std::io;
use std::os::fd::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

const REQ_BUF_LEN: usize = (GRANFS_MAX_WRITE as usize) + 64 * 1024;
const OUT_HDR_LEN: usize = std::mem::size_of::<FuseOutHeader>();
const IN_HDR_LEN: usize = std::mem::size_of::<FuseInHeader>();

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

/// Multi-threaded `/dev/fuse` transport with per-thread cloned fds and pre-allocated 1 MiB buffers.
pub fn run_dev_transport(
    dev_fd: RawFd,
    fs: Arc<GranFs>,
    caps: NegotiatedCaps,
    num_threads: usize,
    shutdown: Arc<AtomicBool>,
) -> io::Result<()> {
    let workers = num_threads.max(1);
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

        let handle = thread::Builder::new()
            .name(format!("granfs-dev-{tid}"))
            .spawn(move || {
                let mut req_buf = vec![0u8; REQ_BUF_LEN];
                let mut rep_buf = vec![0u8; REQ_BUF_LEN];

                while !shutdown_c.load(Ordering::Relaxed) {
                    let n = unsafe {
                        libc::read(
                            worker_fd,
                            req_buf.as_mut_ptr() as *mut libc::c_void,
                            req_buf.len(),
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

                    let Some(hdr) = read_struct::<FuseInHeader>(&req_buf[..IN_HDR_LEN]) else {
                        continue;
                    };
                    let body = &req_buf[IN_HDR_LEN..n];

                    let mut reply = ReplyBuf::new(&mut rep_buf[OUT_HDR_LEN..]);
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

                    if reply.no_reply {
                        continue;
                    }

                    let total_len = (OUT_HDR_LEN + reply.body_len) as u32;
                    let out_hdr = FuseOutHeader {
                        len: total_len,
                        error: reply.error,
                        unique: hdr.unique,
                    };
                    rep_buf[..OUT_HDR_LEN].copy_from_slice(as_bytes(&out_hdr));

                    let _ = unsafe {
                        libc::write(
                            worker_fd,
                            rep_buf.as_ptr() as *const libc::c_void,
                            total_len as usize,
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
