use crate::slab::{ALIGNMENT, AlignedBuf, AlignedSlabPool, align_down, align_up};
use io_uring::{IoUring, opcode, types};
use std::cell::RefCell;
use std::ffi::CString;
use std::io;
use std::os::fd::RawFd;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

const BLKGETSIZE64: libc::c_ulong = 0x8008_1272;
const BLKDISCARD: libc::c_ulong = 0x1277;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("OS I/O error: {0}")]
    Os(#[from] io::Error),
    #[error("I/O out of device bounds: offset={offset}, len={len}, size={size}")]
    OutOfBounds { offset: u64, len: usize, size: u64 },
    #[error("unaligned direct I/O: offset={offset}, len={len}")]
    Unaligned { offset: u64, len: usize },
    #[error("short I/O: expected {expected} bytes, got {actual}")]
    ShortIo { expected: usize, actual: usize },
}

pub type IoResult<T> = Result<T, IoError>;

struct ThreadUring {
    ring: Option<IoUring>,
}

impl ThreadUring {
    fn new() -> Self {
        let ring = IoUring::builder()
            .setup_single_issuer()
            .setup_coop_taskrun()
            .build(64)
            .or_else(|_| IoUring::new(64))
            .ok();
        Self { ring }
    }
}

thread_local! {
    static TL_RING: RefCell<ThreadUring> = RefCell::new(ThreadUring::new());
}

/// High-performance block device / disk-image I/O engine using pure-Rust `io_uring` + `O_DIRECT`.
pub struct BlockDevice {
    fd: RawFd,
    size: u64,
    block_size: u32,
    direct_io: bool,
    is_block_dev: bool,
    use_uring: AtomicBool,
    pool: Arc<AlignedSlabPool>,
}

unsafe impl Send for BlockDevice {}
unsafe impl Sync for BlockDevice {}

impl BlockDevice {
    /// Open an existing block device or disk image file.
    pub fn open(path: impl AsRef<Path>, direct_io: bool) -> IoResult<Arc<Self>> {
        let path_ref = path.as_ref();
        let c_path = CString::new(path_ref.as_os_str().as_encoded_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in path"))?;

        let mut actual_direct = direct_io;
        let base_flags = libc::O_RDWR | libc::O_CLOEXEC;
        let mut fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                if direct_io {
                    base_flags | libc::O_DIRECT
                } else {
                    base_flags
                },
            )
        };

        if fd < 0 && direct_io {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINVAL) {
                // Backing filesystem (e.g. tmpfs) does not support O_DIRECT; fall back gracefully.
                actual_direct = false;
                fd = unsafe { libc::open(c_path.as_ptr(), base_flags) };
            } else {
                return Err(IoError::Os(err));
            }
        }

        if fd < 0 {
            return Err(IoError::Os(io::Error::last_os_error()));
        }

        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } < 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(IoError::Os(err));
        }

        let is_block_dev = (st.st_mode & libc::S_IFMT) == libc::S_IFBLK;
        let size = if is_block_dev {
            let mut dev_size: u64 = 0;
            if unsafe { libc::ioctl(fd, BLKGETSIZE64 as _, &mut dev_size) } < 0 {
                let err = io::Error::last_os_error();
                unsafe { libc::close(fd) };
                return Err(IoError::Os(err));
            }
            dev_size
        } else {
            st.st_size as u64
        };

        Ok(Arc::new(Self {
            fd,
            size,
            block_size: ALIGNMENT as u32,
            direct_io: actual_direct,
            is_block_dev,
            use_uring: AtomicBool::new(true),
            pool: AlignedSlabPool::new(),
        }))
    }

    /// Create or truncate a regular disk image file of `size_bytes` and open it.
    pub fn create_image(
        path: impl AsRef<Path>,
        size_bytes: u64,
        direct_io: bool,
    ) -> IoResult<Arc<Self>> {
        let path_ref = path.as_ref();
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(path_ref)?;
        file.set_len(size_bytes)?;
        drop(file);
        Self::open(path_ref, direct_io)
    }

    #[inline]
    pub fn fd(&self) -> RawFd {
        self.fd
    }

    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[inline]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    #[inline]
    pub fn total_blocks(&self) -> u64 {
        self.size / (self.block_size as u64)
    }

    #[inline]
    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    #[inline]
    pub fn is_block_dev(&self) -> bool {
        self.is_block_dev
    }

    #[inline]
    pub fn pool(&self) -> &Arc<AlignedSlabPool> {
        &self.pool
    }

    #[inline]
    pub fn alloc_buf(&self, len: usize) -> AlignedBuf {
        self.pool.acquire(len)
    }

    /// Perform an aligned direct read directly into a raw 4 KiB-aligned byte slice (zero-copy!).
    pub fn read_aligned_slice(&self, offset: u64, dst: &mut [u8]) -> IoResult<()> {
        let len = dst.len();
        if len == 0 {
            return Ok(());
        }
        if offset.checked_add(len as u64).is_none_or(|end| end > self.size) {
            return Err(IoError::OutOfBounds {
                offset,
                len,
                size: self.size,
            });
        }
        let ptr = dst.as_mut_ptr();
        let aligned = ((ptr as usize) & (ALIGNMENT - 1) == 0)
            && ((offset as usize) & (ALIGNMENT - 1) == 0)
            && (len & (ALIGNMENT - 1) == 0);
        if self.direct_io && !aligned {
            return self.read_exact_at(offset, dst);
        }
        if self.use_uring.load(Ordering::Relaxed) {
            match self.uring_read_raw(offset, ptr, len) {
                Ok(()) => return Ok(()),
                Err(IoError::Os(e))
                    if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) =>
                {
                    self.use_uring.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(e),
            }
        }
        self.pread_raw(offset, ptr, len)
    }

    /// Perform an aligned direct write directly from a raw 4 KiB-aligned byte slice (zero-copy!).
    pub fn write_aligned_slice(&self, offset: u64, src: &[u8]) -> IoResult<()> {
        let len = src.len();
        if len == 0 {
            return Ok(());
        }
        if offset.checked_add(len as u64).is_none_or(|end| end > self.size) {
            return Err(IoError::OutOfBounds {
                offset,
                len,
                size: self.size,
            });
        }
        let ptr = src.as_ptr();
        let aligned = ((ptr as usize) & (ALIGNMENT - 1) == 0)
            && ((offset as usize) & (ALIGNMENT - 1) == 0)
            && (len & (ALIGNMENT - 1) == 0);
        if self.direct_io && !aligned {
            return self.write_all_at(offset, src);
        }
        if self.use_uring.load(Ordering::Relaxed) {
            match self.uring_write_raw(offset, ptr, len) {
                Ok(()) => return Ok(()),
                Err(IoError::Os(e))
                    if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) =>
                {
                    self.use_uring.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(e),
            }
        }
        self.pwrite_raw(offset, ptr, len)
    }

    /// Perform an aligned direct read directly into an `AlignedBuf`.
    pub fn read_aligned(&self, offset: u64, buf: &mut AlignedBuf) -> IoResult<()> {
        let len = buf.len();
        if len == 0 {
            return Ok(());
        }
        if offset.checked_add(len as u64).is_none_or(|end| end > self.size) {
            return Err(IoError::OutOfBounds {
                offset,
                len,
                size: self.size,
            });
        }
        if self.direct_io && ((offset as usize) & (ALIGNMENT - 1) != 0 || len & (ALIGNMENT - 1) != 0)
        {
            return Err(IoError::Unaligned { offset, len });
        }

        if self.use_uring.load(Ordering::Relaxed) {
            match self.uring_read_raw(offset, buf.as_mut_ptr(), len) {
                Ok(()) => return Ok(()),
                Err(IoError::Os(e))
                    if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) =>
                {
                    self.use_uring.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(e),
            }
        }

        self.pread_raw(offset, buf.as_mut_ptr(), len)
    }

    /// Perform an aligned direct write directly from an `AlignedBuf`.
    pub fn write_aligned(&self, offset: u64, buf: &AlignedBuf) -> IoResult<()> {
        let len = buf.len();
        if len == 0 {
            return Ok(());
        }
        if offset.checked_add(len as u64).is_none_or(|end| end > self.size) {
            return Err(IoError::OutOfBounds {
                offset,
                len,
                size: self.size,
            });
        }
        if self.direct_io && ((offset as usize) & (ALIGNMENT - 1) != 0 || len & (ALIGNMENT - 1) != 0)
        {
            return Err(IoError::Unaligned { offset, len });
        }

        if self.use_uring.load(Ordering::Relaxed) {
            match self.uring_write_raw(offset, buf.as_ptr(), len) {
                Ok(()) => return Ok(()),
                Err(IoError::Os(e))
                    if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) =>
                {
                    self.use_uring.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(e),
            }
        }

        self.pwrite_raw(offset, buf.as_ptr(), len)
    }

    /// Submit a batch of aligned reads concurrently via `io_uring` in a single syscall!
    pub fn read_batch_aligned(&self, ops: &mut [(u64, &mut AlignedBuf)]) -> IoResult<()> {
        if ops.is_empty() {
            return Ok(());
        }
        if ops.len() == 1 {
            return self.read_aligned(ops[0].0, ops[0].1);
        }

        for (offset, buf) in ops.iter() {
            let len = buf.len();
            if offset.checked_add(len as u64).is_none_or(|end| end > self.size) {
                return Err(IoError::OutOfBounds {
                    offset: *offset,
                    len,
                    size: self.size,
                });
            }
        }

        if self.use_uring.load(Ordering::Relaxed) {
            let res = TL_RING.with(|cell| {
                let mut guard = cell.borrow_mut();
                let Some(ring) = guard.ring.as_mut() else {
                    return Err(IoError::Os(io::Error::from_raw_os_error(libc::ENOSYS)));
                };

                // Process in chunks of 32 to fit ring SQ safely.
                for chunk in ops.chunks_mut(32) {
                    let count = chunk.len();
                    for (idx, (offset, buf)) in chunk.iter_mut().enumerate() {
                        let sqe = opcode::Read::new(
                            types::Fd(self.fd),
                            buf.as_mut_ptr(),
                            buf.len() as u32,
                        )
                        .offset(*offset)
                        .build()
                        .user_data(idx as u64);
                        unsafe {
                            ring.submission()
                                .push(&sqe)
                                .expect("io_uring SQ has capacity");
                        }
                    }

                    ring.submit_and_wait(count)?;
                    let mut completions = vec![0i32; count];
                    let mut seen = 0;
                    while seen < count {
                        {
                            let mut cq = ring.completion();
                            for cqe in &mut cq {
                                completions[cqe.user_data() as usize] = cqe.result();
                                seen += 1;
                            }
                        }
                        if seen < count {
                            ring.submit_and_wait(count - seen)?;
                        }
                    }

                    for (idx, (_, buf)) in chunk.iter().enumerate() {
                        let r = completions[idx];
                        if r < 0 {
                            return Err(IoError::Os(io::Error::from_raw_os_error(-r)));
                        }
                        if (r as usize) != buf.len() {
                            return Err(IoError::ShortIo {
                                expected: buf.len(),
                                actual: r as usize,
                            });
                        }
                    }
                }
                Ok(())
            });

            match res {
                Ok(()) => return Ok(()),
                Err(IoError::Os(e))
                    if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) =>
                {
                    self.use_uring.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(e),
            }
        }

        for (offset, buf) in ops.iter_mut() {
            self.pread_raw(*offset, buf.as_mut_ptr(), buf.len())?;
        }
        Ok(())
    }

    /// Read arbitrary bytes at any offset/length (automatically aligns for O_DIRECT).
    pub fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> IoResult<()> {
        if out.is_empty() {
            return Ok(());
        }
        let aligned_off = align_down(offset, ALIGNMENT as u64);
        let head = (offset - aligned_off) as usize;
        let aligned_len = align_up(head + out.len(), ALIGNMENT);
        let mut buf = self.pool.acquire(aligned_len);
        self.read_aligned(aligned_off, &mut buf)?;
        out.copy_from_slice(&buf[head..head + out.len()]);
        Ok(())
    }

    /// Write arbitrary bytes at any offset/length (read-modify-write only on unaligned edges).
    pub fn write_all_at(&self, offset: u64, data: &[u8]) -> IoResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let aligned_off = align_down(offset, ALIGNMENT as u64);
        let head = (offset - aligned_off) as usize;
        let aligned_len = align_up(head + data.len(), ALIGNMENT);
        let mut buf = self.pool.acquire(aligned_len);

        if head != 0 || (head + data.len()) != aligned_len {
            // Read boundary blocks first if unaligned.
            self.read_aligned(aligned_off, &mut buf)?;
        }
        buf[head..head + data.len()].copy_from_slice(data);
        self.write_aligned(aligned_off, &buf)
    }

    /// Write an entire block-aligned slice (copies into pooled aligned buffer and writes directly).
    pub fn write_blocks(&self, start_block: u64, data: &[u8]) -> IoResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let aligned_len = align_up(data.len(), ALIGNMENT);
        let mut buf = self.pool.acquire(aligned_len);
        buf[..data.len()].copy_from_slice(data);
        if aligned_len > data.len() {
            buf.zero_tail(data.len(), aligned_len);
        }
        self.write_aligned(start_block * (self.block_size as u64), &buf)
    }

    /// Read `num_blocks` blocks starting at `start_block` into a newly acquired `AlignedBuf`.
    pub fn read_blocks(&self, start_block: u64, num_blocks: usize) -> IoResult<AlignedBuf> {
        let byte_len = num_blocks * (self.block_size as usize);
        let mut buf = self.pool.acquire(byte_len);
        self.read_aligned(start_block * (self.block_size as u64), &mut buf)?;
        Ok(buf)
    }

    /// Flush all device writes to persistent storage (`fdatasync`).
    pub fn fdatasync(&self) -> IoResult<()> {
        let rc = unsafe { libc::fdatasync(self.fd) };
        if rc < 0 {
            Err(IoError::Os(io::Error::last_os_error()))
        } else {
            Ok(())
        }
    }

    /// Issue TRIM / punch-hole on freed blocks (best-effort, ignores ENOTSUP).
    pub fn discard(&self, start_block: u64, block_count: u64) {
        if block_count == 0 {
            return;
        }
        let offset = start_block * (self.block_size as u64);
        let len = block_count * (self.block_size as u64);
        if self.is_block_dev {
            let range: [u64; 2] = [offset, len];
            unsafe {
                libc::ioctl(self.fd, BLKDISCARD as _, range.as_ptr());
            }
        } else {
            unsafe {
                libc::fallocate(
                    self.fd,
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    offset as libc::off_t,
                    len as libc::off_t,
                );
            }
        }
    }

    fn uring_read_raw(&self, mut offset: u64, mut ptr: *mut u8, mut remaining: usize) -> IoResult<()> {
        TL_RING.with(|cell| {
            let mut guard = cell.borrow_mut();
            let Some(ring) = guard.ring.as_mut() else {
                return Err(IoError::Os(io::Error::from_raw_os_error(libc::ENOSYS)));
            };

            while remaining > 0 {
                let chunk = remaining.min(u32::MAX as usize) as u32;
                let sqe = opcode::Read::new(types::Fd(self.fd), ptr, chunk)
                    .offset(offset)
                    .build()
                    .user_data(1);
                unsafe {
                    ring.submission()
                        .push(&sqe)
                        .expect("io_uring SQ has capacity");
                }
                ring.submit_and_wait(1)?;
                let cqe = ring
                    .completion()
                    .next()
                    .ok_or_else(|| IoError::Os(io::Error::from_raw_os_error(libc::EIO)))?;
                let res = cqe.result();
                if res < 0 {
                    return Err(IoError::Os(io::Error::from_raw_os_error(-res)));
                }
                if res == 0 {
                    return Err(IoError::ShortIo {
                        expected: remaining,
                        actual: 0,
                    });
                }
                let n = res as usize;
                offset += n as u64;
                ptr = unsafe { ptr.add(n) };
                remaining -= n;
            }
            Ok(())
        })
    }

    fn uring_write_raw(
        &self,
        mut offset: u64,
        mut ptr: *const u8,
        mut remaining: usize,
    ) -> IoResult<()> {
        TL_RING.with(|cell| {
            let mut guard = cell.borrow_mut();
            let Some(ring) = guard.ring.as_mut() else {
                return Err(IoError::Os(io::Error::from_raw_os_error(libc::ENOSYS)));
            };

            while remaining > 0 {
                let chunk = remaining.min(u32::MAX as usize) as u32;
                let sqe = opcode::Write::new(types::Fd(self.fd), ptr, chunk)
                    .offset(offset)
                    .build()
                    .user_data(2);
                unsafe {
                    ring.submission()
                        .push(&sqe)
                        .expect("io_uring SQ has capacity");
                }
                ring.submit_and_wait(1)?;
                let cqe = ring
                    .completion()
                    .next()
                    .ok_or_else(|| IoError::Os(io::Error::from_raw_os_error(libc::EIO)))?;
                let res = cqe.result();
                if res < 0 {
                    return Err(IoError::Os(io::Error::from_raw_os_error(-res)));
                }
                if res == 0 {
                    return Err(IoError::ShortIo {
                        expected: remaining,
                        actual: 0,
                    });
                }
                let n = res as usize;
                offset += n as u64;
                ptr = unsafe { ptr.add(n) };
                remaining -= n;
            }
            Ok(())
        })
    }

    fn pread_raw(&self, mut offset: u64, mut ptr: *mut u8, mut remaining: usize) -> IoResult<()> {
        while remaining > 0 {
            let n = unsafe {
                libc::pread(
                    self.fd,
                    ptr as *mut libc::c_void,
                    remaining,
                    offset as libc::off_t,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(IoError::Os(err));
            }
            if n == 0 {
                return Err(IoError::ShortIo {
                    expected: remaining,
                    actual: 0,
                });
            }
            let n = n as usize;
            offset += n as u64;
            ptr = unsafe { ptr.add(n) };
            remaining -= n;
        }
        Ok(())
    }

    fn pwrite_raw(&self, mut offset: u64, mut ptr: *const u8, mut remaining: usize) -> IoResult<()> {
        while remaining > 0 {
            let n = unsafe {
                libc::pwrite(
                    self.fd,
                    ptr as *const libc::c_void,
                    remaining,
                    offset as libc::off_t,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(IoError::Os(err));
            }
            if n == 0 {
                return Err(IoError::ShortIo {
                    expected: remaining,
                    actual: 0,
                });
            }
            let n = n as usize;
            offset += n as u64;
            ptr = unsafe { ptr.add(n) };
            remaining -= n;
        }
        Ok(())
    }
}

impl Drop for BlockDevice {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.fd);
        }
    }
}
