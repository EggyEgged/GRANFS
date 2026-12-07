use crate::slab::{ALIGNMENT, AlignedBuf, AlignedSlabPool, align_down, align_up};
use io_uring::{IoUring, opcode, squeue, types};
use std::cell::RefCell;
use std::ffi::CString;
use std::io;
use std::os::fd::RawFd;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// One recorded device operation (only collected while tracing is enabled; used by tests to
/// assert write/flush ordering such as `data=ordered` barriers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoTraceEvent {
    /// A completed aligned write of `len` bytes at byte `offset`.
    Write { offset: u64, len: usize },
    /// A completed `fdatasync`.
    Fdatasync,
}

/// Scatter-gather read target for `BlockDevice::read_batch_slices`.
pub struct ReadSliceOp<'a> {
    pub offset: u64,
    pub dst: &'a mut [u8],
}

/// Scatter-gather write source for `BlockDevice::write_batch_slices`.
pub struct WriteSliceOp<'a> {
    pub offset: u64,
    pub src: &'a [u8],
}

/// Stage-specific error for `BlockDevice::write_ordered_with_barriers`.
#[derive(Debug)]
pub enum OrderedWriteError {
    PreBarrier(IoError),
    Write(IoError),
    PostSync(IoError),
}

const BATCH_CHUNK: usize = 32;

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
    /// Incremented (after completion) for every *data* block write the filesystem issues.
    data_write_gen: AtomicU64,
    /// Highest `data_write_gen` known to be covered by a completed `fdatasync`.
    data_synced_gen: AtomicU64,
    trace_enabled: AtomicBool,
    trace: parking_lot::Mutex<Vec<IoTraceEvent>>,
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
            data_write_gen: AtomicU64::new(0),
            data_synced_gen: AtomicU64::new(0),
            trace_enabled: AtomicBool::new(false),
            trace: parking_lot::Mutex::new(Vec::new()),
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
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > self.size)
        {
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
        self.write_aligned_slice_inner(offset, src)?;
        self.trace_write(offset, src.len());
        Ok(())
    }

    fn write_aligned_slice_inner(&self, offset: u64, src: &[u8]) -> IoResult<()> {
        let len = src.len();
        if len == 0 {
            return Ok(());
        }
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > self.size)
        {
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
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > self.size)
        {
            return Err(IoError::OutOfBounds {
                offset,
                len,
                size: self.size,
            });
        }
        if self.direct_io
            && ((offset as usize) & (ALIGNMENT - 1) != 0 || len & (ALIGNMENT - 1) != 0)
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
        self.write_aligned_inner(offset, buf)?;
        self.trace_write(offset, buf.len());
        Ok(())
    }

    fn write_aligned_inner(&self, offset: u64, buf: &AlignedBuf) -> IoResult<()> {
        let len = buf.len();
        if len == 0 {
            return Ok(());
        }
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > self.size)
        {
            return Err(IoError::OutOfBounds {
                offset,
                len,
                size: self.size,
            });
        }
        if self.direct_io
            && ((offset as usize) & (ALIGNMENT - 1) != 0 || len & (ALIGNMENT - 1) != 0)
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
            self.check_extent(*offset, len)?;
            if self.direct_io
                && (((*offset as usize) & (ALIGNMENT - 1) != 0) || (len & (ALIGNMENT - 1) != 0))
            {
                return Err(IoError::Unaligned {
                    offset: *offset,
                    len,
                });
            }
        }

        for chunk in ops.chunks_mut(BATCH_CHUNK) {
            let mut raw = [(0u64, std::ptr::null_mut::<u8>(), 0usize); BATCH_CHUNK];
            for (i, (offset, buf)) in chunk.iter_mut().enumerate() {
                raw[i] = (*offset, buf.as_mut_ptr(), buf.len());
            }
            self.batch_io_chunk(&raw[..chunk.len()], false)?;
        }
        Ok(())
    }

    /// Submit a batch of raw slice reads concurrently via `io_uring` in a single syscall.
    pub fn read_batch_slices(&self, ops: &mut [ReadSliceOp<'_>]) -> IoResult<()> {
        if ops.is_empty() {
            return Ok(());
        }
        if ops.len() == 1 {
            return self.read_aligned_slice(ops[0].offset, ops[0].dst);
        }

        let mut all_direct_ok = true;
        for op in ops.iter() {
            let len = op.dst.len();
            self.check_extent(op.offset, len)?;
            if len > u32::MAX as usize {
                all_direct_ok = false;
            } else if self.direct_io {
                let ptr = op.dst.as_ptr() as usize;
                if (ptr & (ALIGNMENT - 1) != 0)
                    || ((op.offset as usize) & (ALIGNMENT - 1) != 0)
                    || (len & (ALIGNMENT - 1) != 0)
                {
                    all_direct_ok = false;
                }
            }
        }

        if !all_direct_ok {
            for op in ops.iter_mut() {
                self.read_aligned_slice(op.offset, op.dst)?;
            }
            return Ok(());
        }

        for chunk in ops.chunks_mut(BATCH_CHUNK) {
            let mut raw = [(0u64, std::ptr::null_mut::<u8>(), 0usize); BATCH_CHUNK];
            for (i, op) in chunk.iter_mut().enumerate() {
                raw[i] = (op.offset, op.dst.as_mut_ptr(), op.dst.len());
            }
            self.batch_io_chunk(&raw[..chunk.len()], false)?;
        }
        Ok(())
    }

    /// Submit a batch of aligned writes concurrently via `io_uring` in a single syscall.
    pub fn write_batch_aligned(&self, ops: &[(u64, &AlignedBuf)]) -> IoResult<()> {
        if ops.is_empty() {
            return Ok(());
        }
        if ops.len() == 1 {
            return self.write_aligned(ops[0].0, ops[0].1);
        }

        for (offset, buf) in ops.iter() {
            let len = buf.len();
            self.check_extent(*offset, len)?;
            if self.direct_io
                && (((*offset as usize) & (ALIGNMENT - 1) != 0) || (len & (ALIGNMENT - 1) != 0))
            {
                return Err(IoError::Unaligned {
                    offset: *offset,
                    len,
                });
            }
        }

        for chunk in ops.chunks(BATCH_CHUNK) {
            let mut raw = [(0u64, std::ptr::null_mut::<u8>(), 0usize); BATCH_CHUNK];
            for (i, (offset, buf)) in chunk.iter().enumerate() {
                raw[i] = (*offset, buf.as_ptr() as *mut u8, buf.len());
            }
            self.batch_io_chunk(&raw[..chunk.len()], true)?;
        }
        Ok(())
    }

    /// Submit a batch of raw slice writes concurrently via `io_uring` in a single syscall.
    pub fn write_batch_slices(&self, ops: &[WriteSliceOp<'_>]) -> IoResult<()> {
        if ops.is_empty() {
            return Ok(());
        }
        if ops.len() == 1 {
            return self.write_aligned_slice(ops[0].offset, ops[0].src);
        }

        let mut all_direct_ok = true;
        for op in ops.iter() {
            let len = op.src.len();
            self.check_extent(op.offset, len)?;
            if len > u32::MAX as usize {
                all_direct_ok = false;
            } else if self.direct_io {
                let ptr = op.src.as_ptr() as usize;
                if (ptr & (ALIGNMENT - 1) != 0)
                    || ((op.offset as usize) & (ALIGNMENT - 1) != 0)
                    || (len & (ALIGNMENT - 1) != 0)
                {
                    all_direct_ok = false;
                }
            }
        }

        if !all_direct_ok {
            for op in ops.iter() {
                self.write_aligned_slice(op.offset, op.src)?;
            }
            return Ok(());
        }

        for chunk in ops.chunks(BATCH_CHUNK) {
            let mut raw = [(0u64, std::ptr::null_mut::<u8>(), 0usize); BATCH_CHUNK];
            for (i, op) in chunk.iter().enumerate() {
                raw[i] = (op.offset, op.src.as_ptr() as *mut u8, op.src.len());
            }
            self.batch_io_chunk(&raw[..chunk.len()], true)?;
        }
        Ok(())
    }

    /// Execute `([pre_data_barrier] -> write -> [post_sync])` as a single linked `io_uring`
    /// chain (`IOSQE_IO_LINK`), falling back cleanly to `barrier_data -> write_aligned -> fdatasync`
    /// if `io_uring` or linked `Fsync` is unavailable.
    pub fn write_ordered_with_barriers(
        &self,
        offset: u64,
        buf: &AlignedBuf,
        pre_data_barrier: bool,
        post_sync: bool,
    ) -> Result<(), OrderedWriteError> {
        let len = buf.len();
        if len == 0 {
            return Ok(());
        }
        self.check_extent(offset, len)
            .map_err(OrderedWriteError::Write)?;
        if self.direct_io
            && (((offset as usize) & (ALIGNMENT - 1) != 0) || (len & (ALIGNMENT - 1) != 0))
        {
            return Err(OrderedWriteError::Write(IoError::Unaligned { offset, len }));
        }
        if !pre_data_barrier && !post_sync {
            return self
                .write_aligned(offset, buf)
                .map_err(OrderedWriteError::Write);
        }

        if self.use_uring.load(Ordering::Relaxed) && len <= u32::MAX as usize {
            let gen_before = self.data_write_gen.load(Ordering::Acquire);
            let pre_idx = pre_data_barrier.then_some(0usize);
            let write_idx = usize::from(pre_data_barrier);
            let post_idx = post_sync.then_some(write_idx + 1);
            let count = write_idx + 1 + usize::from(post_sync);

            let mut results = [0i32; 3];
            let uring_res = TL_RING.with(|cell| {
                let mut guard = cell.borrow_mut();
                let Some(ring) = guard.ring.as_mut() else {
                    return Err(IoError::Os(io::Error::from_raw_os_error(libc::ENOSYS)));
                };

                if let Some(pi) = pre_idx {
                    let sqe = opcode::Fsync::new(types::Fd(self.fd))
                        .flags(types::FsyncFlags::DATASYNC)
                        .build()
                        .flags(squeue::Flags::IO_LINK)
                        .user_data(pi as u64);
                    unsafe {
                        ring.submission()
                            .push(&sqe)
                            .expect("io_uring SQ has capacity");
                    }
                }

                let w_sqe = opcode::Write::new(types::Fd(self.fd), buf.as_ptr(), len as u32)
                    .offset(offset)
                    .build()
                    .flags(if post_sync {
                        squeue::Flags::IO_LINK
                    } else {
                        squeue::Flags::empty()
                    })
                    .user_data(write_idx as u64);
                unsafe {
                    ring.submission()
                        .push(&w_sqe)
                        .expect("io_uring SQ has capacity");
                }

                if let Some(si) = post_idx {
                    let sqe = opcode::Fsync::new(types::Fd(self.fd))
                        .flags(types::FsyncFlags::DATASYNC)
                        .build()
                        .user_data(si as u64);
                    unsafe {
                        ring.submission()
                            .push(&sqe)
                            .expect("io_uring SQ has capacity");
                    }
                }

                Self::submit_and_reap_batch(ring, count, &mut results[..count])
            });

            match uring_res {
                Ok(()) => {
                    let unsupported_fsync = pre_idx.is_some_and(|i| {
                        matches!(
                            -results[i],
                            libc::ENOSYS | libc::EPERM | libc::EINVAL | libc::EOPNOTSUPP
                        )
                    }) || post_idx.is_some_and(|i| {
                        results[write_idx] >= 0
                            && matches!(
                                -results[i],
                                libc::ENOSYS | libc::EPERM | libc::EINVAL | libc::EOPNOTSUPP
                            )
                    });
                    if !unsupported_fsync {
                        if let Some(pi) = pre_idx {
                            let r = results[pi];
                            if r < 0 {
                                return Err(OrderedWriteError::PreBarrier(IoError::Os(
                                    io::Error::from_raw_os_error(-r),
                                )));
                            }
                            self.data_synced_gen.fetch_max(gen_before, Ordering::AcqRel);
                            if self.trace_enabled.load(Ordering::Acquire) {
                                self.trace.lock().push(IoTraceEvent::Fdatasync);
                            }
                        }

                        let wr = results[write_idx];
                        if wr < 0 {
                            return Err(OrderedWriteError::Write(IoError::Os(
                                io::Error::from_raw_os_error(-wr),
                            )));
                        }
                        if wr == 0 {
                            return Err(OrderedWriteError::Write(IoError::ShortIo {
                                expected: len,
                                actual: 0,
                            }));
                        }
                        let written = wr as usize;
                        let mut need_extra_sync = false;
                        if written < len {
                            self.pwrite_raw(
                                offset + written as u64,
                                unsafe { buf.as_ptr().add(written) },
                                len - written,
                            )
                            .map_err(OrderedWriteError::Write)?;
                            need_extra_sync = post_sync;
                        }
                        self.trace_write(offset, len);

                        if let Some(si) = post_idx {
                            if need_extra_sync {
                                self.fdatasync().map_err(OrderedWriteError::PostSync)?;
                            } else {
                                let sr = results[si];
                                if sr < 0 {
                                    return Err(OrderedWriteError::PostSync(IoError::Os(
                                        io::Error::from_raw_os_error(-sr),
                                    )));
                                }
                                self.data_synced_gen.fetch_max(gen_before, Ordering::AcqRel);
                                if self.trace_enabled.load(Ordering::Acquire) {
                                    self.trace.lock().push(IoTraceEvent::Fdatasync);
                                }
                            }
                        }
                        return Ok(());
                    }
                    // If Fsync SQE returned ENOSYS/EINVAL, fall through safely; if write already
                    // happened (only post_sync failed with EINVAL), finish with libc::fdatasync().
                    if results[write_idx] == len as i32 && post_sync {
                        self.trace_write(offset, len);
                        return self.fdatasync().map_err(OrderedWriteError::PostSync);
                    }
                }
                Err(IoError::Os(e))
                    if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) =>
                {
                    self.use_uring.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(OrderedWriteError::Write(e)),
            }
        }

        if pre_data_barrier {
            self.barrier_data().map_err(OrderedWriteError::PreBarrier)?;
        }
        self.write_aligned(offset, buf)
            .map_err(OrderedWriteError::Write)?;
        if post_sync {
            self.fdatasync().map_err(OrderedWriteError::PostSync)?;
        }
        Ok(())
    }

    fn submit_and_reap_batch(
        ring: &mut IoUring,
        count: usize,
        results: &mut [i32],
    ) -> IoResult<()> {
        let mut seen = 0usize;
        loop {
            match ring.submit_and_wait(count) {
                Ok(_) => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                    let mut cq = ring.completion();
                    for cqe in &mut cq {
                        let idx = cqe.user_data() as usize;
                        if idx < count {
                            results[idx] = cqe.result();
                        }
                        seen += 1;
                    }
                    if seen >= count {
                        return Ok(());
                    }
                }
                Err(e) => return Err(IoError::Os(e)),
            }
        }
        while seen < count {
            {
                let mut cq = ring.completion();
                for cqe in &mut cq {
                    let idx = cqe.user_data() as usize;
                    if idx < count {
                        results[idx] = cqe.result();
                    }
                    seen += 1;
                }
            }
            if seen < count {
                match ring.submit_and_wait(count - seen) {
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(IoError::Os(e)),
                }
            }
        }
        Ok(())
    }

    fn batch_io_chunk(&self, chunk: &[(u64, *mut u8, usize)], is_write: bool) -> IoResult<()> {
        let count = chunk.len();
        if count == 0 {
            return Ok(());
        }
        if self.use_uring.load(Ordering::Relaxed) {
            let mut results = [0i32; BATCH_CHUNK];
            let res = TL_RING.with(|cell| {
                let mut guard = cell.borrow_mut();
                let Some(ring) = guard.ring.as_mut() else {
                    return Err(IoError::Os(io::Error::from_raw_os_error(libc::ENOSYS)));
                };

                for (idx, &(offset, ptr, len)) in chunk.iter().enumerate() {
                    let sqe = if is_write {
                        opcode::Write::new(types::Fd(self.fd), ptr as *const u8, len as u32)
                            .offset(offset)
                            .build()
                            .user_data(idx as u64)
                    } else {
                        opcode::Read::new(types::Fd(self.fd), ptr, len as u32)
                            .offset(offset)
                            .build()
                            .user_data(idx as u64)
                    };
                    unsafe {
                        ring.submission()
                            .push(&sqe)
                            .expect("io_uring SQ has capacity");
                    }
                }
                Self::submit_and_reap_batch(ring, count, &mut results[..count])
            });

            match res {
                Ok(()) => {
                    for (idx, &(offset, ptr, len)) in chunk.iter().enumerate() {
                        if len == 0 {
                            continue;
                        }
                        let r = results[idx];
                        if r < 0 {
                            return Err(IoError::Os(io::Error::from_raw_os_error(-r)));
                        }
                        if r == 0 {
                            return Err(IoError::ShortIo {
                                expected: len,
                                actual: 0,
                            });
                        }
                        let done = r as usize;
                        if done < len {
                            if is_write {
                                self.pwrite_raw(
                                    offset + done as u64,
                                    unsafe { (ptr as *const u8).add(done) },
                                    len - done,
                                )?;
                            } else {
                                self.pread_raw(
                                    offset + done as u64,
                                    unsafe { ptr.add(done) },
                                    len - done,
                                )?;
                            }
                        }
                        if is_write {
                            self.trace_write(offset, len);
                        }
                    }
                    return Ok(());
                }
                Err(IoError::Os(e))
                    if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) =>
                {
                    self.use_uring.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(e),
            }
        }

        for &(offset, ptr, len) in chunk {
            if is_write {
                self.pwrite_raw(offset, ptr as *const u8, len)?;
                self.trace_write(offset, len);
            } else {
                self.pread_raw(offset, ptr, len)?;
            }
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
        let offset = self.block_offset(start_block, data.len())?;
        let aligned_len = align_up(data.len(), ALIGNMENT);
        self.check_extent(offset, aligned_len)?;
        let mut buf = self
            .pool
            .try_acquire(aligned_len)
            .ok_or_else(Self::enomem)?;
        buf[..data.len()].copy_from_slice(data);
        if aligned_len > data.len() {
            buf.zero_tail(data.len(), aligned_len);
        }
        self.write_aligned(offset, &buf)
    }

    /// Read `num_blocks` blocks starting at `start_block` into a newly acquired `AlignedBuf`.
    ///
    /// All arithmetic is checked and the request is bounds-checked against the device *before*
    /// any buffer is allocated, so a corrupt on-disk block number or count can neither wrap
    /// around to a different offset nor trigger a huge allocation.
    pub fn read_blocks(&self, start_block: u64, num_blocks: usize) -> IoResult<AlignedBuf> {
        let byte_len =
            num_blocks
                .checked_mul(self.block_size as usize)
                .ok_or(IoError::OutOfBounds {
                    offset: start_block,
                    len: usize::MAX,
                    size: self.size,
                })?;
        let offset = self.block_offset(start_block, byte_len)?;
        self.check_extent(offset, byte_len)?;
        let mut buf = self.pool.try_acquire(byte_len).ok_or_else(Self::enomem)?;
        self.read_aligned(offset, &mut buf)?;
        Ok(buf)
    }

    #[inline]
    fn enomem() -> IoError {
        IoError::Os(io::Error::from_raw_os_error(libc::ENOMEM))
    }

    /// `start_block * block_size`, or `OutOfBounds` if that overflows.
    #[inline]
    fn block_offset(&self, start_block: u64, len: usize) -> IoResult<u64> {
        start_block
            .checked_mul(self.block_size as u64)
            .ok_or(IoError::OutOfBounds {
                offset: u64::MAX,
                len,
                size: self.size,
            })
    }

    /// `offset + len` must lie inside the device.
    #[inline]
    fn check_extent(&self, offset: u64, len: usize) -> IoResult<()> {
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > self.size)
        {
            return Err(IoError::OutOfBounds {
                offset,
                len,
                size: self.size,
            });
        }
        Ok(())
    }

    #[inline]
    fn trace_write(&self, offset: u64, len: usize) {
        if self.trace_enabled.load(Ordering::Acquire) {
            self.trace.lock().push(IoTraceEvent::Write { offset, len });
        }
    }

    /// Start recording device operations (clears any previous trace).
    pub fn start_trace(&self) {
        self.trace.lock().clear();
        self.trace_enabled.store(true, Ordering::Release);
    }

    /// Stop recording and return everything recorded since `start_trace`.
    pub fn take_trace(&self) -> Vec<IoTraceEvent> {
        self.trace_enabled.store(false, Ordering::Release);
        std::mem::take(&mut *self.trace.lock())
    }

    /// Record that a filesystem *data* write has completed. Metadata (WAL frames, checkpoints) that
    /// references such data must not become durable before a later `barrier_data()`.
    #[inline]
    pub fn note_data_write(&self) {
        self.data_write_gen.fetch_add(1, Ordering::Release);
    }

    /// True if data writes completed since the last completed `fdatasync`.
    #[inline]
    pub fn data_dirty(&self) -> bool {
        self.data_write_gen.load(Ordering::Acquire) > self.data_synced_gen.load(Ordering::Acquire)
    }

    /// `data=ordered` barrier: flush the device iff data writes are outstanding.
    pub fn barrier_data(&self) -> IoResult<()> {
        if self.data_dirty() {
            self.fdatasync()?;
        }
        Ok(())
    }

    /// Flush all device writes to persistent storage (`fdatasync`).
    pub fn fdatasync(&self) -> IoResult<()> {
        // Everything counted before the syscall starts is covered once it succeeds.
        let gen_before = self.data_write_gen.load(Ordering::Acquire);
        let rc = unsafe { libc::fdatasync(self.fd) };
        if rc < 0 {
            Err(IoError::Os(io::Error::last_os_error()))
        } else {
            self.data_synced_gen.fetch_max(gen_before, Ordering::AcqRel);
            if self.trace_enabled.load(Ordering::Acquire) {
                self.trace.lock().push(IoTraceEvent::Fdatasync);
            }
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

    fn uring_read_raw(
        &self,
        mut offset: u64,
        mut ptr: *mut u8,
        mut remaining: usize,
    ) -> IoResult<()> {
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

    fn pwrite_raw(
        &self,
        mut offset: u64,
        mut ptr: *const u8,
        mut remaining: usize,
    ) -> IoResult<()> {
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
