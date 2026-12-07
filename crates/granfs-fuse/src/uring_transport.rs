use crate::abi::*;
use crate::dispatch::{GRANFS_MAX_WRITE, NegotiatedCaps, ReplyBuf, dispatch_request};
use granfs_core::GranFs;
use granfs_io::AlignedBuf;
use io_uring::{IoUring, cqueue, opcode, squeue, types};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::io;
use std::os::fd::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

/// Slimmer per-CPU queue depth (12 * 12 CPUs = 144 concurrent 1 MiB slots) keeps RSS ultra-light!
const QUEUE_DEPTH: usize = 12;
const WAKE_USER_DATA: u64 = u64::MAX;

/// Payload size per registered ring entry (1 MiB max write/read + 4 KiB headroom, 4 KiB-aligned!).
const PAYLOAD_SIZE: usize = (GRANFS_MAX_WRITE as usize) + 4096;

struct WakeFd(RawFd);

impl WakeFd {
    fn new() -> io::Result<Arc<Self>> {
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Arc::new(Self(fd)))
    }

    #[inline]
    fn notify(&self) {
        let val: u64 = 1;
        unsafe {
            let _ = libc::write(
                self.0,
                (&val as *const u64).cast(),
                std::mem::size_of::<u64>(),
            );
        }
    }
}

impl Drop for WakeFd {
    fn drop(&mut self) {
        unsafe { libc::close(self.0) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OffloadResult {
    slot_idx: usize,
    unique: u64,
    commit_id: u64,
    error: i32,
}

struct QueueMailbox {
    wake_fd: Arc<WakeFd>,
    results: Mutex<Vec<OffloadResult>>,
}

impl QueueMailbox {
    fn new() -> io::Result<Arc<Self>> {
        Ok(Arc::new(Self {
            wake_fd: WakeFd::new()?,
            results: Mutex::new(Vec::with_capacity(QUEUE_DEPTH)),
        }))
    }

    fn push_and_wake(&self, res: OffloadResult) {
        self.results.lock().push(res);
        self.wake_fd.notify();
    }

    fn drain(&self, out: &mut Vec<OffloadResult>) {
        let mut g = self.results.lock();
        if !g.is_empty() {
            out.append(&mut *g);
        }
    }
}

struct OffloadJob {
    fs: Arc<GranFs>,
    opcode: u32,
    nodeid: u64,
    unique: u64,
    commit_id: u64,
    slot_idx: usize,
    mailbox: Arc<QueueMailbox>,
}

struct OffloadQueue {
    jobs: VecDeque<OffloadJob>,
    stop: bool,
    cap: usize,
}

/// Bounded worker pool for blocking durability FUSE ops (`FSYNC`, `FSYNCDIR`, `SYNCFS`) so
/// slow `fdatasync` / WAL / checkpoint waits never stall the 12 slots on a CPU's `io_uring`.
struct SyncOffloadPool {
    shared: Arc<(Mutex<OffloadQueue>, Condvar)>,
    workers: Mutex<Vec<thread::JoinHandle<()>>>,
}

impl SyncOffloadPool {
    fn new(num_workers: usize, queue_cap: usize) -> io::Result<Arc<Self>> {
        let n = num_workers.max(1);
        let shared = Arc::new((
            Mutex::new(OffloadQueue {
                jobs: VecDeque::with_capacity(queue_cap.min(256)),
                stop: false,
                cap: queue_cap.max(1),
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(n);
        for tid in 0..n {
            let shared_c = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("granfs-uring-sync-{tid}"))
                .spawn(move || {
                    let (lock, cv) = &*shared_c;
                    loop {
                        let job = {
                            let mut st = lock.lock();
                            while st.jobs.is_empty() && !st.stop {
                                cv.wait(&mut st);
                            }
                            match st.jobs.pop_front() {
                                Some(j) => j,
                                None => break,
                            }
                        };
                        let err = execute_blocking_op(&job.fs, job.opcode, job.nodeid);
                        job.mailbox.push_and_wake(OffloadResult {
                            slot_idx: job.slot_idx,
                            unique: job.unique,
                            commit_id: job.commit_id,
                            error: err,
                        });
                    }
                })?;
            workers.push(h);
        }
        Ok(Arc::new(Self {
            shared,
            workers: Mutex::new(workers),
        }))
    }

    fn try_submit(&self, job: OffloadJob) -> Result<(), OffloadJob> {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock();
        if st.stop || st.jobs.len() >= st.cap {
            return Err(job);
        }
        st.jobs.push_back(job);
        cv.notify_one();
        Ok(())
    }

    fn shutdown_and_join(&self) {
        let (lock, cv) = &*self.shared;
        {
            let mut st = lock.lock();
            st.stop = true;
            cv.notify_all();
        }
        let handles: Vec<_> = self.workers.lock().drain(..).collect();
        for h in handles {
            let _ = h.join();
        }
    }
}

#[inline]
fn execute_blocking_op(fs: &GranFs, opcode: u32, nodeid: u64) -> i32 {
    let res = match opcode {
        FUSE_FSYNC | FUSE_FSYNCDIR => fs.fsync(nodeid),
        FUSE_SYNCFS => fs.syncfs(),
        _ => return -libc::ENOSYS,
    };
    match res {
        Ok(()) => 0,
        Err(e) => -e.to_errno().abs(),
    }
}

struct UringSlot {
    header: Box<FuseUringReqHeader>,
    /// 4 KiB page-aligned payload buffer enabling TRUE ZERO-COPY O_DIRECT NVMe <-> FUSE transfers!
    payload: AlignedBuf,
    iovs: [libc::iovec; 2],
}

impl UringSlot {
    fn new() -> Self {
        let mut header = Box::new(FuseUringReqHeader::default());
        let mut payload = AlignedBuf::new_unpooled(PAYLOAD_SIZE);
        let iovs = [
            libc::iovec {
                iov_base: (&mut *header as *mut FuseUringReqHeader) as *mut libc::c_void,
                iov_len: std::mem::size_of::<FuseUringReqHeader>(),
            },
            libc::iovec {
                iov_base: payload.as_mut_ptr() as *mut libc::c_void,
                iov_len: payload.len(),
            },
        ];
        Self {
            header,
            payload,
            iovs,
        }
    }
}

fn pin_thread_to_cpu(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

fn build_cmd_80(req: &FuseUringCmdReq) -> [u8; 80] {
    let mut cmd = [0u8; 80];
    let bytes = as_bytes(req);
    cmd[..bytes.len()].copy_from_slice(bytes);
    cmd
}

/// Pure-Rust Linux 6.14–6.18 **`FUSE_OVER_IO_URING`** per-CPU transport with ZERO-COPY aligned ring buffers
/// and non-blocking offload for slow `fsync`/`fsyncdir`/`syncfs` operations!
pub fn run_uring_transport(
    dev_fd: RawFd,
    fs: Arc<GranFs>,
    caps: NegotiatedCaps,
    shutdown: Arc<AtomicBool>,
) -> io::Result<()> {
    let num_cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let failed_queues = Arc::new(AtomicUsize::new(0));
    let sync_pool = SyncOffloadPool::new(num_cpus.clamp(2, 16), num_cpus * QUEUE_DEPTH * 2)?;

    let mut mailboxes = Vec::with_capacity(num_cpus);
    for _ in 0..num_cpus {
        mailboxes.push(QueueMailbox::new()?);
    }
    let all_wakes: Arc<Vec<Arc<WakeFd>>> =
        Arc::new(mailboxes.iter().map(|mb| Arc::clone(&mb.wake_fd)).collect());

    // With FUSE_OVER_IO_URING the kernel still delivers FORGET / BATCH_FORGET / INTERRUPT through
    // plain reads of /dev/fuse (only regular requests use the ring). Keep one reader on the fd so
    // lookup counts are released; without it unlinked inodes could never be reclaimed until
    // unmount.
    let forget_handle = {
        let fs_c = Arc::clone(&fs);
        let shutdown_c = Arc::clone(&shutdown);
        thread::Builder::new()
            .name("granfs-uring-forget".to_string())
            .spawn(move || {
                let _ = crate::dev_transport::run_dev_transport(dev_fd, fs_c, caps, 1, shutdown_c);
            })?
    };

    let mut queue_handles = Vec::with_capacity(num_cpus);
    for qid in 0..num_cpus {
        let fs_c = Arc::clone(&fs);
        let shutdown_c = Arc::clone(&shutdown);
        let failed_c = Arc::clone(&failed_queues);
        let pool_c = Arc::clone(&sync_pool);
        let mb_c = Arc::clone(&mailboxes[qid]);
        let wakes_c = Arc::clone(&all_wakes);

        let handle = thread::Builder::new()
            .name(format!("granfs-uring-{qid}"))
            .spawn(move || {
                pin_thread_to_cpu(qid);
                if let Err(e) = run_uring_queue(
                    dev_fd, qid as u16, fs_c, caps, shutdown_c, pool_c, mb_c, wakes_c,
                ) {
                    eprintln!("[granfs-uring-{qid}] queue exited with error: {e}");
                    failed_c.fetch_add(1, Ordering::Relaxed);
                }
            })?;
        queue_handles.push(handle);
    }

    for h in queue_handles {
        let _ = h.join();
    }
    // Wake and drain all offloaded fsync workers strictly after queue threads exit and before
    // returning so `fs.unmount()` / `dev_fd` close cannot race with any offloaded op.
    sync_pool.shutdown_and_join();
    for w in all_wakes.iter() {
        w.notify();
    }
    let _ = forget_handle.join();

    if failed_queues.load(Ordering::Relaxed) == num_cpus {
        return Err(io::Error::other("all FUSE_OVER_IO_URING queues failed"));
    }
    Ok(())
}

#[inline]
fn commit_slot_zero_body(
    ring: &mut IoUring<squeue::Entry128, cqueue::Entry>,
    dev_fd: RawFd,
    qid: u16,
    slot_idx: usize,
    slot: &mut UringSlot,
    unique: u64,
    commit_id: u64,
    reply_err: i32,
) -> io::Result<()> {
    let out_hdr = FuseOutHeader {
        len: std::mem::size_of::<FuseOutHeader>() as u32,
        error: reply_err,
        unique,
    };
    slot.header.in_out[..std::mem::size_of::<FuseOutHeader>()].copy_from_slice(as_bytes(&out_hdr));
    slot.header.ring_ent_in_out.payload_sz = 0;
    slot.header.ring_ent_in_out.flags = 0;

    let cmd_req = FuseUringCmdReq {
        flags: 0,
        commit_id,
        qid,
        padding: [0; 6],
    };
    let sqe = opcode::UringCmd80::new(types::Fd(dev_fd), FUSE_IO_URING_CMD_COMMIT_AND_FETCH)
        .cmd(build_cmd_80(&cmd_req))
        .build()
        .user_data(slot_idx as u64);

    unsafe {
        ring.submission()
            .push(&sqe)
            .map_err(|_| io::Error::other("SQ full on commit_and_fetch"))
    }
}

#[inline]
fn arm_wake_read(
    ring: &mut IoUring<squeue::Entry128, cqueue::Entry>,
    wake_fd: RawFd,
    wake_buf: &mut u64,
) -> io::Result<()> {
    let sqe: squeue::Entry128 = opcode::Read::new(
        types::Fd(wake_fd),
        (wake_buf as *mut u64).cast::<u8>(),
        std::mem::size_of::<u64>() as u32,
    )
    .build()
    .user_data(WAKE_USER_DATA)
    .into();
    unsafe {
        ring.submission()
            .push(&sqe)
            .map_err(|_| io::Error::other("SQ full arming wake eventfd"))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_uring_queue(
    dev_fd: RawFd,
    qid: u16,
    fs: Arc<GranFs>,
    caps: NegotiatedCaps,
    shutdown: Arc<AtomicBool>,
    sync_pool: Arc<SyncOffloadPool>,
    mailbox: Arc<QueueMailbox>,
    all_wakes: Arc<Vec<Arc<WakeFd>>>,
) -> io::Result<()> {
    // Declare buffers BEFORE `ring` so Rust drops `ring` first on exit, canceling any armed
    // `WAKE_USER_DATA` read before `wake_buf` or `slots` are freed.
    let mut slots: Vec<UringSlot> = (0..QUEUE_DEPTH).map(|_| UringSlot::new()).collect();
    let mut wake_buf: Box<u64> = Box::new(0);
    // Small 64 KiB scratch buffer ONLY for ops that read an input payload AND emit a small reply (CREATE/LOOKUP/GETXATTR).
    // FUSE_READ and FUSE_READDIR/READDIRPLUS write DIRECTLY into `slot.payload` with ZERO copies!
    let mut meta_reply = vec![0u8; 64 * 1024];

    let sq_depth = ((QUEUE_DEPTH * 2 + 8).next_power_of_two()) as u32;
    let mut ring: IoUring<squeue::Entry128, cqueue::Entry> =
        IoUring::<squeue::Entry128, cqueue::Entry>::builder()
            .setup_single_issuer()
            .setup_coop_taskrun()
            .build(sq_depth)
            .or_else(|_| IoUring::<squeue::Entry128, cqueue::Entry>::builder().build(sq_depth))?;

    // Phase 1: Register all `QUEUE_DEPTH` buffer slots with the kernel for queue `qid`.
    for (idx, slot) in slots.iter().enumerate() {
        let cmd_req = FuseUringCmdReq {
            flags: 0,
            commit_id: 0,
            qid,
            padding: [0; 6],
        };
        let cmd80 = build_cmd_80(&cmd_req);
        let mut sqe = opcode::UringCmd80::new(types::Fd(dev_fd), FUSE_IO_URING_CMD_REGISTER)
            .cmd(cmd80)
            .build()
            .user_data(idx as u64);

        unsafe {
            let raw_sqe = (&mut sqe as *mut squeue::Entry128) as *mut u8;
            let addr_val = slot.iovs.as_ptr() as u64;
            let len_val = 2u32;
            std::ptr::write_unaligned(raw_sqe.add(16) as *mut u64, addr_val);
            std::ptr::write_unaligned(raw_sqe.add(24) as *mut u32, len_val);
            ring.submission()
                .push(&sqe)
                .map_err(|_| io::Error::other("SQ full during register"))?;
        }
    }

    arm_wake_read(&mut ring, mailbox.wake_fd.0, &mut wake_buf)?;
    let mut wake_armed = true;
    ring.submit_and_wait(1)?;

    // Phase 2: Tight zero-copy Commit-and-Fetch event loop with non-blocking fsync offload!
    let mut active_slots = QUEUE_DEPTH;
    let mut completed: Vec<(u64, i32)> = Vec::with_capacity(QUEUE_DEPTH + 1);
    let mut offloaded_done: Vec<OffloadResult> = Vec::with_capacity(QUEUE_DEPTH);

    while active_slots > 0 && !shutdown.load(Ordering::Relaxed) {
        completed.clear();
        {
            let mut cq = ring.completion();
            for cqe in &mut cq {
                completed.push((cqe.user_data(), cqe.result()));
            }
        }
        mailbox.drain(&mut offloaded_done);

        if completed.is_empty() && offloaded_done.is_empty() {
            if !wake_armed {
                arm_wake_read(&mut ring, mailbox.wake_fd.0, &mut wake_buf)?;
                wake_armed = true;
            }
            match ring.submit_and_wait(1) {
                Ok(_) => continue,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }

        let mut need_submit = false;
        for &(user_data, res) in &completed {
            if user_data == WAKE_USER_DATA {
                wake_armed = false;
                continue;
            }
            let slot_idx = user_data as usize;
            if res < 0 {
                let errno = -res;
                if errno == libc::ENOTCONN || errno == libc::ENODEV || errno == libc::ECANCELED {
                    active_slots = active_slots.saturating_sub(1);
                    continue;
                }
                if errno == libc::EINTR || errno == libc::EAGAIN {
                    let slot = &slots[slot_idx];
                    let cmd_req = FuseUringCmdReq {
                        flags: 0,
                        commit_id: slot.header.ring_ent_in_out.commit_id,
                        qid,
                        padding: [0; 6],
                    };
                    let sqe = opcode::UringCmd80::new(
                        types::Fd(dev_fd),
                        FUSE_IO_URING_CMD_COMMIT_AND_FETCH,
                    )
                    .cmd(build_cmd_80(&cmd_req))
                    .build()
                    .user_data(slot_idx as u64);
                    unsafe {
                        let _ = ring.submission().push(&sqe);
                    }
                    need_submit = true;
                    continue;
                }
                return Err(io::Error::from_raw_os_error(errno));
            }

            let slot = &mut slots[slot_idx];
            let Some(hdr) = read_struct::<FuseInHeader>(&slot.header.in_out) else {
                continue;
            };
            let commit_id = slot.header.ring_ent_in_out.commit_id;

            // Offload blocking durability ops (`FSYNC`, `FSYNCDIR`, `SYNCFS`) so slow disk
            // flushes/checkpoints never stall the remaining 11 ring slots on this CPU!
            if matches!(hdr.opcode, FUSE_FSYNC | FUSE_FSYNCDIR | FUSE_SYNCFS) {
                let job = OffloadJob {
                    fs: Arc::clone(&fs),
                    opcode: hdr.opcode,
                    nodeid: hdr.nodeid,
                    unique: hdr.unique,
                    commit_id,
                    slot_idx,
                    mailbox: Arc::clone(&mailbox),
                };
                if sync_pool.try_submit(job).is_ok() {
                    continue;
                }
            }

            let payload_sz =
                (slot.header.ring_ent_in_out.payload_sz as usize).min(slot.payload.len());

            // ZERO-COPY FAST PATH: ops with NO input payload (`payload_sz == 0`, including FUSE_READ,
            // FUSE_READDIR, FUSE_READDIRPLUS, FUSE_GETATTR, FUSE_STATX, FUSE_OPEN, FUSE_STATFS, etc.)
            // write their reply DIRECTLY into the 4 KiB-aligned `slot.payload` buffer!
            let (reply_err, reply_len) = if payload_sz == 0 {
                let mut reply = ReplyBuf::new(&mut slot.payload[..]);
                dispatch_request(
                    &fs,
                    &caps,
                    &shutdown,
                    &hdr,
                    &slot.header.op_in,
                    &[],
                    true,
                    &mut reply,
                );
                (reply.error, reply.body_len)
            } else {
                let (err, len) = {
                    let mut reply = ReplyBuf::new(&mut meta_reply);
                    dispatch_request(
                        &fs,
                        &caps,
                        &shutdown,
                        &hdr,
                        &slot.header.op_in,
                        &slot.payload[..payload_sz],
                        true,
                        &mut reply,
                    );
                    (reply.error, reply.body_len)
                };
                if len > 0 {
                    slot.payload[..len].copy_from_slice(&meta_reply[..len]);
                }
                (err, len)
            };

            if hdr.opcode == FUSE_DESTROY {
                for w in all_wakes.iter() {
                    w.notify();
                }
            }

            let out_hdr = FuseOutHeader {
                len: (std::mem::size_of::<FuseOutHeader>() + reply_len) as u32,
                error: reply_err,
                unique: hdr.unique,
            };
            slot.header.in_out[..std::mem::size_of::<FuseOutHeader>()]
                .copy_from_slice(as_bytes(&out_hdr));
            slot.header.ring_ent_in_out.payload_sz = reply_len as u32;
            slot.header.ring_ent_in_out.flags = 0;

            let cmd_req = FuseUringCmdReq {
                flags: 0,
                commit_id,
                qid,
                padding: [0; 6],
            };
            let sqe =
                opcode::UringCmd80::new(types::Fd(dev_fd), FUSE_IO_URING_CMD_COMMIT_AND_FETCH)
                    .cmd(build_cmd_80(&cmd_req))
                    .build()
                    .user_data(slot_idx as u64);

            unsafe {
                ring.submission()
                    .push(&sqe)
                    .map_err(|_| io::Error::other("SQ full on commit_and_fetch"))?;
            }
            need_submit = true;
        }

        mailbox.drain(&mut offloaded_done);
        for res in offloaded_done.drain(..) {
            commit_slot_zero_body(
                &mut ring,
                dev_fd,
                qid,
                res.slot_idx,
                &mut slots[res.slot_idx],
                res.unique,
                res.commit_id,
                res.error,
            )?;
            need_submit = true;
        }

        if !wake_armed && active_slots > 0 && !shutdown.load(Ordering::Relaxed) {
            arm_wake_read(&mut ring, mailbox.wake_fd.0, &mut wake_buf)?;
            wake_armed = true;
            need_submit = true;
        }

        if need_submit && active_slots > 0 && !shutdown.load(Ordering::Relaxed) {
            match ring.submit() {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use granfs_core::{ChecksumMode, CompressionMode, MkfsOptions, MountOptions, ROOT_INO};
    use granfs_io::BlockDevice;
    use std::time::{Duration, Instant};

    #[test]
    fn sync_offload_pool_delivers_completions_via_eventfd_and_iouring_and_shuts_down_cleanly() {
        let img =
            std::env::temp_dir().join(format!("granfs_uring_offload_{}.img", std::process::id()));
        let _ = std::fs::remove_file(&img);
        let dev = BlockDevice::create_image(&img, 16 << 20, true).unwrap();
        GranFs::mkfs(
            dev.clone(),
            MkfsOptions {
                label: "OFFLOAD".into(),
                wal_mb: 1,
                compression: CompressionMode::Off,
                checksum: ChecksumMode::Crc32c,
                alloc_groups: 2,
            },
        )
        .unwrap();
        let fs = GranFs::mount(dev.clone(), MountOptions::default()).unwrap();
        let f = fs.create_file(ROOT_INO, b"sync_test", 0o644, 0, 0).unwrap();
        fs.write(f.ino, 0, b"hello offload").unwrap();

        let mailbox = QueueMailbox::new().unwrap();
        let mut wake_buf: Box<u64> = Box::new(0);
        let mut ring_opt = match IoUring::<squeue::Entry128, cqueue::Entry>::builder()
            .setup_single_issuer()
            .build(16)
        {
            Ok(mut ring) => {
                arm_wake_read(&mut ring, mailbox.wake_fd.0, &mut wake_buf).unwrap();
                ring.submit().unwrap();
                Some(ring)
            }
            Err(e) if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) => None,
            Err(e) => panic!("unexpected io_uring_setup error: {e}"),
        };
        let mut wake_armed = ring_opt.is_some();

        let pool = SyncOffloadPool::new(2, 16).unwrap();
        let jobs = [
            (0usize, FUSE_FSYNC, f.ino, 101u64, 1001u64),
            (1usize, FUSE_FSYNCDIR, ROOT_INO, 102u64, 1002u64),
            (2usize, FUSE_FSYNC, f.ino, 103u64, 1003u64),
            (3usize, FUSE_SYNCFS, ROOT_INO, 104u64, 1004u64),
        ];
        for &(slot_idx, opcode, nodeid, unique, commit_id) in &jobs {
            pool.try_submit(OffloadJob {
                fs: Arc::clone(&fs),
                opcode,
                nodeid,
                unique,
                commit_id,
                slot_idx,
                mailbox: Arc::clone(&mailbox),
            })
            .map_err(|_| ())
            .expect("submit offload job");
        }

        let mut collected = Vec::new();
        let mut wake_events = 0usize;
        let deadline = Instant::now() + Duration::from_secs(10);
        while collected.len() < jobs.len() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for offload completions"
            );
            if let Some(ring) = ring_opt.as_mut() {
                if !wake_armed {
                    arm_wake_read(ring, mailbox.wake_fd.0, &mut wake_buf).unwrap();
                    wake_armed = true;
                }
                ring.submit_and_wait(1).unwrap();
                for cqe in ring.completion() {
                    if cqe.user_data() == WAKE_USER_DATA {
                        assert_eq!(cqe.result(), 8);
                        wake_armed = false;
                        wake_events += 1;
                    }
                }
            } else {
                let mut pfd = libc::pollfd {
                    fd: mailbox.wake_fd.0,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let rc = unsafe { libc::poll(&mut pfd, 1, 1000) };
                assert!(rc > 0);
                let mut val: u64 = 0;
                let rn = unsafe {
                    libc::read(
                        mailbox.wake_fd.0,
                        (&mut val as *mut u64).cast(),
                        std::mem::size_of::<u64>(),
                    )
                };
                assert_eq!(rn, 8);
                assert!(val >= 1);
                wake_events += 1;
            }
            mailbox.drain(&mut collected);
        }

        assert!(wake_events >= 1);
        collected.sort_by_key(|r| r.slot_idx);
        assert_eq!(
            collected,
            vec![
                OffloadResult {
                    slot_idx: 0,
                    unique: 101,
                    commit_id: 1001,
                    error: 0
                },
                OffloadResult {
                    slot_idx: 1,
                    unique: 102,
                    commit_id: 1002,
                    error: 0
                },
                OffloadResult {
                    slot_idx: 2,
                    unique: 103,
                    commit_id: 1003,
                    error: 0
                },
                OffloadResult {
                    slot_idx: 3,
                    unique: 104,
                    commit_id: 1004,
                    error: 0
                },
            ]
        );

        pool.shutdown_and_join();
        drop(ring_opt);
        fs.unmount().unwrap();
        drop(fs);
        drop(dev);
        let _ = std::fs::remove_file(&img);
    }
}
