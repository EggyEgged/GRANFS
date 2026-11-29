use crate::abi::*;
use crate::dispatch::{GRANFS_MAX_WRITE, NegotiatedCaps, ReplyBuf, dispatch_request};
use granfs_core::GranFs;
use granfs_io::AlignedBuf;
use io_uring::{IoUring, cqueue, opcode, squeue, types};
use std::io;
use std::os::fd::RawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

/// Slimmer per-CPU queue depth (12 * 12 CPUs = 144 concurrent 1 MiB slots) keeps RSS ultra-light!
const QUEUE_DEPTH: usize = 12;

/// Payload size per registered ring entry (1 MiB max write/read + 4 KiB headroom, 4 KiB-aligned!).
const PAYLOAD_SIZE: usize = (GRANFS_MAX_WRITE as usize) + 4096;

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

/// Pure-Rust Linux 6.14–6.18 **`FUSE_OVER_IO_URING`** per-CPU transport with ZERO-COPY aligned ring buffers!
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
    let mut handles = Vec::with_capacity(num_cpus);

    for qid in 0..num_cpus {
        let fs_c = Arc::clone(&fs);
        let shutdown_c = Arc::clone(&shutdown);
        let failed_c = Arc::clone(&failed_queues);

        let handle = thread::Builder::new()
            .name(format!("granfs-uring-{qid}"))
            .spawn(move || {
                pin_thread_to_cpu(qid);
                if let Err(e) = run_uring_queue(dev_fd, qid as u16, fs_c, caps, shutdown_c) {
                    eprintln!("[granfs-uring-{qid}] queue exited with error: {e}");
                    failed_c.fetch_add(1, Ordering::Relaxed);
                }
            })?;
        handles.push(handle);
    }

    for h in handles {
        let _ = h.join();
    }

    if failed_queues.load(Ordering::Relaxed) == num_cpus {
        return Err(io::Error::other("all FUSE_OVER_IO_URING queues failed"));
    }
    Ok(())
}

fn run_uring_queue(
    dev_fd: RawFd,
    qid: u16,
    fs: Arc<GranFs>,
    caps: NegotiatedCaps,
    shutdown: Arc<AtomicBool>,
) -> io::Result<()> {
    let mut ring: IoUring<squeue::Entry128, cqueue::Entry> =
        IoUring::<squeue::Entry128, cqueue::Entry>::builder()
            .setup_single_issuer()
            .setup_coop_taskrun()
            .build((QUEUE_DEPTH * 2) as u32)
            .or_else(|_| {
                IoUring::<squeue::Entry128, cqueue::Entry>::builder().build((QUEUE_DEPTH * 2) as u32)
            })?;

    let mut slots: Vec<UringSlot> = (0..QUEUE_DEPTH).map(|_| UringSlot::new()).collect();
    // Small 64 KiB scratch buffer ONLY for ops that read an input payload AND emit a small reply (CREATE/LOOKUP/GETXATTR).
    // FUSE_READ and FUSE_READDIR/READDIRPLUS write DIRECTLY into `slot.payload` with ZERO copies!
    let mut meta_reply = vec![0u8; 64 * 1024];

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

    ring.submit_and_wait(1)?;

    // Phase 2: Tight zero-copy Commit-and-Fetch event loop!
    let mut active_slots = QUEUE_DEPTH;
    while active_slots > 0 && !shutdown.load(Ordering::Relaxed) {
        let mut completed: Vec<(usize, i32)> = Vec::with_capacity(QUEUE_DEPTH);
        {
            let mut cq = ring.completion();
            for cqe in &mut cq {
                completed.push((cqe.user_data() as usize, cqe.result()));
            }
        }

        if completed.is_empty() {
            match ring.submit_and_wait(1) {
                Ok(_) => continue,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }

        let mut submitted_new = 0usize;
        for (slot_idx, res) in completed {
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
                    submitted_new += 1;
                    continue;
                }
                return Err(io::Error::from_raw_os_error(errno));
            }

            let slot = &mut slots[slot_idx];
            let Some(hdr) = read_struct::<FuseInHeader>(&slot.header.in_out) else {
                continue;
            };
            let commit_id = slot.header.ring_ent_in_out.commit_id;
            let payload_sz = (slot.header.ring_ent_in_out.payload_sz as usize).min(slot.payload.len());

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
            let sqe = opcode::UringCmd80::new(
                types::Fd(dev_fd),
                FUSE_IO_URING_CMD_COMMIT_AND_FETCH,
            )
            .cmd(build_cmd_80(&cmd_req))
            .build()
            .user_data(slot_idx as u64);

            unsafe {
                ring.submission()
                    .push(&sqe)
                    .map_err(|_| io::Error::other("SQ full on commit_and_fetch"))?;
            }
            submitted_new += 1;
        }

        if submitted_new > 0 && active_slots > 0 && !shutdown.load(Ordering::Relaxed) {
            match ring.submit_and_wait(1) {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }

    Ok(())
}
