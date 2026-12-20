use clap::Parser;
use granfs_core::checksum::compute_checksum;
use granfs_core::{
    ChecksumMode, CompressionMode, GranFs, MkfsOptions, MountOptions, ROOT_INO, SetAttrReq,
    SyncMode,
};
use granfs_fuse::mount::MountConfig;
use granfs_fuse::{GranFsServer, ServerConfig, TransportMode};
use granfs_io::{AlignedBuf, BlockDevice};
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static COUNTING_ACTIVE: AtomicBool = AtomicBool::new(false);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Parser)]
#[command(about = "GRANFS Phase 3 core & FUSE microbenchmarks")]
struct Args {
    /// Stage label for output comparison (e.g. baseline, gate1_blake3, gate2_zeroalloc)
    #[arg(long, default_value = "run")]
    stage: String,

    /// Also run live unprivileged /dev/fuse benchmarks (requires fusermount3 + /dev/fuse)
    #[arg(long)]
    live_fuse: bool,

    /// Directory for temporary backing images
    #[arg(long, default_value = "/tmp")]
    tmp_dir: PathBuf,
}

fn percentile_us(sorted_ns: &[u64], pct: f64) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ns.len() - 1) as f64 * pct).round() as usize;
    sorted_ns[idx.min(sorted_ns.len() - 1)] as f64 / 1000.0
}

fn bench_blake3() -> (f64, f64) {
    let buf_4k = vec![0x5Au8; 4096];
    let buf_128k: Vec<u8> = (0..(128 * 1024)).map(|i| (i * 31) as u8).collect();

    // Warmup
    let mut sink = 0u64;
    for _ in 0..1000 {
        sink ^= compute_checksum(ChecksumMode::Blake3, &buf_4k);
    }

    let iters_4k = 100_000usize;
    let t0 = Instant::now();
    for _ in 0..iters_4k {
        sink ^= compute_checksum(ChecksumMode::Blake3, &buf_4k);
    }
    let dt_4k = t0.elapsed().as_secs_f64();
    let mbs_4k = (iters_4k * 4096) as f64 / (1024.0 * 1024.0) / dt_4k;

    let iters_128k = 8_000usize;
    let t0 = Instant::now();
    for _ in 0..iters_128k {
        sink ^= compute_checksum(ChecksumMode::Blake3, &buf_128k);
    }
    let dt_128k = t0.elapsed().as_secs_f64();
    let mbs_128k = (iters_128k * 128 * 1024) as f64 / (1024.0 * 1024.0) / dt_128k;

    std::hint::black_box(sink);
    (mbs_4k, mbs_128k)
}

fn bench_core_read_into(tmp_dir: &Path) -> (f64, usize, f64, f64, f64, f64) {
    let img = tmp_dir.join(format!("granfs_mb_core_{}.img", std::process::id()));
    let _ = fs::remove_file(&img);
    let dev = BlockDevice::create_image(&img, 128 << 20, true).unwrap();
    GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "MB".into(),
            wal_mb: 8,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let fs = GranFs::mount(
        dev.clone(),
        MountOptions {
            sync_mode: SyncMode::Relaxed,
            ..Default::default()
        },
    )
    .unwrap();

    // 1. 16 MiB contiguous uncompressed file for 4K random read + alloc counting
    let f = fs.create_file(ROOT_INO, b"raw.bin", 0o644, 0, 0).unwrap();
    let chunk_1m: Vec<u8> = (0..(1024 * 1024)).map(|i| (i * 17 + 3) as u8).collect();
    for off in (0..(16 * 1024 * 1024u64)).step_by(1024 * 1024) {
        fs.write(f.ino, off, &chunk_1m).unwrap();
    }

    let mut dst = AlignedBuf::new_unpooled(4096);
    // Warmup thread-local ring and allocator
    for i in 0..256u64 {
        let _ = fs.read_into(f.ino, (i * 4096) % (16 * 1024 * 1024), &mut dst);
    }

    // Count allocations over 2000 steady-state 4K aligned reads
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ACTIVE.store(true, Ordering::SeqCst);
    let n_alloc_iters = 2000usize;
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let t0 = Instant::now();
    for _ in 0..n_alloc_iters {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let blk = rng % 4096;
        let n = fs.read_into(f.ino, blk * 4096, &mut dst).unwrap();
        std::hint::black_box(n);
    }
    COUNTING_ACTIVE.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let allocs_per_read = allocs / n_alloc_iters;

    // Throughput run (20,000 4K random reads)
    let n_read_iters = 20_000usize;
    let t1 = Instant::now();
    for _ in 0..n_read_iters {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let blk = rng % 4096;
        let n = fs.read_into(f.ino, blk * 4096, &mut dst).unwrap();
        std::hint::black_box(n);
    }
    let dt_read = t1.elapsed().as_secs_f64();
    let rand4k_iops = n_read_iters as f64 / dt_read;

    // 2. Fragmented multi-extent 128K read (32 separate 4K extents)
    let frag = fs.create_file(ROOT_INO, b"frag.bin", 0o644, 0, 0).unwrap();
    let blk4k = vec![0x33u8; 4096];
    // Write in reverse/interleaved 4K extents so they don't coalesce
    for i in 0..64u64 {
        let mut b = blk4k.clone();
        b[0] = i as u8;
        fs.write(frag.ino, ((i * 7) % 64) * 4096, &b).unwrap();
    }
    let mut dst_128k = AlignedBuf::new_unpooled(128 * 1024);
    let n_frag_iters = 1000usize;
    let t2 = Instant::now();
    for _ in 0..n_frag_iters {
        let n = fs.read_into(frag.ino, 0, &mut dst_128k).unwrap();
        std::hint::black_box(n);
    }
    let frag_128k_mbs =
        (n_frag_iters * 128 * 1024) as f64 / (1024.0 * 1024.0) / t2.elapsed().as_secs_f64();

    fs.unmount().unwrap();
    drop(fs);
    drop(dev);
    let _ = fs::remove_file(&img);

    // 3. Compressed LZ4 4K random read latency + 1M multi-chunk write throughput
    let img_lz4 = tmp_dir.join(format!("granfs_mb_lz4_{}.img", std::process::id()));
    let _ = fs::remove_file(&img_lz4);
    let dev_lz4 = BlockDevice::create_image(&img_lz4, 128 << 20, true).unwrap();
    GranFs::mkfs(
        dev_lz4.clone(),
        MkfsOptions {
            label: "MBLZ4".into(),
            wal_mb: 8,
            compression: CompressionMode::AdaptiveLz4,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let fs_lz4 = GranFs::mount(
        dev_lz4.clone(),
        MountOptions {
            sync_mode: SyncMode::Relaxed,
            ..Default::default()
        },
    )
    .unwrap();

    let mut json_1m = Vec::with_capacity(1024 * 1024);
    let mut seq = 0usize;
    while json_1m.len() < 1024 * 1024 {
        json_1m.extend_from_slice(
            format!(
                "{{\"ts\":1732890000,\"seq\":{seq:07},\"msg\":\"granfs phase3 bench line\"}}\n"
            )
            .as_bytes(),
        );
        seq += 1;
    }
    json_1m.truncate(1024 * 1024);

    let f_comp = fs_lz4
        .create_file(ROOT_INO, b"comp.jsonl", 0o644, 0, 0)
        .unwrap();
    let t_cw = Instant::now();
    for i in 0..16u64 {
        fs_lz4.write(f_comp.ino, i * 1024 * 1024, &json_1m).unwrap();
    }
    let lz4_1m_w_mbs = 16.0 / t_cw.elapsed().as_secs_f64();

    // Warmup
    for i in 0..64u64 {
        let _ = fs_lz4.read_into(f_comp.ino, i * 4096, &mut dst);
    }
    let n_comp_reads = 2000usize;
    let mut lats = Vec::with_capacity(n_comp_reads);
    for _ in 0..n_comp_reads {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let off = (rng % 4096) * 4096;
        let tr = Instant::now();
        let n = fs_lz4.read_into(f_comp.ino, off, &mut dst).unwrap();
        lats.push(tr.elapsed().as_nanos() as u64);
        std::hint::black_box(n);
    }
    lats.sort_unstable();
    let comp_p50_us = percentile_us(&lats, 0.50);
    let comp_p99_us = percentile_us(&lats, 0.99);

    fs_lz4.unmount().unwrap();
    drop(fs_lz4);
    drop(dev_lz4);
    let _ = fs::remove_file(&img_lz4);

    let _ = t0;
    (
        rand4k_iops,
        allocs_per_read,
        frag_128k_mbs,
        lz4_1m_w_mbs,
        comp_p50_us,
        comp_p99_us,
    )
}

fn bench_live_fuse(tmp_dir: &Path) -> Option<(f64, f64, f64, f64, f64)> {
    if OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/fuse")
        .is_err()
    {
        return None;
    }
    let base = tmp_dir.join(format!("granfs_mb_fuse_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).ok()?;
    let img = base.join("vol.img");
    let mp = base.join("mnt");
    fs::create_dir_all(&mp).ok()?;

    let dev = BlockDevice::create_image(&img, 128 << 20, true).ok()?;
    GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: "FUSEMB".into(),
            wal_mb: 16,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .ok()?;
    {
        let fs = GranFs::mount(dev.clone(), MountOptions::default()).ok()?;
        fs.setattr(
            ROOT_INO,
            SetAttrReq {
                uid: Some(unsafe { libc::geteuid() }),
                gid: Some(unsafe { libc::getegid() }),
                mode: Some(0o755),
                ..Default::default()
            },
        )
        .ok()?;
        fs.unmount().ok()?;
    }

    let fs = GranFs::mount(dev.clone(), MountOptions::default()).ok()?;
    let mp_c = mp.clone();
    let cfg = ServerConfig {
        mount: MountConfig {
            fs_name: "granfs-mb".into(),
            allow_other: false,
            default_permissions: true,
            max_read: 1 << 20,
        },
        transport: TransportMode::Auto,
        threads: 4,
    };
    let shutdown = Arc::new(AtomicBool::new(false));
    let server = std::thread::spawn(move || GranFsServer::serve(fs, mp_c, cfg, shutdown));

    let parent_dev = fs::metadata(&base).ok()?.dev();
    let t = Instant::now();
    loop {
        if fs::metadata(&mp)
            .map(|m| m.dev() != parent_dev)
            .unwrap_or(false)
        {
            break;
        }
        if server.is_finished() || t.elapsed() > Duration::from_secs(10) {
            let _ = Command::new("fusermount3")
                .args(["-uz", mp.to_str()?])
                .status();
            let _ = server.join();
            let _ = fs::remove_dir_all(&base);
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // 1. 128K sequential write + O_DIRECT 128K sequential read
    let seq_path = mp.join("seq.bin");
    let buf_128k = vec![0x7Au8; 128 * 1024];
    let t0 = Instant::now();
    {
        let mut f = File::create(&seq_path).unwrap();
        for _ in 0..256 {
            f.write_all(&buf_128k).unwrap();
        }
        f.sync_all().unwrap();
    }
    let seq_w_mbs = 32.0 / t0.elapsed().as_secs_f64();

    // Read back with O_DIRECT via aligned buffer (bypasses kernel page cache!)
    let mut abuf = AlignedBuf::new_unpooled(128 * 1024);
    let c_seq = std::ffi::CString::new(seq_path.to_str().unwrap()).unwrap();
    let fd = unsafe { libc::open(c_seq.as_ptr(), libc::O_RDONLY | libc::O_DIRECT) };
    let seq_r_mbs = if fd >= 0 {
        let t1 = Instant::now();
        let mut total = 0usize;
        loop {
            let n = unsafe { libc::read(fd, abuf.as_mut_ptr().cast(), abuf.len()) };
            if n <= 0 {
                break;
            }
            total += n as usize;
        }
        let dt = t1.elapsed().as_secs_f64();
        unsafe { libc::close(fd) };
        (total as f64 / (1024.0 * 1024.0)) / dt
    } else {
        0.0
    };

    // 2. O_DIRECT 4K random read IOPS
    let fd = unsafe { libc::open(c_seq.as_ptr(), libc::O_RDONLY | libc::O_DIRECT) };
    let mut rbuf = AlignedBuf::new_unpooled(4096);
    let rand4k_iops = if fd >= 0 {
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let iters = 4000usize;
        let t2 = Instant::now();
        for _ in 0..iters {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let off = ((rng % 8192) * 4096) as libc::off_t;
            let n = unsafe { libc::pread(fd, rbuf.as_mut_ptr().cast(), 4096, off) };
            assert_eq!(n, 4096);
        }
        let dt = t2.elapsed().as_secs_f64();
        unsafe { libc::close(fd) };
        iters as f64 / dt
    } else {
        0.0
    };

    // 3. Small-file create / open+read(2K) ops/s (tests FUSE_NO_OPEN_SUPPORT)
    let sm_dir = mp.join("sm");
    fs::create_dir_all(&sm_dir).unwrap();
    let payload = [0x42u8; 2048];
    let n_sm = 2000usize;
    let tc = Instant::now();
    for i in 0..n_sm {
        let mut f = File::create(sm_dir.join(format!("f{i}"))).unwrap();
        f.write_all(&payload).unwrap();
    }
    let sm_create_ops = n_sm as f64 / tc.elapsed().as_secs_f64();

    let tr = Instant::now();
    let mut r2k = [0u8; 2048];
    for i in 0..n_sm {
        let mut f = File::open(sm_dir.join(format!("f{i}"))).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.read_exact(&mut r2k).unwrap();
    }
    let sm_read_ops = n_sm as f64 / tr.elapsed().as_secs_f64();

    let _ = Command::new("fusermount3")
        .args(["-uz", mp.to_str().unwrap()])
        .status();
    let _ = server.join();
    let _ = fs::remove_dir_all(&base);

    Some((
        seq_w_mbs,
        seq_r_mbs,
        rand4k_iops,
        sm_create_ops,
        sm_read_ops,
    ))
}

fn main() {
    let args = Args::parse();
    let (b3_4k, b3_128k) = bench_blake3();
    let (core_r4k_iops, allocs_per_read, frag_128k_mbs, lz4_1m_w_mbs, comp_p50_us, comp_p99_us) =
        bench_core_read_into(&args.tmp_dir);

    println!(
        "MICROBENCH|{}|blake3_4k_mbs={:.1}|blake3_128k_mbs={:.1}|core_rand4k_iops={:.0}|allocs_per_read={}|frag_128k_mbs={:.1}|lz4_1m_w_mbs={:.1}|comp_rand4k_p50_us={:.1}|comp_rand4k_p99_us={:.1}",
        args.stage,
        b3_4k,
        b3_128k,
        core_r4k_iops,
        allocs_per_read,
        frag_128k_mbs,
        lz4_1m_w_mbs,
        comp_p50_us,
        comp_p99_us
    );

    if args.live_fuse {
        if let Some((sw, sr, rr4k, sm_c, sm_r)) = bench_live_fuse(&args.tmp_dir) {
            println!(
                "FUSEBENCH|{}|seq128k_w_mbs={:.1}|seq128k_odirect_r_mbs={:.1}|odirect_rand4k_iops={:.0}|sm_create_ops={:.0}|sm_read_ops={:.0}",
                args.stage, sw, sr, rr4k, sm_c, sm_r
            );
        } else {
            println!("FUSEBENCH|{}|skipped=unavailable", args.stage);
        }
    }
}
