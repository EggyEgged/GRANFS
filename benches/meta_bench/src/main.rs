use clap::Parser;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[derive(Parser)]
#[command(
    about = "Head-to-head filesystem metadata, small-file, compressible, and reflink benchmark"
)]
struct Args {
    /// Mounted target directory to benchmark
    dir: PathBuf,

    /// Label for this filesystem (e.g. granfs-raw, granfs-lz4, ext4, xfs, btrfs, f2fs)
    #[arg(long, default_value = "fs")]
    label: String,

    /// Number of parallel threads
    #[arg(long, default_value_t = 8)]
    threads: usize,

    /// Number of small files (2 KiB each) for small-file storm
    #[arg(long, default_value_t = 20000)]
    small_files: usize,

    /// Size in MiB for compressible throughput and reflink tests
    #[arg(long, default_value_t = 256)]
    data_mb: usize,
}

fn main() {
    let args = Args::parse();
    let root = args.dir.join("meta_bench_run");
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create bench root");

    let n_files = args.small_files;
    let threads = args.threads.max(1);
    let per_thread = n_files / threads;

    // Pre-create per-thread subdirs so directory contention is realistic (and also test single-dir readdir).
    let storm_dir = root.join("storm");
    fs::create_dir_all(&storm_dir).unwrap();
    for t in 0..threads {
        fs::create_dir_all(storm_dir.join(format!("t{t}"))).unwrap();
    }

    let payload_2k: Vec<u8> = (0..2048).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    let payload_arc = Arc::new(payload_2k);

    // 1. Small-file CREATE + WRITE (2 KiB x N)
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for t in 0..threads {
        let dir = storm_dir.join(format!("t{t}"));
        let p = Arc::clone(&payload_arc);
        handles.push(thread::spawn(move || {
            for i in 0..per_thread {
                let path = dir.join(format!("f_{i:06}.dat"));
                let mut f = File::create(&path).unwrap();
                f.write_all(&p).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let create_s = t0.elapsed().as_secs_f64();
    let create_ops = (per_thread * threads) as f64 / create_s;

    // 2. Small-file STAT (warm)
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for t in 0..threads {
        let dir = storm_dir.join(format!("t{t}"));
        handles.push(thread::spawn(move || {
            let mut total_sz = 0u64;
            for i in 0..per_thread {
                let path = dir.join(format!("f_{i:06}.dat"));
                total_sz += fs::metadata(&path).unwrap().len();
            }
            total_sz
        }));
    }
    let mut total_bytes = 0u64;
    for h in handles {
        total_bytes += h.join().unwrap();
    }
    assert_eq!(total_bytes, (per_thread * threads * 2048) as u64);
    let stat_s = t0.elapsed().as_secs_f64();
    let stat_ops = (per_thread * threads) as f64 / stat_s;

    // 3. Small-file READ (2 KiB x N)
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for t in 0..threads {
        let dir = storm_dir.join(format!("t{t}"));
        handles.push(thread::spawn(move || {
            let mut buf = [0u8; 2048];
            let mut sum = 0u64;
            for i in 0..per_thread {
                let path = dir.join(format!("f_{i:06}.dat"));
                let mut f = File::open(&path).unwrap();
                f.read_exact(&mut buf).unwrap();
                sum += buf[0] as u64;
            }
            sum
        }));
    }
    for h in handles {
        let _ = h.join().unwrap();
    }
    let read_s = t0.elapsed().as_secs_f64();
    let read_ops = (per_thread * threads) as f64 / read_s;

    // 4. READDIR across all subdirs
    let t0 = Instant::now();
    let mut dir_entries = 0usize;
    for t in 0..threads {
        let dir = storm_dir.join(format!("t{t}"));
        for entry in fs::read_dir(&dir).unwrap() {
            let _ = entry.unwrap();
            dir_entries += 1;
        }
    }
    let readdir_s = t0.elapsed().as_secs_f64();
    let readdir_ops = dir_entries as f64 / readdir_s;

    // 5. Small-file UNLINK (delete all N files)
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for t in 0..threads {
        let dir = storm_dir.join(format!("t{t}"));
        handles.push(thread::spawn(move || {
            for i in 0..per_thread {
                let path = dir.join(format!("f_{i:06}.dat"));
                fs::remove_file(&path).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let unlink_s = t0.elapsed().as_secs_f64();
    let unlink_ops = (per_thread * threads) as f64 / unlink_s;

    // 6. Compressible realistic structured log/JSON throughput (write + fsync, then read)
    let comp_path = root.join("structured.jsonl");
    let mut chunk_1m = Vec::with_capacity(1024 * 1024);
    let mut line_no = 0usize;
    while chunk_1m.len() < 1024 * 1024 {
        let s = format!(
            "{{\"ts\":1732890000,\"level\":\"INFO\",\"service\":\"granola-node\",\"seq\":{line_no:07},\"msg\":\"processed storage extent cleanly\",\"ok\":true}}\n"
        );
        chunk_1m.extend_from_slice(s.as_bytes());
        line_no += 1;
    }
    chunk_1m.truncate(1024 * 1024);

    let t0 = Instant::now();
    {
        let mut f = File::create(&comp_path).unwrap();
        for _ in 0..args.data_mb {
            f.write_all(&chunk_1m).unwrap();
        }
        f.sync_all().unwrap();
    }
    let comp_write_s = t0.elapsed().as_secs_f64();
    let comp_write_mbs = args.data_mb as f64 / comp_write_s;

    let t0 = Instant::now();
    {
        let mut f = File::open(&comp_path).unwrap();
        let mut rbuf = vec![0u8; 1024 * 1024];
        let mut total = 0usize;
        loop {
            let n = f.read(&mut rbuf).unwrap();
            if n == 0 {
                break;
            }
            total += n;
        }
        assert_eq!(total, args.data_mb * 1024 * 1024);
    }
    let comp_read_s = t0.elapsed().as_secs_f64();
    let comp_read_mbs = args.data_mb as f64 / comp_read_s;

    // 7. Reflink / copy_file_range (clone `data_mb` MiB file)
    let clone_path = root.join("structured_clone.jsonl");
    let total_clone_bytes = (args.data_mb * 1024 * 1024) as u64;
    let t0 = Instant::now();
    copy_file_range_all(&comp_path, &clone_path, total_clone_bytes);
    let reflink_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Cleanup
    let _ = fs::remove_dir_all(&root);

    println!(
        "RESULT|{}|{:.0}|{:.0}|{:.0}|{:.0}|{:.0}|{:.1}|{:.1}|{:.2}",
        args.label,
        create_ops,
        stat_ops,
        read_ops,
        readdir_ops,
        unlink_ops,
        comp_write_mbs,
        comp_read_mbs,
        reflink_ms
    );
}

fn copy_file_range_all(src: &Path, dst: &Path, total: u64) {
    let f_in = File::open(src).unwrap();
    let f_out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(dst)
        .unwrap();
    let mut off_in: libc::loff_t = 0;
    let mut off_out: libc::loff_t = 0;
    let mut rem = total as usize;
    while rem > 0 {
        let n = unsafe {
            libc::copy_file_range(
                f_in.as_raw_fd(),
                &mut off_in,
                f_out.as_raw_fd(),
                &mut off_out,
                rem,
                0,
            )
        };
        assert!(
            n > 0,
            "copy_file_range failed: {}",
            std::io::Error::last_os_error()
        );
        rem -= n as usize;
    }
}
