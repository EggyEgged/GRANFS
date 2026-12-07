use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use granfs_core::{CompressionMode, GranFs, MountOptions, SyncMode};
use granfs_fuse::mount::MountConfig;
use granfs_fuse::{GranFsServer, ServerConfig, TransportMode};
use granfs_io::BlockDevice;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

static GLOBAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: libc::c_int) {
    GLOBAL_SHUTDOWN.store(true, Ordering::SeqCst);
}

#[derive(Copy, Clone, ValueEnum)]
enum CompressOpt {
    Auto,
    Off,
    Adaptive,
    Lz4,
}

#[derive(Copy, Clone, ValueEnum)]
enum SyncOpt {
    Strict,
    Relaxed,
}

#[derive(Copy, Clone, ValueEnum)]
enum TransportOpt {
    Auto,
    Uring,
    Devfuse,
}

#[derive(Parser)]
#[command(
    name = "mount.granfs",
    about = "Mount a GRANFS (Granola Filesystem) block device or disk image"
)]
struct Args {
    /// Block device or GRANFS disk image
    device: PathBuf,

    /// Directory mountpoint
    mountpoint: PathBuf,

    /// Comma-separated mount options (e.g. -o allow_other,compress=off,transport=uring)
    #[arg(short = 'o', long = "options")]
    options: Option<String>,

    /// Override compression mode
    #[arg(long, value_enum, default_value_t = CompressOpt::Auto)]
    compress: CompressOpt,

    /// Durability sync mode
    #[arg(long, value_enum, default_value_t = SyncOpt::Strict)]
    sync: SyncOpt,

    /// FUSE kernel transport mode
    #[arg(long, value_enum, default_value_t = TransportOpt::Auto)]
    transport: TransportOpt,

    /// Number of worker threads (defaults to all available CPU threads)
    #[arg(long)]
    threads: Option<usize>,

    /// Disable O_DIRECT on backing storage (use OS page cache for backing file)
    #[arg(long)]
    buffered_io: bool,

    /// Enable TRIM/punch-hole discard on freed blocks
    #[arg(long)]
    discard: bool,

    /// Disable allow_other mount flag
    #[arg(long)]
    no_allow_other: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let mut compression_override = match args.compress {
        CompressOpt::Auto => None,
        CompressOpt::Off => Some(CompressionMode::Off),
        CompressOpt::Adaptive => Some(CompressionMode::AdaptiveLz4),
        CompressOpt::Lz4 => Some(CompressionMode::AlwaysLz4),
    };
    let mut sync_mode = match args.sync {
        SyncOpt::Strict => SyncMode::Strict,
        SyncOpt::Relaxed => SyncMode::Relaxed,
    };
    let mut transport = match args.transport {
        TransportOpt::Auto => TransportMode::Auto,
        TransportOpt::Uring => TransportMode::Uring,
        TransportOpt::Devfuse => TransportMode::DevFuse,
    };
    let mut direct_io = !args.buffered_io;
    let mut allow_other = !args.no_allow_other;
    let mut enable_discard = args.discard;
    let mut threads = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    });

    if let Some(opts_str) = &args.options {
        for part in opts_str.split(',') {
            let part = part.trim();
            match part {
                "allow_other" => allow_other = true,
                "no_allow_other" => allow_other = false,
                "discard" => enable_discard = true,
                "buffered" => direct_io = false,
                "direct" => direct_io = true,
                "compress=off" => compression_override = Some(CompressionMode::Off),
                "compress=adaptive" => compression_override = Some(CompressionMode::AdaptiveLz4),
                "compress=lz4" => compression_override = Some(CompressionMode::AlwaysLz4),
                "sync=strict" => sync_mode = SyncMode::Strict,
                "sync=relaxed" => sync_mode = SyncMode::Relaxed,
                "transport=auto" => transport = TransportMode::Auto,
                "transport=uring" => transport = TransportMode::Uring,
                "transport=devfuse" => transport = TransportMode::DevFuse,
                s if s.starts_with("threads=") => {
                    if let Ok(t) = s["threads=".len()..].parse::<usize>() {
                        threads = t.max(1);
                    }
                }
                _ => {}
            }
        }
    }

    let dev = BlockDevice::open(&args.device, direct_io)
        .with_context(|| format!("opening {}", args.device.display()))?;

    let fs = GranFs::mount(
        dev,
        MountOptions {
            compression_override,
            sync_mode,
            relatime: true,
            enable_discard,
            reap_orphans: true,
        },
    )
    .context("mounting GRANFS core")?;

    // Install clean SIGINT/SIGTERM handler so killing mount.granfs cleanly checkpoints and unmounts!
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_signal as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGTERM,
            handle_signal as *const () as libc::sighandler_t,
        );
    }

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_watcher = Arc::clone(&shutdown);
    let mp_watcher = args.mountpoint.clone();
    std::thread::spawn(move || {
        while !shutdown_watcher.load(Ordering::Relaxed) {
            if GLOBAL_SHUTDOWN.load(Ordering::Relaxed) {
                shutdown_watcher.store(true, Ordering::SeqCst);
                if let Ok(c_mp) = std::ffi::CString::new(mp_watcher.as_os_str().as_encoded_bytes())
                {
                    unsafe {
                        if libc::umount2(c_mp.as_ptr(), 0) < 0 {
                            libc::umount2(c_mp.as_ptr(), libc::MNT_DETACH);
                        }
                    }
                }
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    });

    let cfg = ServerConfig {
        mount: MountConfig {
            fs_name: args.device.display().to_string(),
            allow_other,
            default_permissions: true,
            max_read: 1024 * 1024,
        },
        transport,
        threads,
    };

    GranFsServer::serve(fs, &args.mountpoint, cfg, shutdown)
        .with_context(|| format!("serving GRANFS at {}", args.mountpoint.display()))?;

    Ok(())
}
