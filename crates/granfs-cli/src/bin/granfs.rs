use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use granfs_core::{BLOCK_SIZE_U64, GranFs, MountOptions};
use granfs_io::BlockDevice;
use std::io::Write;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

const GRANFS_SUPER_MAGIC: i64 = 0x4752_414E; // "GRAN"
const GRANFS_IOC_RESIZE_FS: libc::Ioctl = 0x4010_4701u32 as libc::Ioctl;

#[repr(C)]
struct GranfsResizeArgs {
    new_total_blocks: u64,
    flags: u64,
}

#[derive(Parser)]
#[command(
    name = "granfs",
    about = "GRANFS (Granola Filesystem) administration CLI: info, stats, snapshots, checkpoint, resize"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Show volume superblock and layout metadata
    Info { device: PathBuf },
    /// Show live runtime stats from a mounted GRANFS volume
    Stats { mountpoint: PathBuf },
    /// Manage instant CoW snapshots (works on both mounted paths and offline devices)
    Snapshot {
        #[command(subcommand)]
        action: SnapAction,
    },
    /// Force an immediate CoW checkpoint on a mounted GRANFS volume
    Checkpoint { mountpoint: PathBuf },
    /// Grow a mounted (online) or unmounted (offline) GRANFS volume
    Resize {
        /// Mounted GRANFS directory (online) or unmounted block device / image file (offline)
        target: PathBuf,
        /// New filesystem size (e.g. 1G, 768M, 204800b, or "max"; default: full device capacity)
        new_size: Option<String>,
    },
}

#[derive(Subcommand)]
enum SnapAction {
    /// Create a named instant O(1) CoW snapshot
    Create { target: PathBuf, name: String },
    /// List existing snapshots
    List { target: PathBuf },
    /// Delete a snapshot and reclaim unshared blocks
    Delete { target: PathBuf, name: String },
    /// Restore volume state to a named snapshot
    Restore { target: PathBuf, name: String },
}

fn ctl_path(target: &Path) -> Option<PathBuf> {
    let p = target.join(".granfs").join("ctl");
    if p.exists() { Some(p) } else { None }
}

fn send_ctl(ctl: &Path, cmd: &str) -> Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .open(ctl)
        .with_context(|| format!("opening {}", ctl.display()))?;
    f.write_all(cmd.as_bytes())?;
    f.sync_all()?;
    Ok(())
}

/// Parse a size specification into `Option<u64>` 4 KiB blocks (`None` means grow to device max).
fn parse_size_to_blocks(spec: &str) -> Result<Option<u64>> {
    let s = spec.trim();
    if s.eq_ignore_ascii_case("max") {
        return Ok(None);
    }
    if let Some(num) = s.strip_suffix(['b', 'B']) {
        // Handle `<N>b` (4 KiB blocks) unless it ends with KiB/MiB/GiB/TiB/KB/MB/GB/TB
        let lower = s.to_ascii_lowercase();
        if !lower.ends_with("kb")
            && !lower.ends_with("mb")
            && !lower.ends_with("gb")
            && !lower.ends_with("tb")
            && !lower.ends_with("kib")
            && !lower.ends_with("mib")
            && !lower.ends_with("gib")
            && !lower.ends_with("tib")
        {
            let blks: u64 = num
                .parse()
                .with_context(|| format!("invalid block count '{spec}'"))?;
            anyhow::ensure!(blks > 0, "block count must be > 0");
            return Ok(Some(blks));
        }
    }

    let lower = s.to_ascii_lowercase();
    let (digits, mult): (&str, u64) = if let Some(n) = lower
        .strip_suffix("tib")
        .or_else(|| lower.strip_suffix("tb"))
        .or_else(|| lower.strip_suffix('t'))
    {
        (n, 1024u64 * 1024 * 1024 * 1024)
    } else if let Some(n) = lower
        .strip_suffix("gib")
        .or_else(|| lower.strip_suffix("gb"))
        .or_else(|| lower.strip_suffix('g'))
    {
        (n, 1024u64 * 1024 * 1024)
    } else if let Some(n) = lower
        .strip_suffix("mib")
        .or_else(|| lower.strip_suffix("mb"))
        .or_else(|| lower.strip_suffix('m'))
    {
        (n, 1024u64 * 1024)
    } else if let Some(n) = lower
        .strip_suffix("kib")
        .or_else(|| lower.strip_suffix("kb"))
        .or_else(|| lower.strip_suffix('k'))
    {
        (n, 1024u64)
    } else {
        (lower.as_str(), 1u64)
    };

    let val: u64 = digits
        .parse()
        .with_context(|| format!("invalid size specification '{spec}'"))?;
    let bytes = val
        .checked_mul(mult)
        .with_context(|| format!("size '{spec}' overflows u64"))?;
    anyhow::ensure!(
        bytes >= BLOCK_SIZE_U64 && bytes.is_multiple_of(BLOCK_SIZE_U64),
        "size '{spec}' ({bytes} bytes) must be a non-zero multiple of 4096 bytes"
    );
    Ok(Some(bytes / BLOCK_SIZE_U64))
}

fn is_block_device_mounted(device: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(device) else {
        return false;
    };
    if !meta.file_type().is_block_device() {
        return false;
    }
    let rdev = meta.rdev();
    let maj_min = format!("{}:{}", libc::major(rdev), libc::minor(rdev));
    let Ok(mountinfo) = std::fs::read_to_string("/proc/self/mountinfo") else {
        return false;
    };
    mountinfo.lines().any(|line| {
        line.split_whitespace()
            .nth(2)
            .is_some_and(|id| id == maj_min)
    })
}

fn statfs_granfs(fd: libc::c_int) -> Result<libc::statfs> {
    let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstatfs(fd, &mut sfs) };
    if rc < 0 {
        return Err(std::io::Error::last_os_error()).context("fstatfs failed");
    }
    anyhow::ensure!(
        sfs.f_type == GRANFS_SUPER_MAGIC,
        "target is not a mounted GRANFS filesystem (f_type={:#x})",
        sfs.f_type
    );
    Ok(sfs)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info { device } => {
            let dev = BlockDevice::open(&device, true)?;
            let sb = GranFs::read_superblock(&dev)?;
            let total_mb = (sb.total_blocks * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
            println!("GRANFS (Granola Filesystem) Volume Info");
            println!("  Label:        {}", sb.label_str());
            println!("  Version:      {}", sb.version);
            println!("  Generation:   {}", sb.generation);
            println!(
                "  Total Size:   {:.2} MiB ({} blocks)",
                total_mb, sb.total_blocks
            );
            println!("  Compression:  {:?}", sb.compression_mode);
            println!("  Checksum:     {:?}", sb.checksum_mode);
            println!("  Alloc Groups: {}", sb.num_alloc_groups);
            println!("  WAL Head Seq: {}", sb.wal_head_seq);
            if sb.version >= 3 {
                println!(
                    "  MetaTree:     root={} (height={})",
                    sb.meta_root_block, sb.meta_tree_height
                );
                println!(
                    "  AllocTree:    root={} (height={})",
                    sb.alloc_root_block, sb.alloc_tree_height
                );
                println!(
                    "  SnapTree:     root={} (height={}, active={})",
                    sb.snap_root_block, sb.snap_tree_height, sb.active_snap_count
                );
                println!(
                    "  Live Inodes:  {} (orphans={})",
                    sb.live_inode_count, sb.orphan_count
                );
                println!("  Free Hint:    {} blocks", sb.free_blocks_hint);
            } else {
                println!(
                    "  Active Ckpt:  {}",
                    if sb.active_checkpoint == 0 { "A" } else { "B" }
                );
            }
        }
        Commands::Stats { mountpoint } => {
            let stats_file = mountpoint.join(".granfs").join("stats");
            let content = std::fs::read_to_string(&stats_file)
                .with_context(|| format!("reading {}", stats_file.display()))?;
            print!("{content}");
        }
        Commands::Checkpoint { mountpoint } => {
            let ctl = ctl_path(&mountpoint).with_context(|| {
                format!("{} is not a mounted GRANFS volume", mountpoint.display())
            })?;
            send_ctl(&ctl, "checkpoint\n")?;
            println!("Checkpoint completed.");
        }
        Commands::Resize { target, new_size } => {
            let target_blocks = match new_size.as_deref() {
                Some(spec) => parse_size_to_blocks(spec)?,
                None => None,
            };
            let meta =
                std::fs::metadata(&target).with_context(|| format!("stat {}", target.display()))?;
            if meta.is_dir() {
                let dir = std::fs::File::open(&target)
                    .with_context(|| format!("opening mountpoint {}", target.display()))?;
                let before = statfs_granfs(dir.as_raw_fd())?;
                let req = GranfsResizeArgs {
                    new_total_blocks: target_blocks.unwrap_or(0),
                    flags: 0,
                };
                let rc = unsafe {
                    libc::ioctl(
                        dir.as_raw_fd(),
                        GRANFS_IOC_RESIZE_FS,
                        &req as *const GranfsResizeArgs,
                    )
                };
                if rc < 0 {
                    return Err(std::io::Error::last_os_error()).with_context(|| {
                        format!("online GRANFS_IOC_RESIZE_FS failed on {}", target.display())
                    });
                }
                let after = statfs_granfs(dir.as_raw_fd())?;
                let old_mb = (before.f_blocks * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
                let new_mb = (after.f_blocks * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
                println!(
                    "Online resize succeeded on {}: {:.2} MiB ({} data blocks) -> {:.2} MiB ({} data blocks)",
                    target.display(),
                    old_mb,
                    before.f_blocks,
                    new_mb,
                    after.f_blocks
                );
            } else {
                anyhow::ensure!(
                    !is_block_device_mounted(&target),
                    "{} is currently mounted; pass the mountpoint directory for online grow",
                    target.display()
                );
                let dev = BlockDevice::open(&target, true)
                    .with_context(|| format!("opening {}", target.display()))?;
                let old_sb = GranFs::read_superblock(&dev)?;
                let new_sb = GranFs::resize_offline(dev, target_blocks)
                    .with_context(|| format!("offline resize failed on {}", target.display()))?;
                let old_mb = (old_sb.total_blocks * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
                let new_mb = (new_sb.total_blocks * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
                println!(
                    "Offline resize succeeded on {}: {:.2} MiB ({} blocks, {} AGs) -> {:.2} MiB ({} blocks, {} AGs)",
                    target.display(),
                    old_mb,
                    old_sb.total_blocks,
                    old_sb.num_alloc_groups,
                    new_mb,
                    new_sb.total_blocks,
                    new_sb.num_alloc_groups
                );
            }
        }
        Commands::Snapshot { action } => match action {
            SnapAction::Create { target, name } => {
                if let Some(ctl) = ctl_path(&target) {
                    send_ctl(&ctl, &format!("snapshot create {name}\n"))?;
                    println!(
                        "Created live snapshot '{name}' at {}/.granfs/snapshots/{name}",
                        target.display()
                    );
                } else {
                    let dev = BlockDevice::open(&target, true)?;
                    let fs = GranFs::mount(dev, MountOptions::default())?;
                    let id = fs.create_snapshot(&name)?;
                    fs.unmount()?;
                    println!("Created offline snapshot '{name}' (id={id}).");
                }
            }
            SnapAction::List { target } => {
                let snap_dir = target.join(".granfs").join("snapshots");
                if snap_dir.is_dir() {
                    println!("Snapshots in {}:", target.display());
                    for entry in std::fs::read_dir(&snap_dir)? {
                        let entry = entry?;
                        println!("  - {}", entry.file_name().to_string_lossy());
                    }
                } else {
                    let dev = BlockDevice::open(&target, true)?;
                    let fs = GranFs::mount(dev, MountOptions::default())?;
                    println!("Snapshots on {}:", target.display());
                    for (name, id, ts, inodes) in fs.list_snapshots() {
                        println!("  - {name} (id={id}, inodes={inodes}, ts={})", ts.sec);
                    }
                }
            }
            SnapAction::Delete { target, name } => {
                if let Some(ctl) = ctl_path(&target) {
                    send_ctl(&ctl, &format!("snapshot delete {name}\n"))?;
                    println!("Deleted live snapshot '{name}'.");
                } else {
                    let dev = BlockDevice::open(&target, true)?;
                    let fs = GranFs::mount(dev, MountOptions::default())?;
                    fs.delete_snapshot(&name)?;
                    fs.unmount()?;
                    println!("Deleted offline snapshot '{name}'.");
                }
            }
            SnapAction::Restore { target, name } => {
                if let Some(ctl) = ctl_path(&target) {
                    send_ctl(&ctl, &format!("snapshot restore {name}\n"))?;
                    println!("Restored live volume to snapshot '{name}'.");
                } else {
                    let dev = BlockDevice::open(&target, true)?;
                    let fs = GranFs::mount(dev, MountOptions::default())?;
                    fs.restore_snapshot(&name)?;
                    fs.unmount()?;
                    println!("Restored offline volume to snapshot '{name}'.");
                }
            }
        },
    }
    Ok(())
}
