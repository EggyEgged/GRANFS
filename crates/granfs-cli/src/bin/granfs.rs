use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use granfs_core::{BLOCK_SIZE_U64, GranFs, MountOptions};
use granfs_io::BlockDevice;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "granfs",
    about = "GRANFS (Granola Filesystem) administration CLI: info, stats, snapshots, scrub"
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
            println!("  Total Size:   {:.2} MiB ({} blocks)", total_mb, sb.total_blocks);
            println!("  Compression:  {:?}", sb.compression_mode);
            println!("  Checksum:     {:?}", sb.checksum_mode);
            println!("  Alloc Groups: {}", sb.num_alloc_groups);
            println!("  WAL Head Seq: {}", sb.wal_head_seq);
            println!("  Active Ckpt:  {}", if sb.active_checkpoint == 0 { "A" } else { "B" });
        }
        Commands::Stats { mountpoint } => {
            let stats_file = mountpoint.join(".granfs").join("stats");
            let content = std::fs::read_to_string(&stats_file)
                .with_context(|| format!("reading {}", stats_file.display()))?;
            print!("{content}");
        }
        Commands::Checkpoint { mountpoint } => {
            let ctl = ctl_path(&mountpoint)
                .with_context(|| format!("{} is not a mounted GRANFS volume", mountpoint.display()))?;
            send_ctl(&ctl, "checkpoint\n")?;
            println!("Checkpoint completed.");
        }
        Commands::Snapshot { action } => match action {
            SnapAction::Create { target, name } => {
                if let Some(ctl) = ctl_path(&target) {
                    send_ctl(&ctl, &format!("snapshot create {name}\n"))?;
                    println!("Created live snapshot '{name}' at {}/.granfs/snapshots/{name}", target.display());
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
