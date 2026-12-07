use clap::Parser;
use granfs_core::{FsckMode, FsckOptions, GranFs};
use granfs_io::BlockDevice;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "fsck.granfs",
    about = "Check consistency, scrub checksums, and repair a GRANFS (Granola Filesystem) volume"
)]
struct Args {
    /// Block device or GRANFS disk image
    device: PathBuf,

    /// Automatic repair / preen mode (standard Linux boot `fsck -a` / `fsck -p`)
    #[arg(short = 'a', alias = "preen")]
    auto: bool,

    /// Standard preen flag (alias for -a)
    #[arg(short = 'p')]
    preen: bool,

    /// Assume yes to all prompts (full offline repair)
    #[arg(short = 'y')]
    yes: bool,

    /// Read-only check, make no changes
    #[arg(short = 'n')]
    no_modify: bool,

    /// Show progress (accepted for boot `fsck` compatibility)
    #[arg(short = 'C', num_args = 0..=1, default_missing_value = "0")]
    progress: Option<String>,

    /// Force check even if filesystem seems clean
    #[arg(short = 'f')]
    force: bool,

    /// Read and verify CRC32C/BLAKE3 checksums of EVERY data extent on disk
    #[arg(long)]
    scrub: bool,

    /// With -y --scrub, clear/punch extents whose data fails checksum verification
    #[arg(long)]
    zero_corrupt: bool,
}

/// Returns `Some(is_rw)` if `device` is a block device currently mounted in `/proc/self/mountinfo`.
fn check_block_dev_mounted(device: &Path) -> Option<bool> {
    let meta = std::fs::metadata(device).ok()?;
    if !meta.file_type().is_block_device() {
        return None;
    }
    let rdev = meta.rdev();
    let maj = libc::major(rdev);
    let min = libc::minor(rdev);
    let maj_min = format!("{maj}:{min}");

    let mountinfo = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    for line in mountinfo.lines() {
        let mut fields = line.split_whitespace();
        let _id = fields.next()?;
        let _parent = fields.next()?;
        let dev_id = fields.next()?;
        let _root = fields.next()?;
        let _mp = fields.next()?;
        let opts = fields.next()?;
        if dev_id == maj_min {
            let is_ro = opts.split(',').any(|o| o == "ro");
            return Some(!is_ro);
        }
    }
    None
}

fn main() {
    let args = Args::parse();
    let _ = (args.progress, args.force);

    let want_repair = args.auto || args.preen || args.yes;
    if args.no_modify && want_repair {
        eprintln!("fsck.granfs: -n cannot be combined with -a/-p/-y");
        std::process::exit(8);
    }
    if args.zero_corrupt && (!args.yes || !args.scrub) {
        eprintln!("fsck.granfs: --zero-corrupt requires both -y and --scrub");
        std::process::exit(8);
    }

    let mode = if args.no_modify || !want_repair {
        FsckMode::CheckOnly
    } else if args.yes {
        FsckMode::YesRepair
    } else {
        FsckMode::AutoRepair
    };

    if mode != FsckMode::CheckOnly {
        if let Some(is_rw) = check_block_dev_mounted(&args.device) {
            if is_rw {
                eprintln!(
                    "fsck.granfs: {} is mounted read-write; refusing offline repair",
                    args.device.display()
                );
                std::process::exit(8);
            }
        }
    }

    let dev = match BlockDevice::open(&args.device, true) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("fsck.granfs: error opening {}: {e}", args.device.display());
            std::process::exit(8);
        }
    };

    let opts = FsckOptions {
        mode,
        scrub_data: args.scrub,
        zero_corrupt_data: args.zero_corrupt,
    };

    let report = match GranFs::fsck_with_options(dev, opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("fsck.granfs: failed on {}: {e}", args.device.display());
            std::process::exit(8);
        }
    };

    println!("GRANFS (Granola Filesystem) Consistency Check");
    println!("  Device:               {}", args.device.display());
    println!("  Superblock Gen:       {}", report.superblock_gen);
    println!("  WAL Records Replayed: {}", report.wal_records_replayed);
    println!("  Live Inodes:          {}", report.live_inodes);
    println!("  Snapshots:            {}", report.snapshots);
    println!("  Total Data Extents:   {}", report.total_extents);
    if args.scrub {
        println!("  Extents Scrubbed OK:  {}", report.extents_scrubbed);
    }

    if !report.repairs.is_empty() {
        println!("  Repairs Applied:      {}", report.repairs.len());
        for rep in &report.repairs {
            println!("  [FIXED] {rep}");
        }
    }

    if report.errors.is_empty() && report.repairs.is_empty() {
        println!("  Status:               CLEAN (0 errors)");
        std::process::exit(0);
    } else if report.errors.is_empty() {
        println!(
            "  Status:               REPAIRED ({} fixes committed)",
            report.repairs.len()
        );
        std::process::exit(1);
    } else {
        println!(
            "  Status:               CORRUPT ({} errors)",
            report.errors.len()
        );
        for err in &report.errors {
            eprintln!("  [ERROR] {err}");
        }
        std::process::exit(4);
    }
}
