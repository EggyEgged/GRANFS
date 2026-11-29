use clap::Parser;
use granfs_core::GranFs;
use granfs_io::BlockDevice;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "fsck.granfs",
    about = "Check consistency and scrub checksums of a GRANFS (Granola Filesystem) volume"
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

    /// Assume yes to all prompts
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
}

fn main() {
    let args = Args::parse();
    let _ = (args.auto, args.preen, args.yes, args.no_modify, args.progress, args.force);

    let dev = match BlockDevice::open(&args.device, true) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("fsck.granfs: error opening {}: {e}", args.device.display());
            std::process::exit(8);
        }
    };

    let report = match GranFs::fsck(dev, args.scrub) {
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

    if report.errors.is_empty() {
        println!("  Status:               CLEAN (0 errors)");
        std::process::exit(0);
    } else {
        println!("  Status:               CORRUPT ({} errors)", report.errors.len());
        for err in &report.errors {
            eprintln!("  [ERROR] {err}");
        }
        std::process::exit(4);
    }
}
