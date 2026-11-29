use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use granfs_core::{BLOCK_SIZE_U64, ChecksumMode, CompressionMode, GranFs, MkfsOptions};
use granfs_io::BlockDevice;
use std::path::PathBuf;

#[derive(Copy, Clone, ValueEnum)]
enum CompressArg {
    Off,
    Adaptive,
    Lz4,
}

#[derive(Copy, Clone, ValueEnum)]
enum ChecksumArg {
    Crc32c,
    Blake3,
}

#[derive(Parser)]
#[command(
    name = "mkfs.granfs",
    about = "Format a block device or disk image with GRANFS (Granola Filesystem)"
)]
struct Args {
    /// Target block device (e.g. /dev/nvme0n1p4, /dev/loop0) or disk image path
    device: PathBuf,

    /// Create/truncate a disk image of this size in MiB (only for regular files)
    #[arg(long)]
    size_mb: Option<u64>,

    /// Volume label (up to 63 bytes)
    #[arg(short = 'L', long, default_value = "GRANFS")]
    label: String,

    /// Write-Ahead Log ring size in MiB
    #[arg(long, default_value_t = 64)]
    wal_mb: u64,

    /// Default transparent compression mode
    #[arg(long, value_enum, default_value_t = CompressArg::Adaptive)]
    compress: CompressArg,

    /// Data/metadata integrity checksum algorithm
    #[arg(long, value_enum, default_value_t = ChecksumArg::Crc32c)]
    checksum: ChecksumArg,

    /// Number of sharded Allocation Groups (1..64)
    #[arg(long, default_value_t = 16)]
    alloc_groups: u32,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let dev = if let Some(mb) = args.size_mb {
        BlockDevice::create_image(&args.device, mb * 1024 * 1024, true)
            .with_context(|| format!("creating {} MiB image at {}", mb, args.device.display()))?
    } else {
        BlockDevice::open(&args.device, true)
            .with_context(|| format!("opening {}", args.device.display()))?
    };

    let compression = match args.compress {
        CompressArg::Off => CompressionMode::Off,
        CompressArg::Adaptive => CompressionMode::AdaptiveLz4,
        CompressArg::Lz4 => CompressionMode::AlwaysLz4,
    };
    let checksum = match args.checksum {
        ChecksumArg::Crc32c => ChecksumMode::Crc32c,
        ChecksumArg::Blake3 => ChecksumMode::Blake3,
    };

    let sb = GranFs::mkfs(
        dev.clone(),
        MkfsOptions {
            label: args.label,
            wal_mb: args.wal_mb,
            compression,
            checksum,
            alloc_groups: args.alloc_groups,
        },
    )
    .context("formatting GRANFS")?;

    let total_mb = (sb.total_blocks * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
    let data_mb =
        ((sb.total_blocks - sb.data_start_block) * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
    let wal_mb = (sb.wal_block_count * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
    let cp_mb = (sb.checkpoint_max_blocks * 2 * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);

    println!("GRANFS (Granola Filesystem) v{} formatted successfully!", sb.version);
    println!("  Device:        {}", args.device.display());
    println!("  Label:         {}", sb.label_str());
    println!("  Total Size:    {:.2} MiB ({} x 4 KiB blocks)", total_mb, sb.total_blocks);
    println!("  Data Region:   {:.2} MiB ({} Allocation Groups)", data_mb, sb.num_alloc_groups);
    println!("  WAL Ring:      {:.2} MiB", wal_mb);
    println!("  Checkpoints:   {:.2} MiB (dual CoW A/B)", cp_mb);
    println!("  Compression:   {:?}", sb.compression_mode);
    println!("  Checksum:      {:?}", sb.checksum_mode);
    println!("  Direct I/O:    {}", dev.is_direct_io());
    Ok(())
}
