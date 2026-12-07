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

#[derive(Copy, Clone, ValueEnum)]
enum FormatVersionArg {
    V2,
    V3,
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

    /// Cap formatted filesystem size to this many 4 KiB blocks (<= device size)
    #[arg(long)]
    max_blocks: Option<u64>,

    /// Block size in bytes (must be 4096; accepted for standard mkfs compatibility)
    #[arg(short = 'b', long)]
    block_size: Option<u64>,

    /// Force overwrite existing filesystem (accepted for standard mkfs compatibility)
    #[arg(short = 'f', long)]
    force: bool,

    /// On-disk format version (v3 = paged CoW B+trees; v2 = legacy checkpoint slots for FUSE)
    #[arg(long, value_enum, default_value_t = FormatVersionArg::V3)]
    format: FormatVersionArg,

    /// Quiet output (accepted for standard mkfs compatibility)
    #[arg(short = 'q', long)]
    quiet: bool,
}

fn detect_existing_fs(dev: &BlockDevice) -> Option<&'static str> {
    let mut probe = vec![0u8; 131_072];
    let len = dev.size().min(probe.len() as u64) as usize;
    if len < 512 || dev.read_exact_at(0, &mut probe[..len]).is_err() {
        return None;
    }
    let b = &probe[..len];
    if b.len() >= 8 && &b[0..8] == b"GRANFS01" {
        return Some("granfs");
    }
    if b.len() >= 4 && &b[0..4] == b"XFSB" {
        return Some("xfs");
    }
    if b.len() >= 0x10048 && &b[0x10040..0x10048] == b"_BHRfS_M" {
        return Some("btrfs");
    }
    if b.len() >= 0x43a && u16::from_le_bytes([b[0x438], b[0x439]]) == 0xEF53 {
        return Some("ext2/ext3/ext4");
    }
    if b.len() >= 0x404
        && u32::from_le_bytes([b[0x400], b[0x401], b[0x402], b[0x403]]) == 0xF2F5_2010
    {
        return Some("f2fs");
    }
    if b.len() >= 4 {
        let m0 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if m0 == 0x28cd_3d45 || m0 == 0x453d_cd28 {
            return Some("cramfs");
        }
        if m0 == 0x1bad_face || m0 == 0xcefa_ad1b {
            return Some("bfs");
        }
    }
    if b.len() >= 0x412 {
        let minix_magic = u16::from_le_bytes([b[0x410], b[0x411]]);
        if matches!(minix_magic, 0x137F | 0x138F | 0x2468 | 0x2478 | 0x4d5a) {
            return Some("minix");
        }
    }
    if b.len() >= 512 && b[510] == 0x55 && b[511] == 0xAA {
        if (&b[54..59] == b"FAT12" || &b[54..59] == b"FAT16" || &b[82..87] == b"FAT32")
            || ((b[0] == 0xEB || b[0] == 0xE9)
                && matches!(u16::from_le_bytes([b[11], b[12]]), 512 | 1024 | 2048 | 4096))
        {
            return Some("vfat/fat");
        }
    }
    if b.len() >= 4 && (&b[0..4] == b"hsqs" || &b[0..4] == b"sqsh") {
        return Some("squashfs");
    }
    if b.len() >= 0x1003a && &b[0x10034..0x1003a] == b"ReIsEr" {
        return Some("reiserfs");
    }
    if b.len() >= 0x8004 && &b[0x8000..0x8004] == b"JFS1" {
        return Some("jfs");
    }
    if b.len() >= 4096 && (&b[4086..4096] == b"SWAPSPACE2" || &b[4086..4096] == b"SWAP-SPACE") {
        return Some("swap");
    }
    None
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(bs) = args.block_size {
        if bs != BLOCK_SIZE_U64 {
            anyhow::bail!("unsupported block size {bs} (GRANFS requires 4096-byte blocks)");
        }
    }

    let dev = if let Some(mb) = args.size_mb {
        BlockDevice::create_image(&args.device, mb * 1024 * 1024, true)
            .with_context(|| format!("creating {} MiB image at {}", mb, args.device.display()))?
    } else {
        let existing = BlockDevice::open(&args.device, true)
            .with_context(|| format!("opening {}", args.device.display()))?;
        if !args.force {
            if let Some(fs_name) = detect_existing_fs(&existing) {
                anyhow::bail!(
                    "{}: appears to contain an existing filesystem ({}); use -f/--force to overwrite",
                    args.device.display(),
                    fs_name
                );
            }
        }
        existing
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

    let opts = MkfsOptions {
        label: args.label,
        wal_mb: args.wal_mb,
        compression,
        checksum,
        alloc_groups: args.alloc_groups,
    };
    let sb = match args.format {
        FormatVersionArg::V3 => GranFs::mkfs_v3_with_blocks(dev.clone(), opts, args.max_blocks),
        FormatVersionArg::V2 => GranFs::mkfs_with_blocks(dev.clone(), opts, args.max_blocks),
    }
    .context("formatting GRANFS")?;

    if !args.quiet {
        let total_mb = (sb.total_blocks * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
        let data_mb =
            ((sb.total_blocks - sb.data_start_block) * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
        let wal_mb = (sb.wal_block_count * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);

        println!(
            "GRANFS (Granola Filesystem) v{} formatted successfully!",
            sb.version
        );
        println!("  Device:        {}", args.device.display());
        println!("  Label:         {}", sb.label_str());
        println!(
            "  Total Size:    {:.2} MiB ({} x 4 KiB blocks)",
            total_mb, sb.total_blocks
        );
        println!(
            "  Data Region:   {:.2} MiB ({} Allocation Groups)",
            data_mb, sb.num_alloc_groups
        );
        println!("  WAL Ring:      {:.2} MiB", wal_mb);
        if sb.version >= 3 {
            println!(
                "  CoW B+Trees:   MetaRoot={} (h={}), AllocRoot={} (h={})",
                sb.meta_root_block, sb.meta_tree_height, sb.alloc_root_block, sb.alloc_tree_height
            );
        } else {
            let cp_mb = (sb.checkpoint_max_blocks * 2 * BLOCK_SIZE_U64) as f64 / (1024.0 * 1024.0);
            println!("  Checkpoints:   {:.2} MiB (dual CoW A/B)", cp_mb);
        }
        println!("  Compression:   {:?}", sb.compression_mode);
        println!("  Checksum:      {:?}", sb.checksum_mode);
        println!("  Direct I/O:    {}", dev.is_direct_io());
    }
    Ok(())
}
