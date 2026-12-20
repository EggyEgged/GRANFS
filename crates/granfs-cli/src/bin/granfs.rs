use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use granfs_core::send_recv::{
    DiffStats, InodeSnapshotBundle, OfflineImageSource, SnapDiffEntry, SnapInfo,
    SnapshotMetaSource, decode_streamed_meta_items, encode_send_stream, recv_stream,
};
use granfs_core::{BLOCK_SIZE_U64, FsError, FsResult, GranFs, MountOptions, Timestamp};
use granfs_io::{BlockDevice, IoError};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

const GRANFS_SUPER_MAGIC: i64 = 0x4752_414E; // "GRAN"
const GRANFS_IOC_RESIZE_FS: libc::Ioctl = 0x4010_4701u32 as libc::Ioctl;
const GRANFS_IOC_SNAP_INFO: libc::Ioctl = 0xC138_4702u32 as libc::Ioctl;
const GRANFS_IOC_SNAP_DIFF: libc::Ioctl = 0xC040_4703u32 as libc::Ioctl;
const GRANFS_IOC_SNAP_READ_DATA: libc::Ioctl = 0xC040_4704u32 as libc::Ioctl;
const GRANFS_IOC_ENABLE_VERITY: libc::Ioctl = 0xC040_4705u32 as libc::Ioctl;
const GRANFS_IOC_MEASURE_VERITY: libc::Ioctl = 0x8040_4706u32 as libc::Ioctl;
const GRANFS_IOC_TX_BEGIN: libc::Ioctl = 0xC020_4707u32 as libc::Ioctl;
const GRANFS_IOC_TX_COMMIT: libc::Ioctl = 0xC020_4708u32 as libc::Ioctl;
const GRANFS_IOC_TX_ABORT: libc::Ioctl = 0x0000_4709u32 as libc::Ioctl;
const GRANFS_IOC_PACK_HOT: libc::Ioctl = 0xC040_470Bu32 as libc::Ioctl;

#[repr(C)]
#[derive(Clone, Copy)]
struct GranfsPackHotEntry {
    fd: i32,
    flags: u32,
    page_offset: u64,
}

#[repr(C)]
struct GranfsPackHotArgs {
    entries_ptr: u64,
    entry_count: u32,
    flags: u32,
    out_pack_id: u64,
    out_pack_phys_start: u64,
    out_pack_blocks: u32,
    out_inodes_packed: u32,
    reserved: [u64; 3],
}

const _: () = assert!(std::mem::size_of::<GranfsPackHotEntry>() == 16);
const _: () = assert!(std::mem::size_of::<GranfsPackHotArgs>() == 64);

#[repr(C)]
struct GranfsResizeArgs {
    new_total_blocks: u64,
    flags: u64,
}

#[repr(C)]
struct GranfsSnapInfoArgs {
    snap_name: [u8; 256],
    name_len: u32,
    _pad0: u32,
    snap_id: u64,
    created_sec: i64,
    created_nsec: u32,
    _pad1: u32,
    snap_gen: u64,
    vol_uuid: [u8; 16],
}

#[repr(C)]
struct GranfsSnapDiffArgs {
    base_snap_id: u64,
    tgt_snap_id: u64,
    resume_ino: u64,
    out_ptr: u64,
    out_cap: u32,
    out_len: u32,
    has_more: u8,
    _pad: [u8; 7],
    nodes_visited: u64,
    nodes_pruned: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GranfsSnapDiffEntIo {
    ino: u64,
    kind: u8,
    _pad: [u8; 7],
}

#[repr(C)]
struct GranfsSnapReadDataArgs {
    snap_id: u64,
    ino: u64,
    offset_or_key: u64,
    out_ptr: u64,
    out_cap: u32,
    out_len: u32,
    mode: u32,
    item_type: u8,
    has_more: u8,
    _pad: [u8; 2],
    _reserved: [u64; 2],
}

#[repr(C)]
struct GranfsVerityEnableArgs {
    version: u32,
    hash_alg: u32,
    block_size: u32,
    flags: u32,
    data_size: u64,
    hash_blocks: u64,
    root_hash: [u8; 32],
}

#[repr(C)]
struct GranfsVerityMeasureArgs {
    version: u32,
    hash_alg: u32,
    block_size: u32,
    levels: u32,
    data_size: u64,
    hash_blocks: u64,
    root_hash: [u8; 32],
}

const _: () = assert!(std::mem::size_of::<GranfsVerityEnableArgs>() == 64);
const _: () = assert!(std::mem::size_of::<GranfsVerityMeasureArgs>() == 64);

#[repr(C)]
struct GranfsTxBeginArgs {
    flags: u32,
    tx_fd: i32,
    tx_id: u64,
    reserved: [u64; 2],
}

#[repr(C)]
struct GranfsTxCommitArgs {
    flags: u32,
    _pad: u32,
    generation: u64,
    committed_inodes: u64,
    reserved: u64,
}

const _: () = assert!(std::mem::size_of::<GranfsTxBeginArgs>() == 32);
const _: () = assert!(std::mem::size_of::<GranfsTxCommitArgs>() == 32);

struct KernelMountSource {
    dir_file: File,
}

impl KernelMountSource {
    fn open(mountpoint: &Path) -> Result<Self> {
        let dir_file = File::open(mountpoint)
            .with_context(|| format!("opening mounted GRANFS path {}", mountpoint.display()))?;
        let _ = statfs_granfs(dir_file.as_raw_fd())?;
        Ok(Self { dir_file })
    }
}

fn os_to_fs_err(e: std::io::Error) -> FsError {
    match e.raw_os_error() {
        Some(libc::ENOENT) => FsError::NotFound,
        Some(libc::EPERM) | Some(libc::EACCES) => FsError::PermissionDenied,
        Some(libc::EINVAL) => FsError::InvalidArg("kernel ioctl returned EINVAL"),
        _ => FsError::Io(IoError::Os(e)),
    }
}

impl SnapshotMetaSource for KernelMountSource {
    fn snap_info(&mut self, name: &str) -> FsResult<SnapInfo> {
        let nb = name.as_bytes();
        if nb.is_empty() || nb.len() > 255 {
            return Err(FsError::InvalidArg("invalid snapshot name length"));
        }
        let mut req = GranfsSnapInfoArgs {
            snap_name: [0u8; 256],
            name_len: nb.len() as u32,
            _pad0: 0,
            snap_id: 0,
            created_sec: 0,
            created_nsec: 0,
            _pad1: 0,
            snap_gen: 0,
            vol_uuid: [0u8; 16],
        };
        req.snap_name[..nb.len()].copy_from_slice(nb);
        let rc = unsafe {
            libc::ioctl(
                self.dir_file.as_raw_fd(),
                GRANFS_IOC_SNAP_INFO,
                &mut req as *mut GranfsSnapInfoArgs,
            )
        };
        if rc < 0 {
            return Err(os_to_fs_err(std::io::Error::last_os_error()));
        }
        Ok(SnapInfo {
            id: req.snap_id,
            created_ts: Timestamp {
                sec: req.created_sec,
                nsec: req.created_nsec,
            },
            meta_root_block: 0,
            meta_tree_height: 0,
            snap_gen: req.snap_gen,
            vol_uuid: req.vol_uuid,
        })
    }

    fn diff_inodes(
        &mut self,
        base_snap_id: Option<u64>,
        tgt_snap_id: u64,
    ) -> FsResult<(Vec<SnapDiffEntry>, DiffStats)> {
        let mut out = Vec::new();
        let mut buf = vec![
            GranfsSnapDiffEntIo {
                ino: 0,
                kind: 0,
                _pad: [0; 7],
            };
            4096
        ];
        let mut resume_ino = 0u64;
        let mut total_visited = 0u64;
        let mut total_pruned = 0u64;
        loop {
            let mut req = GranfsSnapDiffArgs {
                base_snap_id: base_snap_id.unwrap_or(0),
                tgt_snap_id,
                resume_ino,
                out_ptr: buf.as_mut_ptr() as u64,
                out_cap: buf.len() as u32,
                out_len: 0,
                has_more: 0,
                _pad: [0; 7],
                nodes_visited: 0,
                nodes_pruned: 0,
            };
            let rc = unsafe {
                libc::ioctl(
                    self.dir_file.as_raw_fd(),
                    GRANFS_IOC_SNAP_DIFF,
                    &mut req as *mut GranfsSnapDiffArgs,
                )
            };
            if rc < 0 {
                return Err(os_to_fs_err(std::io::Error::last_os_error()));
            }
            total_visited += req.nodes_visited;
            total_pruned += req.nodes_pruned;
            for ent in &buf[..req.out_len as usize] {
                out.push(SnapDiffEntry {
                    ino: ent.ino,
                    kind: ent.kind,
                });
            }
            if req.has_more == 0 {
                break;
            }
            resume_ino = req.resume_ino;
        }
        let stats = DiffStats {
            nodes_visited: total_visited,
            nodes_pruned: total_pruned,
            changed_inodes: out.len() as u64,
        };
        Ok((out, stats))
    }

    fn read_inode_bundle(&mut self, snap_id: u64, ino: u64) -> FsResult<InodeSnapshotBundle> {
        let mut raw_all = Vec::new();
        let mut chunk = vec![0u8; 256 * 1024];
        let mut item_type = 0u8;
        let mut key = 0u64;
        loop {
            let mut req = GranfsSnapReadDataArgs {
                snap_id,
                ino,
                offset_or_key: key,
                out_ptr: chunk.as_mut_ptr() as u64,
                out_cap: chunk.len() as u32,
                out_len: 0,
                mode: 1,
                item_type,
                has_more: 0,
                _pad: [0; 2],
                _reserved: [0; 2],
            };
            let rc = unsafe {
                libc::ioctl(
                    self.dir_file.as_raw_fd(),
                    GRANFS_IOC_SNAP_READ_DATA,
                    &mut req as *mut GranfsSnapReadDataArgs,
                )
            };
            if rc < 0 {
                return Err(os_to_fs_err(std::io::Error::last_os_error()));
            }
            raw_all.extend_from_slice(&chunk[..req.out_len as usize]);
            if req.has_more == 0 {
                break;
            }
            item_type = req.item_type;
            key = req.offset_or_key;
        }
        decode_streamed_meta_items(&raw_all)
    }

    fn read_file_range(
        &mut self,
        snap_id: u64,
        ino: u64,
        offset: u64,
        len: usize,
    ) -> FsResult<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let cap = len.min(1024 * 1024);
        let mut buf = vec![0u8; cap];
        let mut req = GranfsSnapReadDataArgs {
            snap_id,
            ino,
            offset_or_key: offset,
            out_ptr: buf.as_mut_ptr() as u64,
            out_cap: cap as u32,
            out_len: 0,
            mode: 0,
            item_type: 0,
            has_more: 0,
            _pad: [0; 2],
            _reserved: [0; 2],
        };
        let rc = unsafe {
            libc::ioctl(
                self.dir_file.as_raw_fd(),
                GRANFS_IOC_SNAP_READ_DATA,
                &mut req as *mut GranfsSnapReadDataArgs,
            )
        };
        if rc < 0 {
            return Err(os_to_fs_err(std::io::Error::last_os_error()));
        }
        buf.truncate(req.out_len as usize);
        Ok(buf)
    }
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
    /// Enable or disable crash-volatile (granfs.ephemeral) mode on an empty directory
    Ephemeral {
        /// Target empty directory on a mounted GRANFS volume
        dir: PathBuf,
        /// "on" (default) or "off"
        #[arg(default_value = "on")]
        state: String,
    },
    /// Stream a full or incremental birth_gen snapshot delta stream (GSND) to stdout
    Send {
        /// Base snapshot name for incremental delta stream
        #[arg(short = 'p', long = "parent")]
        base: Option<String>,
        /// Either <mnt>/.granfs/snapshots/<snap>, or <mnt>/<img_dev> followed by <snap>
        target: PathBuf,
        /// Target snapshot name (when <target> is mountpoint or block image)
        snap: Option<String>,
    },
    /// Receive and verify a GSND snapshot stream from stdin into target directory
    Recv {
        /// Optional out-of-tree incremental state map path (.gmap)
        #[arg(long)]
        state: Option<PathBuf>,
        /// Target directory (mounted GRANFS dir or any destination directory)
        target: PathBuf,
    },
    /// Configure rolling logarithmic micro-snapshots (.granfs/ctl auto-snap)
    AutoSnap {
        /// Mounted GRANFS mountpoint directory
        mountpoint: PathBuf,
        /// Action: "on", "off", or "trigger"
        action: String,
        /// Optional interval in seconds when action is "on" (default: 300)
        interval_secs: Option<u64>,
    },
    /// Seal or measure native BLAKE3 B+Tree verity metadata on a regular file
    Verity {
        #[command(subcommand)]
        action: VerityAction,
    },
    /// Run a command inside an atomic arbitrary-directory GRANFS transaction
    Tx {
        #[command(subcommand)]
        action: TxAction,
    },
    /// Configure or inspect bounded-RAM opportunistic CoW deduplication
    Dedup {
        /// Mounted GRANFS mountpoint directory
        mountpoint: PathBuf,
        /// "status", "on", "opportunistic", "off", or power-of-two MiB cap ("1", "2", "4", "8", "16")
        action: String,
    },
    /// Pack hot 4 KiB pages in execution order into one contiguous physical extent (`GRANFS_IOC_PACK_HOT`)
    Pack {
        /// Optional trace file with lines: `<path> <hex_or_dec_page_offset>`
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Pack the first N 4 KiB pages of each positional file without explicit offsets
        #[arg(long)]
        first_pages: Option<u64>,
        /// Target file specifications: `<path>` or `<path:off1,off2,...>`
        specs: Vec<String>,
    },
}

#[derive(Subcommand)]
enum TxAction {
    /// Open a private staging tx_fd on <dir>, run <cmd...>, commit on exit 0 else abort
    Run {
        dir: PathBuf,
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
}

#[derive(Subcommand)]
enum VerityAction {
    /// Seal a regular file read-only with a 4 KiB BLAKE3 Merkle tree
    Enable { path: PathBuf },
    /// Read the sealed 32-byte BLAKE3 verity root digest in O(1)
    Measure { path: PathBuf },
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
        Commands::Ephemeral { dir, state } => {
            let val = match state.trim() {
                "on" | "1" | "true" => b"1",
                "off" | "0" | "false" => b"0",
                other => {
                    anyhow::bail!("invalid ephemeral state '{other}' (expected 'on' or 'off')")
                }
            };
            let c_path = std::ffi::CString::new(dir.to_string_lossy().as_bytes())
                .context("ephemeral directory path contains interior NUL")?;
            let rc = unsafe {
                libc::setxattr(
                    c_path.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    val.as_ptr().cast(),
                    val.len(),
                    0,
                )
            };
            if rc < 0 {
                return Err(std::io::Error::last_os_error()).with_context(|| {
                    format!("setting user.granfs.ephemeral on {}", dir.display())
                });
            }
            println!(
                "Set granfs.ephemeral={} on {}",
                if val == b"1" { "on" } else { "off" },
                dir.display()
            );
        }
        Commands::Send { base, target, snap } => {
            let (vol_target, snap_name) = match snap {
                Some(s) => (target, s),
                None => {
                    // Support `<mnt>/.granfs/snapshots/<snap>` directly!
                    let name = target
                        .file_name()
                        .context("missing snapshot name; pass `<mnt> <snap>` or `<mnt>/.granfs/snapshots/<snap>`")?
                        .to_string_lossy()
                        .into_owned();
                    let snaps_dir = target.parent().context("invalid snapshot path")?;
                    let dot_granfs = snaps_dir.parent().context("invalid snapshot path")?;
                    anyhow::ensure!(
                        snaps_dir.file_name().is_some_and(|n| n == "snapshots")
                            && dot_granfs.file_name().is_some_and(|n| n == ".granfs"),
                        "pass `<mnt_or_img> <snap>` or `<mnt>/.granfs/snapshots/<snap>`"
                    );
                    let mnt = dot_granfs
                        .parent()
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| PathBuf::from("/"));
                    let mnt = if mnt.as_os_str().is_empty() {
                        PathBuf::from("/")
                    } else {
                        mnt
                    };
                    (mnt, name)
                }
            };
            let meta = std::fs::metadata(&vol_target)
                .with_context(|| format!("stat {}", vol_target.display()))?;
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            let summary = if meta.is_dir() {
                let mut src = KernelMountSource::open(&vol_target)?;
                encode_send_stream(&mut src, base.as_deref(), &snap_name, &mut lock)
                    .with_context(|| format!("live granfs send of '{snap_name}'"))?
            } else {
                let dev = BlockDevice::open(&vol_target, true)
                    .with_context(|| format!("opening {}", vol_target.display()))?;
                let mut src = OfflineImageSource::open(&dev)?;
                encode_send_stream(&mut src, base.as_deref(), &snap_name, &mut lock)
                    .with_context(|| format!("offline granfs send of '{snap_name}'"))?
            };
            eprintln!(
                "Sent snapshot '{snap_name}' (changed_inodes={}, records={}, bytes={}, nodes_visited={}, nodes_pruned={})",
                summary.changed_inodes,
                summary.records_sent,
                summary.data_bytes_sent,
                summary.nodes_visited,
                summary.nodes_pruned
            );
        }
        Commands::Recv { state, target } => {
            let stdin = std::io::stdin();
            let mut lock = stdin.lock();
            let summary = recv_stream(&mut lock, &target, state.as_deref())
                .with_context(|| format!("receiving GSND stream into {}", target.display()))?;
            println!(
                "Received snapshot id={} gen={} (records={}, data_bytes={}) into {}",
                summary.target_snap_id,
                summary.target_snap_gen,
                summary.records_applied,
                summary.data_bytes_written,
                target.display()
            );
        }
        Commands::AutoSnap {
            mountpoint,
            action,
            interval_secs,
        } => {
            let ctl = ctl_path(&mountpoint).with_context(|| {
                format!("{} is not a mounted GRANFS volume", mountpoint.display())
            })?;
            let cmd = match (action.as_str(), interval_secs) {
                ("on", Some(sec)) => format!("auto-snap on {sec}\n"),
                ("on", None) => "auto-snap on\n".to_string(),
                ("off", None) => "auto-snap off\n".to_string(),
                ("trigger", None) => "auto-snap trigger\n".to_string(),
                _ => anyhow::bail!(
                    "invalid auto-snap arguments (expected 'on [secs]', 'off', or 'trigger')"
                ),
            };
            send_ctl(&ctl, &cmd)?;
            println!(
                "Applied '{cmd_trim}' on {}",
                mountpoint.display(),
                cmd_trim = cmd.trim()
            );
        }
        Commands::Verity { action } => match action {
            VerityAction::Enable { path } => {
                let f = std::fs::File::open(&path)
                    .with_context(|| format!("opening {} for verity enable", path.display()))?;
                let mut args = GranfsVerityEnableArgs {
                    version: granfs_core::verity::VERITY_VERSION as u32,
                    hash_alg: granfs_core::verity::VERITY_HASH_ALG_BLAKE3 as u32,
                    block_size: granfs_core::verity::VERITY_BLOCK_SIZE as u32,
                    flags: 0,
                    data_size: 0,
                    hash_blocks: 0,
                    root_hash: [0u8; 32],
                };
                let rc = unsafe {
                    libc::ioctl(
                        f.as_raw_fd(),
                        GRANFS_IOC_ENABLE_VERITY,
                        &mut args as *mut GranfsVerityEnableArgs,
                    )
                };
                if rc < 0 {
                    return Err(std::io::Error::last_os_error()).with_context(|| {
                        format!("GRANFS_IOC_ENABLE_VERITY failed on {}", path.display())
                    });
                }
                let hex: String = args.root_hash.iter().map(|b| format!("{b:02x}")).collect();
                println!(
                    "verity enabled: path={} root_hash={hex} data_size={} hash_blocks={}",
                    path.display(),
                    args.data_size,
                    args.hash_blocks
                );
            }
            VerityAction::Measure { path } => {
                let f = std::fs::File::open(&path)
                    .with_context(|| format!("opening {} for verity measure", path.display()))?;
                let mut args = GranfsVerityMeasureArgs {
                    version: 0,
                    hash_alg: 0,
                    block_size: 0,
                    levels: 0,
                    data_size: 0,
                    hash_blocks: 0,
                    root_hash: [0u8; 32],
                };
                let rc = unsafe {
                    libc::ioctl(
                        f.as_raw_fd(),
                        GRANFS_IOC_MEASURE_VERITY,
                        &mut args as *mut GranfsVerityMeasureArgs,
                    )
                };
                if rc < 0 {
                    return Err(std::io::Error::last_os_error()).with_context(|| {
                        format!("GRANFS_IOC_MEASURE_VERITY failed on {}", path.display())
                    });
                }
                let hex: String = args.root_hash.iter().map(|b| format!("{b:02x}")).collect();
                println!(
                    "root_hash={hex} version={} hash_alg={} block_size={} levels={} data_size={} hash_blocks={}",
                    args.version,
                    args.hash_alg,
                    args.block_size,
                    args.levels,
                    args.data_size,
                    args.hash_blocks
                );
            }
        },
        Commands::Dedup { mountpoint, action } => {
            if action == "status" {
                let stats_file = mountpoint.join(".granfs").join("stats");
                let content = std::fs::read_to_string(&stats_file)
                    .with_context(|| format!("reading {}", stats_file.display()))?;
                for line in content.lines() {
                    if line.starts_with("dedup=") {
                        println!("{line}");
                    }
                }
            } else {
                let ctl = ctl_path(&mountpoint).with_context(|| {
                    format!("{} is not a mounted GRANFS volume", mountpoint.display())
                })?;
                send_ctl(&ctl, &format!("dedup {action}\n"))?;
                println!("Applied 'dedup {action}' on {}", mountpoint.display());
            }
        }
        Commands::Tx { action } => match action {
            TxAction::Run { dir, cmd } => {
                anyhow::ensure!(!cmd.is_empty(), "command must not be empty");
                let dir_f = std::fs::File::open(&dir)
                    .with_context(|| format!("opening target dir {}", dir.display()))?;
                let mut begin_args = GranfsTxBeginArgs {
                    flags: 0,
                    tx_fd: -1,
                    tx_id: 0,
                    reserved: [0; 2],
                };
                let rc = unsafe {
                    libc::ioctl(
                        dir_f.as_raw_fd(),
                        GRANFS_IOC_TX_BEGIN,
                        &mut begin_args as *mut GranfsTxBeginArgs,
                    )
                };
                if rc < 0 {
                    return Err(std::io::Error::last_os_error()).with_context(|| {
                        format!("GRANFS_IOC_TX_BEGIN failed on {}", dir.display())
                    });
                }
                let tx_fd = begin_args.tx_fd;
                anyhow::ensure!(tx_fd >= 0, "kernel returned invalid tx_fd {tx_fd}");
                // Clear FD_CLOEXEC so the child process inherits `tx_fd` and `/proc/self/fd/<fd>`.
                if unsafe { libc::fcntl(tx_fd, libc::F_SETFD, 0) } < 0 {
                    let e = std::io::Error::last_os_error();
                    unsafe {
                        libc::ioctl(tx_fd, GRANFS_IOC_TX_ABORT, 0);
                        libc::close(tx_fd);
                    }
                    return Err(e).context("clearing FD_CLOEXEC on tx_fd");
                }
                let status_res = std::process::Command::new(&cmd[0])
                    .args(&cmd[1..])
                    .env("GRANFS_TX_FD", tx_fd.to_string())
                    .env("GRANFS_TX_DIR", format!("/proc/self/fd/{tx_fd}"))
                    .status();
                let status = match status_res {
                    Ok(s) => s,
                    Err(e) => {
                        unsafe {
                            libc::ioctl(tx_fd, GRANFS_IOC_TX_ABORT, 0);
                            libc::close(tx_fd);
                        }
                        return Err(e).with_context(|| format!("spawning {}", cmd[0]));
                    }
                };
                if status.success() {
                    let mut commit_args = GranfsTxCommitArgs {
                        flags: 0,
                        _pad: 0,
                        generation: 0,
                        committed_inodes: 0,
                        reserved: 0,
                    };
                    let crc = unsafe {
                        libc::ioctl(
                            tx_fd,
                            GRANFS_IOC_TX_COMMIT,
                            &mut commit_args as *mut GranfsTxCommitArgs,
                        )
                    };
                    let commit_err = if crc < 0 {
                        Some(std::io::Error::last_os_error())
                    } else {
                        None
                    };
                    unsafe { libc::close(tx_fd) };
                    if let Some(e) = commit_err {
                        return Err(e).with_context(|| {
                            format!("GRANFS_IOC_TX_COMMIT failed on {}", dir.display())
                        });
                    }
                    println!(
                        "tx committed: tx_id={} generation={} committed_inodes={}",
                        begin_args.tx_id, commit_args.generation, commit_args.committed_inodes
                    );
                } else {
                    unsafe {
                        libc::ioctl(tx_fd, GRANFS_IOC_TX_ABORT, 0);
                        libc::close(tx_fd);
                    }
                    let code = status.code().unwrap_or(1);
                    anyhow::bail!("tx aborted: child exited with status {code}");
                }
            }
        },
        Commands::Pack {
            trace,
            first_pages,
            specs,
        } => {
            fn parse_u64_auto(s: &str) -> Result<u64> {
                let t = s.trim();
                if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                    u64::from_str_radix(hex, 16)
                        .with_context(|| format!("invalid hex offset '{t}'"))
                } else {
                    t.parse::<u64>()
                        .with_context(|| format!("invalid offset '{t}'"))
                }
            }

            let mut req_pairs: Vec<(PathBuf, u64)> = Vec::new();
            if let Some(trace_path) = trace {
                let text = std::fs::read_to_string(&trace_path)
                    .with_context(|| format!("reading trace file {}", trace_path.display()))?;
                for (ln, line) in text.lines().enumerate() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    let mut it = trimmed.split_whitespace();
                    let p_str = it.next().with_context(|| {
                        format!("{}:{}: missing path", trace_path.display(), ln + 1)
                    })?;
                    let off_str = it.next().with_context(|| {
                        format!("{}:{}: missing page offset", trace_path.display(), ln + 1)
                    })?;
                    let off = parse_u64_auto(off_str)?;
                    anyhow::ensure!(
                        off.is_multiple_of(BLOCK_SIZE_U64),
                        "{}:{}: offset {off} is not 4096-byte aligned",
                        trace_path.display(),
                        ln + 1
                    );
                    req_pairs.push((PathBuf::from(p_str), off));
                }
            }

            for spec in specs {
                if let Some((path_part, offs_part)) = spec.split_once(':') {
                    let p = PathBuf::from(path_part);
                    for tok in offs_part.split(',') {
                        if tok.trim().is_empty() {
                            continue;
                        }
                        let off = parse_u64_auto(tok)?;
                        anyhow::ensure!(
                            off.is_multiple_of(BLOCK_SIZE_U64),
                            "offset {off} for {} is not 4096-byte aligned",
                            p.display()
                        );
                        req_pairs.push((p.clone(), off));
                    }
                } else {
                    let p = PathBuf::from(&spec);
                    let meta =
                        std::fs::metadata(&p).with_context(|| format!("stat {}", p.display()))?;
                    let total_pages = meta.len().div_ceil(BLOCK_SIZE_U64);
                    let take = first_pages.unwrap_or(total_pages).min(total_pages);
                    for pg in 0..take {
                        req_pairs.push((p.clone(), pg * BLOCK_SIZE_U64));
                    }
                }
            }

            anyhow::ensure!(!req_pairs.is_empty(), "no pages specified to pack");
            anyhow::ensure!(req_pairs.len() <= 4096, "too many pages (>4096)");

            let mut files: Vec<File> = Vec::new();
            let mut path_to_fd: std::collections::HashMap<PathBuf, i32> =
                std::collections::HashMap::new();
            let mut entries: Vec<GranfsPackHotEntry> = Vec::with_capacity(req_pairs.len());
            for (p, off) in req_pairs {
                let fd = if let Some(&fd) = path_to_fd.get(&p) {
                    fd
                } else {
                    let f = File::open(&p).with_context(|| format!("opening {}", p.display()))?;
                    let fd = f.as_raw_fd();
                    files.push(f);
                    path_to_fd.insert(p, fd);
                    fd
                };
                entries.push(GranfsPackHotEntry {
                    fd,
                    flags: 0,
                    page_offset: off,
                });
            }

            let target_fd = files[0].as_raw_fd();
            let mut args = GranfsPackHotArgs {
                entries_ptr: entries.as_ptr() as u64,
                entry_count: entries.len() as u32,
                flags: 0,
                out_pack_id: 0,
                out_pack_phys_start: 0,
                out_pack_blocks: 0,
                out_inodes_packed: 0,
                reserved: [0; 3],
            };
            let rc = unsafe {
                libc::ioctl(
                    target_fd,
                    GRANFS_IOC_PACK_HOT,
                    &mut args as *mut GranfsPackHotArgs,
                )
            };
            if rc < 0 {
                return Err(std::io::Error::last_os_error()).context("GRANFS_IOC_PACK_HOT failed");
            }
            println!(
                "packed: pack_id={} pack_phys_start={} pack_blocks={} inodes_packed={}",
                args.out_pack_id,
                args.out_pack_phys_start,
                args.out_pack_blocks,
                args.out_inodes_packed
            );
        }
    }
    Ok(())
}
