# GRANFS (Granola Filesystem) — Architecture & Usage Guide

**GRANFS (Granola Filesystem)** is a 100% pure-Rust, daily-drivable Linux filesystem engineered for maximum throughput, ultra-low latency, crash consistency, and rich modern storage features with zero C library dependencies (`libfuse` / `liburing` not required).

## Architecture

### 1. Pure-Rust Linux FUSE 7.45 + `FUSE_OVER_IO_URING` Transport (`granfs-fuse`)
- Speaks the Linux 6.18 kernel FUSE 7.45 ABI directly over `/dev/fuse` and Linux's **`FUSE_OVER_IO_URING`** transport (`IORING_SETUP_SQE128`, `FUSE_IO_URING_CMD_REGISTER`, `FUSE_IO_URING_CMD_COMMIT_AND_FETCH`).
- Spawns one CPU-pinned worker per core (`sched_setaffinity`) with 4 KiB page-aligned registered ring payload buffers (`AlignedBuf`) enabling **zero-copy DMA** between NVMe (`O_DIRECT`) and kernel FUSE ring buffers.
- Negotiates `FUSE_WRITEBACK_CACHE`, `FUSE_MAX_PAGES` (256 pages = 1 MiB transfers), `FUSE_PARALLEL_DIROPS`, `FUSE_DO_READDIRPLUS`, `FUSE_CACHE_SYMLINKS`, `FUSE_ASYNC_READ`, `FUSE_ASYNC_DIO`, `FUSE_EXPLICIT_INVAL_DATA`, `FOPEN_KEEP_CACHE`, `FOPEN_NOFLUSH`, `FOPEN_CACHE_DIR`, and `FOPEN_PARALLEL_DIRECT_WRITES`.
- Automatically falls back to multi-threaded `/dev/fuse` (`FUSE_DEV_IOC_CLONE`) if `FUSE_OVER_IO_URING` is disabled.

### 2. Direct Async Block I/O Engine (`granfs-io`)
- Thread-local pure-Rust `io_uring` submission/completion rings (`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN`) paired with `O_DIRECT` (preventing double-caching with kernel VFS page cache) and a 4 KiB-aligned slab buffer pool (`AlignedSlabPool`).
- Automatic fallback to buffered I/O on backing filesystems that do not support `O_DIRECT` (e.g., `tmpfs`).

### 3. On-Disk Format & Storage Engine (`granfs-core`)
- **Superblock Primary (Block 0) + Mirror (Block 1)**: Magic `GRANFS01`, atomic ping-pong generation commits, SSE4.2 CRC32C protected.
- **Sequential Group-Commit WAL Ring**: Coalesces concurrent `fsync`/`fdatasync` calls into a single sequential `O_DIRECT` batch write + barrier flush, enabling top-tier synchronous commit IOPS and millisecond crash recovery.
- **Dual-Root CoW Checkpoints (Slot A / B)**: LZ4-compressed, CRC32C-verified atomic metadata checkpoints.
- **Sharded In-Memory Metadata (64 Shards) + `FastDir`**: O(1) directory lookups and stable POSIX `readdir` slot offsets.
- **Inline Small Files ($\le 3,584\text{ B}$)**: Embedded directly inside inode metadata/WAL with zero data block allocation or extra seeks; automatically promotes to sparse-aware extents when grown.
- **Sharded Allocation Groups (16 AGs) with Split-Capable CoW Refcounts**:
  - Supports O(1) zero-copy reflinks (`copy_file_range` / `cp --reflink=auto`) and instant O(1) read-only CoW snapshots (`.granfs/snapshots/<name>`).
  - **Exclusive-Owner In-Place Overwrite Fast Path**: When an uncompressed extent has `refcount == 1` (unshared), aligned random overwrites update physical blocks in place with per-4 KiB-block SSE4.2 CRC32C updates — eliminating extent fragmentation and unlocking 45k+ NVMe / 260k+ RAM random 4K write IOPS while preserving 100% CoW isolation the moment a snapshot or reflink shares the extent.
- **Adaptive Transparent LZ4 Compression**: Fast 4 KiB prefix entropy probe skips incompressible/random payloads automatically; only stores compressed extents when at least 1 whole 4 KiB physical block is saved.
- **End-to-End Integrity Checksums**: Hardware SSE4.2 CRC32C (default, >20 GB/s/core) or pure-Rust BLAKE3-64 (`--checksum blake3`) detects silent bit-rot and returns `EIO`.

### 4. In-Kernel Linux `6.18.65` Driver (`kernel/fs-granfs`)
- **Zero-Copy `iomap` + Async Parallel CoW `O_DIRECT` (`granfs.rs`)**:
  - Buffered writes reserve delayed blocks (`IOMAP_DELALLOC`) and defer CoW allocation, bio submission, CRC32C computation, extent updates, WAL commits, and `H1` deferred frees to writeback completion (`ioend_wq`).
  - Under default `checksum=on`, aligned `O_DIRECT` overwrites acquire shared `inode_lock_shared`, allocate CoW blocks using offset-striped AG hints (`gi.ino ^ (blk_start >> 20)`), track per-`kiocb` state in 16-shard `GranfsDioReq` maps (`__iomap_dio_rw(..., 0, req_ptr, 0)`), compute per-4 KiB SSE4.2 CRC32C checksums in `granfs_dio_submit_io` prior to `submit_bio`, and linearize extent splicing + `SetBlockCrcs` WAL staging + `H1` deferred frees in `granfs_dio_end_io` outside `i_rwsem`.
  - Sub-4 KiB unaligned `O_DIRECT` writes under `checksum=on` fall back to CoW buffered read-modify-write + range writeback/invalidation (`H2`), while buffered page-cache reads (`granfs_read_folio` / `granfs_readahead`) and `fsck-granfs --scrub` verify stored per-4 KiB CRC32C checksums on readback.
- **Fallible $O(\log N)$ Extent & Allocator Metadata (`btree.rs`, `inode.rs`, `allocator.rs`)**:
  - Inode extent maps use an in-kernel fallible `ExtentBTree` (`GFP_NOFS`-guarded via `NofsGuard`) with pre-reserved `NodePool` buffers inside `splice_range_collect`.
  - Allocation groups store free extents (`free_by_offset`, `free_by_len`) and shared refcount runs (`ref_runs`) in `kernel::rbtree::RBTree` with `RBTreeNodeReservation` and 2-pass `try_lock` AG selection.
- **Multi-Frame `GWAL` Batching & `GKC2` Checkpoints (`wal.rs`, `granfs.c`)**:
  - Stages up to `8 MiB` of 64-byte `GWAL` records (`4 MiB` auto-flush threshold) across up to `1 MiB` frames submitted under a single `blk_start_plug` batch (`granfs_bdev_write_segs`), using `AddExtent`-tracked data barriers (`M6`), lock-free durability/span atomics, and dual-slot LZ4-compressed `GKC2` CoW checkpoints.
- **Post-Hardening v2 KVM Benchmarks (`checksum=on`)**: Raw CSVs are recorded in [benches/results/kernel_nvme.csv](../benches/results/kernel_nvme.csv) and [benches/results/kernel_ram.csv](../benches/results/kernel_ram.csv) (`35,021` IOPS NVMe / `119,143` IOPS RAM `Rand 4K W`; `184,902` ops/s NVMe / `878,723` ops/s RAM `2K Create`; `1.56x` NVMe and `1.21x` RAM 13-workload geomean vs `ext4`).

## Quick Start

```bash
# Build native-optimized release binaries
cargo build --workspace --release

# Enable Linux kernel FUSE-over-io_uring (optional, recommended for max speed)
echo Y | doas tee /sys/module/fuse/parameters/enable_uring

# Format a 4 GiB disk image (or raw block device like /dev/nvme0n1p4)
./target/release/mkfs-granfs /tmp/granola.img --size-mb 4096 --label GRANOLA --compress adaptive

# Mount GRANFS
mkdir -p /tmp/granola_mnt
doas ./target/release/mount-granfs /tmp/granola.img /tmp/granola_mnt

# Live volume stats & instant O(1) CoW snapshots
./target/release/granfs stats /tmp/granola_mnt
./target/release/granfs snapshot create /tmp/granola_mnt snap1
ls /tmp/granola_mnt/.granfs/snapshots/snap1

# Unmount & verify integrity with full data scrub
doas umount /tmp/granola_mnt
./target/release/fsck-granfs /tmp/granola.img --scrub
```
