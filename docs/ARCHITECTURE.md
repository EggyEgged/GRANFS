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
