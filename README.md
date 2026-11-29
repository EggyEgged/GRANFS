# GRANFS (Granola Filesystem)

**GRANFS (Granola Filesystem)** is a pure-Rust Linux filesystem available in two editions sharing the `GRANFS01` on-disk layout:

1. **In-Kernel Linux `6.18.65` Driver (`CONFIG_GRANFS_FS=y`, `CONFIG_RUST=y`)** — Built into Linux with `iomap` zero-copy buffered/direct I/O, inline small files (`<= 3.5 KiB`), CoW reflinks & snapshots, sequential `REQ_FUA` group-commit WAL, dual LZ4-compressed `GKC2` CoW checkpoints, hardware SSE4.2 CRC32C per-4 KiB data integrity (`checksum=on` default), POSIX ACLs, `security.*` xattrs, `chattr +i/+a`, `FITRIM`/`discard`, and native `ro -> fsck -> remount,rw` root (`/`) boot support.
2. **Userspace `FUSE_OVER_IO_URING` Edition (`granfs-fuse`)** — Zero-C-dependency Rust daemon (`libfuse` / `liburing` not required) speaking Linux FUSE 7.45 over `io_uring` SQE128 rings with adaptive LZ4 compression and CRC32C/BLAKE3 checksumming.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the detailed storage and FUSE transport design.

---

## Benchmarks (Hardened In-Kernel `checksum=on` Default)

Measured in QEMU/KVM (`8 vCPUs`, `6 GiB RAM`, raw `io_uring` `cache=none` NVMe `/dev/vda` and 2 GiB `/dev/ram0`). Raw CSVs are in [benches/results/kernel_nvme.csv](benches/results/kernel_nvme.csv) and [benches/results/kernel_ram.csv](benches/results/kernel_ram.csv).

| Baseline Filesystem | NVMe (12 Core Workloads) | NVMe (All 13 incl. Reflink) | RAM (12 Core Workloads) | RAM (All 13 incl. Reflink) |
|---|---:|---:|---:|---:|
| **vs `ext4`** | **1.45x (+44.5%)** | **1.78x (+78.1%)** | **1.39x (+38.6%)** | **2.32x (+132.2%)** |
| **vs `XFS`** | **1.53x (+53.1%)** | **1.24x (+24.1%)** | **1.49x (+49.4%)** | **1.44x (+43.8%)** |
| **vs `Btrfs`** | **2.21x (+120.9%)** | **1.50x (+49.6%)** | **4.42x (+342.0%)** | **3.81x (+280.8%)** |
| **vs `F2FS`** | **1.25x (+25.0%)** | **1.48x (+48.3%)** | **1.68x (+68.1%)** | **2.76x (+176.3%)** |

---

## Repository Layout

- `crates/granfs-io` — Pure-Rust `io_uring` + `O_DIRECT` aligned slab I/O engine
- `crates/granfs-core` — `GRANFS01` format, WAL, CoW allocator/reflinks/snapshots, adaptive LZ4, unified `fsck` (`GCKP` + kernel `GKCP`/`GKC2`/`GWAL`)
- `crates/granfs-fuse` — Pure-Rust FUSE 7.45 + `FUSE_OVER_IO_URING` daemon
- `crates/granfs-cli` — `mkfs-granfs`, `mount-granfs`, `fsck-granfs`, `granfs` admin CLI
- `kernel/fs-granfs` — In-kernel Rust filesystem sources (`granfs.rs`, `inode.rs`, `wal.rs`, `allocator.rs`, `format.rs`)
- `kernel/rust-helpers` & `kernel/patches` — Minimal C helpers and Linux `6.18.65` integration patch
- `kernel/configs` — Hardened KVM root-boot kernel defconfig (`granfs-kvm.defconfig`)
- `benches/` — Benchmark runner, `meta-bench` / `root-verify` suite, and CSV results

---

## Quick Start

### 1. Userspace Edition (`mkfs-granfs`, `mount-granfs`, `fsck-granfs`)

> Note: `.cargo/config.toml` enables `target-cpu=native` for local SSE4.2/AVX optimizations.

```bash
cargo build --workspace --release
cargo test --workspace --offline

# Format and mount a 4 GiB image
./target/release/mkfs-granfs /tmp/granola.img --size-mb 4096 --label GRANOLA --compress adaptive
mkdir -p /tmp/granola_mnt
sudo ./target/release/mount-granfs /tmp/granola.img /tmp/granola_mnt

# Unmount and scrub
sudo umount /tmp/granola_mnt
./target/release/fsck-granfs /tmp/granola.img --scrub
```

### 2. In-Kernel Linux `6.18.65` Build & KVM Verification

```bash
# Fetch/extract Linux 6.18.65, copy fs/granfs, apply kernel hooks, and configure
./kernel/apply_kernel_patch.sh

# Build kernel (requires clang/llvm + Rust-for-Linux toolchain)
make -C kernel/linux-6.18.65 -j"$(nproc)" LLVM=1 bzImage

# Run initramfs-less root=/dev/vda boot tests, fuzz rejection suite, and KVM benchmarks
./kernel/test_security_fuzz.sh
./kernel/build_initramfs.sh
./kernel/test_root_boot.sh
./kernel/run_kvm_bench.sh
```

---

## Status & Known Limitations

- **Hardened & KVM-verified**: Tested across hostile image fuzzing (`test_security_fuzz.sh`), native `ro -> fsck-granfs -a -> remount,rw -> remount,ro` KVM root boot (`test_root_boot.sh`), and `fsck-granfs --scrub` bit-rot detection.
- **Metadata model**: Live inode/directory tables reside in RAM (`default_max_inodes()` clamps between `100,000` and `2,000,000`, overridable via `max_inodes=N`); no on-disk B-tree inode paging yet.
- **`O_DIRECT` & checksums**: Per-4 KiB hardware CRC32C (`checksum=on`) protects buffered page-cache I/O; `O_DIRECT` overwrites clear stale buffered CRCs and bypass per-4K data hashing.
- **Not yet implemented**: Native `fscrypt` (use LUKS2/`dm-crypt` underneath, enabled in `granfs-kvm.defconfig`), quotas, multi-device RAID, online resize, NFS export, or full multi-day upstream `xfstests` runs.

---

## License

- Userspace workspace (`crates/`, `benches/`): dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
- Linux kernel module (`kernel/fs-granfs/`, `kernel/rust-helpers/`): `GPL-2.0` per SPDX file headers.
