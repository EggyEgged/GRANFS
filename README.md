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
| **vs `ext4`** | **0.96x (-3.5%)** | **1.56x (+56.4%)** | **0.73x (-27.0%)** | **1.21x (+21.1%)** |
| **vs `XFS`** | **1.00x (+0.4%)** | **1.13x (+12.8%)** | **0.81x (-18.5%)** | **0.81x (-19.4%)** |
| **vs `Btrfs`** | **1.50x (+50.3%)** | **1.36x (+36.5%)** | **3.35x (+235.2%)** | **3.11x (+211.3%)** |
| **vs `F2FS`** | **0.90x (-10.4%)** | **1.45x (+45.2%)** | **0.88x (-11.8%)** | **1.44x (+44.0%)** |

### NVMe (`/dev/vda`)
| Filesystem | Seq W (MB/s) | Seq R Cold (MB/s) | Rand 4K R (IOPS) | Rand 4K W (IOPS) | Sync 4K (IOPS) | Warm R (MB/s) | Reflink 256M (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **granfs** | 898.2 | 2994.2 | 207628 | 35021 | 588 | 5824.5 | 0.14 |
| **ext4** | 1030.2 | 3605.6 | 209160 | 37190 | 508 | 9751.4 | 72.22 |
| **xfs** | 1011.9 | 3506.8 | 205353 | 38052 | 728 | 9933.7 | 0.64 |
| **btrfs** | 903.0 | 2942.5 | 180540 | 28988 | 381 | 6366.5 | 0.06 |
| **f2fs** | 932.6 | 3368.4 | 192481 | 35853 | 1117 | 9918.1 | 66.36 |

| Filesystem | 2K Create (ops/s) | Stat (ops/s) | 2K Read (ops/s) | Readdir (ent/s) | Unlink (ops/s) | 256M Write+fsync (MB/s) |
|---|---:|---:|---:|---:|---:|---:|
| **granfs** | 184902 | 3725708 | 1153716 | 16876726 | 730725 | 988.5 |
| **ext4** | 296158 | 4483659 | 1870503 | 5786110 | 591675 | 822.5 |
| **xfs** | 185393 | 4568288 | 1734299 | 13074527 | 198183 | 808.1 |
| **btrfs** | 49816 | 4073024 | 1873136 | 9926544 | 49302 | 777.4 |
| **f2fs** | 268895 | 3771143 | 1516606 | 11284459 | 667792 | 865.7 |

### RAM (`/dev/ram0`)
| Filesystem | Seq W (MB/s) | Seq R Cold (MB/s) | Rand 4K R (IOPS) | Rand 4K W (IOPS) | Sync 4K (IOPS) | Warm R (MB/s) | Reflink 256M (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **granfs** | 2031.7 | 2909.1 | 2834947 | 119143 | 126809 | 6222.7 | 0.14 |
| **ext4** | 2064.5 | 3413.3 | 2662229 | 2375732 | 970960 | 9766.0 | 73.84 |
| **xfs** | 2285.7 | 3324.7 | 2792939 | 2195269 | 997350 | 9518.9 | 0.10 |
| **btrfs** | 1488.4 | 2245.6 | 573411 | 66040 | 10757 | 7316.0 | 0.18 |
| **f2fs** | 1718.1 | 3282.1 | 2687870 | 606330 | 535500 | 6669.2 | 72.82 |

| Filesystem | 2K Create (ops/s) | Stat (ops/s) | 2K Read (ops/s) | Readdir (ent/s) | Unlink (ops/s) | 256M Write+fsync (MB/s) |
|---|---:|---:|---:|---:|---:|---:|
| **granfs** | 878723 | 4611909 | 1690385 | 14794103 | 660599 | 2174.8 |
| **ext4** | 207623 | 6557001 | 1954753 | 5832565 | 653095 | 2341.8 |
| **xfs** | 159017 | 5522313 | 1766220 | 9967784 | 162449 | 2415.8 |
| **btrfs** | 17222 | 1980626 | 576314 | 9475992 | 34499 | 1783.2 |
| **f2fs** | 285219 | 4593632 | 1753250 | 11593638 | 597745 | 1987.0 |

---

## Repository Layout

- `crates/granfs-io` — Pure-Rust `io_uring` + `O_DIRECT` aligned slab I/O engine
- `crates/granfs-core` — `GRANFS01` format, WAL, CoW allocator/reflinks/snapshots, adaptive LZ4, unified `fsck` (`GCKP` + kernel `GKCP`/`GKC2`/`GWAL`)
- `crates/granfs-fuse` — Pure-Rust FUSE 7.45 + `FUSE_OVER_IO_URING` daemon
- `crates/granfs-cli` — `mkfs-granfs`, `mount-granfs`, `fsck-granfs`, `granfs` admin CLI
- `kernel/fs-granfs` — In-kernel Rust filesystem sources (`granfs.rs`, `inode.rs`, `btree.rs`, `wal.rs`, `allocator.rs`, `format.rs`)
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
- **`O_DIRECT` & checksums**: Under default `checksum=on`, aligned `O_DIRECT` writes use async shared-lock CoW with per-4 KiB hardware CRC32C hashing in bio submission (`granfs_dio_submit_io`) and linearized WAL/extent commit in `granfs_dio_end_io`; sub-4 KiB unaligned `O_DIRECT` writes fall back to CoW buffered read-modify-write so sibling bytes and CRCs stay intact, while buffered page-cache reads and `fsck-granfs --scrub` verify per-4 KiB CRC32C checksums on readback.
- **Not yet implemented**: Native `fscrypt` (use LUKS2/`dm-crypt` underneath, enabled in `granfs-kvm.defconfig`), quotas, multi-device RAID, online resize, NFS export, or full multi-day upstream `xfstests` runs.

---

## License

- Userspace workspace (`crates/`, `benches/`): dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
- Linux kernel module (`kernel/fs-granfs/`, `kernel/rust-helpers/`): `GPL-2.0` per SPDX file headers.
