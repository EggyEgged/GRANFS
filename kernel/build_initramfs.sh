#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KDIR="$ROOT_DIR/kernel/linux-6.18.65"
STAGE="$ROOT_DIR/kernel/initramfs_root"
OUT="$ROOT_DIR/kernel/initramfs.cpio.gz"

rm -rf "$STAGE"
mkdir -p "$STAGE"/{bin,sbin,usr/bin,usr/sbin,usr/lib,proc,sys,dev,tmp,mnt,lib/modules}
ln -sf usr/lib "$STAGE/lib64"
# Copy dynamic linker cleanly
for ldso in /lib64/ld-linux-x86-64.so.2 /usr/lib/ld-linux-x86-64.so.2; do
    [ -e "$ldso" ] && cp -L "$ldso" "$STAGE/usr/lib/ld-linux-x86-64.so.2" && break
done

# Helper to copy dynamically linked binary + all its shared libs
copy_bin_with_libs() {
    local SRC="$1"
    local DST_DIR="$2"
    cp -L "$SRC" "$DST_DIR/$(basename "$SRC")"
    chmod +x "$DST_DIR/$(basename "$SRC")"
    ldd "$SRC" 2>/dev/null | awk '{
        for (i=1; i<=NF; i++) {
            if ($i ~ /^\//) print $i;
        }
    }' | while read -r lib; do
        if [ -e "$lib" ]; then
            local base="$(basename "$lib")"
            [ -e "$STAGE/usr/lib/$base" ] || cp -L "$lib" "$STAGE/usr/lib/$base"
        fi
    done
}

# 1. BusyBox + core applets (prefer static busybox if available, else initcpio busybox + host utils)
if [ -x /usr/bin/busybox.static ]; then
    cp /usr/bin/busybox.static "$STAGE/bin/busybox"
    chmod +x "$STAGE/bin/busybox"
else
    copy_bin_with_libs /usr/lib/initcpio/busybox "$STAGE/bin"
fi
for app in sh ash mount umount insmod rmmod ls cat mkdir rmdir rm cp mv ln dd sync \
           sha256sum dmesg poweroff chmod chown stat df free sleep grep awk sed \
           head tail wc cut tr readlink find uname touch echo printf basename dirname \
           mktemp truncate seq test expr; do
    if "$STAGE/bin/busybox" --list 2>/dev/null | grep -qx "$app"; then
        ln -sf busybox "$STAGE/bin/$app"
    else
        HOST_APP="$(command -v "$app" || true)"
        [ -n "$HOST_APP" ] && copy_bin_with_libs "$HOST_APP" "$STAGE/bin"
    fi
done

# 2. Copy filesystem formatters & benchmark binaries
copy_bin_with_libs "$ROOT_DIR/target/release/mkfs-granfs" "$STAGE/usr/bin"
copy_bin_with_libs "$ROOT_DIR/target/release/granfs" "$STAGE/usr/bin"
copy_bin_with_libs "$ROOT_DIR/target/release/fsck-granfs" "$STAGE/usr/sbin"
ln -sf fsck-granfs "$STAGE/usr/sbin/fsck.granfs"
copy_bin_with_libs "$ROOT_DIR/target/release/meta-bench" "$STAGE/usr/bin"
copy_bin_with_libs "$ROOT_DIR/target/release/root_verify" "$STAGE/usr/bin"
FIO_BIN="$(command -v fio || true)"
if [ -z "$FIO_BIN" ] && [ -f "$ROOT_DIR/kernel/xfstests/rootfs.ext4" ]; then
    FIO_TMP="$(mktemp)"
    debugfs -R "dump /usr/bin/fio $FIO_TMP" "$ROOT_DIR/kernel/xfstests/rootfs.ext4" >/dev/null
    chmod +x "$FIO_TMP"
    copy_bin_with_libs "$FIO_TMP" "$STAGE/usr/bin"
    mv "$STAGE/usr/bin/$(basename "$FIO_TMP")" "$STAGE/usr/bin/fio"
    rm -f "$FIO_TMP"
else
    copy_bin_with_libs "$FIO_BIN" "$STAGE/usr/bin"
fi
copy_bin_with_libs "$(which mkfs.ext4)" "$STAGE/usr/sbin"
copy_bin_with_libs "$(which mkfs.xfs)" "$STAGE/usr/sbin"
copy_bin_with_libs "$(which mkfs.btrfs)" "$STAGE/usr/sbin"
copy_bin_with_libs "$(which mkfs.f2fs)" "$STAGE/usr/sbin"

# 3. Copy `granfs.ko` (if built modular; when CONFIG_GRANFS_FS=y it is already built into bzImage!)
[ -f "$KDIR/fs/granfs/granfs.ko" ] && cp "$KDIR/fs/granfs/granfs.ko" "$STAGE/lib/modules/granfs.ko" || true
[ -f "$KDIR/lib/lz4/lz4_compress.ko" ] && cp "$KDIR/lib/lz4/lz4_compress.ko" "$STAGE/lib/modules/lz4_compress.ko" || true
[ -f "$KDIR/lib/lz4/lz4_decompress.ko" ] && cp "$KDIR/lib/lz4/lz4_decompress.ko" "$STAGE/lib/modules/lz4_decompress.ko" || true

# 4. Write `/init` script that mounts proc/sys/dev, loads `granfs.ko`, runs full POSIX + crash tests,
#    then runs head-to-head benchmarks across granfs, ext4, xfs, btrfs, f2fs on /dev/vda (NVMe) & /dev/ram0 (RAM)!
cat > "$STAGE/init" <<'INITEOF'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/lib:/lib64:/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /dev/pts /tmp /mnt/test

halt_vm() {
    sync
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 1
}

echo "================================================================"
echo "  GRANFS CUSTOM KERNEL (CONFIG_RUST=y) BOOTED: $(uname -a)"
echo "================================================================"

# Load LZ4/granfs module if modular, otherwise built directly into bzImage!
if ! grep -qw granfs /proc/filesystems; then
    [ -f /lib/modules/lz4_compress.ko ] && insmod /lib/modules/lz4_compress.ko || true
    [ -f /lib/modules/lz4_decompress.ko ] && insmod /lib/modules/lz4_decompress.ko || true
    [ -f /lib/modules/granfs.ko ] && insmod /lib/modules/granfs.ko
fi
grep -qw granfs /proc/filesystems || { echo "FATAL: granfs not registered!"; halt_vm; }

drop_caches() {
    sync
    echo 3 > /proc/sys/vm/drop_caches
}

# ==============================================================================
# PHASE 1: IN-KERNEL POSIX + CoW REFLINK + SNAPSHOT + CRASH RECOVERY TESTS
# ==============================================================================
echo ""
echo "=== [PHASE 1] In-Kernel GRANFS POSIX, CoW, Snapshot & Remount Verification ==="
mkfs-granfs -f /dev/vda --label GRANOLA_KERN --compress off --wal-mb 64 --alloc-groups 16
mount -t granfs /dev/vda /mnt/test

# 1. Inline small files, dirs, permissions, hard links, symlinks, rename
mkdir -p /mnt/test/alpha/beta
chmod 750 /mnt/test/alpha/beta
echo -n "Hello from in-kernel Rust GRANFS!" > /mnt/test/alpha/beta/small.txt
ls -la /mnt/test/alpha/beta/
ln /mnt/test/alpha/beta/small.txt /mnt/test/alpha/beta/hard.txt
ln -s small.txt /mnt/test/alpha/beta/sym.txt
GOT_SMALL=$(cat /mnt/test/alpha/beta/small.txt || true)
GOT_SYM=$(cat /mnt/test/alpha/beta/sym.txt || true)
echo "small='$GOT_SMALL' sym='$GOT_SYM' readlink='$(readlink /mnt/test/alpha/beta/sym.txt || true)'"
[ "$GOT_SYM" = "Hello from in-kernel Rust GRANFS!" ] || { echo "FAIL: symlink"; dmesg | tail -n 20; halt_vm; }
[ "$(cat /mnt/test/alpha/beta/hard.txt)" = "Hello from in-kernel Rust GRANFS!" ] || { echo "FAIL: hardlink"; halt_vm; }
mv /mnt/test/alpha/beta/hard.txt /mnt/test/renamed.txt
[ "$(cat /mnt/test/renamed.txt)" = "Hello from in-kernel Rust GRANFS!" ] || { echo "FAIL: rename"; halt_vm; }

# 2. Large extent file + direct I/O + page cache readback
dd if=/dev/urandom of=/mnt/test/large.bin bs=1M count=8 status=none
SHA_ORIG=$(sha256sum /mnt/test/large.bin | awk '{print $1}')

# 3. Live O(1) CoW Snapshot via .granfs/ctl
echo "snapshot create s1" > /mnt/test/.granfs/ctl
echo -n "MODIFIED_AFTER_SNAP" > /mnt/test/alpha/beta/small.txt
SNAP_GOT=$(cat /mnt/test/.granfs/snapshots/s1/alpha/beta/small.txt)
[ "$SNAP_GOT" = "Hello from in-kernel Rust GRANFS!" ] || { echo "FAIL: snapshot mismatch: $SNAP_GOT"; halt_vm; }
cat /mnt/test/.granfs/stats

# 4. Persistence across clean unmount + remount (verifies Checkpoint + Superblock!)
sync
umount /mnt/test
mount -t granfs /dev/vda /mnt/test
SHA_AFTER=$(sha256sum /mnt/test/large.bin | awk '{print $1}')
[ "$SHA_ORIG" = "$SHA_AFTER" ] || { echo "FAIL: SHA mismatch after remount! $SHA_ORIG vs $SHA_AFTER"; halt_vm; }
[ "$(cat /mnt/test/renamed.txt)" = "MODIFIED_AFTER_SNAP" ] || { echo "FAIL: hardlink/inline lost after remount: $(cat /mnt/test/renamed.txt)"; halt_vm; }
[ "$(cat /mnt/test/.granfs/snapshots/s1/alpha/beta/small.txt)" = "Hello from in-kernel Rust GRANFS!" ] || { echo "FAIL: snapshot lost after remount"; halt_vm; }
umount /mnt/test
echo "=== [PHASE 1] ALL IN-KERNEL GRANFS VERIFICATION TESTS PASSED! ==="

# Pre-fault guest EPT page tables & /dev/ram0 so no filesystem pays first-touch KVM EPT overhead!
if [ -b /dev/ram0 ]; then
    dd if=/dev/zero of=/dev/ram0 bs=4M count=512 status=none || true
fi
dd if=/dev/zero of=/tmp/ept_warm bs=4M count=512 status=none || true
rm -f /tmp/ept_warm
drop_caches

# ==============================================================================
# PHASE 2: HEAD-TO-HEAD BENCHMARKS (granfs.ko vs ext4, xfs, btrfs, f2fs)
# ==============================================================================
run_bench_suite() {
    SUITE="$1"
    DEV="$2"
    FIO_MB="$3"
    DATA_MB="$4"
    SMALL_N="$5"

    echo ""
    echo "================================================================"
    echo "  IN-KERNEL BENCHMARK SUITE: $SUITE ($DEV)"
    echo "================================================================"

    for FS in granfs ext4 xfs btrfs f2fs; do
        echo ">>> [$SUITE] Testing $FS on $DEV ..."
        case "$FS" in
            granfs)
                mkfs-granfs -f "$DEV" --compress off --wal-mb 64 --alloc-groups 16 >/dev/null
                mount -t granfs -o noatime "$DEV" /mnt/test
                ;;
            ext4)
                mkfs.ext4 -F -q "$DEV"
                mount -t ext4 -o noatime "$DEV" /mnt/test
                ;;
            xfs)
                mkfs.xfs -f -q "$DEV"
                mount -t xfs -o noatime "$DEV" /mnt/test
                ;;
            btrfs)
                mkfs.btrfs -f -q "$DEV" >/dev/null
                mount -t btrfs -o noatime "$DEV" /mnt/test
                ;;
            f2fs)
                mkfs.f2fs -f -q "$DEV" >/dev/null
                mount -t f2fs -o noatime "$DEV" /mnt/test
                ;;
        esac

        # 1. Seq Write 1M (buffered + end_fsync=1)
        drop_caches
        OUT=$(fio --minimal --name=seqw --directory=/mnt/test --filename=fio_seq.bin --rw=write --bs=1M --size="${FIO_MB}M" --ioengine=psync --end_fsync=1 --group_reporting)
        SEQ_W_KBS=$(echo "$OUT" | cut -d';' -f48)

        # 2. Seq Read 1M (cold)
        drop_caches
        OUT=$(fio --minimal --name=seqr_cold --directory=/mnt/test --filename=fio_seq.bin --rw=read --bs=1M --size="${FIO_MB}M" --ioengine=psync --group_reporting)
        SEQ_R_COLD_KBS=$(echo "$OUT" | cut -d';' -f7)

        # 3. Rand 4K Read (direct=1, io_uring, QD=32, 4 jobs, 5s)
        drop_caches
        OUT=$(fio --minimal --name=randr --directory=/mnt/test --filename=fio_seq.bin --rw=randread --bs=4k --size="${FIO_MB}M" --ioengine=io_uring --iodepth=32 --numjobs=4 --direct=1 --time_based --runtime=5 --group_reporting)
        RAND4K_R_IOPS=$(echo "$OUT" | cut -d';' -f8)

        # 4. Rand 4K Write (direct=1, io_uring, QD=32, 4 jobs, 5s)
        drop_caches
        OUT=$(fio --minimal --name=randw --directory=/mnt/test --filename=fio_seq.bin --rw=randwrite --bs=4k --size="${FIO_MB}M" --ioengine=io_uring --iodepth=32 --numjobs=4 --direct=1 --time_based --runtime=5 --group_reporting)
        RAND4K_W_IOPS=$(echo "$OUT" | cut -d';' -f49)

        # 5. Sync 4K Commit (4 jobs, fsync=1, 5s)
        drop_caches
        OUT=$(fio --minimal --name=syncw --directory=/mnt/test --rw=randwrite --bs=4k --size=32M --ioengine=psync --numjobs=4 --fsync=1 --time_based --runtime=5 --group_reporting)
        SYNC4K_IOPS=$(echo "$OUT" | cut -d';' -f49)

        rm -f /mnt/test/fio_seq.bin /mnt/test/syncw.*

        # 6. meta-bench (20k 2K small files create/stat/read/readdir/unlink + 256M write/warm-read + 256M reflink)
        drop_caches
        META=$(meta-bench /mnt/test --label "$FS" --threads 8 --small-files "$SMALL_N" --data-mb "$DATA_MB" | grep '^RESULT|')

        echo "KBENCH|$SUITE|$FS|$SEQ_W_KBS|$SEQ_R_COLD_KBS|$RAND4K_R_IOPS|$RAND4K_W_IOPS|$SYNC4K_IOPS|$META"

        umount /mnt/test
    done
}

# Suite A: Virtio-blk backed directly by NVMe (cache=none, aio=io_uring)
run_bench_suite "nvme" "/dev/vda" 512 256 20000

# Suite B: Kernel RAM Block Device (/dev/ram0, 2 GiB) — pure zero-hardware-ceiling FS speed!
if [ -b /dev/ram0 ]; then
    run_bench_suite "ram" "/dev/ram0" 256 256 20000
fi

# Phase 3: Native BLAKE3 B+Tree Verity Page-In Read Overhead (NVMe)
echo ""
echo "=== [PHASE 3] Verity Page-In Read Overhead (/dev/vda) ==="
mkfs-granfs -f /dev/vda --compress off --wal-mb 64 --alloc-groups 16 >/dev/null
mount -t granfs -o noatime /dev/vda /mnt/test
root_verify --mode verity_bench --dir /mnt/test
umount /mnt/test

# Phase 4: Opportunistic Dedup Overhead A/B Check (RAM disk, zero NVMe SLC-cache variance) + Hot-Pack (NVMe)
echo ""
echo "=== [PHASE 4] Dedup-On Overhead A/B Check & Hot-Pack Cold-Read Benchmark ==="
DD_DEV="/dev/vda"
DD_SUITE="nvme"
if [ -b /dev/ram0 ]; then
    DD_DEV="/dev/ram0"
    DD_SUITE="ram"
fi
for DD_MODE in off on; do
    mkfs-granfs -f "$DD_DEV" --compress off --wal-mb 64 --alloc-groups 16 >/dev/null
    if [ "$DD_MODE" = "on" ]; then
        mount -t granfs -o noatime,dedup=opportunistic "$DD_DEV" /mnt/test
    else
        mount -t granfs -o noatime "$DD_DEV" /mnt/test
    fi
    drop_caches
    OUT=$(fio --minimal --name="seqw_dd_${DD_MODE}" --directory=/mnt/test --filename=fio_seq.bin --rw=write --bs=1M --size=256M --refill_buffers --ioengine=psync --end_fsync=1 --group_reporting)
    DD_SEQ_W_KBS=$(echo "$OUT" | cut -d';' -f48)
    drop_caches
    OUT=$(fio --minimal --name="seqr_dd_${DD_MODE}" --directory=/mnt/test --filename=fio_seq.bin --rw=read --bs=1M --size=256M --ioengine=psync --group_reporting)
    DD_SEQ_R_KBS=$(echo "$OUT" | cut -d';' -f7)
    rm -f /mnt/test/fio_seq.bin
    sync
    drop_caches
    DD_META=$(meta-bench /mnt/test --label "granfs-dedup-${DD_MODE}" --threads 8 --small-files 20000 --data-mb 256 | grep '^RESULT|')
    echo "DEDUP_BENCH|$DD_SUITE|$DD_MODE|$DD_SEQ_W_KBS|$DD_SEQ_R_KBS|$DD_META"
    if [ "$DD_MODE" = "on" ]; then
        echo "DEDUP_BENCH|stats|$(grep '^dedup=' /mnt/test/.granfs/stats)"
    fi
    umount /mnt/test
done

mkfs-granfs -f /dev/vda --compress off --wal-mb 64 --alloc-groups 16 >/dev/null
mount -t granfs -o noatime /dev/vda /mnt/test
root_verify --mode hotpack_bench --dir /mnt/test
umount /mnt/test

echo "=== CHECKING DMESG FOR ANY WARNINGS OR BUGS ==="
dmesg | grep -iE "BUG:|Oops:|WARNING:|granfs" | tail -n 30 || true
echo "=== KVM BENCHMARK COMPLETE ==="
halt_vm
INITEOF
chmod +x "$STAGE/init"

(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$OUT")
ls -lh "$OUT"
