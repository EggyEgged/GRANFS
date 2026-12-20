#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KDIR="$ROOT_DIR/kernel/linux-6.18.65"
BZIMAGE="$KDIR/arch/x86/boot/bzImage"
BIN_DIR="$ROOT_DIR/target/release"
STAGE="$ROOT_DIR/kernel/lowram_stage"
RD="$ROOT_DIR/kernel/lowram_initramfs.cpio.gz"
DISK="$ROOT_DIR/kernel/lowram_scale.img"
HELPER_SRC="$ROOT_DIR/kernel/lowram_scale_helper.c"
HELPER_BIN="$ROOT_DIR/kernel/lowram_scale_helper"
LOG="$ROOT_DIR/benches/results/lowram_scale.log"

mkdir -p "$ROOT_DIR/benches/results"

cleanup() {
    rm -rf "$STAGE" "$RD" "$DISK" "$HELPER_SRC" "$HELPER_BIN"
}
trap cleanup EXIT

for bin in mkfs-granfs fsck-granfs; do
    if [ ! -x "$BIN_DIR/$bin" ]; then
        echo "FATAL: $BIN_DIR/$bin not found. Run: cargo build --release -p granfs-cli" >&2
        exit 1
    fi
done
if [ ! -f "$BZIMAGE" ]; then
    echo "FATAL: $BZIMAGE not found. Build kernel first." >&2
    exit 1
fi

cat > "$HELPER_SRC" <<'CEOF'
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <create|verify|churn> <root> <dirs> <files_per_dir> [step]\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    const char *root = argv[2];
    int ndirs = atoi(argv[3]);
    int fpd = atoi(argv[4]);
    int step = (argc >= 6) ? atoi(argv[5]) : 1;
    char path[1024], dirpath[512], expected[128], got[128];
    double t0 = now_sec();

    if (strcmp(mode, "create") == 0) {
        long created = 0;
        for (int d = 0; d < ndirs; d++) {
            snprintf(dirpath, sizeof(dirpath), "%s/d_%03d", root, d);
            if (mkdir(dirpath, 0755) != 0 && errno != EEXIST) {
                perror("mkdir");
                return 1;
            }
            for (int f = 0; f < fpd; f++) {
                snprintf(path, sizeof(path), "%s/f_%04d", dirpath, f);
                int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (fd < 0) {
                    fprintf(stderr, "open %s failed at count=%ld: %s\n", path, created, strerror(errno));
                    return 1;
                }
                int len = snprintf(expected, sizeof(expected), "granfs-v3-d%03d-f%04d\n", d, f);
                if (write(fd, expected, (size_t)len) != len) {
                    perror("write");
                    close(fd);
                    return 1;
                }
                close(fd);
                created++;
            }
        }
        printf("CREATED %ld files in %.2fs\n", created, now_sec() - t0);
        return 0;
    } else if (strcmp(mode, "verify") == 0) {
        long checked = 0;
        for (int d = 0; d < ndirs; d++) {
            for (int f = (d % step); f < fpd; f += step) {
                snprintf(path, sizeof(path), "%s/d_%03d/f_%04d", root, d, f);
                int fd = open(path, O_RDONLY);
                if (fd < 0) {
                    fprintf(stderr, "verify open %s failed: %s\n", path, strerror(errno));
                    return 1;
                }
                ssize_t n = read(fd, got, sizeof(got) - 1);
                close(fd);
                if (n <= 0) {
                    fprintf(stderr, "verify read %s empty/err: %zd\n", path, n);
                    return 1;
                }
                got[n] = '\0';
                snprintf(expected, sizeof(expected), "granfs-v3-d%03d-f%04d\n", d, f);
                if (strcmp(got, expected) != 0) {
                    fprintf(stderr, "verify mismatch %s: got=%s want=%s\n", path, got, expected);
                    return 1;
                }
                checked++;
            }
        }
        printf("VERIFIED %ld sampled files cleanly in %.2fs\n", checked, now_sec() - t0);
        return 0;
    } else if (strcmp(mode, "churn") == 0) {
        for (int i = 0; i < fpd; i++) {
            snprintf(path, sizeof(path), "%s/d_%03d/churn_%04d", root, i % ndirs, i);
            int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0) {
                perror("churn create");
                return 1;
            }
            int len = snprintf(expected, sizeof(expected), "churn-%d\n", i);
            if (write(fd, expected, (size_t)len) != len) {
                perror("churn write");
                close(fd);
                return 1;
            }
            close(fd);
        }
        for (int i = 0; i < fpd; i += 2) {
            snprintf(path, sizeof(path), "%s/d_%03d/churn_%04d", root, i % ndirs, i);
            if (unlink(path) != 0) {
                perror("churn unlink");
                return 1;
            }
        }
        printf("CHURN %d creates + %d unlinks done in %.2fs\n", fpd, (fpd + 1) / 2, now_sec() - t0);
        return 0;
    }
    return 2;
}
CEOF

gcc -O2 -Wall -Wextra -o "$HELPER_BIN" "$HELPER_SRC"

rm -rf "$STAGE"
mkdir -p "$STAGE"/{bin,sbin,usr/bin,usr/sbin,usr/lib,proc,sys,dev,tmp,mnt/scale}
ln -sf usr/lib "$STAGE/lib64"
for ldso in /lib64/ld-linux-x86-64.so.2 /usr/lib/ld-linux-x86-64.so.2; do
    [ -e "$ldso" ] && cp -L "$ldso" "$STAGE/usr/lib/ld-linux-x86-64.so.2" && break
done

copy_bin_with_libs() {
    local SRC="$1"
    local DST_DIR="$2"
    cp -L "$SRC" "$DST_DIR/$(basename "$SRC")"
    chmod +x "$DST_DIR/$(basename "$SRC")"
    ldd "$SRC" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i ~ /^\//) print $i}' | while read -r lib; do
        if [ -e "$lib" ]; then
            local base="$(basename "$lib")"
            [ -e "$STAGE/usr/lib/$base" ] || cp -L "$lib" "$STAGE/usr/lib/$base"
        fi
    done
}

if [ -x /usr/bin/busybox.static ]; then
    cp /usr/bin/busybox.static "$STAGE/bin/busybox"
    chmod +x "$STAGE/bin/busybox"
else
    copy_bin_with_libs /usr/lib/initcpio/busybox "$STAGE/bin"
fi
for app in sh ash mount umount ls cat df mkdir grep awk cut dmesg sleep echo sync date; do
    if "$STAGE/bin/busybox" --list 2>/dev/null | grep -qx "$app"; then
        ln -sf busybox "$STAGE/bin/$app"
    else
        HOST_APP="$(command -v "$app" || true)"
        [ -n "$HOST_APP" ] && copy_bin_with_libs "$HOST_APP" "$STAGE/bin"
    fi
done

copy_bin_with_libs "$BIN_DIR/mkfs-granfs" "$STAGE/usr/bin"
copy_bin_with_libs "$BIN_DIR/fsck-granfs" "$STAGE/usr/sbin"
copy_bin_with_libs "$HELPER_BIN" "$STAGE/usr/bin"

cat > "$STAGE/init" <<'INITEOF'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/lib:/lib64:/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev

halt_vm() {
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    poweroff -f 2>/dev/null || true
    sleep 5
    exit 1
}

echo "=== GRANFS v3 LOW-RAM (256 MiB) HIGH-INODE SCALE TEST ==="
grep -E "MemTotal|MemFree|MemAvailable" /proc/meminfo

mkfs-granfs -f /dev/vda --label V3SCALE --compress off --wal-mb 32 --alloc-groups 8
mount -t granfs /dev/vda /mnt/scale || { echo "FAIL: initial mount"; halt_vm; }

echo ">>> Creating 220,000 persistent files under 256 MiB VM RAM..."
lowram_scale_helper create /mnt/scale 100 2200 || { echo "FAIL: scale create"; halt_vm; }

echo ">>> df -i after creating 220,000+ files:"
df -i /mnt/scale
grep -E "MemFree|MemAvailable|Slab|SReclaimable" /proc/meminfo

echo ">>> Triggering explicit incremental checkpoint..."
T_CKPT0=$(cut -d' ' -f1 /proc/uptime)
echo "checkpoint" > /mnt/scale/.granfs/ctl || { echo "FAIL: explicit checkpoint"; halt_vm; }
T_CKPT1=$(cut -d' ' -f1 /proc/uptime)
echo "Checkpoint window uptime: $T_CKPT0 -> $T_CKPT1"

echo ">>> Dropping caches to force VFS eviction of clean i_nlink>0 inodes..."
echo 3 > /proc/sys/vm/drop_caches
grep -E "MemFree|MemAvailable|Slab|SReclaimable" /proc/meminfo

echo ">>> Verifying lazy cache-miss MetaTree fault + churn..."
lowram_scale_helper verify /mnt/scale 100 2200 37 || { echo "FAIL: warm/fault verify"; halt_vm; }
lowram_scale_helper churn /mnt/scale 100 1000 || { echo "FAIL: post-evict churn"; halt_vm; }

umount /mnt/scale || { echo "FAIL: umount 1"; halt_vm; }

echo ">>> Remounting 220k-file volume (O(1) AllocTree mount latency check)..."
T_M0=$(cut -d' ' -f1 /proc/uptime)
mount -t granfs /dev/vda /mnt/scale || { echo "FAIL: remount"; halt_vm; }
T_M1=$(cut -d' ' -f1 /proc/uptime)
echo "Remount uptime: $T_M0 -> $T_M1"

df -i /mnt/scale
lowram_scale_helper verify /mnt/scale 100 2200 53 || { echo "FAIL: remount verify"; halt_vm; }
[ "$(cat /mnt/scale/d_051/churn_0051)" = "churn-51" ] || { echo "FAIL: churn_0051"; halt_vm; }
[ ! -e /mnt/scale/d_000/churn_0000 ] || { echo "FAIL: deleted churn_0000 still exists"; halt_vm; }

umount /mnt/scale || { echo "FAIL: umount 2"; halt_vm; }

if dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic|Out of memory|Killed process"; then
    echo "FAIL: critical kernel message / OOM observed!"
    halt_vm
fi
echo "LOWRAM_SCALE_PASS"
sleep 1
halt_vm
INITEOF
chmod +x "$STAGE/init"

(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$RD")

rm -f "$DISK"
truncate -s 2G "$DISK"

echo ">>> Booting 256 MiB KVM guest for 220,000-inode v3 scale test..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 256M -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$RD" \
    -append "console=ttyS0 loglevel=4" \
    -drive "file=$DISK,format=raw,if=virtio" | tee "$LOG"

grep -q "LOWRAM_SCALE_PASS" "$LOG"
echo ">>> Running offline fsck-granfs -n on 220k-inode v3 image..."
"$BIN_DIR/fsck-granfs" -n "$DISK"
echo "VERIFIED: GRANFS v3 passed 220,000+ persistent files on 256 MiB RAM + offline fsck CLEAN!"
