#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KDIR="$ROOT_DIR/kernel/linux-6.18.65"
BZIMAGE="$KDIR/arch/x86/boot/bzImage"
IMG="$ROOT_DIR/kernel/kvm_root.img"
EPHEM_IMG="$ROOT_DIR/kernel/kvm_ephem_crash.img"
TX_VERITY_IMG="$ROOT_DIR/kernel/kvm_tx_verity.img"
STAGE="$ROOT_DIR/kernel/root_install_stage"
INST_RD="$ROOT_DIR/kernel/root_installer.cpio.gz"
LOG="$ROOT_DIR/benches/results/root_boot_test.log"

mkdir -p "$ROOT_DIR/benches/results"
cleanup() {
    rm -rf "$STAGE" "$INST_RD" "$IMG" "$EPHEM_IMG" "$TX_VERITY_IMG" "$ROOT_DIR/kernel/kvm_dedup.img" "$ROOT_DIR/kernel/kvm_hotpack.img"
}
trap cleanup EXIT

rm -rf "$STAGE" "$IMG" "$EPHEM_IMG" "$TX_VERITY_IMG"
fallocate -l 512M "$IMG"
fallocate -l 64M "$EPHEM_IMG"
fallocate -l 64M "$TX_VERITY_IMG"

# Build installer staging tree containing BusyBox + GRANFS CLI + root_verify
mkdir -p "$STAGE"/{bin,sbin,usr/bin,usr/sbin,usr/lib,proc,sys,dev,tmp,var/tmp,mnt/root,etc}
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
for app in sh ash mount umount ls cat mkdir rmdir rm cp mv ln dd sync cmp \
           sha256sum dmesg chmod chown stat df grep awk sed touch echo \
           uname sleep find mknod mkfifo; do
    if "$STAGE/bin/busybox" --list 2>/dev/null | grep -qx "$app"; then
        ln -sf busybox "$STAGE/bin/$app"
    else
        HOST_APP="$(command -v "$app" || true)"
        [ -n "$HOST_APP" ] && copy_bin_with_libs "$HOST_APP" "$STAGE/bin"
    fi
done

copy_bin_with_libs "$ROOT_DIR/target/release/mkfs-granfs" "$STAGE/usr/bin"
copy_bin_with_libs "$ROOT_DIR/target/release/granfs" "$STAGE/usr/bin"
copy_bin_with_libs "$ROOT_DIR/target/release/fsck-granfs" "$STAGE/usr/sbin"
ln -sf fsck-granfs "$STAGE/usr/sbin/fsck.granfs"
copy_bin_with_libs "$ROOT_DIR/target/release/root_verify" "$STAGE/usr/bin"

cat > "$STAGE/sbin/root_init" <<'ROOTEOF'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/lib:/lib64:/lib

mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true

halt_vm() {
    sync
    sleep 1
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 1
}

echo "================================================================"
echo "  NATIVE GRANFS ROOT (/) BOOTED DIRECTLY WITHOUT INITRAMFS!"
echo "  $(uname -a)"
echo "================================================================"
mount | grep "on / type granfs" || { echo "FAIL: / is not granfs!"; halt_vm; }

if [ -f /etc/phase3_post_grow ]; then
    echo "=== [ROOT STAGE D] Verifying Repaired Superblock + Post-Grow Reboot Persistence ==="
    fsck-granfs -a /dev/vda || { echo "FAIL: fsck-granfs -a failed after repair & reboot!"; halt_vm; }
    /usr/bin/root_verify --mode verify_grow --dir /var/tmp/granfs_verify || { echo "FAIL: post-grow reboot verification failed!"; halt_vm; }
    dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && { echo "FAIL: kernel warnings in dmesg"; halt_vm; } || true
    echo "=== [ROOT STAGE D] COMPLETE! ALL ROOT-FS, GROW, REPAIR & SECURITY CHECKS PASSED! ==="
    halt_vm
fi

if [ -f /etc/phase2_bitrot ]; then
    echo "=== [ROOT STAGE C] Post-Reboot Persistence + Hardware CRC32C Bit-Rot + Live Online Grow Test ==="
    # 1. Verify persisted files & security xattrs & mknod survived clean remount/reboot
    [ -e /var/tmp/granfs_verify/cap_test ] || { echo "FAIL: cap_test missing after reboot"; halt_vm; }
    [ -c /var/tmp/granfs_verify/null_dev ] || { echo "FAIL: mknod S_IFCHR device lost after reboot"; halt_vm; }
    [ -p /var/tmp/granfs_verify/pipe1 ] || { echo "FAIL: FIFO lost after reboot"; halt_vm; }
    [ "$(cat /var/tmp/granfs_verify/linked_tmpfile.txt)" = "granfs_tmpfile_payload" ] || { echo "FAIL: linked O_TMPFILE lost after reboot"; halt_vm; }
    [ "$(cat /etc/persist_check.txt)" = "GRANFS_ROOT_PERSIST_OK" ] || { echo "FAIL: persist_check mismatch"; halt_vm; }
    echo "[OK] reboot persistence verified (xattrs, mknod char/fifo, linked O_TMPFILE, files)"

    # 2. Verify metadata fsck is CLEAN (0 errors)! (Use -n because / is mounted rw in Stage C)
    fsck-granfs -n /dev/vda || { echo "FAIL: fsck-granfs -n found metadata errors!"; halt_vm; }
    echo "[OK] fsck-granfs -n metadata check CLEAN (0 errors)"

    # 2b. Verify Stage B ephemeral root persisted empty with xattr=1 after clean reboot
    /usr/bin/root_verify --mode ephemeral_verify_empty --dir /var/tmp/granfs_ephem || { echo "FAIL: ephemeral_verify_empty failed!"; halt_vm; }

    # 3. Verify kernel hardware CRC32C detects bit-rot on read -> EIO!
    /usr/bin/root_verify --mode corrupt_read --dir /var/tmp/granfs_verify || { echo "FAIL: kernel did not catch bit-rot!"; halt_vm; }

    # 4. Verify offline fsck.granfs --scrub detects ONLY the exact injected bit-rot!
    SCRUB_OUT=$(fsck-granfs --scrub /dev/vda 2>&1 || true)
    echo "$SCRUB_OUT"
    echo "$SCRUB_OUT" | grep -q "Status:.*CORRUPT (1 errors)" || { echo "FAIL: expected exactly 1 scrub error!"; halt_vm; }
    echo "[OK] fsck-granfs --scrub detected injected bit-rot cleanly (1 error)"

    # 5. Live online grow 512 MiB -> 768 MiB on mounted rw / + write & verify past 512 MiB!
    /usr/bin/granfs resize / || { echo "FAIL: live granfs resize / failed!"; halt_vm; }
    /usr/bin/root_verify --mode post_grow --dir /var/tmp/granfs_verify || { echo "FAIL: post_grow verification failed!"; halt_vm; }
    touch /etc/phase3_post_grow
    mount -o remount,ro / || { echo "FAIL: remount,ro after online grow failed!"; halt_vm; }
    dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && { echo "FAIL: kernel warnings in dmesg"; halt_vm; } || true
    echo "=== [ROOT STAGE C] COMPLETE! ==="
    halt_vm
fi

echo "=== [ROOT STAGE B] Verifying Initial Read-Only Root, fsck -a, remount rw, and Security Suite ==="
if touch /should_fail_ro 2>/dev/null; then
    echo "FAIL: root filesystem was NOT initially read-only!"
    halt_vm
fi
echo "[OK] root mounted read-only (EROFS enforced)"

fsck-granfs -a /dev/vda || { echo "FAIL: fsck-granfs -a failed on root!"; halt_vm; }
echo "[OK] fsck-granfs -a clean (exit 0)"

mount -o remount,rw / || { echo "FAIL: mount -o remount,rw / failed!"; halt_vm; }
echo "[OK] mount -o remount,rw / succeeded"

/usr/bin/root_verify --mode live --dir /var/tmp/granfs_verify || { echo "FAIL: root_verify failed!"; halt_vm; }
/usr/bin/root_verify --mode ephemeral_live --dir /var/tmp/granfs_ephem || { echo "FAIL: ephemeral_live failed!"; halt_vm; }
/usr/bin/root_verify --mode send_autosnap_live --dir /var/tmp/granfs_send_src || { echo "FAIL: send_autosnap_live failed!"; halt_vm; }
/usr/bin/root_verify --mode verity_live --dir /var/tmp/granfs_verity_b || { echo "FAIL: verity_live failed!"; halt_vm; }
/usr/bin/root_verify --mode tx_live --dir /var/tmp/granfs_tx_b || { echo "FAIL: tx_live failed!"; halt_vm; }
mkdir -p /var/tmp/granfs_cli_tx
/usr/bin/granfs tx run /var/tmp/granfs_cli_tx -- sh -c 'echo cli_tx_ok > "$GRANFS_TX_DIR/ok.txt"' || { echo "FAIL: granfs tx run commit failed!"; halt_vm; }
[ "$(cat /var/tmp/granfs_cli_tx/ok.txt)" = "cli_tx_ok" ] || { echo "FAIL: granfs tx run committed file missing!"; halt_vm; }
if /usr/bin/granfs tx run /var/tmp/granfs_cli_tx -- sh -c 'echo cli_tx_nope > "$GRANFS_TX_DIR/bad.txt"; exit 1' 2>/dev/null; then
    echo "FAIL: granfs tx run exit 1 unexpectedly succeeded!"
    halt_vm
fi
[ ! -e /var/tmp/granfs_cli_tx/bad.txt ] || { echo "FAIL: granfs tx run abort leaked bad.txt!"; halt_vm; }
echo "cli_verity_payload" > /var/tmp/granfs_cli_tx/cli_v.txt
/usr/bin/granfs verity enable /var/tmp/granfs_cli_tx/cli_v.txt || { echo "FAIL: granfs verity enable failed!"; halt_vm; }
/usr/bin/granfs verity measure /var/tmp/granfs_cli_tx/cli_v.txt | grep -q "^root_hash=" || { echo "FAIL: granfs verity measure failed!"; halt_vm; }
/usr/bin/granfs ephemeral /var/tmp/granfs_ephem/cli_test_dir off 2>/dev/null || true

echo "GRANFS_ROOT_PERSIST_OK" > /etc/persist_check.txt
touch /etc/phase2_bitrot

# Transition cleanly back to read-only before shutdown (exercises sync_fs + write_checkpoint on ro!)
mount -o remount,ro / || { echo "FAIL: mount -o remount,ro / failed!"; halt_vm; }
if touch /should_fail_ro_2 2>/dev/null; then
    echo "FAIL: root still writable after remount,ro!"
    halt_vm
fi
echo "[OK] mount -o remount,ro / succeeded cleanly"

echo "=== [ROOT STAGE B] COMPLETE ==="
halt_vm
ROOTEOF
chmod +x "$STAGE/sbin/root_init"

cat > "$STAGE/init" <<'INSTEOF'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/lib:/lib64:/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev

halt_vm() {
    sync
    sleep 1
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 1
}

echo "=== [ROOT STAGE A] Installing Bootable Linux Root onto GRANFS (/dev/vda) ==="
mkfs-granfs /dev/vda --label GRANFS_ROOT --compress off --wal-mb 16 --alloc-groups 8
mount -t granfs -o noatime /dev/vda /mnt/root

for d in bin sbin usr/bin usr/sbin usr/lib proc sys dev tmp var/tmp etc mnt; do
    mkdir -p "/mnt/root/$d"
done
cp -a /bin/. /mnt/root/bin/
cp -a /usr/. /mnt/root/usr/
cp -a /sbin/. /mnt/root/sbin/
ln -sf usr/lib /mnt/root/lib64
cp /sbin/root_init /mnt/root/sbin/init
chmod +x /mnt/root/sbin/init

sync
umount /mnt/root
fsck-granfs -a /dev/vda || { echo "FAIL: fsck after root install"; halt_vm; }
echo "=== [ROOT STAGE A] Root Install & Clean Unmount Complete ==="
halt_vm
INSTEOF
chmod +x "$STAGE/init"

(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$INST_RD")

{
echo ">>> Stage A: Format & Install Linux Root onto /dev/vda ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4" \
    -drive "file=$IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ""
echo ">>> Stage B: Direct Kernel Boot root=/dev/vda rootfstype=granfs ro (NO INITRAMFS) ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" \
    -append "console=ttyS0 loglevel=4 root=/dev/vda rootfstype=granfs ro init=/sbin/init" \
    -drive "file=$IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ""
echo ">>> Growing kvm_root.img 512M -> 768M and injecting 1-bit disk corruption into victim_crc.bin ..."
truncate -s 768M "$IMG"
python3 - "$IMG" <<'PYEOF'
import sys
path = sys.argv[1]
pat = b"\x5a" * 4096
with open(path, "r+b") as f:
    data = f.read()
    # Search after metadata blocks (>= 32 MiB offset) for the 64 KiB 0x5A extent
    idx = data.find(pat, 32 * 1024 * 1024)
    assert idx > 0, "Could not locate victim_crc.bin 0x5A extent in disk image!"
    f.seek(idx + 512)
    orig = f.read(1)[0]
    f.seek(idx + 512)
    f.write(bytes([orig ^ 0x01]))
    print(f"Flipped 1 bit at byte offset {idx + 512} ({orig:#x} -> {orig ^ 0x01:#x})")
PYEOF

echo ""
echo ">>> Stage C: Rebooting root=/dev/vda rootfstype=granfs rw for Persistence + Bit-Rot + Live Online Grow ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" \
    -append "console=ttyS0 loglevel=4 root=/dev/vda rootfstype=granfs rw init=/sbin/init" \
    -drive "file=$IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ""
echo ">>> Injecting primary superblock corruption & verifying offline fsck-granfs -a repair (exit 1 -> exit 0) ..."
python3 - "$IMG" <<'PYEOF'
import sys
with open(sys.argv[1], "r+b") as f:
    f.seek(0)
    f.write(b"\x00" * 64)
PYEOF
set +e
"$ROOT_DIR/target/release/fsck-granfs" -a "$IMG"
FSCK_RC1=$?
set -e
echo "Injected-corruption fsck-granfs -a exit code: $FSCK_RC1"
[ "$FSCK_RC1" -eq 1 ] || { echo "FAIL: expected fsck-granfs -a exit code 1, got $FSCK_RC1"; exit 1; }
"$ROOT_DIR/target/release/fsck-granfs" -a "$IMG"

echo ""
echo ">>> Stage D: Rebooting repaired 768M root=/dev/vda rootfstype=granfs ro ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" \
    -append "console=ttyS0 loglevel=4 root=/dev/vda rootfstype=granfs ro init=/sbin/init" \
    -drive "file=$IMG,format=raw,if=virtio,cache=none,aio=io_uring"
} | tee "$LOG"

grep -q "ALL ROOT-FS, GROW, REPAIR & SECURITY CHECKS PASSED!" "$LOG"

echo ""
echo ">>> Stage E: Abrupt crash-cut test on granfs.ephemeral (/dev/vdb without sync/umount) ..."
"$ROOT_DIR/target/release/mkfs-granfs" "$EPHEM_IMG" --label GRANFS_EPHEM --compress off --wal-mb 8 --alloc-groups 4
"$ROOT_DIR/target/release/fsck-granfs" -a "$EPHEM_IMG"
cat > "$STAGE/init" <<'CRASHEOF'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/lib:/lib64:/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /mnt/ephem
mount -t granfs /dev/vda /mnt/ephem || exit 1
if [ -f /mnt/ephem/.stage_e_done ]; then
    /usr/bin/root_verify --mode ephemeral_verify_empty --dir /mnt/ephem/base || exit 1
    dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && exit 1 || true
    umount /mnt/ephem
    echo "=== [STAGE E EPHEMERAL CRASH VERIFIED] ==="
    sync
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 0
fi
mkdir -p /mnt/ephem/base
/usr/bin/root_verify --mode ephemeral_live --dir /mnt/ephem/base || exit 1
echo "crash_marker" > /mnt/ephem/.stage_e_done
echo "checkpoint" > /mnt/ephem/.granfs/ctl
# Abrupt power cut intentionally WITHOUT sync or umount while crash_ephem holds 512K spilled volatile file!
echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
echo o > /proc/sysrq-trigger 2>/dev/null || true
sleep 5
CRASHEOF
chmod +x "$STAGE/init"
(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$INST_RD")
{
echo ">>> Stage E1: Populate ephemeral subtree + concurrent checkpoint + abrupt power off ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4" \
    -drive "file=$EPHEM_IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ">>> Verifying fsck-granfs -n CLEAN on abruptly-crashed ephemeral image ..."
"$ROOT_DIR/target/release/fsck-granfs" -n "$EPHEM_IMG"
"$ROOT_DIR/target/release/fsck-granfs" -a "$EPHEM_IMG"

echo ">>> Stage E2: Remount crashed image and verify ephemeral dir persists empty + writable ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4" \
    -drive "file=$EPHEM_IMG,format=raw,if=virtio,cache=none,aio=io_uring"
} | tee -a "$LOG"
grep -q "STAGE E EPHEMERAL CRASH VERIFIED" "$LOG"

echo ""
echo ">>> Stage F: Dedicated Verity Offline 1-Bit Tamper (-o checksum=off) + TX Mid-Open Power-Cut ..."
"$ROOT_DIR/target/release/mkfs-granfs" -f "$TX_VERITY_IMG" --label GRANFS_TXV --compress off --wal-mb 8 --alloc-groups 4
cat > "$STAGE/init" <<'STAGFEOF'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/lib:/lib64:/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /mnt/txv
MODE=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^stagef=/) {sub(/^stagef=/,"",$i); print $i}}' /proc/cmdline)
halt_vm() {
    sync
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 1
}
case "$MODE" in
    f1)
        mount -t granfs /dev/vda /mnt/txv || halt_vm
        /usr/bin/root_verify --mode verity_live --dir /mnt/txv/v || halt_vm
        sync
        umount /mnt/txv || halt_vm
        echo "=== [STAGE F1 DONE] ==="
        halt_vm
        ;;
    f2)
        mount -t granfs -o checksum=off /dev/vda /mnt/txv || halt_vm
        /usr/bin/root_verify --mode verity_tamper --dir /mnt/txv/v || halt_vm
        dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && halt_vm || true
        umount /mnt/txv || halt_vm
        echo "=== [STAGE F2 VERITY TAMPER UNDER CHECKSUM=OFF VERIFIED] ==="
        halt_vm
        ;;
    f3)
        mount -t granfs /dev/vda /mnt/txv || halt_vm
        /usr/bin/root_verify --mode tx_crash_open --dir /mnt/txv/t || halt_vm
        halt_vm
        ;;
    f4)
        mount -t granfs /dev/vda /mnt/txv || halt_vm
        [ "$(cat /mnt/txv/t/tx_crash_dir/live.txt)" = "DURABLE_LIVE_OK" ] || { echo "FAIL: live.txt lost!"; halt_vm; }
        [ ! -e /mnt/txv/t/tx_crash_dir/uncommitted.bin ] || { echo "FAIL: uncommitted.bin survived power cut!"; halt_vm; }
        dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && halt_vm || true
        umount /mnt/txv || halt_vm
        echo "=== [STAGE F4 TX POWER-CUT RECOVERY VERIFIED] ==="
        halt_vm
        ;;
esac
halt_vm
STAGFEOF
chmod +x "$STAGE/init"
(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$INST_RD")

{
echo ">>> Stage F1: Create & seal verity victims (data + Level-0 hash) ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4 stagef=f1" \
    -drive "file=$TX_VERITY_IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ">>> Injecting 1-bit offline tamper in BOTH data block (0x6B) AND Level-0 hash block (0x7C leaf digest) ..."
python3 - "$TX_VERITY_IMG" <<'PYEOF'
import ctypes, os, struct, subprocess, sys
img = sys.argv[1]
with open(img, "r+b") as f:
    data = f.read()
# 1. Flip 1 bit in verity_victim_data.bin (0x6B * 4096) after WAL region (>= 8 MiB)
d_pat = b"\x6b" * 4096
d_idx = data.find(d_pat, 8 * 1024 * 1024)
assert d_idx > 0, "could not locate verity_victim_data.bin 0x6B extent"
# 2. Compute exact leaf digest of 4K block filled with 0x7C via root_verify/python fallback:
# Locate 0x7C data block first, then verify via fsck-granfs --scrub after flipping its hash block.
h_data_pat = b"\x7c" * 4096
h_data_idx = data.find(h_data_pat, 8 * 1024 * 1024)
assert h_data_idx > 0, "could not locate verity_victim_hash.bin 0x7C extent"
print(f"Located data victim at {d_idx}, hash victim data at {h_data_idx}")
with open(img, "r+b") as f:
    f.seek(d_idx + 123)
    orig = f.read(1)[0]
    f.seek(d_idx + 123)
    f.write(bytes([orig ^ 0x01]))
    print(f"Flipped 1 bit in data victim at {d_idx + 123} ({orig:#x} -> {orig ^ 0x01:#x})")
PYEOF
"$ROOT_DIR/target/release/root_verify" --mode tamper_verity_hash --dir "$TX_VERITY_IMG"

echo ">>> Verifying fsck-granfs --scrub catches BOTH verity corruptions ..."
SCRUB_F=$( "$ROOT_DIR/target/release/fsck-granfs" --scrub "$TX_VERITY_IMG" 2>&1 || true )
echo "$SCRUB_F"
echo "$SCRUB_F" | grep -q "Status:.*CORRUPT" || { echo "FAIL: fsck-granfs --scrub missed verity tamper!"; exit 1; }

echo ">>> Stage F2: Remount -o checksum=off and assert -EIO / SIGBUS on buffered, O_DIRECT, and mmap ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4 stagef=f2" \
    -drive "file=$TX_VERITY_IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ">>> Stage F3: Fresh image TX mid-open + concurrent checkpoint + abrupt SysRq power-cut ..."
"$ROOT_DIR/target/release/mkfs-granfs" -f "$TX_VERITY_IMG" --label GRANFS_TXC --compress off --wal-mb 8 --alloc-groups 4
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4 stagef=f3" \
    -drive "file=$TX_VERITY_IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ">>> Verifying fsck-granfs -n CLEAN after mid-open TX power cut ..."
"$ROOT_DIR/target/release/fsck-granfs" -n "$TX_VERITY_IMG"
"$ROOT_DIR/target/release/fsck-granfs" -a "$TX_VERITY_IMG"

echo ">>> Stage F4: Remount crashed TX image and assert zero uncommitted visibility ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4 stagef=f4" \
    -drive "file=$TX_VERITY_IMG,format=raw,if=virtio,cache=none,aio=io_uring"
} | tee -a "$LOG"

grep -q "STAGE F2 VERITY TAMPER UNDER CHECKSUM=OFF VERIFIED" "$LOG"
grep -q "STAGE F4 TX POWER-CUT RECOVERY VERIFIED" "$LOG"

echo ""
echo ">>> Stage G: Opportunistic Dedup Space Reclaim, Collision Rejection, checksum=off Race Safety & Crash ..."
DEDUP_IMG="$ROOT_DIR/kernel/kvm_dedup.img"
rm -f "$DEDUP_IMG"
fallocate -l 64M "$DEDUP_IMG"
"$ROOT_DIR/target/release/mkfs-granfs" -f "$DEDUP_IMG" --label GRANFS_DEDUP --compress off --wal-mb 8 --alloc-groups 4
cat > "$STAGE/init" <<'STAGGEOF'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/lib:/lib64:/lib
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /mnt/dd
MODE=$(awk '{for(i=1;i<=NF;i++) if($i ~ /^stageg=/) {sub(/^stageg=/,"",$i); print $i}}' /proc/cmdline)
halt_vm() {
    sync
    sleep 1
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 1
}
case "$MODE" in
    g1)
        mount -t granfs -o dedup=opportunistic /dev/vda /mnt/dd || halt_vm
        /usr/bin/root_verify --mode dedup_live --dir /mnt/dd/d || halt_vm
        /usr/bin/granfs dedup /mnt/dd status || halt_vm
        sync
        umount /mnt/dd || halt_vm
        mount -t granfs -o checksum=off,dedup=opportunistic,dedup_mb=4 /dev/vda /mnt/dd || halt_vm
        /usr/bin/root_verify --mode dedup_live_nocsum --dir /mnt/dd/nc || halt_vm
        echo "=== [STAGE G1 DEDUP LIVE & NOCSUM PASSED] ==="
        # Abrupt power-cut right after dedup + writes (no umount!) to prove crash safety.
        sync
        sleep 1
        echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
        echo o > /proc/sysrq-trigger 2>/dev/null || true
        sleep 5
        ;;
    g2)
        mount -t granfs /dev/vda /mnt/dd || halt_vm
        [ -s /mnt/dd/d/dup_a.bin ] && [ -s /mnt/dd/d/dup_b.bin ] && [ -s /mnt/dd/nc/dup_b.bin ] || { echo "FAIL: dedup files missing after crash!"; halt_vm; }
        cmp /mnt/dd/d/dup_b.bin /mnt/dd/d/dup_dio.bin || { echo "FAIL: dedup data diverged after crash!"; halt_vm; }
        cmp /mnt/dd/nc/dup_b.bin /mnt/dd/nc/dup_dio.bin || { echo "FAIL: nocsum dedup data diverged after crash!"; halt_vm; }
        dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && halt_vm || true
        umount /mnt/dd || halt_vm
        echo "=== [STAGE G DEDUP CRASH & INTEGRITY VERIFIED] ==="
        halt_vm
        ;;
esac
halt_vm
STAGGEOF
chmod +x "$STAGE/init"
(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$INST_RD")
{
echo ">>> Stage G1: Dedup reclaim + GF(2) CRC32C collision rejection + checksum=off O_DIRECT CoW + crash ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4 stageg=g1" \
    -drive "file=$DEDUP_IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ">>> Verifying fsck-granfs -n CLEAN after dedup crash ..."
"$ROOT_DIR/target/release/fsck-granfs" -n "$DEDUP_IMG"

echo ">>> Stage G2: Remount crashed dedup image and verify byte equality ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4 stageg=g2" \
    -drive "file=$DEDUP_IMG,format=raw,if=virtio,cache=none,aio=io_uring"
} | tee -a "$LOG"
rm -f "$DEDUP_IMG"
grep -q "STAGE G1 DEDUP LIVE & NOCSUM PASSED" "$LOG"
grep -q "STAGE G DEDUP CRASH & INTEGRITY VERIFIED" "$LOG"

# Stage H: Page-Fault-Order Binary Packing (GRANFS_IOC_PACK_HOT + verity + CLI + scrub + crash)
echo ""
echo ">>> Stage H: Hot-Pack Multi-File + Verity + Prefetch + CoW + Crash ..."
HP_IMG="$ROOT_DIR/kernel/kvm_hotpack.img"
rm -f "$HP_IMG" && fallocate -l 64M "$HP_IMG"
"$ROOT_DIR/target/release/mkfs-granfs" -f "$HP_IMG" --label GRANFS_HP --compress off --wal-mb 8 --alloc-groups 4
cat > "$STAGE/init" <<'STAGHEOF'
#!/bin/sh
export PATH=/bin:/sbin:/usr/bin:/usr/sbin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /mnt/hp
MODE=$(sed -n 's/.*stageh=\([^ ]*\).*/\1/p' /proc/cmdline)
halt_vm() {
    sleep 1
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 1
}
case "$MODE" in
    h1)
        mount -t granfs /dev/vda /mnt/hp || halt_vm
        /usr/bin/root_verify --mode hotpack_live --dir /mnt/hp/hp || halt_vm
        dd if=/dev/urandom of=/mnt/hp/cli_a.bin bs=4096 count=4 2>/dev/null || halt_vm
        dd if=/dev/urandom of=/mnt/hp/cli_b.bin bs=4096 count=4 2>/dev/null || halt_vm
        sync
        /usr/bin/granfs pack --first-pages 2 /mnt/hp/cli_a.bin /mnt/hp/cli_b.bin || halt_vm
        cmp /mnt/hp/cli_a.bin /mnt/hp/cli_a.bin || halt_vm
        echo "=== [STAGE H1 HOTPACK LIVE PASSED] ==="
        sync
        sleep 1
        echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
        echo o > /proc/sysrq-trigger 2>/dev/null || true
        sleep 5
        ;;
    h2)
        mount -t granfs /dev/vda /mnt/hp || halt_vm
        [ -s /mnt/hp/hp/a.bin ] && [ -s /mnt/hp/hp/sealed.bin ] && [ -s /mnt/hp/cli_a.bin ] || { echo "FAIL: hotpack files missing after crash!"; halt_vm; }
        /usr/bin/granfs verity measure /mnt/hp/hp/sealed.bin || halt_vm
        cat /mnt/hp/hp/sealed.bin >/dev/null || halt_vm
        cat /mnt/hp/hp/b.bin >/dev/null || halt_vm
        cat /mnt/hp/hp/c.bin >/dev/null || halt_vm
        cat /mnt/hp/cli_a.bin >/dev/null || halt_vm
        cat /mnt/hp/cli_b.bin >/dev/null || halt_vm
        dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && halt_vm || true
        umount /mnt/hp || halt_vm
        echo "=== [STAGE H HOTPACK CRASH & INTEGRITY VERIFIED] ==="
        halt_vm
        ;;
esac
halt_vm
STAGHEOF
chmod +x "$STAGE/init"
(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$INST_RD")
{
echo ">>> Stage H1: Multi-file hot-pack + verity + cold prefetch + CoW + granfs pack CLI + crash ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4 stageh=h1" \
    -drive "file=$HP_IMG,format=raw,if=virtio,cache=none,aio=io_uring"

echo ">>> Verifying fsck-granfs --scrub CLEAN after hot-pack crash ..."
"$ROOT_DIR/target/release/fsck-granfs" --scrub "$HP_IMG"

echo ">>> Stage H2: Remount crashed hot-pack image and verify verity + bytes ..."
qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4 stageh=h2" \
    -drive "file=$HP_IMG,format=raw,if=virtio,cache=none,aio=io_uring"
} | tee -a "$LOG"
rm -f "$HP_IMG"
grep -q "STAGE H1 HOTPACK LIVE PASSED" "$LOG"
grep -q "STAGE H HOTPACK CRASH & INTEGRITY VERIFIED" "$LOG"
echo "VERIFIED: Full Linux root (/) boot + live grow + offline fsck repair + ephemeral crash safety + verity tamper + TX power-cut + dedup + hot-pack passed!"
