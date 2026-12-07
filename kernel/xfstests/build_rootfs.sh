#!/usr/bin/env bash
# One-time unprivileged builder for the cached Void Linux x86_64 ext4 KVM rootfs
# with upstream xfstests-dev compiled from source + GNU/DM/ACL/XFS test tools.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
XFT_DIR="$ROOT_DIR/kernel/xfstests"
KDIR="$ROOT_DIR/kernel/linux-6.18.65"
BZIMAGE="$KDIR/arch/x86/boot/bzImage"
ROOTFS="$XFT_DIR/rootfs.ext4"
STAGE="$XFT_DIR/stage"
INST_RD="$XFT_DIR/installer.cpio.gz"
VOID_TARBALL="$XFT_DIR/void-rootfs.tar.xz"
BUILD_LOG="$ROOT_DIR/benches/results/xfstests_rootfs_build.log"
mkdir -p "$ROOT_DIR/benches/results"

XFSTESTS_REPO="${XFSTESTS_REPO:-https://git.kernel.org/pub/scm/fs/xfs/xfstests-dev.git}"
XFSTESTS_REV="${XFSTESTS_REV:-}"
if [ -z "$XFSTESTS_REV" ] && [ -f "$XFT_DIR/xfstests.rev" ]; then
    XFSTESTS_REV="$(tr -d '[:space:]' < "$XFT_DIR/xfstests.rev")"
fi
ROOTFS_SIZE_GB="${ROOTFS_SIZE_GB:-4}"

if [ ! -f "$BZIMAGE" ]; then
    echo "FATAL: $BZIMAGE not found. Build the kernel first." >&2
    exit 1
fi

cleanup() {
    rm -rf "$STAGE" "$INST_RD" "$XFT_DIR/provision_guest.sh" "$XFT_DIR/provision.env"
}
trap cleanup EXIT

# 1. Download official Void Linux x86_64 glibc ROOTFS tarball (cached locally)
if [ ! -f "$VOID_TARBALL" ]; then
    echo ">>> Fetching latest Void Linux x86_64 ROOTFS filename..."
    INDEX_URL="https://repo-default.voidlinux.org/live/current/"
    TAR_NAME="$(curl -fsSL "$INDEX_URL" | grep -oE 'void-x86_64-ROOTFS-[0-9]+\.tar\.xz' | sort -u | tail -n 1)"
    if [ -z "$TAR_NAME" ]; then
        echo "FATAL: Could not discover Void x86_64 ROOTFS tarball from $INDEX_URL" >&2
        exit 1
    fi
    echo ">>> Downloading $INDEX_URL$TAR_NAME ..."
    curl -fL --retry 3 "${INDEX_URL}${TAR_NAME}" -o "${VOID_TARBALL}.part"
    mv "${VOID_TARBALL}.part" "$VOID_TARBALL"
fi

# 2. Create fresh sparse ext4 rootfs image
rm -f "$ROOTFS"
truncate -s "${ROOTFS_SIZE_GB}G" "$ROOTFS"

# 3. Build minimal BusyBox installer initramfs (runs as real UID 0 inside KVM)
rm -rf "$STAGE"
mkdir -p "$STAGE"/{bin,sbin,usr/bin,usr/sbin,usr/lib,proc,sys,dev,tmp,mnt/host,mnt/root}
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
for app in sh ash mount umount ls cat mkdir rmdir rm cp mv ln dd sync \
           chmod chown chroot tar xz unxz ip ifconfig route grep awk sed \
           echo printf sleep touch uname; do
    if "$STAGE/bin/busybox" --list 2>/dev/null | grep -qx "$app"; then
        ln -sf busybox "$STAGE/bin/$app"
    else
        HOST_APP="$(command -v "$app" || true)"
        [ -n "$HOST_APP" ] && copy_bin_with_libs "$HOST_APP" "$STAGE/bin"
    fi
done
copy_bin_with_libs "$(command -v mkfs.ext4)" "$STAGE/usr/sbin"

cat > "$XFT_DIR/provision.env" <<EOF
XFSTESTS_REPO="$XFSTESTS_REPO"
XFSTESTS_REV="$XFSTESTS_REV"
EOF

# Create guest provisioning script (single-quoted heredoc so zero host expansion occurs!)
cat > "$XFT_DIR/provision_guest.sh" <<'PROVISION_EOF'
#!/bin/bash
set -euo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
source /mnt/host/provision.env

echo "=== [PROVISION] Updating xbps & base packages, then installing xfstests dependencies ==="
mkdir -p /mnt/host/xbps_cache
xbps-install -c /mnt/host/xbps_cache -Suy xbps || true
xbps-install -c /mnt/host/xbps_cache -Suy
xbps-install -c /mnt/host/xbps_cache -Sy \
    bash coreutils util-linux diffutils findutils grep gawk sed perl bc file \
    psmisc procps-ng e2fsprogs-devel xfsprogs xfsprogs-devel \
    lvm2 acl acl-progs acl-devel attr attr-progs attr-devel fio \
    git gcc make autoconf automake libtool patch pkg-config linux-headers \
    libaio-devel liburing-devel inih-devel libuuid-devel openssl-devel \
    gdbm-devel libcap-devel python3 gzip xz which

echo "=== [PROVISION] Creating xfstests QA users & mountpoints ==="
groupadd -f fsgqa
id fsgqa >/dev/null 2>&1 || useradd -m -g fsgqa fsgqa
id fsgqa2 >/dev/null 2>&1 || useradd -m -g fsgqa fsgqa2
if ! id 123456-fsgqa >/dev/null 2>&1; then
    useradd --badname -m -g fsgqa 123456-fsgqa 2>/dev/null || {
        F_GID="$(getent group fsgqa | cut -d: -f3)"
        echo "123456-fsgqa:x:1099:${F_GID}::/home/123456-fsgqa:/bin/bash" >> /etc/passwd
        echo "123456-fsgqa:!:19000:0:99999:7:::" >> /etc/shadow
        mkdir -p /home/123456-fsgqa
        chown 1099:"${F_GID}" /home/123456-fsgqa
    }
fi
groupadd -f daemon
id daemon >/dev/null 2>&1 || useradd -r -g daemon daemon
mkdir -p /mnt/test /mnt/scratch /mnt/host /usr/local/bin /usr/local/sbin

echo "=== [PROVISION] Cloning and building xfstests-dev ==="
rm -rf /opt/xfstests
git clone --depth 50 "$XFSTESTS_REPO" /opt/xfstests
cd /opt/xfstests
if [ -n "$XFSTESTS_REV" ]; then
    git fetch --depth 50 origin "$XFSTESTS_REV" || true
    git checkout "$XFSTESTS_REV"
fi
REV="$(git rev-parse HEAD)"
echo "$REV" > /mnt/host/xfstests.rev
echo "Pinned xfstests-dev commit: $REV"

# Apply existing granfs.patch if present, otherwise generate it cleanly against common/rc
if [ -f /mnt/host/granfs.patch ] && patch -p1 --dry-run -s < /mnt/host/granfs.patch >/dev/null 2>&1; then
    echo ">>> Applying existing /mnt/host/granfs.patch ..."
    patch -p1 < /mnt/host/granfs.patch
else
    echo ">>> Wiring granfs into common/rc and exporting /mnt/host/granfs.patch ..."
    python3 - /opt/xfstests/common/rc <<'PYEOF'
import sys, re

path = sys.argv[1]
with open(path, "r") as f:
    src = f.read()

def inject_after_case(func_names, snippet, required=True):
    global src
    if isinstance(func_names, str):
        func_names = [func_names]
    for func_name in func_names:
        m_fn = re.search(rf'^{func_name}\(\)\s*\n\{{', src, re.M)
        if not m_fn:
            continue
        start = m_fn.start()
        m_end = re.search(r'^\}', src[start:], re.M)
        end = start + m_end.end()
        body = src[start:end]
        if "granfs)" in body or '"granfs")' in body:
            return
        m_case = re.search(r'^[ \t]*case[ \t]+["\']?\$FSTYP["\']?[ \t]+in[ \t]*\n', body, re.M)
        if m_case:
            pos = start + m_case.end()
            src = src[:pos] + snippet + src[pos:]
            return
    if required:
        raise RuntimeError(f"case $FSTYP in not found in {func_names}")

inject_after_case(
    "_test_mkfs",
    '    granfs)\n\t$MKFS_GRANFS_PROG $MKFS_OPTIONS $* $TEST_DEV\n\t;;\n',
)

inject_after_case(
    ["_scratch_mkfs", "_try_scratch_mkfs"],
    '    granfs)\n\t$MKFS_GRANFS_PROG $MKFS_OPTIONS $* $SCRATCH_DEV\n\t;;\n',
)

inject_after_case(
    ["_try_scratch_mkfs_sized", "_scratch_mkfs_sized"],
    '    granfs)\n\tlocal bs=${blocksize:-4096}\n\t[ "$bs" -ne 4096 ] && _notrun "granfs only supports 4096-byte blocks"\n\tlocal gblks=$((fssize / bs))\n\t$MKFS_GRANFS_PROG $MKFS_OPTIONS -b $bs --max-blocks $gblks $SCRATCH_DEV\n\t;;\n',
)

inject_after_case(
    "_check_test_fs",
    '    granfs)\n\t_check_generic_filesystem $TEST_DEV\n\t;;\n',
)

inject_after_case(
    "_check_scratch_fs",
    '    granfs)\n\t_check_generic_filesystem $device\n\t;;\n',
)

inject_after_case(
    "_supports_filetype",
    '\tgranfs)\n\t\techo 1\n\t\t;;\n',
    required=False,
)

with open(path, "w") as f:
    f.write(src)
PYEOF
    git diff common/rc > /mnt/host/granfs.patch
fi

make -j"$(nproc)"

for bin in ltp/fsstress ltp/fsx src/godown src/fssum; do
    if [ ! -x "/opt/xfstests/$bin" ]; then
        echo "FATAL: Expected xfstests binary missing: $bin" >&2
        exit 1
    fi
done

echo "=== [PROVISION] Installing /sbin/xfstests_init ==="
cat > /sbin/xfstests_init <<'INIT_EOF'
#!/bin/bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LC_ALL=C

mount -t proc proc /proc 2>/dev/null || true
mount -t sysfs sysfs /sys 2>/dev/null || true
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/pts /dev/shm /run /tmp /mnt/host /mnt/test /mnt/scratch
ip link set lo up 2>/dev/null || true
mount -t devpts devpts /dev/pts 2>/dev/null || true
mount -t tmpfs tmpfs /tmp 2>/dev/null || true
mount -t tmpfs tmpfs /run 2>/dev/null || true

halt_vm() {
    local code="${1:-0}"
    echo "XFSTESTS_VM_EXIT_CODE=$code"
    sync
    sleep 1
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit "$code"
}

# Start udevd so dmsetup/dm-flakey udev cookies and /dev/mapper nodes work reliably
if [ -x /usr/bin/udevd ]; then
    /usr/bin/udevd --daemon
    udevadm trigger --action=add 2>/dev/null || true
    udevadm settle --timeout=5 2>/dev/null || true
fi

# Mount host 9p shares
mount -t 9p -o trans=virtio,version=9p2000.L,msize=1048576 hostxft /mnt/host || {
    echo "FATAL: failed to mount 9p hostxft share"
    halt_vm 1
}
mkdir -p /mnt/host/results /mnt/bin
mount -t 9p -o trans=virtio,version=9p2000.L,msize=1048576,ro hostbin /mnt/bin || {
    echo "FATAL: failed to mount 9p hostbin share"
    halt_vm 1
}

# Refresh GRANFS CLI binaries from host (NEVER install mount.granfs FUSE helper!)
rm -f /sbin/mount.granfs /usr/sbin/mount.granfs /usr/local/sbin/mount.granfs
cp -f /mnt/bin/mkfs-granfs /usr/local/bin/mkfs-granfs
cp -f /mnt/bin/fsck-granfs /usr/local/sbin/fsck.granfs
ln -sf /usr/local/sbin/fsck.granfs /usr/local/bin/fsck-granfs
cp -f /mnt/host/mkfs.granfs /usr/local/sbin/mkfs.granfs
chmod +x /usr/local/bin/mkfs-granfs /usr/local/sbin/fsck.granfs /usr/local/sbin/mkfs.granfs

# Sync local.config from host
cp -f /mnt/host/local.config /opt/xfstests/local.config

# Verify kernel granfs & dm targets
grep -qw granfs /proc/filesystems || { echo "FATAL: granfs not in /proc/filesystems"; halt_vm 1; }
echo "=== Kernel: $(uname -a) ==="
echo "=== DM targets: $(dmsetup targets 2>/dev/null | tr '\n' ' ') ==="

# Format fresh TEST_DEV (/dev/vdb) with GRANFS before running ./check
mkfs.granfs -f -q --compress off --wal-mb 32 --alloc-groups 8 /dev/vdb || {
    echo "FATAL: mkfs.granfs on /dev/vdb failed"
    halt_vm 1
}

if [ ! -f /mnt/host/run_args.sh ]; then
    echo "FATAL: /mnt/host/run_args.sh missing"
    halt_vm 1
fi

cd /opt/xfstests
dmesg -C || true

set +e
bash /mnt/host/run_args.sh
RC=$?
set -e

dmesg > /mnt/host/results/guest_dmesg.log 2>&1 || true
echo "=== DMESG CRITICAL CHECK ==="
if grep -iE 'BUG:|Oops:|WARNING:|Call Trace:|possible recursive locking|circular locking|inconsistent lock state|sleeping function called from invalid context|Kernel panic|KASAN:|UBSAN:' /mnt/host/results/guest_dmesg.log; then
    echo "DMESG_CRITICAL_FOUND=1"
else
    echo "DMESG_CRITICAL_FOUND=0"
fi

halt_vm "$RC"
INIT_EOF
chmod +x /sbin/xfstests_init
rm -rf /var/cache/xbps/*
echo "=== [PROVISION] COMPLETE! ==="
PROVISION_EOF
chmod +x "$XFT_DIR/provision_guest.sh"

cat > "$STAGE/init" <<'INST_EOF'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/usr/lib:/lib64:/lib

mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev
mkdir -p /mnt/host /mnt/root

halt_vm() {
    sync
    sleep 1
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 1
}

echo "=== [ROOTFS BUILDER] Mounting host 9p share and formatting /dev/vda ==="
mount -t 9p -o trans=virtio,version=9p2000.L,msize=1048576 hostxft /mnt/host || { echo "FAIL: 9p mount"; halt_vm; }
mkfs.ext4 -F -q /dev/vda || { echo "FAIL: mkfs.ext4"; halt_vm; }
mount -t ext4 /dev/vda /mnt/root || { echo "FAIL: mount ext4"; halt_vm; }

echo "=== [ROOTFS BUILDER] Extracting Void Linux x86_64 ROOTFS onto /dev/vda ==="
unxz -c /mnt/host/void-rootfs.tar.xz | tar -xpf - -C /mnt/root || { echo "FAIL: tar extract"; halt_vm; }

mount --bind /proc /mnt/root/proc
mount --bind /sys /mnt/root/sys
mount --bind /dev /mnt/root/dev
mkdir -p /mnt/root/dev/shm /mnt/root/mnt/host
mount -t tmpfs tmpfs /mnt/root/dev/shm
mount --bind /mnt/host /mnt/root/mnt/host

# Configure QEMU SLIRP networking (10.0.2.15/24, gw 10.0.2.2, dns 10.0.2.3)
ip link set lo up || true
ip link set eth0 up || true
ip addr add 10.0.2.15/24 dev eth0 || true
ip route add default via 10.0.2.2 || true
printf 'nameserver 10.0.2.3\n' > /mnt/root/etc/resolv.conf

echo "=== [ROOTFS BUILDER] Running chroot provisioning ==="
if chroot /mnt/root /bin/bash /mnt/host/provision_guest.sh; then
    echo "ROOTFS_BUILD_STATUS=OK"
else
    echo "ROOTFS_BUILD_STATUS=FAIL"
fi

umount /mnt/root/mnt/host || true
umount /mnt/root/dev/shm || true
umount /mnt/root/dev || true
umount /mnt/root/sys || true
umount /mnt/root/proc || true
sync
umount /mnt/root || true
halt_vm
INST_EOF
chmod +x "$STAGE/init"

(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$INST_RD")

echo ">>> Booting QEMU/KVM rootfs builder (4 vCPUs, 4 GiB RAM, SLIRP user-net)..."
qemu-system-x86_64 \
    -enable-kvm -cpu host -smp 4 -m 4G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$INST_RD" \
    -append "console=ttyS0 loglevel=4" \
    -drive "file=$ROOTFS,format=raw,if=virtio,cache=writeback" \
    -netdev user,id=net0 -device virtio-net-pci,netdev=net0 \
    -virtfs "local,path=$XFT_DIR,mount_tag=hostxft,security_model=none" \
    | tee "$BUILD_LOG"

if ! grep -q "ROOTFS_BUILD_STATUS=OK" "$BUILD_LOG"; then
    echo "FATAL: Rootfs build failed! See $BUILD_LOG" >&2
    rm -f "$ROOTFS"
    exit 1
fi

ls -lh "$ROOTFS"
echo "VERIFIED: Cached xfstests Void Linux rootfs built at $ROOTFS"
