#!/usr/bin/env bash
# Reproducible KVM upstream fstests (xfstests) runner for in-kernel Rust GRANFS.
#
# Usage:
#   ./kernel/run_xfstests.sh --quick                    # Run generic -g quick
#   ./kernel/run_xfstests.sh --crash                    # Run dm-flakey + log + shutdown + recoveryloop crash tests
#   ./kernel/run_xfstests.sh --tests "generic/001 ..."  # Run explicit test list
#   ./kernel/run_xfstests.sh --lockdep --crash          # Run with optional lockdep debug kernel
#   ./kernel/run_xfstests.sh --no-exclude --quick       # Ignore exclude.txt (baseline audit)
#   ./kernel/run_xfstests.sh --rebuild-rootfs           # Force rebuild of cached Void rootfs
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KDIR="$ROOT_DIR/kernel/linux-6.18.65"
XFT_DIR="$ROOT_DIR/kernel/xfstests"
ROOTFS="$XFT_DIR/rootfs.ext4"
RES_DIR="$ROOT_DIR/benches/results/xfstests"
BIN_DIR="$ROOT_DIR/target/release"

MODE=""
CUSTOM_TESTS=""
USE_LOCKDEP=0
USE_EXCLUDE=1
REBUILD_ROOTFS=0
DISK_SIZE_GB="${XFSTESTS_DISK_GB:-4}"
VM_MEM="${XFSTESTS_MEM:-4G}"
VM_CPUS="${XFSTESTS_CPUS:-4}"
RUN_TAG=""

while [ $# -gt 0 ]; do
    case "$1" in
        --quick)
            MODE="quick"
            shift
            ;;
        --crash)
            MODE="crash"
            shift
            ;;
        --tests)
            MODE="custom"
            CUSTOM_TESTS="$2"
            shift 2
            ;;
        --lockdep)
            USE_LOCKDEP=1
            shift
            ;;
        --no-exclude)
            USE_EXCLUDE=0
            shift
            ;;
        --rebuild-rootfs)
            REBUILD_ROOTFS=1
            shift
            ;;
        --tag)
            RUN_TAG="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [ "$REBUILD_ROOTFS" -eq 1 ]; then
    rm -f "$ROOTFS"
    "$XFT_DIR/build_rootfs.sh"
    [ -z "$MODE" ] && exit 0
fi

[ -z "$MODE" ] && MODE="quick"

if [ ! -f "$ROOTFS" ]; then
    echo ">>> Cached xfstests rootfs not found at $ROOTFS; building it once..."
    "$XFT_DIR/build_rootfs.sh"
fi

for bin in mkfs-granfs fsck-granfs; do
    if [ ! -x "$BIN_DIR/$bin" ]; then
        echo "FATAL: $BIN_DIR/$bin not found. Run: cargo build --release -p granfs-cli" >&2
        exit 1
    fi
done

# Select kernel image (standard bzImage vs optional lockdep debug kernel)
BZIMAGE="$KDIR/arch/x86/boot/bzImage"
if [ "$USE_LOCKDEP" -eq 1 ]; then
    LOCKDEP_BZ="$XFT_DIR/bzImage.lockdep"
    LOCKDEP_OUT="$XFT_DIR/build_lockdep"
    NEED_LOCKDEP_BUILD=0
    if [ ! -f "$LOCKDEP_BZ" ] || [ "$ROOT_DIR/kernel/configs/granfs-debug.fragment" -nt "$LOCKDEP_BZ" ] || [ "$ROOT_DIR/kernel/configs/granfs-kvm.defconfig" -nt "$LOCKDEP_BZ" ]; then
        NEED_LOCKDEP_BUILD=1
    fi
    for f in "$ROOT_DIR/kernel/fs-granfs/"*.rs "$ROOT_DIR/kernel/rust-helpers/granfs.c"; do
        if [ -f "$f" ] && [ "$f" -nt "$LOCKDEP_BZ" ]; then
            NEED_LOCKDEP_BUILD=1
        fi
    done
    if [ "$NEED_LOCKDEP_BUILD" -eq 1 ]; then
        echo ">>> Building/updating lockdep debug kernel using kernel/configs/granfs-debug.fragment ..."
        mkdir -p "$LOCKDEP_OUT"
        cp -p "$KDIR/.config" "$LOCKDEP_OUT/saved.config"
        restore_nonlockdep_config() {
            if [ -f "$LOCKDEP_OUT/saved.config" ]; then
                cp -p "$LOCKDEP_OUT/saved.config" "$KDIR/.config"
                make -C "$KDIR" LLVM=1 olddefconfig >/dev/null || true
            fi
        }
        trap restore_nonlockdep_config EXIT
        while IFS= read -r line; do
            case "$line" in
                CONFIG_*=y)
                    sym="${line#CONFIG_}"
                    sym="${sym%=y}"
                    "$KDIR/scripts/config" --file "$KDIR/.config" --enable "$sym"
                    ;;
            esac
        done < "$ROOT_DIR/kernel/configs/granfs-debug.fragment"
        make -C "$KDIR" LLVM=1 olddefconfig >/dev/null
        "$ROOT_DIR/kernel/apply_kernel_patch.sh" >/dev/null
        make -C "$KDIR" -j"$(nproc)" LLVM=1 bzImage
        cp -f "$KDIR/arch/x86/boot/bzImage" "$LOCKDEP_BZ"
        cp -f "$LOCKDEP_OUT/saved.config" "$KDIR/.config"
        touch "$KDIR/.config"
        make -C "$KDIR" LLVM=1 olddefconfig >/dev/null
        make -C "$KDIR" -j"$(nproc)" LLVM=1 bzImage
        trap - EXIT
    fi
    BZIMAGE="$LOCKDEP_BZ"
fi

if [ ! -f "$BZIMAGE" ]; then
    echo "FATAL: $BZIMAGE not found. Build the kernel first." >&2
    exit 1
fi

TAG="${RUN_TAG:-$MODE}"
[ "$USE_LOCKDEP" -eq 1 ] && TAG="${TAG}_lockdep"
OUT_DIR="$RES_DIR/$TAG"
mkdir -p "$OUT_DIR" "$XFT_DIR/results"
rm -rf "$XFT_DIR/results/"*

TEST_IMG="$XFT_DIR/test_dev_${TAG}.img"
SCRATCH_IMG="$XFT_DIR/scratch_dev_${TAG}.img"
if command -v qemu-img >/dev/null 2>&1; then
    ROOTFS_OVL="$XFT_DIR/rootfs_ovl_${TAG}.qcow2"
    ROOTFS_FMT="qcow2"
else
    ROOTFS_OVL="$XFT_DIR/rootfs_ovl_${TAG}.raw"
    ROOTFS_FMT="raw"
fi
cleanup() {
    rm -f "$TEST_IMG" "$SCRATCH_IMG" "$ROOTFS_OVL" "$XFT_DIR/run_args.sh"
}
trap cleanup EXIT

rm -f "$TEST_IMG" "$SCRATCH_IMG" "$ROOTFS_OVL"
truncate -s "${DISK_SIZE_GB}G" "$TEST_IMG"
truncate -s "${DISK_SIZE_GB}G" "$SCRATCH_IMG"
if [ "$ROOTFS_FMT" = "qcow2" ]; then
    qemu-img create -q -f qcow2 -F raw -b "$ROOTFS" "$ROOTFS_OVL"
else
    cp --reflink=auto --sparse=always "$ROOTFS" "$ROOTFS_OVL"
fi

EXCLUDE_FLAG=""
if [ "$USE_EXCLUDE" -eq 1 ] && [ -f "$XFT_DIR/exclude.txt" ]; then
    EXCLUDE_FLAG="-E /mnt/host/exclude.txt"
fi

PATCH_PREAMBLE='cat > /usr/local/bin/hostname <<'\''HNEOF'\''
#!/bin/sh
echo granfs-kvm
HNEOF
chmod +x /usr/local/bin/hostname
mkdir -p /tmp/xfstests_results
ip link set lo up 2>/dev/null || true
git checkout -- common/rc && patch -p1 -s < /mnt/host/granfs.patch'
COPY_RESULTS='cp -a /tmp/xfstests_results/. /mnt/host/results/ 2>/dev/null || true'
case "$MODE" in
    quick)
        cat > "$XFT_DIR/run_args.sh" <<EOF
$PATCH_PREAMBLE
set +e
./check $EXCLUDE_FLAG -g quick
CHECK_RC=\$?
$COPY_RESULTS
exit \$CHECK_RC
EOF
        ;;
    crash)
        # Run dm-flakey, log, shutdown, and recoveryloop generic tests
        cat > "$XFT_DIR/run_args.sh" <<EOF
$PATCH_PREAMBLE
TESTS=\$(./check -n -g log -g shutdown -g recoveryloop 2>/dev/null | grep '^generic/' | sort -u)
FLAKY=\$(grep -rl '_init_flakey' tests/generic/ | sed 's|^tests/||' | grep -E '^generic/[0-9]+$' | sort -u)
ALL_CRASH=\$(printf "%s\n%s\n" "\$TESTS" "\$FLAKY" | grep '^generic/' | sort -u)
echo ">>> Running \$(echo "\$ALL_CRASH" | wc -w) crash-consistency tests (dm-flakey + log + shutdown + recoveryloop)..."
set +e
./check $EXCLUDE_FLAG \$ALL_CRASH
CHECK_RC=\$?
$COPY_RESULTS
exit \$CHECK_RC
EOF
        ;;
    custom)
        cat > "$XFT_DIR/run_args.sh" <<EOF
$PATCH_PREAMBLE
set +e
./check $EXCLUDE_FLAG $CUSTOM_TESTS
CHECK_RC=\$?
$COPY_RESULTS
exit \$CHECK_RC
EOF
        ;;
esac

LOG_FILE="$OUT_DIR/console.log"
echo ">>> Running xfstests mode='$MODE' (lockdep=$USE_LOCKDEP, exclude=$USE_EXCLUDE) in KVM..."
echo ">>> Kernel: $BZIMAGE"

export TMPDIR="${TMPDIR:-/tmp}"
qemu-system-x86_64 \
    -enable-kvm -cpu host -smp "$VM_CPUS" -m "$VM_MEM" -nographic -no-reboot \
    -kernel "$BZIMAGE" \
    -append "console=ttyS0 loglevel=4 root=/dev/vda rootfstype=ext4 rw init=/sbin/xfstests_init" \
    -drive "file=$ROOTFS_OVL,format=$ROOTFS_FMT,if=virtio,cache=writeback" \
    -drive "file=$TEST_IMG,format=raw,if=virtio,cache=none,aio=threads" \
    -drive "file=$SCRATCH_IMG,format=raw,if=virtio,cache=none,aio=threads" \
    -virtfs "local,path=$XFT_DIR,mount_tag=hostxft,security_model=none" \
    -virtfs "local,path=$BIN_DIR,mount_tag=hostbin,security_model=none" \
    | tee "$LOG_FILE"

cp -a "$XFT_DIR/results/." "$OUT_DIR/" 2>/dev/null || true

VM_RC="$(grep -oE 'XFSTESTS_VM_EXIT_CODE=[0-9]+' "$LOG_FILE" | tail -n 1 | cut -d= -f2 || echo 1)"
DMESG_CRIT="$(grep -oE 'DMESG_CRITICAL_FOUND=[0-9]+' "$LOG_FILE" | tail -n 1 | cut -d= -f2 || echo 1)"

echo ""
echo "================================================================"
echo "  XFSTESTS SUMMARY ($TAG)"
echo "================================================================"
grep -E '^(Ran:|Not run:|Failures:|Passed all|Failed [0-9]+ of)' "$LOG_FILE" || true
echo "  VM Exit Code:       $VM_RC"
echo "  DMESG Criticals:    $DMESG_CRIT"
echo "  Artifacts Dir:      $OUT_DIR"
echo "================================================================"

if [ "$DMESG_CRIT" != "0" ]; then
    echo "FAIL: Kernel BUG/Oops/WARNING/lockdep splat detected in guest dmesg!" >&2
    exit 1
fi
if [ "$VM_RC" != "0" ]; then
    echo "FAIL: xfstests exited with code $VM_RC" >&2
    exit 1
fi
echo "PASS: xfstests ($TAG) completed with 0 unexpected failures and 0 kernel warnings!"
