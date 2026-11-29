#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT_DIR/target/release"
WORK="/tmp/granfs_verify"
IMG="$WORK/test.granfs"
MNT="$WORK/mnt"
LOG="$WORK/daemon.log"

cleanup() {
    umount -l "$MNT" 2>/dev/null || true
    if [ -n "${DAEMON_PID:-}" ]; then
        kill -9 "$DAEMON_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

rm -rf "$WORK"
mkdir -p "$MNT"

echo "=== [$(date +%H:%M:%S)] [1/7] Enabling FUSE_OVER_IO_URING in kernel ==="
echo Y > /sys/module/fuse/parameters/enable_uring
echo "enable_uring = $(cat /sys/module/fuse/parameters/enable_uring)"

echo "=== [$(date +%H:%M:%S)] [2/7] Formatting 512 MiB GRANFS image ==="
"$BIN/mkfs-granfs" "$IMG" --size-mb 512 --label GRANOLA_TEST --compress adaptive

echo "=== [$(date +%H:%M:%S)] [3/7] Mounting GRANFS with FUSE_OVER_IO_URING ==="
"$BIN/mount-granfs" "$IMG" "$MNT" --transport=uring >"$LOG" 2>&1 &
DAEMON_PID=$!

for i in $(seq 1 40); do
    if mountpoint -q "$MNT"; then
        break
    fi
    sleep 0.1
done
mountpoint -q "$MNT" || { echo "FAIL: mountpoint did not come up"; cat "$LOG"; exit 1; }
sleep 0.2
cat "$LOG"

echo "=== [$(date +%H:%M:%S)] [4/7] Running POSIX + Advanced Feature Verification ==="
python3 - "$MNT" <<'PYEOF'
import os, sys, stat, errno

mnt = sys.argv[1]

# 1. Directories, files, permissions, inline small file
d1 = os.path.join(mnt, "alpha", "beta")
os.makedirs(d1, mode=0o750)
assert stat.S_IMODE(os.stat(d1).st_mode) == 0o750

f_small = os.path.join(d1, "small.txt")
with open(f_small, "wb") as f:
    f.write(b"Granola Filesystem inline payload!")
assert open(f_small, "rb").read() == b"Granola Filesystem inline payload!"

os.chmod(f_small, 0o640)
assert stat.S_IMODE(os.stat(f_small).st_mode) == 0o640

# 2. Hard links & Symlinks
f_hard = os.path.join(d1, "small_hard.txt")
os.link(f_small, f_hard)
assert os.stat(f_small).st_ino == os.stat(f_hard).st_ino
assert os.stat(f_small).st_nlink == 2

f_sym = os.path.join(d1, "small_sym.txt")
os.symlink("small.txt", f_sym)
assert os.readlink(f_sym) == "small.txt"
assert open(f_sym, "rb").read() == b"Granola Filesystem inline payload!"

# 3. Large compressible file + random overwrite inside compressed extent
f_big = os.path.join(mnt, "big.bin")
data = bytearray()
for i in range(4096):
    data.extend(f"granfs-record-{i:06d}-abcdefghijklmnopqrstuvwxyz\n".encode())
with open(f_big, "wb") as f:
    f.write(data)
    f.flush()
    os.fsync(f.fileno())

patch = (b"PATCHED_4096_BYTES_" * 220)[:4096]
with open(f_big, "r+b") as f:
    f.seek(20480)
    f.write(patch)
    f.flush()
    os.fsync(f.fileno())
data[20480:20480+4096] = patch
got = open(f_big, "rb").read()
assert got == bytes(data), f"mismatch after partial overwrite: {len(got)} vs {len(data)}"

# 4. Sparse file & SEEK_HOLE / SEEK_DATA
f_sparse = os.path.join(mnt, "sparse.bin")
with open(f_sparse, "wb") as f:
    f.seek(1024 * 1024)
    f.write(b"END_OF_SPARSE_HOLE")
st_sp = os.stat(f_sparse)
assert st_sp.st_size == 1024 * 1024 + 18
assert st_sp.st_blocks < 64, f"sparse file consumed too many blocks: {st_sp.st_blocks}"
with open(f_sparse, "rb") as f:
    assert f.read(4096) == b"\x00" * 4096
    data_off = os.lseek(f.fileno(), 0, os.SEEK_DATA)
    assert data_off == 1024 * 1024, f"SEEK_DATA returned {data_off}"

# 5. Extended attributes (xattr)
os.setxattr(f_small, "user.granfs.tag", b"crunchy-granola")
assert os.getxattr(f_small, "user.granfs.tag") == b"crunchy-granola"
assert "user.granfs.tag" in os.listxattr(f_small)
os.removexattr(f_small, "user.granfs.tag")
try:
    os.getxattr(f_small, "user.granfs.tag")
    assert False, "expected ENODATA"
except OSError as e:
    assert e.errno == errno.ENODATA

# 6. O(1) CoW Reflink (copy_file_range) + mutation isolation
f_clone = os.path.join(mnt, "big_clone.bin")
with open(f_big, "rb") as fi, open(f_clone, "wb") as fo:
    total = len(data)
    copied = 0
    while copied < total:
        n = os.copy_file_range(fi.fileno(), fo.fileno(), total - copied)
        assert n > 0
        copied += n
assert open(f_clone, "rb").read() == bytes(data)
with open(f_clone, "r+b") as f:
    f.seek(0)
    f.write(b"CLONE_ONLY_EDIT")
assert open(f_big, "rb").read(15) == bytes(data[:15])
assert open(f_clone, "rb").read(15) == b"CLONE_ONLY_EDIT"

# 7. Rename & atomic overwrite
f_ren = os.path.join(mnt, "renamed.txt")
os.rename(f_hard, f_ren)
assert not os.path.exists(f_hard)
assert open(f_ren, "rb").read() == b"Granola Filesystem inline payload!"

print("Python POSIX + CoW + xattr + sparse verification PASSED!")
PYEOF

echo "=== [5/7] Verifying Live Online CoW Snapshots & .granfs/stats ==="
"$BIN/granfs" snapshot create "$MNT" snap_v1
echo "MODIFIED_LIVE" > "$MNT/alpha/beta/small.txt"
sync
SNAP_CONTENT=$(cat "$MNT/.granfs/snapshots/snap_v1/alpha/beta/small.txt")
[ "$SNAP_CONTENT" = "Granola Filesystem inline payload!" ] || { echo "FAIL: snapshot content mismatch: $SNAP_CONTENT"; exit 1; }
"$BIN/granfs" stats "$MNT"

echo "=== [6/7] Simulating Sudden Power Loss (SIGKILL) + fsck-granfs --scrub + WAL Recovery ==="
EXPECTED_SHA=$(sha256sum "$MNT/big.bin" | awk '{print $1}')
kill -9 "$DAEMON_PID" || true
wait "$DAEMON_PID" 2>/dev/null || true
DAEMON_PID=""
umount -l "$MNT" 2>/dev/null || true

"$BIN/fsck-granfs" "$IMG" --scrub

"$BIN/mount-granfs" "$IMG" "$MNT" --transport=uring >"$LOG" 2>&1 &
DAEMON_PID=$!
for i in $(seq 1 40); do
    if mountpoint -q "$MNT"; then
        break
    fi
    sleep 0.1
done
RECOVERED_SHA=$(sha256sum "$MNT/big.bin" | awk '{print $1}')
[ "$EXPECTED_SHA" = "$RECOVERED_SHA" ] || { echo "FAIL: SHA mismatch after crash recovery!"; exit 1; }
SNAP_AFTER=$(cat "$MNT/.granfs/snapshots/snap_v1/alpha/beta/small.txt")
[ "$SNAP_AFTER" = "Granola Filesystem inline payload!" ] || { echo "FAIL: snapshot lost after crash!"; exit 1; }
echo "Crash recovery + SHA-256 + snapshot verification PASSED!"

echo "=== [7/7] Daily-Driver Dogfood Test: Copy GRANFS source into GRANFS and run cargo check ==="
mkdir -p "$MNT/dogfood"
cp -a "$ROOT_DIR/Cargo.toml" "$ROOT_DIR/Cargo.lock" "$ROOT_DIR/.cargo" "$ROOT_DIR/crates" "$ROOT_DIR/benches" "$MNT/dogfood/"
CARGO_BIN="${CARGO:-$(command -v cargo)}"
(cd "$MNT/dogfood" && "$CARGO_BIN" check --workspace --offline)
echo "Daily-driver dogfood cargo check on mounted GRANFS PASSED!"

umount "$MNT"
wait "$DAEMON_PID" 2>/dev/null || true
DAEMON_PID=""
"$BIN/fsck-granfs" "$IMG" --scrub
rm -rf "$WORK"
echo "=== ALL GRANFS VERIFICATION TESTS PASSED! ==="
