#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KDIR="$ROOT_DIR/kernel/linux-6.18.65"
BZIMAGE="$KDIR/arch/x86/boot/bzImage"
STAGE="$ROOT_DIR/kernel/fuzz_stage"
FUZZ_RD="$ROOT_DIR/kernel/fuzz_initramfs.cpio.gz"
LOG="$ROOT_DIR/benches/results/security_fuzz.log"
IMGS_DIR="$ROOT_DIR/kernel/fuzz_imgs"

mkdir -p "$ROOT_DIR/benches/results" "$IMGS_DIR"
cleanup() {
    rm -rf "$STAGE" "$FUZZ_RD" "$IMGS_DIR"
}
trap cleanup EXIT

# Generate 7 crafted malicious/corrupted GRANFS disk images on host
python3 - "$IMGS_DIR" <<'PYEOF'
import os, struct, zlib, sys

out_dir = sys.argv[1]
BLK = 4096

def crc32c_sw(data: bytes) -> int:
    # Castagnoli CRC32C table
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x82F63B78
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF

def make_sb(total_blocks=4096, gen=2, wal_start=2, wal_cnt=32, cp_a=34, cp_b=66, cp_max=32,
            cp_a_bytes=0, cp_b_bytes=0, active_cp=0, data_start=98, num_ags=4, next_ino=2):
    body = bytearray()
    body += b"GRANFS01"
    body += struct.pack("<II", 1, BLK)
    body += struct.pack("<QQQ", total_blocks, gen, wal_start)
    body += struct.pack("<QQ", wal_cnt, 0)
    body += struct.pack("<QQQ", cp_a, cp_b, cp_max)
    body += struct.pack("<QQ", cp_a_bytes, cp_b_bytes)
    body += struct.pack("<BBBB", active_cp, 0, 0, 0)
    body += struct.pack("<QI", data_start, num_ags)
    body += struct.pack("<QQ", 1, next_ino)
    body += b"\x11" * 16
    body += b"FUZZ\0" + b"\x00" * 59
    blk = bytearray(BLK)
    blk[:len(body)] = body
    blk[BLK-4:] = struct.pack("<I", crc32c_sw(bytes(body)))
    return bytes(blk)

def write_img(name, size_mb, sb0, cp_data=None, cp_off_blk=34):
    p = os.path.join(out_dir, name)
    with open(p, "wb") as f:
        f.truncate(size_mb * 1024 * 1024)
        f.seek(0)
        f.write(sb0)
        f.seek(BLK)
        f.write(sb0)
        if cp_data is not None:
            f.seek(cp_off_blk * BLK)
            f.write(cp_data)

# 1. Corrupt CRC / random garbage superblock
write_img("fuzz1_bad_crc.img", 16, b"\xaa" * BLK)

# 2. Total blocks > actual device size (16 MiB = 4096 blocks, claim 1,000,000)
write_img("fuzz2_oversize_total.img", 16, make_sb(total_blocks=1_000_000))

# 3. Overlapping WAL and Data Region
write_img("fuzz3_overlap_wal_data.img", 16, make_sb(wal_start=2, wal_cnt=200, data_start=50))

# 4. OOM Bomb checkpoint header (claims 100 GiB raw_len with valid CRC!)
bomb_comp = b"\x00" * 16
bomb_hdr = b"GKC2" + struct.pack("<I", crc32c_sw(bomb_comp)) + struct.pack("<QQQ", 2, 100 * 1024**3, len(bomb_comp)) + bomb_comp
write_img("fuzz4_oom_bomb.img", 16, make_sb(cp_a_bytes=len(bomb_hdr)), cp_data=bomb_hdr)

# 5. Overflow/Huge num_alloc_groups = 99999
write_img("fuzz5_bad_ags.img", 16, make_sb(num_ags=99999))

# 6. checkpoint_a_bytes > checkpoint_max_blocks * 4096
write_img("fuzz6_cp_oob.img", 16, make_sb(cp_max=4, cp_a_bytes=1024 * 1024))

# 7. Corrupt LZ4 payload with valid CRC32C!
bad_comp = b"\xff\xff\xff\xff\xff\xff"
bad_hdr = b"GKC2" + struct.pack("<I", crc32c_sw(bad_comp)) + struct.pack("<QQQ", 2, 512, len(bad_comp)) + bad_comp
write_img("fuzz7_bad_lz4.img", 16, make_sb(cp_a_bytes=len(bad_hdr)), cp_data=bad_hdr)

print("Generated 7 hostile fuzz disk images cleanly.")
PYEOF

rm -rf "$STAGE"
mkdir -p "$STAGE"/{bin,usr/bin,usr/lib,proc,sys,dev,mnt/fuzz}
cp /usr/bin/busybox.static "$STAGE/bin/busybox"
chmod +x "$STAGE/bin/busybox"
for app in sh ash mount umount ls cat dmesg grep sleep echo; do
    ln -sf busybox "$STAGE/bin/$app"
done

cat > "$STAGE/init" <<'INITEOF'
#!/bin/sh
export PATH=/bin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev

halt_vm() {
    echo 1 > /proc/sys/kernel/sysrq 2>/dev/null || true
    echo o > /proc/sysrq-trigger 2>/dev/null || true
    sleep 5
    exit 1
}

echo "=== GRANFS ZERO-TRUST UNTRUSTED DISK-IMAGE FUZZ SUITE ==="
for DEV in /dev/vd*; do
    case "$DEV" in
        *vda|*vdb|*vdc|*vdd|*vde|*vdf|*vdg)
            if mount -t granfs "$DEV" /mnt/fuzz 2>/dev/null; then
                echo "FAIL: hostile image $DEV mounted when it MUST have been rejected!"
                umount /mnt/fuzz
                halt_vm
            else
                echo "[OK] safely rejected malicious image $DEV"
            fi
            ;;
    esac
done

dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && { echo "FAIL: kernel Oops/BUG/WARNING during fuzz!"; halt_vm; } || true
echo "ALL_FUZZ_IMAGES_SAFELY_REJECTED"
halt_vm
INITEOF
chmod +x "$STAGE/init"
(cd "$STAGE" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$FUZZ_RD")

DRIVES=()
for f in "$IMGS_DIR"/*.img; do
    DRIVES+=(-drive "file=$f,format=raw,if=virtio")
done

qemu-system-x86_64 -enable-kvm -cpu host -smp 4 -m 2G -nographic -no-reboot \
    -kernel "$BZIMAGE" -initrd "$FUZZ_RD" \
    -append "console=ttyS0 loglevel=4" \
    "${DRIVES[@]}" | tee "$LOG"

grep -q "ALL_FUZZ_IMAGES_SAFELY_REJECTED" "$LOG"
echo "VERIFIED: All 7 crafted hostile disk images rejected cleanly with zero kernel bugs!"
