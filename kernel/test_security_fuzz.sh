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

# Generate 14 crafted malicious/corrupted GRANFS v2/v3/GBT3 disk images on host
python3 - "$IMGS_DIR" <<'PYEOF'
import os, struct, sys

out_dir = sys.argv[1]
BLK = 4096
UUID = b"\x11" * 16

def crc32c_sw(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x82F63B78
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF

def make_sb(version=3, total_blocks=4096, gen=2, wal_start=2, wal_cnt=32, cp_a=34, cp_b=34, cp_max=0,
            cp_a_bytes=0, cp_b_bytes=0, active_cp=0, data_start=34, num_ags=4, next_ino=2, wal_epoch=1,
            meta_root=34, alloc_root=35, snap_root=36, meta_h=1, alloc_h=1, snap_h=1,
            node_shift=12, ag_size=1016):
    body = bytearray()
    body += b"GRANFS01"
    body += struct.pack("<II", version, BLK)
    body += struct.pack("<QQQ", total_blocks, gen, wal_start)
    body += struct.pack("<QQ", wal_cnt, 0)
    body += struct.pack("<QQQ", cp_a, cp_b, cp_max)
    body += struct.pack("<QQ", cp_a_bytes, cp_b_bytes)
    body += struct.pack("<BBBB", active_cp, 0, 0, 0)
    body += struct.pack("<QI", data_start, num_ags)
    body += struct.pack("<QQ", 1, next_ino)
    body += UUID
    body += b"FUZZ\0" + b"\x00" * 59
    body += struct.pack("<Q", wal_epoch)
    if version >= 3:
        body += struct.pack("<QQQ", meta_root, alloc_root, snap_root)
        body += struct.pack("<BBBB", meta_h, alloc_h, snap_h, node_shift)
        body += struct.pack("<IQQQQQQ", 0, 1, 4000, 0, 1, 0, ag_size)
        body += b"\x00" * 16
    blk = bytearray(BLK)
    blk[:len(body)] = body
    blk[BLK-4:] = struct.pack("<I", crc32c_sw(bytes(body)))
    return bytes(blk)

def make_gbt3_node(node_type, level, gen, self_blk, items_kv=None, children=None,
                   corrupt_crc=False, corrupt_val_off=None, uuid=UUID):
    buf = bytearray(BLK)
    buf[0:4] = b"GBT3"
    buf[4] = node_type
    buf[5] = level
    if level == 0:
        items_kv = items_kv or []
        buf[6:8] = struct.pack("<H", len(items_kv))
        heap = BLK
        for i, (key_bytes, val_bytes) in enumerate(items_kv):
            heap -= len(val_bytes)
            buf[heap:heap+len(val_bytes)] = val_bytes
            v_off = corrupt_val_off if corrupt_val_off is not None else heap
            off = 56 + i * 21
            buf[off:off+17] = key_bytes
            buf[off+17:off+19] = struct.pack("<H", v_off)
            buf[off+19:off+21] = struct.pack("<H", len(val_bytes))
    else:
        children = children or []
        buf[6:8] = struct.pack("<H", len(children))
        for i, (min_key_bytes, cblk, cgen) in enumerate(children):
            off = 56 + i * 33
            buf[off:off+17] = min_key_bytes
            buf[off+17:off+25] = struct.pack("<Q", cblk)
            buf[off+25:off+33] = struct.pack("<Q", cgen)
    buf[16:24] = struct.pack("<Q", gen)
    buf[24:32] = struct.pack("<Q", self_blk)
    buf[40:56] = uuid
    crc = crc32c_sw(bytes(buf))
    if corrupt_crc:
        crc ^= 0xDEADBEEF
    buf[12:16] = struct.pack("<I", crc)
    return bytes(buf)

def bkey(obj_id, itype, ikey):
    return struct.pack("<QBQ", obj_id, itype, ikey)

def empty_alloc_leaf(blk=35, gen=2):
    val = struct.pack("<Q", 4000)
    return make_gbt3_node(2, 0, gen, blk, items_kv=[(bkey(0, 1, 37), val)])

def write_v3_img(name, sb0, blk_map=None, size_mb=16):
    p = os.path.join(out_dir, name)
    with open(p, "wb") as f:
        f.truncate(size_mb * 1024 * 1024)
        f.seek(0)
        f.write(sb0)
        f.seek(BLK)
        f.write(sb0)
        if blk_map:
            for blkno, data in blk_map.items():
                f.seek(blkno * BLK)
                f.write(data)

# 1. Corrupt CRC / random garbage superblock
write_v3_img("fuzz01_bad_crc.img", b"\xaa" * BLK)

# 2. Legacy v2 superblock rejected with EINVAL on v3 kernel
write_v3_img("fuzz02_v2_rejected.img", make_sb(version=2, data_start=98))

# 3. Total blocks > actual device size (16 MiB = 4096 blocks, claim 1,000,000)
write_v3_img("fuzz03_oversize_total.img", make_sb(total_blocks=1_000_000))

# 4. Overlapping WAL and Data Region
write_v3_img("fuzz04_overlap_wal_data.img", make_sb(wal_start=2, wal_cnt=200, data_start=50))

# 5. Overflow/Huge num_alloc_groups = 99999
write_v3_img("fuzz05_bad_ags.img", make_sb(num_ags=99999))

# 6. Out-of-bounds meta_root_block (beyond 4096)
write_v3_img("fuzz06_oob_meta_root.img", make_sb(meta_root=999999))

# 7. Corrupt GBT3 root height = 99 (> MAX_BTREE_HEIGHT)
write_v3_img("fuzz07_bad_tree_height.img", make_sb(alloc_h=99))

# 8. Huge WAL block count > MAX_WAL_BLOCKS (262144) (H5)
write_v3_img("fuzz08_huge_wal_cnt.img", make_sb(wal_cnt=1 << 20))

# 9. Valid SB + corrupted GBT3 AllocTree node CRC
write_v3_img("fuzz09_bad_gbt3_crc.img", make_sb(), {
    35: make_gbt3_node(2, 0, 2, 35, items_kv=[(bkey(0, 1, 37), struct.pack("<Q", 4000))], corrupt_crc=True),
})

# 10. GBT3 self_block spoofing (root block at 35 claims self_block=99)
write_v3_img("fuzz10_gbt3_self_spoof.img", make_sb(), {
    35: make_gbt3_node(2, 0, 2, 99, items_kv=[(bkey(0, 1, 37), struct.pack("<Q", 4000))]),
})

# 11. GBT3 level skew (SB expects height=2 -> level=1, disk node claims level=0)
write_v3_img("fuzz11_gbt3_level_skew.img", make_sb(alloc_h=2), {
    35: empty_alloc_leaf(35, gen=2),
})

# 12. GBT3 out-of-order unsorted keys inside leaf
write_v3_img("fuzz12_gbt3_unsorted_keys.img", make_sb(), {
    35: make_gbt3_node(2, 0, 2, 35, items_kv=[
        (bkey(1, 1, 500), struct.pack("<Q", 10)),
        (bkey(0, 1, 37), struct.pack("<Q", 400)),
    ]),
})

# 13. GBT3 corrupted leaf slot offset overlapping node header (< 56)
write_v3_img("fuzz13_gbt3_bad_slot_off.img", make_sb(), {
    35: make_gbt3_node(2, 0, 2, 35, items_kv=[(bkey(0, 1, 37), struct.pack("<Q", 4000))], corrupt_val_off=16),
})

# 14. GBT3 internal node child generation > parent generation (`H5` stale-gen bypass)
write_v3_img("fuzz14_gbt3_child_future_gen.img", make_sb(alloc_h=2, gen=2), {
    35: make_gbt3_node(2, 1, 2, 35, children=[(bkey(0, 1, 37), 37, 99)]),
    37: empty_alloc_leaf(37, gen=99),
})

print("Generated 14 hostile v2/v3/GBT3 fuzz disk images cleanly.")
PYEOF

# 15..18: Genuine mountable v3 images with crafted hostile verity items on /evil (ino=2)
"$ROOT_DIR/target/release/root_verify" --mode make_verity_fuzz --dir "$IMGS_DIR"

rm -rf "$STAGE"
mkdir -p "$STAGE"/{bin,usr/bin,usr/lib,proc,sys,dev,mnt/fuzz}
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
for app in sh ash mount umount ls cat dmesg grep sleep echo; do
    if "$STAGE/bin/busybox" --list 2>/dev/null | grep -qx "$app"; then
        ln -sf busybox "$STAGE/bin/$app"
    else
        HOST_APP="$(command -v "$app" || true)"
        [ -n "$HOST_APP" ] && copy_bin_with_libs "$HOST_APP" "$STAGE/bin"
    fi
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
for DEV in /dev/vd[a-n]; do
    if [ -b "$DEV" ]; then
        if mount -t granfs "$DEV" /mnt/fuzz 2>/dev/null; then
            echo "FAIL: hostile image $DEV mounted when it MUST have been rejected!"
            umount /mnt/fuzz
            halt_vm
        else
            echo "[OK] safely rejected malicious image $DEV"
        fi
    fi
done
for DEV in /dev/vd[o-r]; do
    if [ -b "$DEV" ]; then
        if mount -t granfs "$DEV" /mnt/fuzz 2>/dev/null; then
            if cat /mnt/fuzz/evil >/dev/null 2>&1; then
                echo "FAIL: hostile verity image $DEV allowed reading /evil!"
                umount /mnt/fuzz
                halt_vm
            else
                echo "[OK] hostile verity image $DEV mounted cleanly and rejected /evil read"
                umount /mnt/fuzz
            fi
        else
            echo "FAIL: mountable verity fuzz image $DEV unexpectedly failed mount!"
            halt_vm
        fi
    fi
done

dmesg | grep -iE "BUG:|Oops:|WARNING:|Kernel panic" && { echo "FAIL: kernel Oops/BUG/WARNING during fuzz!"; halt_vm; } || true
echo "ALL_FUZZ_IMAGES_SAFELY_REJECTED"
sleep 1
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
echo "VERIFIED: All 18 crafted hostile v2/v3/GBT3/verity disk images rejected cleanly with zero kernel bugs!"
