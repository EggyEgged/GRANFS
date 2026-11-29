#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT_DIR/target/release"
RESULTS_DIR="$ROOT_DIR/benches/results"
mkdir -p "$RESULTS_DIR"

if ! command -v fio >/dev/null 2>&1; then
    echo "Installing fio via xbps-install..."
    xbps-install -Sy fio
fi

echo Y > /sys/module/fuse/parameters/enable_uring
echo "Kernel FUSE_OVER_IO_URING = $(cat /sys/module/fuse/parameters/enable_uring)"

# Clean any leftover mounts/loop devices from prior interrupted runs
umount -l /tmp/granfs_bench_mnt_nvme /tmp/granfs_bench_mnt_ram 2>/dev/null || true
losetup -D 2>/dev/null || true

drop_caches() {
    sync
    echo 3 > /proc/sys/vm/drop_caches
}

fio_bw_mbs() {
    local DIR="$1"
    python3 -c "import sys,json; d=json.load(sys.stdin); print('{:.1f}'.format(d['jobs'][0]['$DIR']['bw_bytes']/1048576.0))"
}

fio_iops() {
    local DIR="$1"
    python3 -c "import sys,json; d=json.load(sys.stdin); print('{:.0f}'.format(d['jobs'][0]['$DIR']['iops']))"
}

run_suite() {
    local SUITE_NAME="$1"
    local IMG_PATH="$2"
    local SIZE_MB="$3"
    local SMALL_FILES="$4"
    local DATA_MB="$5"
    local FIO_FILE_MB="$6"
    local OUT_CSV="$RESULTS_DIR/${SUITE_NAME}.csv"

    local MNT="/tmp/granfs_bench_mnt_${SUITE_NAME}"
    mkdir -p "$MNT"

    echo "fs,seq_w_mbs,seq_r_cold_mbs,seq_r_warm_mbs,rand4k_r_iops,rand4k_w_iops,sync4k_iops,small_create_ops,small_stat_ops,small_read_ops,readdir_ops,small_unlink_ops,comp_w_mbs,comp_r_mbs,reflink_ms,rss_mb" > "$OUT_CSV"

    echo ""
    echo "========================================================================="
    echo "  BENCHMARK SUITE: $SUITE_NAME (${SIZE_MB} MiB backing at $IMG_PATH)"
    echo "========================================================================="

    rm -f "$IMG_PATH"
    truncate -s "${SIZE_MB}M" "$IMG_PATH"
    # Preallocate extents on NVMe so host FS allocation doesn't add noise
    fallocate -l "${SIZE_MB}M" "$IMG_PATH" 2>/dev/null || dd if=/dev/zero of="$IMG_PATH" bs=1M count="$SIZE_MB" status=none

    local LOOP_DEV
    if [[ "$SUITE_NAME" == "nvme" ]]; then
        LOOP_DEV=$(losetup --direct-io=on --show -f "$IMG_PATH")
    else
        LOOP_DEV=$(losetup --show -f "$IMG_PATH")
    fi
    echo "Attached loop device: $LOOP_DEV"

    cleanup_suite() {
        umount -l "$MNT" 2>/dev/null || true
        if [ -n "${GRANFS_PID:-}" ]; then
            kill -9 "$GRANFS_PID" 2>/dev/null || true
            GRANFS_PID=""
        fi
        losetup -d "$LOOP_DEV" 2>/dev/null || true
        rm -f "$IMG_PATH"
    }
    trap cleanup_suite RETURN

    for FS in granfs-raw granfs-lz4 ext4 xfs btrfs f2fs; do
        echo ""
        echo ">>> Testing [$SUITE_NAME] $FS ..."
        GRANFS_PID=""

        case "$FS" in
            granfs-raw)
                "$BIN/mkfs-granfs" "$LOOP_DEV" --compress off --wal-mb 64 --alloc-groups 16 >/dev/null
                "$BIN/mount-granfs" "$LOOP_DEV" "$MNT" --transport=uring --compress=off >"/tmp/granfs_${FS}.log" 2>&1 &
                GRANFS_PID=$!
                for _ in $(seq 1 50); do mountpoint -q "$MNT" && break; sleep 0.1; done
                ;;
            granfs-lz4)
                "$BIN/mkfs-granfs" "$LOOP_DEV" --compress adaptive --wal-mb 64 --alloc-groups 16 >/dev/null
                "$BIN/mount-granfs" "$LOOP_DEV" "$MNT" --transport=uring --compress=adaptive >"/tmp/granfs_${FS}.log" 2>&1 &
                GRANFS_PID=$!
                for _ in $(seq 1 50); do mountpoint -q "$MNT" && break; sleep 0.1; done
                ;;
            ext4)
                mkfs.ext4 -F -q "$LOOP_DEV"
                mount -t ext4 -o noatime "$LOOP_DEV" "$MNT"
                ;;
            xfs)
                mkfs.xfs -f -q "$LOOP_DEV"
                mount -t xfs -o noatime "$LOOP_DEV" "$MNT"
                ;;
            btrfs)
                mkfs.btrfs -f -q "$LOOP_DEV" >/dev/null
                mount -t btrfs -o noatime "$LOOP_DEV" "$MNT"
                ;;
            f2fs)
                mkfs.f2fs -f -q "$LOOP_DEV" >/dev/null
                mount -t f2fs -o noatime "$LOOP_DEV" "$MNT"
                ;;
        esac

        mountpoint -q "$MNT" || { echo "Mount failed for $FS"; cat "/tmp/granfs_${FS}.log" 2>/dev/null || true; exit 1; }

        # 1. Sequential Write 1M (buffered + end_fsync=1)
        drop_caches
        local FIO_SW FIO_SR_COLD FIO_SR_WARM FIO_RR FIO_RW FIO_SYNC
        FIO_SW=$(fio --name=seqw --directory="$MNT" --filename=fio_seq.bin --rw=write --bs=1M --size="${FIO_FILE_MB}M" --ioengine=psync --end_fsync=1 --group_reporting --output-format=json)
        local SEQ_W_MBS
        SEQ_W_MBS=$(fio_bw_mbs write <<< "$FIO_SW")

        # 2. Sequential Read 1M (cold)
        drop_caches
        FIO_SR_COLD=$(fio --name=seqr_cold --directory="$MNT" --filename=fio_seq.bin --rw=read --bs=1M --size="${FIO_FILE_MB}M" --ioengine=psync --group_reporting --output-format=json)
        local SEQ_R_COLD_MBS
        SEQ_R_COLD_MBS=$(fio_bw_mbs read <<< "$FIO_SR_COLD")

        # 3. Sequential Read 1M (warm cached)
        FIO_SR_WARM=$(fio --name=seqr_warm --directory="$MNT" --filename=fio_seq.bin --rw=read --bs=1M --size="${FIO_FILE_MB}M" --ioengine=psync --group_reporting --output-format=json)
        local SEQ_R_WARM_MBS
        SEQ_R_WARM_MBS=$(fio_bw_mbs read <<< "$FIO_SR_WARM")

        # 4. Random 4K Read (direct=1, io_uring, QD=32, 4 jobs, 5s)
        drop_caches
        FIO_RR=$(fio --name=randr --directory="$MNT" --filename=fio_seq.bin --rw=randread --bs=4k --size="${FIO_FILE_MB}M" --ioengine=io_uring --iodepth=32 --numjobs=4 --direct=1 --time_based --runtime=5 --group_reporting --output-format=json)
        local RAND4K_R_IOPS
        RAND4K_R_IOPS=$(fio_iops read <<< "$FIO_RR")

        # 5. Random 4K Write (direct=1, io_uring, QD=32, 4 jobs, 5s)
        drop_caches
        FIO_RW=$(fio --name=randw --directory="$MNT" --filename=fio_seq.bin --rw=randwrite --bs=4k --size="${FIO_FILE_MB}M" --ioengine=io_uring --iodepth=32 --numjobs=4 --direct=1 --time_based --runtime=5 --group_reporting --output-format=json)
        local RAND4K_W_IOPS
        RAND4K_W_IOPS=$(fio_iops write <<< "$FIO_RW")

        # 6. Random 4K Sync Commit (4 jobs, fsync=1, 5s) — DB WAL/journal stress
        drop_caches
        FIO_SYNC=$(fio --name=syncw --directory="$MNT" --rw=randwrite --bs=4k --size=32M --ioengine=psync --numjobs=4 --fsync=1 --time_based --runtime=5 --group_reporting --output-format=json)
        local SYNC4K_IOPS
        SYNC4K_IOPS=$(fio_iops write <<< "$FIO_SYNC")

        rm -f "$MNT"/fio_seq.bin "$MNT"/syncw.*

        # 7. Pure-Rust meta-bench (small-file storm, stat, read, readdir, unlink, compressible JSONL, reflink)
        drop_caches
        local META_LINE
        META_LINE=$("$BIN/meta-bench" "$MNT" --label "$FS" --threads 8 --small-files "$SMALL_FILES" --data-mb "$DATA_MB" | grep '^RESULT|')
        IFS='|' read -r _ _ S_CREATE S_STAT S_READ S_READDIR S_UNLINK COMP_W COMP_R REFLINK_MS <<< "$META_LINE"

        # Capture daemon RSS (MiB) if GRANFS
        local RSS_MB="N/A"
        if [ -n "$GRANFS_PID" ] && [ -r "/proc/$GRANFS_PID/status" ]; then
            local RSS_KB
            RSS_KB=$(awk '/VmRSS:/ {print $2}' "/proc/$GRANFS_PID/status")
            RSS_MB=$(python3 -c "print(f'{${RSS_KB:-0}/1024:.1f}')")
        fi

        echo "$FS,$SEQ_W_MBS,$SEQ_R_COLD_MBS,$SEQ_R_WARM_MBS,$RAND4K_R_IOPS,$RAND4K_W_IOPS,$SYNC4K_IOPS,$S_CREATE,$S_STAT,$S_READ,$S_READDIR,$S_UNLINK,$COMP_W,$COMP_R,$REFLINK_MS,$RSS_MB" >> "$OUT_CSV"
        echo "  -> SeqW=${SEQ_W_MBS} MB/s | SeqR(cold)=${SEQ_R_COLD_MBS} | SeqR(warm)=${SEQ_R_WARM_MBS} | Rand4KR=${RAND4K_R_IOPS} IOPS | Rand4KW=${RAND4K_W_IOPS} IOPS | Sync4K=${SYNC4K_IOPS} IOPS"
        echo "  -> SmallCreate=${S_CREATE}/s | Stat=${S_STAT}/s | Read=${S_READ}/s | Readdir=${S_READDIR}/s | Unlink=${S_UNLINK}/s | CompW=${COMP_W} MB/s | CompR=${COMP_R} MB/s | Reflink=${REFLINK_MS} ms | RSS=${RSS_MB} MiB"

        # Clean unmount
        umount "$MNT"
        if [ -n "$GRANFS_PID" ]; then
            wait "$GRANFS_PID" 2>/dev/null || true
            GRANFS_PID=""
        fi
    done

    echo ""
    echo "--- Summary Table ($SUITE_NAME) ---"
    python3 - "$OUT_CSV" <<'PYEOF'
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
print("| Filesystem | Seq W (MB/s) | Seq R Cold (MB/s) | Seq R Warm (MB/s) | Rand 4K R (IOPS) | Rand 4K W (IOPS) | Sync 4K (IOPS) | RSS (MiB) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    print(f"| **{r['fs']}** | {r['seq_w_mbs']} | {r['seq_r_cold_mbs']} | {r['seq_r_warm_mbs']} | {r['rand4k_r_iops']} | {r['rand4k_w_iops']} | {r['sync4k_iops']} | {r['rss_mb']} |")
print("")
print("| Filesystem | 2K Create (ops/s) | Stat (ops/s) | 2K Read (ops/s) | Readdir (ent/s) | Unlink (ops/s) | Comp W (MB/s) | Comp R (MB/s) | Reflink 256M (ms) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    print(f"| **{r['fs']}** | {r['small_create_ops']} | {r['small_stat_ops']} | {r['small_read_ops']} | {r['readdir_ops']} | {r['small_unlink_ops']} | {r['comp_w_mbs']} | {r['comp_r_mbs']} | {r['reflink_ms']} |")
PYEOF
}

# Suite A: NVMe Loopback (4 GiB)
run_suite "nvme" "/var/tmp/granfs_bench_nvme.img" 4096 20000 256 512

# Suite B: RAM-backed Loopback (/dev/shm, 1.5 GiB)
run_suite "ram" "/dev/shm/granfs_bench_ram.img" 1536 20000 256 256
