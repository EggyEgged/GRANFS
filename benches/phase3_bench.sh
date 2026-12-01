#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT_DIR/target/release"
RESULTS_DIR="$ROOT_DIR/benches/results"
mkdir -p "$RESULTS_DIR"

STAGE="phase3"
SUITE="both"
BASELINE_STAGE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage) STAGE="$2"; shift 2 ;;
        --suite) SUITE="$2"; shift 2 ;;
        --compare) BASELINE_STAGE="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if ! command -v fio >/dev/null 2>&1; then
    echo "ERROR: fio is required"
    exit 1
fi

ENABLE_URING="$(cat /sys/module/fuse/parameters/enable_uring 2>/dev/null || echo unknown)"
echo "Host kernel: $(uname -r) | fuse.enable_uring=$ENABLE_URING | stage=$STAGE"

umount -l /tmp/granfs_p3_mnt_nvme /tmp/granfs_p3_mnt_ram 2>/dev/null || true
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

fio_lat_pct_us() {
    local SECTION="$1"
    local FIELD="$2"
    local PCT="$3"
    python3 -c "import sys,json; d=json.load(sys.stdin); p=d['jobs'][0]['$SECTION']['$FIELD']['percentile']; print('{:.1f}'.format(p['$PCT']/1000.0))"
}

run_suite() {
    local SUITE_NAME="$1"
    local IMG_PATH="$2"
    local SIZE_MB="$3"
    local SMALL_FILES="$4"
    local DATA_MB="$5"
    local FIO_FILE_MB="$6"
    local OUT_CSV="$RESULTS_DIR/${STAGE}_${SUITE_NAME}.csv"
    local MNT="/tmp/granfs_p3_mnt_${SUITE_NAME}"
    mkdir -p "$MNT"

    echo "fs,transport,enable_uring,seq128k_w_mbs,seq128k_r_cold_mbs,seq128k_r_warm_mbs,rand4k_r_iops,rand4k_w_iops,sync4k_iops,fsync_p50_us,fsync_p99_us,small_create_ops,small_stat_ops,small_read_ops,readdir_ops,small_unlink_ops,comp_rand4k_p50_us,comp_rand4k_p99_us,comp_w_mbs,comp_r_mbs,reflink_ms,rss_mb" > "$OUT_CSV"

    rm -f "$IMG_PATH"
    truncate -s "${SIZE_MB}M" "$IMG_PATH"
    fallocate -l "${SIZE_MB}M" "$IMG_PATH" 2>/dev/null || dd if=/dev/zero of="$IMG_PATH" bs=1M count="$SIZE_MB" status=none

    local LOOP_DEV
    if [[ "$SUITE_NAME" == "nvme" ]]; then
        LOOP_DEV=$(losetup --direct-io=on --show -f "$IMG_PATH")
    else
        LOOP_DEV=$(losetup --show -f "$IMG_PATH")
    fi
    echo "Suite=$SUITE_NAME | loop=$LOOP_DEV | size=${SIZE_MB}MiB"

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

    for FS in granfs-raw granfs-lz4 granfs-blake3 ext4 xfs f2fs; do
        echo ">>> [$SUITE_NAME] $FS ..."
        GRANFS_PID=""
        local TRANSPORT="kernel"

        case "$FS" in
            granfs-raw)
                "$BIN/mkfs-granfs" "$LOOP_DEV" --compress off --checksum crc32c --wal-mb 64 --alloc-groups 16 >/dev/null
                "$BIN/mount-granfs" "$LOOP_DEV" "$MNT" --transport=auto --compress=off >"/tmp/granfs_p3_${FS}.log" 2>&1 &
                GRANFS_PID=$!
                for _ in $(seq 1 50); do mountpoint -q "$MNT" && break; sleep 0.1; done
                TRANSPORT=$(grep -o 'transport=[^ ]*' "/tmp/granfs_p3_${FS}.log" | head -n1 | cut -d= -f2 || echo "unknown")
                ;;
            granfs-lz4)
                "$BIN/mkfs-granfs" "$LOOP_DEV" --compress adaptive --checksum crc32c --wal-mb 64 --alloc-groups 16 >/dev/null
                "$BIN/mount-granfs" "$LOOP_DEV" "$MNT" --transport=auto --compress=adaptive >"/tmp/granfs_p3_${FS}.log" 2>&1 &
                GRANFS_PID=$!
                for _ in $(seq 1 50); do mountpoint -q "$MNT" && break; sleep 0.1; done
                TRANSPORT=$(grep -o 'transport=[^ ]*' "/tmp/granfs_p3_${FS}.log" | head -n1 | cut -d= -f2 || echo "unknown")
                ;;
            granfs-blake3)
                "$BIN/mkfs-granfs" "$LOOP_DEV" --compress adaptive --checksum blake3 --wal-mb 64 --alloc-groups 16 >/dev/null
                "$BIN/mount-granfs" "$LOOP_DEV" "$MNT" --transport=auto --compress=adaptive >"/tmp/granfs_p3_${FS}.log" 2>&1 &
                GRANFS_PID=$!
                for _ in $(seq 1 50); do mountpoint -q "$MNT" && break; sleep 0.1; done
                TRANSPORT=$(grep -o 'transport=[^ ]*' "/tmp/granfs_p3_${FS}.log" | head -n1 | cut -d= -f2 || echo "unknown")
                ;;
            ext4)
                mkfs.ext4 -F -q "$LOOP_DEV"
                mount -t ext4 -o noatime "$LOOP_DEV" "$MNT"
                ;;
            xfs)
                mkfs.xfs -f -q "$LOOP_DEV"
                mount -t xfs -o noatime "$LOOP_DEV" "$MNT"
                ;;
            f2fs)
                mkfs.f2fs -f -q "$LOOP_DEV" >/dev/null
                mount -t f2fs -o noatime "$LOOP_DEV" "$MNT"
                ;;
        esac

        mountpoint -q "$MNT" || { echo "Mount failed for $FS"; cat "/tmp/granfs_p3_${FS}.log" 2>/dev/null || true; exit 1; }

        # 1. 128K Sequential Write (end_fsync=1)
        drop_caches
        local FIO_SW SEQ_W_MBS
        FIO_SW=$(fio --name=seqw --directory="$MNT" --filename=fio_seq.bin --rw=write --bs=128k --size="${FIO_FILE_MB}M" --ioengine=psync --end_fsync=1 --group_reporting --output-format=json)
        SEQ_W_MBS=$(fio_bw_mbs write <<< "$FIO_SW")

        # 2. 128K Sequential Read (cold + warm)
        drop_caches
        local FIO_SR_COLD SEQ_R_COLD_MBS FIO_SR_WARM SEQ_R_WARM_MBS
        FIO_SR_COLD=$(fio --name=seqr_cold --directory="$MNT" --filename=fio_seq.bin --rw=read --bs=128k --size="${FIO_FILE_MB}M" --ioengine=psync --group_reporting --output-format=json)
        SEQ_R_COLD_MBS=$(fio_bw_mbs read <<< "$FIO_SR_COLD")
        FIO_SR_WARM=$(fio --name=seqr_warm --directory="$MNT" --filename=fio_seq.bin --rw=read --bs=128k --size="${FIO_FILE_MB}M" --ioengine=psync --group_reporting --output-format=json)
        SEQ_R_WARM_MBS=$(fio_bw_mbs read <<< "$FIO_SR_WARM")

        # 3. 4K Random Read / Write (direct=1, io_uring, QD=32, 4 jobs, 5s)
        drop_caches
        local FIO_RR RAND4K_R_IOPS FIO_RW RAND4K_W_IOPS
        FIO_RR=$(fio --name=randr --directory="$MNT" --filename=fio_seq.bin --rw=randread --bs=4k --size="${FIO_FILE_MB}M" --ioengine=io_uring --iodepth=32 --numjobs=4 --direct=1 --time_based --runtime=5 --group_reporting --output-format=json)
        RAND4K_R_IOPS=$(fio_iops read <<< "$FIO_RR")

        drop_caches
        FIO_RW=$(fio --name=randw --directory="$MNT" --filename=fio_seq.bin --rw=randwrite --bs=4k --size="${FIO_FILE_MB}M" --ioengine=io_uring --iodepth=32 --numjobs=4 --direct=1 --time_based --runtime=5 --group_reporting --output-format=json)
        RAND4K_W_IOPS=$(fio_iops write <<< "$FIO_RW")

        # 4. fsync p50/p99 latency + Sync 4K IOPS
        drop_caches
        local FIO_SYNC SYNC4K_IOPS FSYNC_P50 FSYNC_P99
        FIO_SYNC=$(fio --name=syncw --directory="$MNT" --rw=randwrite --bs=4k --size=32M --ioengine=psync --numjobs=4 --fsync=1 --time_based --runtime=5 --group_reporting --output-format=json)
        SYNC4K_IOPS=$(fio_iops write <<< "$FIO_SYNC")
        FSYNC_P50=$(fio_lat_pct_us sync lat_ns 50.000000 <<< "$FIO_SYNC")
        FSYNC_P99=$(fio_lat_pct_us sync lat_ns 99.000000 <<< "$FIO_SYNC")

        rm -f "$MNT"/fio_seq.bin "$MNT"/syncw.*

        # 5. Compressed-extent 4K random read latency (realistic compressible JSONL data)
        local COMP_FILE="$MNT/comp_rand.jsonl"
        python3 - "$COMP_FILE" "$DATA_MB" <<'PYEOF'
import sys
path, mb = sys.argv[1], int(sys.argv[2])
block = (b'{"ts":1732890000,"level":"INFO","service":"granola-node","msg":"storage extent ok","ok":true}\n' * 1024)[:65536]
with open(path, "wb") as f:
    for _ in range(mb * 16):
        f.write(block)
    f.flush()
PYEOF
        sync
        drop_caches
        local FIO_COMP_R COMP_P50 COMP_P99
        FIO_COMP_R=$(fio --name=comprand --filename="$COMP_FILE" --rw=randread --bs=4k --size="${DATA_MB}M" --ioengine=io_uring --iodepth=16 --numjobs=4 --direct=1 --time_based --runtime=5 --group_reporting --output-format=json)
        COMP_P50=$(fio_lat_pct_us read clat_ns 50.000000 <<< "$FIO_COMP_R")
        COMP_P99=$(fio_lat_pct_us read clat_ns 99.000000 <<< "$FIO_COMP_R")
        rm -f "$COMP_FILE"

        # 6. Multi-threaded metadata create / stat / read / readdir / unlink + compressible throughput + reflink
        drop_caches
        local META_LINE
        META_LINE=$("$BIN/meta-bench" "$MNT" --label "$FS" --threads 8 --small-files "$SMALL_FILES" --data-mb "$DATA_MB" | grep '^RESULT|')
        IFS='|' read -r _ _ S_CREATE S_STAT S_READ S_READDIR S_UNLINK COMP_W COMP_R REFLINK_MS <<< "$META_LINE"

        local RSS_MB="N/A"
        if [ -n "$GRANFS_PID" ] && [ -r "/proc/$GRANFS_PID/status" ]; then
            local RSS_KB
            RSS_KB=$(awk '/VmRSS:/ {print $2}' "/proc/$GRANFS_PID/status")
            RSS_MB=$(python3 -c "print(f'{${RSS_KB:-0}/1024:.1f}')")
        fi

        echo "$FS,$TRANSPORT,$ENABLE_URING,$SEQ_W_MBS,$SEQ_R_COLD_MBS,$SEQ_R_WARM_MBS,$RAND4K_R_IOPS,$RAND4K_W_IOPS,$SYNC4K_IOPS,$FSYNC_P50,$FSYNC_P99,$S_CREATE,$S_STAT,$S_READ,$S_READDIR,$S_UNLINK,$COMP_P50,$COMP_P99,$COMP_W,$COMP_R,$REFLINK_MS,$RSS_MB" >> "$OUT_CSV"

        umount "$MNT"
        if [ -n "$GRANFS_PID" ]; then
            wait "$GRANFS_PID" 2>/dev/null || true
            GRANFS_PID=""
        fi
    done

    echo ""
    echo "=== Results: $OUT_CSV ==="
    cat "$OUT_CSV"

    if [[ -n "$BASELINE_STAGE" && -f "$RESULTS_DIR/${BASELINE_STAGE}_${SUITE_NAME}.csv" ]]; then
        python3 - "$RESULTS_DIR/${BASELINE_STAGE}_${SUITE_NAME}.csv" "$OUT_CSV" <<'PYEOF'
import csv, sys
with open(sys.argv[1]) as f:
    base = {r['fs']: r for r in csv.DictReader(f)}
with open(sys.argv[2]) as f:
    cur = {r['fs']: r for r in csv.DictReader(f)}
print("\n--- Delta vs baseline ---")
metrics = ["seq128k_w_mbs", "seq128k_r_cold_mbs", "rand4k_r_iops", "rand4k_w_iops", "sync4k_iops", "fsync_p99_us", "small_create_ops", "small_stat_ops", "small_read_ops", "small_unlink_ops", "comp_rand4k_p99_us"]
for fs in cur:
    if fs not in base:
        continue
    diffs = []
    for m in metrics:
        b, c = float(base[fs][m]), float(cur[fs][m])
        pct = ((c - b) / b * 100.0) if b else 0.0
        diffs.append(f"{m}={c:.1f} ({pct:+.1f}%)")
    print(f"{fs}: " + ", ".join(diffs))
PYEOF
    fi
}

if [[ "$SUITE" == "nvme" || "$SUITE" == "both" ]]; then
    run_suite "nvme" "/var/tmp/granfs_p3_nvme.img" 4096 20000 256 512
fi
if [[ "$SUITE" == "ram" || "$SUITE" == "both" ]]; then
    run_suite "ram" "/dev/shm/granfs_p3_ram.img" 1536 20000 256 256
fi
