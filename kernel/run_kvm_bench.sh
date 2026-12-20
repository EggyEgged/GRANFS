#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KDIR="$ROOT_DIR/kernel/linux-6.18.65"
BZIMAGE="$KDIR/arch/x86/boot/bzImage"
INITRD="$ROOT_DIR/kernel/initramfs.cpio.gz"
DISK="$ROOT_DIR/kernel/kvm_nvme.img"
LOG="$ROOT_DIR/benches/results/kvm_run.log"
mkdir -p "$ROOT_DIR/benches/results"

cleanup() {
    rm -f "$DISK"
}
trap cleanup EXIT

rm -f "$DISK"
fallocate -l 4G "$DISK" 2>/dev/null || dd if=/dev/zero of="$DISK" bs=1M count=4096 status=none

echo "Booting custom CONFIG_RUST=y Linux 6.18.65 kernel + granfs.ko in QEMU/KVM (8 vCPUs, 6 GiB RAM)..."
qemu-system-x86_64 \
    -enable-kvm \
    -cpu host \
    -smp 8 \
    -m 6G \
    -mem-prealloc \
    -nographic \
    -no-reboot \
    -kernel "$BZIMAGE" \
    -initrd "$INITRD" \
    -append "console=ttyS0 loglevel=4" \
    -drive "file=$DISK,format=raw,if=virtio,cache=none,aio=io_uring" \
    | tee "$LOG"

echo ""
echo "=== PARSING IN-KERNEL BENCHMARK RESULTS ==="
python3 - "$LOG" "$ROOT_DIR/benches/results" <<'PYEOF'
import csv, math, os, sys

log_path, out_dir = sys.argv[1], sys.argv[2]
suites = {}

with open(log_path) as f:
    for line in f:
        line = line.strip()
        if not line.startswith("KBENCH|"):
            continue
        # Format: KBENCH|suite|fs|seq_w_kbs|seq_r_cold_kbs|rand4k_r_iops|rand4k_w_iops|sync4k_iops|RESULT|fs|c|st|r|rd|u|cw|cr|ref
        p = line.split("|")
        if len(p) < 18:
            continue
        suite = p[1]
        fs = p[2]
        row = {
            "fs": fs,
            "seq_w_mbs": f"{float(p[3])/1024.0:.1f}",
            "seq_r_cold_mbs": f"{float(p[4])/1024.0:.1f}",
            "rand4k_r_iops": f"{float(p[5]):.0f}",
            "rand4k_w_iops": f"{float(p[6]):.0f}",
            "sync4k_iops": f"{float(p[7]):.0f}",
            "small_create_ops": p[10],
            "small_stat_ops": p[11],
            "small_read_ops": p[12],
            "readdir_ops": p[13],
            "small_unlink_ops": p[14],
            "comp_w_mbs": p[15],
            "warm_r_mbs": p[16],
            "reflink_ms": p[17],
        }
        suites.setdefault(suite, []).append(row)

for suite, rows in suites.items():
    csv_path = os.path.join(out_dir, f"kernel_{suite}.csv")
    with open(csv_path, "w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n### In-Kernel Custom Linux 6.18.65 Results ({suite.upper()})")
    print("| Filesystem | Seq W (MB/s) | Seq R Cold (MB/s) | Rand 4K R (IOPS) | Rand 4K W (IOPS) | Sync 4K (IOPS) | Warm R (MB/s) | Reflink 256M (ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| **{r['fs']}** | {r['seq_w_mbs']} | {r['seq_r_cold_mbs']} | {r['rand4k_r_iops']} | {r['rand4k_w_iops']} | {r['sync4k_iops']} | {r['warm_r_mbs']} | {r['reflink_ms']} |")
    print("")
    print("| Filesystem | 2K Create (ops/s) | Stat (ops/s) | 2K Read (ops/s) | Readdir (ent/s) | Unlink (ops/s) | 256M Write+fsync (MB/s) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| **{r['fs']}** | {r['small_create_ops']} | {r['small_stat_ops']} | {r['small_read_ops']} | {r['readdir_ops']} | {r['small_unlink_ops']} | {r['comp_w_mbs']} |")

    by_fs = {r["fs"]: r for r in rows}
    if "granfs" in by_fs and "ext4" in by_fs:
        g, e = by_fs["granfs"], by_fs["ext4"]
        hib = [
            ("Seq Write 1M", "seq_w_mbs"),
            ("Seq Read Cold", "seq_r_cold_mbs"),
            ("Rand 4K Read", "rand4k_r_iops"),
            ("Rand 4K Write", "rand4k_w_iops"),
            ("Sync 4K Commit", "sync4k_iops"),
            ("2K Create", "small_create_ops"),
            ("Stat", "small_stat_ops"),
            ("2K Read", "small_read_ops"),
            ("Readdir", "readdir_ops"),
            ("Unlink", "small_unlink_ops"),
            ("256M Write+fsync", "comp_w_mbs"),
            ("Warm Cached Read", "warm_r_mbs"),
        ]
        r_no_ref, r_all = [], []
        print(f"\n--- IN-KERNEL GRANFS vs EXT4 ({suite.upper()}) ---")
        for label, key in hib:
            gv, ev = float(g[key]), float(e[key])
            ratio = gv / ev if ev > 0 else 1.0
            r_no_ref.append(ratio)
            r_all.append(ratio)
            print(f"  {label:18s}: {ratio:6.2f}x ({(ratio-1)*100:+7.1f}%)")
        rr = float(e["reflink_ms"]) / max(float(g["reflink_ms"]), 0.001)
        r_all.append(rr)
        print(f"  {'Reflink 256M':18s}: {rr:6.2f}x ({(rr-1)*100:+7.1f}%)")
        gm1 = math.exp(sum(math.log(x) for x in r_no_ref) / len(r_no_ref))
        gm2 = math.exp(sum(math.log(x) for x in r_all) / len(r_all))
        print(f"  => Geomean (12 core workloads): {gm1:.2f}x ({(gm1-1)*100:+.1f}%)")
        print(f"  => Geomean (all 13 incl reflink): {gm2:.2f}x ({(gm2-1)*100:+.1f}%)")

print("\n### Phase 4: Opportunistic Dedup-On & Hot-Pack Summary")
with open(log_path) as f:
    for line in f:
        line = line.strip()
        if line.startswith("DEDUP_BENCH|") or line.startswith("HOTPACK_BENCH|"):
            print(" ", line)
PYEOF
