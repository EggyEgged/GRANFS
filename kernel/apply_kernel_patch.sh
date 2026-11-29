#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KVER="6.18.65"
KDIR="${1:-$ROOT_DIR/kernel/linux-$KVER}"
TARBALL="$ROOT_DIR/kernel/linux-$KVER.tar.xz"

if [ ! -d "$KDIR" ]; then
    if [ ! -f "$TARBALL" ]; then
        echo "Downloading Linux $KVER..."
        curl -fL "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-$KVER.tar.xz" -o "$TARBALL"
    fi
    echo "Extracting $TARBALL into $ROOT_DIR/kernel/..."
    tar -xf "$TARBALL" -C "$ROOT_DIR/kernel"
fi

echo "Installing GRANFS kernel sources into $KDIR..."
mkdir -p "$KDIR/fs/granfs"
cp -a "$ROOT_DIR/kernel/fs-granfs/"* "$KDIR/fs/granfs/"
cp -a "$ROOT_DIR/kernel/rust-helpers/granfs.c" "$KDIR/rust/helpers/granfs.c"

if patch -d "$KDIR" -p1 --dry-run -s < "$ROOT_DIR/kernel/patches/linux-6.18.65-granfs.patch" >/dev/null 2>&1; then
    patch -d "$KDIR" -p1 < "$ROOT_DIR/kernel/patches/linux-6.18.65-granfs.patch"
else
    echo "Kernel hook patch appears already applied; skipping patch step."
fi

if [ ! -f "$KDIR/.config" ]; then
    cp "$ROOT_DIR/kernel/configs/granfs-kvm.defconfig" "$KDIR/.config"
    make -C "$KDIR" LLVM=1 olddefconfig
fi

echo "Done! Build with: make -C \"$KDIR\" -j\"\$(nproc)\" LLVM=1 bzImage"
