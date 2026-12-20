use clap::Parser;
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "live")]
    mode: String,
    #[arg(long, default_value = "/var/tmp/granfs_verify")]
    dir: String,
}

const FS_IOC_GETFLAGS: libc::Ioctl = 0x8008_6601u32 as libc::Ioctl;
const FS_IOC_SETFLAGS: libc::Ioctl = 0x4008_6602u32 as libc::Ioctl;
const FITRIM: libc::Ioctl = 0xC018_5879u32 as libc::Ioctl;
const FS_IOC_FIEMAP: libc::Ioctl = 0xC020_660Bu32 as libc::Ioctl;
const GRANFS_IOC_RESIZE_FS: libc::Ioctl = 0x4010_4701u32 as libc::Ioctl;
const GRANFS_IOC_ENABLE_VERITY: libc::Ioctl = 0xC040_4705u32 as libc::Ioctl;
const GRANFS_IOC_MEASURE_VERITY: libc::Ioctl = 0x8040_4706u32 as libc::Ioctl;
const GRANFS_IOC_PACK_HOT: libc::Ioctl = 0xC040_470Bu32 as libc::Ioctl;

#[repr(C)]
#[derive(Clone, Copy)]
struct GranfsPackHotEntry {
    fd: i32,
    flags: u32,
    page_offset: u64,
}

#[repr(C)]
struct GranfsPackHotArgs {
    entries_ptr: u64,
    entry_count: u32,
    flags: u32,
    out_pack_id: u64,
    out_pack_phys_start: u64,
    out_pack_blocks: u32,
    out_inodes_packed: u32,
    reserved: [u64; 3],
}

const _: () = assert!(std::mem::size_of::<GranfsPackHotEntry>() == 16);
const _: () = assert!(std::mem::size_of::<GranfsPackHotArgs>() == 64);
const GRANFS_IOC_TX_BEGIN: libc::Ioctl = 0xC020_4707u32 as libc::Ioctl;
const GRANFS_IOC_TX_COMMIT: libc::Ioctl = 0xC020_4708u32 as libc::Ioctl;
const GRANFS_IOC_TX_ABORT: libc::Ioctl = 0x0000_4709u32 as libc::Ioctl;
const GRANFS_IOC_TX_UNLINK: libc::Ioctl = 0x4018_470Au32 as libc::Ioctl;
const FICLONE: libc::Ioctl = 0x4004_9409u32 as libc::Ioctl;
const FICLONERANGE: libc::Ioctl = 0x4020_940Du32 as libc::Ioctl;
const FS_IMMUTABLE_FL: libc::c_long = 0x0000_0010;
const FS_APPEND_FL: libc::c_long = 0x0000_0020;
const FS_VERITY_FL: libc::c_long = 0x0010_0000;
const STATX_ATTR_VERITY: u64 = 0x0010_0000;
const TX_UNLINK_RMDIR: u32 = 1 << 1;

#[repr(C)]
struct GranfsVerityEnableArgs {
    version: u32,
    hash_alg: u32,
    block_size: u32,
    flags: u32,
    data_size: u64,
    hash_blocks: u64,
    root_hash: [u8; 32],
}

#[repr(C)]
struct GranfsVerityMeasureArgs {
    version: u32,
    hash_alg: u32,
    block_size: u32,
    levels: u32,
    data_size: u64,
    hash_blocks: u64,
    root_hash: [u8; 32],
}

#[repr(C)]
struct GranfsTxBeginArgs {
    flags: u32,
    tx_fd: i32,
    tx_id: u64,
    reserved: [u64; 2],
}

#[repr(C)]
#[derive(Debug)]
struct GranfsTxCommitArgs {
    flags: u32,
    _pad: u32,
    generation: u64,
    committed_inodes: u64,
    reserved: u64,
}

#[repr(C)]
struct GranfsTxUnlinkArgs {
    path_ptr: u64,
    path_len: u32,
    flags: u32,
    reserved: u64,
}

#[repr(C)]
struct FileCloneRange {
    src_fd: i64,
    src_offset: u64,
    src_length: u64,
    dest_offset: u64,
}

fn enable_verity(f: &File) -> GranfsVerityEnableArgs {
    let mut a = GranfsVerityEnableArgs {
        version: granfs_core::verity::VERITY_VERSION as u32,
        hash_alg: granfs_core::verity::VERITY_HASH_ALG_BLAKE3 as u32,
        block_size: granfs_core::verity::VERITY_BLOCK_SIZE as u32,
        flags: 0,
        data_size: 0,
        hash_blocks: 0,
        root_hash: [0u8; 32],
    };
    let rc = unsafe { libc::ioctl(f.as_raw_fd(), GRANFS_IOC_ENABLE_VERITY, &mut a) };
    assert!(
        rc == 0,
        "GRANFS_IOC_ENABLE_VERITY failed: {}",
        std::io::Error::last_os_error()
    );
    a
}

fn measure_verity(f: &File) -> GranfsVerityMeasureArgs {
    let mut a = GranfsVerityMeasureArgs {
        version: 0,
        hash_alg: 0,
        block_size: 0,
        levels: 0,
        data_size: 0,
        hash_blocks: 0,
        root_hash: [0u8; 32],
    };
    let rc = unsafe { libc::ioctl(f.as_raw_fd(), GRANFS_IOC_MEASURE_VERITY, &mut a) };
    assert!(
        rc == 0,
        "GRANFS_IOC_MEASURE_VERITY failed: {}",
        std::io::Error::last_os_error()
    );
    a
}

fn statfs_bfree(path: &Path) -> u64 {
    let f = File::open(path).expect("open for statfs");
    let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
    check(unsafe { libc::fstatfs(f.as_raw_fd(), &mut sfs) }, "fstatfs");
    sfs.f_bfree
}

fn force_sync_ckpt(path: &Path) {
    unsafe { libc::sync() };
    let mut cur = path;
    loop {
        let ctl = cur.join(".granfs").join("ctl");
        if ctl.exists() {
            let mut f = OpenOptions::new().write(true).open(&ctl).expect("open ctl");
            f.write_all(b"checkpoint\n").expect("write checkpoint");
            return;
        }
        match cur.parent() {
            Some(p) => cur = p,
            None => return,
        }
    }
}

fn tx_begin(dir_f: &File) -> (i32, u64) {
    let mut a = GranfsTxBeginArgs {
        flags: 0,
        tx_fd: -1,
        tx_id: 0,
        reserved: [0; 2],
    };
    let rc = unsafe { libc::ioctl(dir_f.as_raw_fd(), GRANFS_IOC_TX_BEGIN, &mut a) };
    assert!(
        rc == 0,
        "GRANFS_IOC_TX_BEGIN failed: {}",
        std::io::Error::last_os_error()
    );
    assert!(a.tx_fd >= 0);
    (a.tx_fd, a.tx_id)
}

fn tx_commit_raw(tx_fd: i32) -> Result<GranfsTxCommitArgs, i32> {
    let mut a = GranfsTxCommitArgs {
        flags: 0,
        _pad: 0,
        generation: 0,
        committed_inodes: 0,
        reserved: 0,
    };
    let rc = unsafe { libc::ioctl(tx_fd, GRANFS_IOC_TX_COMMIT, &mut a) };
    if rc == 0 {
        Ok(a)
    } else {
        Err(std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO))
    }
}

fn tx_abort(tx_fd: i32) {
    let rc = unsafe { libc::ioctl(tx_fd, GRANFS_IOC_TX_ABORT, 0) };
    assert!(
        rc == 0,
        "GRANFS_IOC_TX_ABORT failed: {}",
        std::io::Error::last_os_error()
    );
}

fn tx_unlink(tx_fd: i32, rel: &str, flags: u32) {
    let b = rel.as_bytes();
    let a = GranfsTxUnlinkArgs {
        path_ptr: b.as_ptr() as u64,
        path_len: b.len() as u32,
        flags,
        reserved: 0,
    };
    let rc = unsafe { libc::ioctl(tx_fd, GRANFS_IOC_TX_UNLINK, &a) };
    assert!(
        rc == 0,
        "GRANFS_IOC_TX_UNLINK({rel}) failed: {}",
        std::io::Error::last_os_error()
    );
}

fn openat_file(dir_fd: i32, rel: &str, flags: i32, mode: u32) -> File {
    let c = cstr(rel);
    let fd = unsafe { libc::openat(dir_fd, c.as_ptr(), flags, mode) };
    assert!(
        fd >= 0,
        "openat({rel}) failed: {}",
        std::io::Error::last_os_error()
    );
    unsafe { std::os::unix::io::FromRawFd::from_raw_fd(fd) }
}

fn assert_mmap_read_sigbus(path: &Path) {
    let f = File::open(path).expect("open victim for mmap");
    let len = f.metadata().unwrap().len() as usize;
    assert!(len >= 4096);
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork failed");
    if pid == 0 {
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            unsafe { libc::_exit(2) };
        }
        let v = unsafe { std::ptr::read_volatile(ptr as *const u8) };
        let _ = v;
        unsafe { libc::_exit(0) };
    }
    let mut status: i32 = 0;
    check(
        unsafe { libc::waitpid(pid, &mut status, 0) },
        "waitpid mmap",
    );
    assert!(
        libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGBUS,
        "expected SIGBUS reading tampered mmap {}, got status={status:#x}",
        path.display()
    );
}

fn assert_direct_read_eio(path: &Path) {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .expect("open victim O_DIRECT");
    let mut buf = vec![0u8; 8192];
    let mis = (buf.as_ptr() as usize) % 4096;
    let off = if mis == 0 { 0 } else { 4096 - mis };
    let nr = unsafe {
        libc::pread(
            f.as_raw_fd(),
            buf[off..off + 4096].as_mut_ptr().cast(),
            4096,
            0,
        )
    };
    let err = std::io::Error::last_os_error().raw_os_error();
    assert!(
        nr < 0 && err == Some(libc::EIO),
        "expected O_DIRECT EIO on {}, got nr={nr} err={err:?}",
        path.display()
    );
}

fn make_verity_fuzz_images(out_dir: &Path) {
    use granfs_core::btree_v3::{
        ALLOC_ITEM_AG_DESC, ALLOC_ITEM_FREE_RUN, AllocAgDescItem, BTreeKey, INODE_FLAG_HAS_VERITY,
        META_ITEM_DIR_HASH, META_ITEM_DIR_INDEX, META_ITEM_EXTENT, META_ITEM_INODE,
        META_ITEM_VERITY_EXTENT, META_ITEM_VERITY_ROOT, MetaDirHashEntry, MetaDirIndexItem,
        MetaExtentItem, MetaInodeItem, bulk_load_nodes, encode_dir_hash_bucket, fnv1a_64,
    };
    use granfs_core::format::{
        BLOCK_SIZE_USIZE, INODE_F_VERITY, NODE_TYPE_ALLOC, NODE_TYPE_META, NODE_TYPE_SNAP, ROOT_INO,
    };
    use granfs_core::verity::MetaVerityRootItem;
    use granfs_core::{ChecksumMode, CompressionMode, GranFs, MkfsOptions, Timestamp};
    use granfs_io::BlockDevice;

    let ts = Timestamp { sec: 1, nsec: 0 };
    let valid_vr = MetaVerityRootItem::new(8192, 1, 1, [0x22u8; 32]);
    let mut bad_hdr = valid_vr.encode();
    bad_hdr[0] = 9;
    bad_hdr[1] = 9;
    bad_hdr[4..8].copy_from_slice(&0xFFu32.to_le_bytes());

    let mut bad_size = valid_vr.encode();
    bad_size[8..16].copy_from_slice(&4096u64.to_le_bytes());

    let cases: [(&str, [u8; 88], Option<MetaExtentItem>); 4] = [
        ("fuzz15_verity_bad_hdr.img", bad_hdr, None),
        ("fuzz16_verity_bad_size_hash.img", bad_size, None),
        ("fuzz17_verity_missing_extent.img", valid_vr.encode(), None),
        (
            "fuzz18_verity_oob_extent.img",
            valid_vr.encode(),
            Some(MetaExtentItem {
                logical_len: 4096,
                phys_block: 99_999,
                phys_blocks: 1,
                birth_gen: 2,
            }),
        ),
    ];

    for (fname, vr_bytes, vr_ext_opt) in cases {
        let img = out_dir.join(fname);
        let dev = BlockDevice::create_image(&img, 16 * 1024 * 1024, true).unwrap();
        let mut sb = GranFs::mkfs_v3(
            dev.clone(),
            MkfsOptions {
                label: "VFUZZ".into(),
                wal_mb: 2,
                compression: CompressionMode::Off,
                checksum: ChecksumMode::Crc32c,
                alloc_groups: 4,
            },
        )
        .unwrap();
        let mut next_blk = sb.data_start_block;
        let data_phys = next_blk;
        next_blk += 2;
        dev.write_blocks(data_phys, &[0u8; 8192]).unwrap();

        let dir_name = b"evil";
        let h = fnv1a_64(dir_name);
        let mut meta_items: Vec<(BTreeKey, Vec<u8>)> = vec![
            (
                BTreeKey::new(ROOT_INO, META_ITEM_INODE, 0),
                MetaInodeItem {
                    mode: 0o040755,
                    uid: 0,
                    gid: 0,
                    nlink: 2,
                    rdev: 0,
                    fs_flags: 0,
                    size: 0,
                    atime: ts,
                    mtime: ts,
                    ctime: ts,
                    inline_flags: 0,
                    dir_next_seq: 1,
                    extent_count_hint: 0,
                }
                .encode(),
            ),
            (
                BTreeKey::new(ROOT_INO, META_ITEM_DIR_HASH, h),
                encode_dir_hash_bucket(&[MetaDirHashEntry {
                    child_ino: 2,
                    d_type: 8,
                    dir_seq: 0,
                    name: dir_name.to_vec(),
                }])
                .unwrap(),
            ),
            (
                BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 0),
                MetaDirIndexItem {
                    child_ino: 2,
                    d_type: 8,
                    name: dir_name.to_vec(),
                }
                .encode()
                .unwrap(),
            ),
            (
                BTreeKey::new(2, META_ITEM_INODE, 0),
                MetaInodeItem {
                    mode: 0o100644,
                    uid: 0,
                    gid: 0,
                    nlink: 1,
                    rdev: 0,
                    fs_flags: INODE_F_VERITY,
                    size: 8192,
                    atime: ts,
                    mtime: ts,
                    ctime: ts,
                    inline_flags: INODE_FLAG_HAS_VERITY,
                    dir_next_seq: 0,
                    extent_count_hint: 1,
                }
                .encode(),
            ),
            (
                BTreeKey::new(2, META_ITEM_EXTENT, 0),
                MetaExtentItem {
                    logical_len: 8192,
                    phys_block: data_phys,
                    phys_blocks: 2,
                    birth_gen: 2,
                }
                .encode(),
            ),
            (
                BTreeKey::new(2, META_ITEM_VERITY_ROOT, 0),
                vr_bytes.to_vec(),
            ),
        ];
        if let Some(vr_ext) = vr_ext_opt {
            meta_items.push((
                BTreeKey::new(2, META_ITEM_VERITY_EXTENT, 0),
                vr_ext.encode(),
            ));
        }
        meta_items.sort_by_key(|(k, _)| *k);

        let (meta_root, meta_h, meta_nodes, snap_root, snap_h, snap_nodes) = {
            let mut alloc_blk = || -> granfs_core::FsResult<u64> {
                let b = next_blk;
                next_blk += 1;
                Ok(b)
            };
            let (mr, mh, mn) =
                bulk_load_nodes(meta_items, NODE_TYPE_META, 2, sb.uuid, &mut alloc_blk).unwrap();
            let (sr, sh, sn) =
                bulk_load_nodes(Vec::new(), NODE_TYPE_SNAP, 2, sb.uuid, &mut alloc_blk).unwrap();
            (mr, mh, mn, sr, sh, sn)
        };
        let alloc_reserve = next_blk + 4;
        let ag_size = sb.ag_size_blocks;
        let mut alloc_items: Vec<(BTreeKey, Vec<u8>)> = Vec::new();
        for ag in 0..sb.num_alloc_groups {
            let ag_s = sb.data_start_block + ag as u64 * ag_size;
            let ag_e = (ag_s + ag_size).min(sb.total_blocks);
            let ag_len = ag_e.saturating_sub(ag_s);
            alloc_items.push((
                BTreeKey::new(ag as u64, ALLOC_ITEM_AG_DESC, 0),
                AllocAgDescItem {
                    start_block: ag_s,
                    total_blocks: ag_len,
                }
                .encode(),
            ));
            let fs = ag_s.max(alloc_reserve);
            if fs < ag_e {
                alloc_items.push((
                    BTreeKey::new(ag as u64, ALLOC_ITEM_FREE_RUN, fs),
                    (ag_e - fs).to_le_bytes().to_vec(),
                ));
            }
        }
        alloc_items.sort_by_key(|(k, _)| *k);
        let mut alloc_blk2 = || -> granfs_core::FsResult<u64> {
            let b = next_blk;
            next_blk += 1;
            Ok(b)
        };
        let (alloc_root, alloc_h, alloc_nodes) =
            bulk_load_nodes(alloc_items, NODE_TYPE_ALLOC, 2, sb.uuid, &mut alloc_blk2).unwrap();
        assert!(next_blk <= alloc_reserve);

        for (b, buf) in meta_nodes
            .iter()
            .chain(snap_nodes.iter())
            .chain(alloc_nodes.iter())
        {
            dev.write_blocks(*b, buf).unwrap();
        }
        sb.generation = 2;
        sb.next_ino = 3;
        sb.live_inode_count = 2;
        sb.meta_root_block = meta_root;
        sb.meta_tree_height = meta_h;
        sb.snap_root_block = snap_root;
        sb.snap_tree_height = snap_h;
        sb.alloc_root_block = alloc_root;
        sb.alloc_tree_height = alloc_h;
        let sbb: [u8; BLOCK_SIZE_USIZE] = sb.encode();
        dev.write_blocks(0, &sbb).unwrap();
        dev.write_blocks(1, &sbb).unwrap();
    }
    println!("Generated 4 mountable hostile verity fuzz images (fuzz15..fuzz18).");

    // 19..21: Genuine mountable v3 images with crafted hostile META_ITEM_HOT_PACK items on /evil (ino=2).
    use granfs_core::btree_v3::{
        EXTENT_F_HOT_PACK, HOT_PACK_VERSION, INODE_FLAG_HAS_HOT_PACK, INODE_FLAG_INLINE,
        MAX_HOT_PACK_BLOCKS, META_ITEM_HOT_PACK, META_ITEM_INLINE_DATA, MetaHotPackItem,
    };

    let hp_oob = MetaHotPackItem {
        version: HOT_PACK_VERSION,
        flags: EXTENT_F_HOT_PACK,
        pad: 0,
        pack_blocks: 2,
        pack_id: 1,
        pack_phys_start: 99_999,
        reserved: 0,
    };
    let hp_oversize = MetaHotPackItem {
        version: HOT_PACK_VERSION,
        flags: EXTENT_F_HOT_PACK,
        pad: 0,
        pack_blocks: MAX_HOT_PACK_BLOCKS + 1,
        pack_id: 2,
        pack_phys_start: 2048,
        reserved: 0,
    };
    let mut hp_bad_ver = MetaHotPackItem::new(3, 2048, 2).encode();
    hp_bad_ver[0] = 99;

    let hp_cases: [(&str, bool, [u8; 32]); 3] = [
        ("fuzz19_hotpack_oob_phys.img", false, hp_oob.encode()),
        (
            "fuzz20_hotpack_oversize_blocks.img",
            false,
            hp_oversize.encode(),
        ),
        ("fuzz21_hotpack_bad_ver_inline.img", true, hp_bad_ver),
    ];

    for (fname, is_inline, hp_bytes) in hp_cases {
        let img = out_dir.join(fname);
        let dev = BlockDevice::create_image(&img, 16 * 1024 * 1024, true).unwrap();
        let mut sb = GranFs::mkfs_v3(
            dev.clone(),
            MkfsOptions {
                label: "HFUZZ".into(),
                wal_mb: 2,
                compression: CompressionMode::Off,
                checksum: ChecksumMode::Crc32c,
                alloc_groups: 4,
            },
        )
        .unwrap();
        let mut next_blk = sb.data_start_block;
        let data_phys = next_blk;
        if !is_inline {
            next_blk += 2;
            dev.write_blocks(data_phys, &[0u8; 8192]).unwrap();
        }
        let dir_name = b"evil";
        let h = fnv1a_64(dir_name);
        let mut meta_items: Vec<(BTreeKey, Vec<u8>)> = vec![
            (
                BTreeKey::new(ROOT_INO, META_ITEM_INODE, 0),
                MetaInodeItem {
                    mode: 0o040755,
                    uid: 0,
                    gid: 0,
                    nlink: 2,
                    rdev: 0,
                    fs_flags: 0,
                    size: 0,
                    atime: ts,
                    mtime: ts,
                    ctime: ts,
                    inline_flags: 0,
                    dir_next_seq: 1,
                    extent_count_hint: 0,
                }
                .encode(),
            ),
            (
                BTreeKey::new(ROOT_INO, META_ITEM_DIR_HASH, h),
                encode_dir_hash_bucket(&[MetaDirHashEntry {
                    child_ino: 2,
                    d_type: 8,
                    dir_seq: 0,
                    name: dir_name.to_vec(),
                }])
                .unwrap(),
            ),
            (
                BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, 0),
                MetaDirIndexItem {
                    child_ino: 2,
                    d_type: 8,
                    name: dir_name.to_vec(),
                }
                .encode()
                .unwrap(),
            ),
            (
                BTreeKey::new(2, META_ITEM_INODE, 0),
                MetaInodeItem {
                    mode: 0o100644,
                    uid: 0,
                    gid: 0,
                    nlink: 1,
                    rdev: 0,
                    fs_flags: 0,
                    size: if is_inline { 4 } else { 8192 },
                    atime: ts,
                    mtime: ts,
                    ctime: ts,
                    inline_flags: INODE_FLAG_HAS_HOT_PACK
                        | if is_inline { INODE_FLAG_INLINE } else { 0 },
                    dir_next_seq: 0,
                    extent_count_hint: if is_inline { 0 } else { 1 },
                }
                .encode(),
            ),
            (BTreeKey::new(2, META_ITEM_HOT_PACK, 0), hp_bytes.to_vec()),
        ];
        if is_inline {
            meta_items.push((BTreeKey::new(2, META_ITEM_INLINE_DATA, 0), b"evil".to_vec()));
        } else {
            meta_items.push((
                BTreeKey::new(2, META_ITEM_EXTENT, 0),
                MetaExtentItem {
                    logical_len: 8192,
                    phys_block: data_phys,
                    phys_blocks: 2,
                    birth_gen: 2,
                }
                .encode(),
            ));
        }
        meta_items.sort_by_key(|(k, _)| *k);

        let (meta_root, meta_h, meta_nodes, snap_root, snap_h, snap_nodes) = {
            let mut alloc_blk = || -> granfs_core::FsResult<u64> {
                let b = next_blk;
                next_blk += 1;
                Ok(b)
            };
            let (mr, mh, mn) =
                bulk_load_nodes(meta_items, NODE_TYPE_META, 2, sb.uuid, &mut alloc_blk).unwrap();
            let (sr, sh, sn) =
                bulk_load_nodes(Vec::new(), NODE_TYPE_SNAP, 2, sb.uuid, &mut alloc_blk).unwrap();
            (mr, mh, mn, sr, sh, sn)
        };
        let alloc_reserve = next_blk + 4;
        let ag_size = sb.ag_size_blocks;
        let mut alloc_items: Vec<(BTreeKey, Vec<u8>)> = Vec::new();
        for ag in 0..sb.num_alloc_groups {
            let ag_s = sb.data_start_block + ag as u64 * ag_size;
            let ag_e = (ag_s + ag_size).min(sb.total_blocks);
            let ag_len = ag_e.saturating_sub(ag_s);
            alloc_items.push((
                BTreeKey::new(ag as u64, ALLOC_ITEM_AG_DESC, 0),
                AllocAgDescItem {
                    start_block: ag_s,
                    total_blocks: ag_len,
                }
                .encode(),
            ));
            let fs = ag_s.max(alloc_reserve);
            if fs < ag_e {
                alloc_items.push((
                    BTreeKey::new(ag as u64, ALLOC_ITEM_FREE_RUN, fs),
                    (ag_e - fs).to_le_bytes().to_vec(),
                ));
            }
        }
        alloc_items.sort_by_key(|(k, _)| *k);
        let mut alloc_blk2 = || -> granfs_core::FsResult<u64> {
            let b = next_blk;
            next_blk += 1;
            Ok(b)
        };
        let (alloc_root, alloc_h, alloc_nodes) =
            bulk_load_nodes(alloc_items, NODE_TYPE_ALLOC, 2, sb.uuid, &mut alloc_blk2).unwrap();
        assert!(next_blk <= alloc_reserve);

        for (b, buf) in meta_nodes
            .iter()
            .chain(snap_nodes.iter())
            .chain(alloc_nodes.iter())
        {
            dev.write_blocks(*b, buf).unwrap();
        }
        sb.generation = 2;
        sb.next_ino = 3;
        sb.live_inode_count = 2;
        sb.meta_root_block = meta_root;
        sb.meta_tree_height = meta_h;
        sb.snap_root_block = snap_root;
        sb.snap_tree_height = snap_h;
        sb.alloc_root_block = alloc_root;
        sb.alloc_tree_height = alloc_h;
        let sbb: [u8; BLOCK_SIZE_USIZE] = sb.encode();
        dev.write_blocks(0, &sbb).unwrap();
        dev.write_blocks(1, &sbb).unwrap();
    }
    println!("Generated 3 mountable hostile hot-pack fuzz images (fuzz19..fuzz21).");
}

#[repr(C)]
struct FstrimRange {
    start: u64,
    len: u64,
    minlen: u64,
}

#[repr(C)]
struct GranfsResizeArgs {
    new_total_blocks: u64,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FiemapExtent {
    fe_logical: u64,
    fe_physical: u64,
    fe_length: u64,
    fe_reserved64: [u64; 2],
    fe_flags: u32,
    fe_reserved: [u32; 3],
}

#[repr(C)]
struct FiemapWithExtents<const N: usize> {
    fm_start: u64,
    fm_length: u64,
    fm_flags: u32,
    fm_mapped_extents: u32,
    fm_extent_count: u32,
    fm_reserved: u32,
    fm_extents: [FiemapExtent; N],
}

fn first_fiemap_phys(f: &File) -> u64 {
    let mut fm = FiemapWithExtents {
        fm_start: 0,
        fm_length: u64::MAX,
        fm_flags: 0,
        fm_mapped_extents: 0,
        fm_extent_count: 8,
        fm_reserved: 0,
        fm_extents: [FiemapExtent {
            fe_logical: 0,
            fe_physical: 0,
            fe_length: 0,
            fe_reserved64: [0; 2],
            fe_flags: 0,
            fe_reserved: [0; 3],
        }; 8],
    };
    let rc = unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_FIEMAP, &mut fm as *mut _) };
    assert!(
        rc >= 0,
        "FS_IOC_FIEMAP failed: {}",
        std::io::Error::last_os_error()
    );
    assert!(fm.fm_mapped_extents >= 1, "expected >= 1 mapped extent");
    fm.fm_extents[0].fe_physical
}

fn fiemap_phys_at(f: &File, off: u64) -> u64 {
    let mut fm = FiemapWithExtents {
        fm_start: off,
        fm_length: 4096,
        fm_flags: 0,
        fm_mapped_extents: 0,
        fm_extent_count: 8,
        fm_reserved: 0,
        fm_extents: [FiemapExtent {
            fe_logical: 0,
            fe_physical: 0,
            fe_length: 0,
            fe_reserved64: [0; 2],
            fe_flags: 0,
            fe_reserved: [0; 3],
        }; 8],
    };
    let rc = unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_FIEMAP, &mut fm as *mut _) };
    assert!(
        rc >= 0,
        "FS_IOC_FIEMAP at {off} failed: {}",
        std::io::Error::last_os_error()
    );
    assert!(
        fm.fm_mapped_extents >= 1,
        "expected mapped extent at offset {off}"
    );
    let e = fm.fm_extents[0];
    assert!(off >= e.fe_logical && off < e.fe_logical + e.fe_length);
    e.fe_physical + (off - e.fe_logical)
}

fn drop_caches_guest() {
    let _ = std::fs::write("/proc/sys/vm/drop_caches", "3\n");
}

fn pattern_page(tag: u8, page_idx: usize) -> Vec<u8> {
    let mut out = vec![0u8; 4096];
    for (i, b) in out.iter_mut().enumerate() {
        let mut x = ((tag as u64) << 32) ^ ((page_idx as u64) << 12) ^ (i as u64);
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        *b = (x ^ (x >> 27)) as u8;
    }
    out
}

fn pack_hot_ioctl(files: &[&File], pairs: &[(usize, u64)]) -> GranfsPackHotArgs {
    let entries: Vec<GranfsPackHotEntry> = pairs
        .iter()
        .map(|&(fi, off)| GranfsPackHotEntry {
            fd: files[fi].as_raw_fd(),
            flags: 0,
            page_offset: off,
        })
        .collect();
    let mut args = GranfsPackHotArgs {
        entries_ptr: entries.as_ptr() as u64,
        entry_count: entries.len() as u32,
        flags: 0,
        out_pack_id: 0,
        out_pack_phys_start: 0,
        out_pack_blocks: 0,
        out_inodes_packed: 0,
        reserved: [0; 3],
    };
    let rc = unsafe { libc::ioctl(files[0].as_raw_fd(), GRANFS_IOC_PACK_HOT, &mut args) };
    assert!(
        rc == 0,
        "GRANFS_IOC_PACK_HOT failed: {}",
        std::io::Error::last_os_error()
    );
    args
}

fn run_hotpack_live(base: &Path, ctl_mnt: &Path) {
    use std::os::unix::fs::MetadataExt;
    std::fs::create_dir_all(base).unwrap();
    let stats = ctl_mnt.join(".granfs").join("stats");

    // Create 4 files interleaved with padding so hot pages live at scattered physical offsets.
    let names = ["a.bin", "b.bin", "c.bin", "sealed.bin"];
    let mut orig_data: Vec<Vec<u8>> = Vec::new();
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    for (idx, name) in names.iter().enumerate() {
        let p = base.join(name);
        let mut buf = Vec::with_capacity(16 * 4096);
        for pg in 0..16usize {
            buf.extend_from_slice(&pattern_page((idx + 1) as u8, pg));
        }
        std::fs::write(&p, &buf).unwrap();
        File::open(&p).unwrap().sync_all().unwrap();
        orig_data.push(buf);
        paths.push(p);

        let pad = base.join(format!("pad_{idx}.bin"));
        std::fs::write(&pad, vec![0xA0u8 + idx as u8; 128 * 1024]).unwrap();
        File::open(&pad).unwrap().sync_all().unwrap();
    }

    // Seal `sealed.bin` with BLAKE3 Merkle tree (`INODE_F_VERITY`); must be opened read-only (no writers -> ETXTBSY).
    let sealed_ro = File::open(&paths[3]).unwrap();
    let ver_en = enable_verity(&sealed_ro);
    drop(sealed_ro);
    let root_before = ver_en.root_hash;

    // Record timestamps and sizes BEFORE packing.
    let meta_before: Vec<(u64, i64, i64, i64, i64)> = paths
        .iter()
        .map(|p| {
            let m = std::fs::metadata(p).unwrap();
            (
                m.len(),
                m.mtime(),
                m.mtime_nsec(),
                m.ctime(),
                m.ctime_nsec(),
            )
        })
        .collect();

    let files: Vec<File> = paths.iter().map(|p| File::open(p).unwrap()).collect();
    let frefs: Vec<&File> = files.iter().collect();

    // Execution order interleaving all 4 files (including sealed.bin) + a duplicate entry to test dedup.
    let order: Vec<(usize, u64)> = vec![
        (0, 0),
        (3, 0),
        (1, 4096),
        (3, 12288),
        (2, 8192),
        (0, 16384),
        (1, 20480),
        (3, 4096),
        (2, 24576),
        (0, 0), // duplicate -> deduplicated preserving first-seen slot 0
        (0, 32768),
        (1, 36864),
        (2, 40960),
    ];
    let expected_unique: Vec<(usize, u64)> = order
        .iter()
        .copied()
        .filter({
            let mut seen = std::collections::HashSet::new();
            move |&x| seen.insert(x)
        })
        .collect();
    let res = pack_hot_ioctl(&frefs, &order);
    assert!(res.out_pack_id != 0);
    assert_eq!(res.out_pack_blocks as usize, expected_unique.len());
    assert_eq!(res.out_inodes_packed, 4);

    // Verify exact contiguous FIEMAP order matches execution order!
    let pack_base = res.out_pack_phys_start * 4096;
    for (slot, &(fi, off)) in expected_unique.iter().enumerate() {
        let got_phys = fiemap_phys_at(&files[fi], off);
        assert_eq!(
            got_phys,
            pack_base + (slot as u64) * 4096,
            "slot {slot} file {fi} off {off} not packed contiguously"
        );
    }

    // Verify unchanged verity BLAKE3 root, i_size, mtime, ctime!
    let ver_after = measure_verity(&files[3]);
    assert_eq!(
        ver_after.root_hash, root_before,
        "verity root changed after pack!"
    );
    for (idx, p) in paths.iter().enumerate() {
        let m = std::fs::metadata(p).unwrap();
        let after = (
            m.len(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
        );
        assert_eq!(
            after,
            meta_before[idx],
            "metadata/timestamps churned on {}",
            p.display()
        );
    }
    drop(files);

    // Drop caches and read cold across all 4 files (incl. sealed.bin), verifying prefetch hits!
    let st_pre = std::fs::read_to_string(&stats).unwrap();
    let reads_before = parse_stat_u64(&st_pre, "hot_pack_prefetch_reads").unwrap_or(0);
    let hits_before = parse_stat_u64(&st_pre, "hot_pack_prefetch_hits").unwrap_or(0);
    drop_caches_guest();
    let mut page_buf = [0u8; 4096];
    for &(fi, off) in &expected_unique {
        let mut f = File::open(&paths[fi]).unwrap();
        use std::io::{Seek, SeekFrom};
        f.seek(SeekFrom::Start(off)).unwrap();
        f.read_exact(&mut page_buf).unwrap();
        assert_eq!(
            &page_buf[..],
            &orig_data[fi][off as usize..off as usize + 4096],
            "cold packed read mismatch file={fi} off={off}"
        );
    }
    let st_post = std::fs::read_to_string(&stats).unwrap();
    let reads_after = parse_stat_u64(&st_post, "hot_pack_prefetch_reads").unwrap_or(0);
    let hits_after = parse_stat_u64(&st_post, "hot_pack_prefetch_hits").unwrap_or(0);
    assert_eq!(
        reads_after,
        reads_before + 1,
        "expected exactly 1 sequential pack prefetch read across all 4 files: {reads_before} -> {reads_after} stats={st_post}"
    );
    assert!(
        hits_after >= hits_before + 4,
        "expected >= 4 prefetch hits (at least 1 per packed file), got {hits_before} -> {hits_after} stats={st_post}"
    );
    // Verify full contents of all 4 files (including untouched pages).
    for (idx, p) in paths.iter().enumerate() {
        assert_eq!(std::fs::read(p).unwrap(), orig_data[idx]);
    }
    println!(
        "[OK] hotpack_live: pack_id={} phys={} blks={} verity+mtime+ctime intact prefetch_reads={}->{} hits={}->{}",
        res.out_pack_id,
        res.out_pack_phys_start,
        res.out_pack_blocks,
        reads_before,
        reads_after,
        hits_before,
        hits_after
    );

    // Post-pack CoW write to packed page 0 of a.bin MUST isolate all other files!
    let mut f_a = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&paths[0])
        .unwrap();
    let cow_page = vec![0xEEu8; 4096];
    use std::io::{Seek, SeekFrom};
    f_a.seek(SeekFrom::Start(0)).unwrap();
    f_a.write_all(&cow_page).unwrap();
    f_a.sync_all().unwrap();
    drop(f_a);
    let got_a = std::fs::read(&paths[0]).unwrap();
    assert_eq!(&got_a[..4096], &cow_page[..]);
    assert_eq!(&got_a[4096..], &orig_data[0][4096..]);
    for idx in 1..4 {
        assert_eq!(std::fs::read(&paths[idx]).unwrap(), orig_data[idx]);
    }
    println!("[OK] hotpack_live: post-pack CoW write isolated sibling packed files");
}

fn run_hotpack_bench(base: &Path) {
    use std::io::{Seek, SeekFrom};
    use std::time::Instant;
    let d = base.join("hp_bench");
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();

    const N_FILES: usize = 16;
    const HOT_PER_FILE: usize = 16; // 256 scattered 4 KiB hot pages (1 MiB pack)
    const FILE_PAGES: usize = 128; // 512 KiB per file (hot pages spaced every 8 pages = 32 KiB)
    let mut paths = Vec::with_capacity(N_FILES);
    let mut order = Vec::with_capacity(N_FILES * HOT_PER_FILE);
    for fi in 0..N_FILES {
        let p = d.join(format!("lib_{fi:02}.so"));
        let mut buf = vec![0u8; FILE_PAGES * 4096];
        for pg in 0..FILE_PAGES {
            buf[pg * 4096..(pg + 1) * 4096].copy_from_slice(&pattern_page((fi + 1) as u8, pg));
        }
        std::fs::write(&p, &buf).unwrap();
        File::open(&p).unwrap().sync_all().unwrap();
        paths.push(p);
    }
    // Interleave fault order across all 16 files to mimic cold ELF/DSO startup faults.
    for h in 0..HOT_PER_FILE {
        for fi in 0..N_FILES {
            order.push((fi, (h * 8 * 4096) as u64));
        }
    }

    let measure = |paths: &[std::path::PathBuf], order: &[(usize, u64)]| -> f64 {
        let mut samples = Vec::new();
        let mut buf = [0u8; 4096];
        for _ in 0..3 {
            drop_caches_guest();
            let files: Vec<File> = paths.iter().map(|p| File::open(p).unwrap()).collect();
            let t0 = Instant::now();
            for &(fi, off) in order {
                let mut f = &files[fi];
                f.seek(SeekFrom::Start(off)).unwrap();
                f.read_exact(&mut buf).unwrap();
            }
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[1]
    };

    let scattered_ms = measure(&paths, &order);
    let files: Vec<File> = paths.iter().map(|p| File::open(p).unwrap()).collect();
    let frefs: Vec<&File> = files.iter().collect();
    let res = pack_hot_ioctl(&frefs, &order);
    drop(files);
    let packed_ms = measure(&paths, &order);
    let speedup = scattered_ms / packed_ms.max(0.001);
    println!(
        "HOTPACK_BENCH|pages={}|files={}|pack_blocks={}|scattered_ms={:.3}|packed_ms={:.3}|speedup={:.2}x",
        order.len(),
        N_FILES,
        res.out_pack_blocks,
        scattered_ms,
        packed_ms,
        speedup
    );
    let _ = std::fs::remove_dir_all(&d);
}

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap()
}

fn check(rc: libc::c_int, msg: &str) {
    assert!(rc >= 0, "{msg}: {}", std::io::Error::last_os_error());
}

fn parse_stat_u64(stats: &str, key: &str) -> Option<u64> {
    let prefix = format!("{key}=");
    for tok in stats.split_whitespace() {
        if let Some(val) = tok.strip_prefix(&prefix) {
            return val.parse::<u64>().ok();
        }
    }
    None
}

fn statfs_free_blocks(path: &Path) -> u64 {
    let c = cstr(&path.to_string_lossy());
    let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statfs(c.as_ptr(), &mut sfs) };
    check(rc, "statfs");
    sfs.f_bfree as u64
}

fn crc32c_table_sw() -> [u32; 256] {
    let mut tbl = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ 0x82F6_3B78;
            } else {
                c >>= 1;
            }
        }
        tbl[i as usize] = c;
    }
    tbl
}

fn crc32c_sw(tbl: &[u32; 256], data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c = (c >> 8) ^ tbl[((c ^ b as u32) & 0xFF) as usize];
    }
    c ^ !0u32
}

fn forge_crc32c_collision_4k(orig: &[u8; 4096], flip_pos: usize) -> [u8; 4096] {
    let tbl = crc32c_table_sw();
    let mut inv = [0u8; 256];
    for i in 0..256 {
        inv[(tbl[i] >> 24) as usize] = i as u8;
    }
    let crc_raw = |data: &[u8]| -> u32 {
        let mut c = !0u32;
        for &b in data {
            c = (c >> 8) ^ tbl[((c ^ b as u32) & 0xFF) as usize];
        }
        c
    };
    let target = crc_raw(orig);
    let mut out = *orig;
    out[flip_pos] ^= 0xFF;
    let before_tail = crc_raw(&out[..4092]);
    let mut cur = target;
    for _ in 0..4 {
        let k = inv[(cur >> 24) as usize];
        cur = ((cur ^ tbl[k as usize]) << 8) ^ (k as u32);
    }
    out[4092..4096].copy_from_slice(&(cur ^ before_tail).to_le_bytes());
    assert_eq!(crc32c_sw(&tbl, orig), crc32c_sw(&tbl, &out));
    assert_ne!(orig, &out);
    out
}

fn alloc_aligned_4k(nbytes: usize, fill: u8) -> (Vec<u8>, usize) {
    let mut buf = vec![fill; nbytes + 4096];
    let addr = buf.as_ptr() as usize;
    let mis = addr % 4096;
    let off = if mis == 0 { 0 } else { 4096 - mis };
    buf[off..off + nbytes].fill(fill);
    (buf, off)
}

fn first_fiemap_phys_path(path: &Path) -> u64 {
    let f = File::open(path).unwrap();
    first_fiemap_phys(&f)
}

fn run_dedup_live(base: &Path, ctl_mnt: &Path, expect_checksum_off: bool) {
    std::fs::create_dir_all(base).unwrap();
    let ctl = ctl_mnt.join(".granfs").join("ctl");
    let stats = ctl_mnt.join(".granfs").join("stats");

    // 1. Validate invalid dedup ring sizes are rejected with EINVAL.
    for bad in ["3", "32", "0foo", "99"] {
        let mut f = OpenOptions::new().write(true).open(&ctl).unwrap();
        let err = f
            .write_all(format!("dedup {bad}\n").as_bytes())
            .unwrap_err();
        assert_eq!(
            err.raw_os_error(),
            Some(libc::EINVAL),
            "expected EINVAL for dedup {bad}, got {err}"
        );
    }
    std::fs::write(&ctl, "dedup 4\n").unwrap();
    let st0 = std::fs::read_to_string(&stats).unwrap();
    assert!(st0.contains("dedup=on dedup_mb=4"), "bad stats: {st0}");

    // 2. Write 3 identical 4 MiB non-repeating files (buffered + O_DIRECT), wait for background dedup, verify reclaim.
    let mut payload = vec![0u8; 4 * 1024 * 1024];
    for (i, b) in payload.iter_mut().enumerate() {
        let mut x = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        *b = (x ^ (x >> 31)) as u8;
    }
    let free_before = statfs_free_blocks(ctl_mnt);
    let p1 = base.join("dup_a.bin");
    let p2 = base.join("dup_b.bin");
    let p3 = base.join("dup_dio.bin");
    std::fs::write(&p1, &payload).unwrap();
    File::open(&p1).unwrap().sync_all().unwrap();
    std::fs::write(&p2, &payload).unwrap();
    File::open(&p2).unwrap().sync_all().unwrap();

    // O_DIRECT write of identical payload
    let (mut abuf, aoff) = alloc_aligned_4k(payload.len(), 0);
    abuf[aoff..aoff + payload.len()].copy_from_slice(&payload);
    let f3 = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .custom_flags(libc::O_DIRECT)
        .open(&p3)
        .unwrap();
    let mut wdone = 0usize;
    while wdone < payload.len() {
        let chunk = (payload.len() - wdone).min(256 * 1024);
        let nw = unsafe {
            libc::pwrite(
                f3.as_raw_fd(),
                abuf[aoff + wdone..].as_ptr().cast(),
                chunk,
                wdone as libc::loff_t,
            )
        };
        assert_eq!(nw, chunk as isize, "O_DIRECT dup write failed");
        wdone += chunk;
    }
    f3.sync_all().unwrap();
    drop(f3);

    // Poll `.granfs/stats` for background dedup worker to finish duplicate blocks.
    // A fragmented 1-block boundary across 2x1024 blocks can leave at most 1 straddling 4-block chunk un-deduped.
    let mut hits = 0u64;
    let mut saved = 0u64;
    for _ in 0..200 {
        let s = std::fs::read_to_string(&stats).unwrap();
        hits = parse_stat_u64(&s, "dedup_hits").unwrap_or(0);
        saved = parse_stat_u64(&s, "dedup_blocks_saved").unwrap_or(0);
        if saved >= 2000 {
            std::thread::sleep(std::time::Duration::from_millis(150));
            let s2 = std::fs::read_to_string(&stats).unwrap();
            hits = parse_stat_u64(&s2, "dedup_hits").unwrap_or(hits);
            saved = parse_stat_u64(&s2, "dedup_blocks_saved").unwrap_or(saved);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    std::fs::write(&ctl, "checkpoint\n").unwrap();
    let free_after = statfs_free_blocks(ctl_mnt);
    let pa = first_fiemap_phys_path(&p1);
    let pb = first_fiemap_phys_path(&p2);
    let pc = first_fiemap_phys_path(&p3);
    assert!(
        hits > 0 && saved > 0,
        "expected dedup hits>0 saved>0, got hits={hits} saved={saved}"
    );
    assert_eq!(
        pa, pb,
        "expected dup_a and dup_b to share phys block ({pa} vs {pb})"
    );
    assert_eq!(
        pa, pc,
        "expected dup_a and dup_dio to share phys block ({pa} vs {pc})"
    );
    assert_eq!(std::fs::read(&p1).unwrap(), payload);
    assert_eq!(std::fs::read(&p2).unwrap(), payload);
    assert_eq!(std::fs::read(&p3).unwrap(), payload);
    let final_stats = std::fs::read_to_string(&stats).unwrap();
    let used_delta = free_before.saturating_sub(free_after);
    assert!(
        used_delta < 1600,
        "expected dedup space reclaim (3x1024 blks -> ~1024 used): free_before={free_before} free_after={free_after} used_delta={used_delta} saved={saved} stats={final_stats}"
    );
    println!(
        "[OK] dedup reclaim (checksum_off={expect_checksum_off}): hits={hits} saved_blks={saved} shared_phys={pa} free={free_before}->{free_after} (used_delta={used_delta})"
    );

    // 3. Deterministic GF(2) CRC32C hash-collision rejection test!
    let mut blk0 = [0u8; 4096];
    for (i, b) in blk0.iter_mut().enumerate() {
        *b = ((i * 37) ^ 0xA5) as u8;
    }
    let blk0_coll = forge_crc32c_collision_4k(&blk0, 13);
    let mut col_a = Vec::with_capacity(16384);
    let mut col_b = Vec::with_capacity(16384);
    col_a.extend_from_slice(&blk0);
    col_b.extend_from_slice(&blk0_coll);
    for blk_i in 1u8..4 {
        col_a.extend_from_slice(&[blk_i; 4096]);
        col_b.extend_from_slice(&[blk_i; 4096]);
    }
    let st_pre_col = std::fs::read_to_string(&stats).unwrap();
    let cols_before = parse_stat_u64(&st_pre_col, "dedup_collisions").unwrap_or(0);
    let ca = base.join("col_a.bin");
    let cb = base.join("col_b.bin");
    // Use O_DIRECT 16 KiB writes so checksum=off allocates each 4-block chunk contiguously even on a fragmented AG.
    let (mut ca_buf, ca_off) = alloc_aligned_4k(col_a.len(), 0);
    ca_buf[ca_off..ca_off + col_a.len()].copy_from_slice(&col_a);
    let (mut cb_buf, cb_off) = alloc_aligned_4k(col_b.len(), 0);
    cb_buf[cb_off..cb_off + col_b.len()].copy_from_slice(&col_b);
    let fa = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .custom_flags(libc::O_DIRECT)
        .open(&ca)
        .unwrap();
    let nwa = unsafe { libc::pwrite(fa.as_raw_fd(), ca_buf[ca_off..].as_ptr().cast(), 16384, 0) };
    assert_eq!(nwa, 16384, "col_a O_DIRECT write failed");
    fa.sync_all().unwrap();
    drop(fa);
    let fb = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .custom_flags(libc::O_DIRECT)
        .open(&cb)
        .unwrap();
    let nwb = unsafe { libc::pwrite(fb.as_raw_fd(), cb_buf[cb_off..].as_ptr().cast(), 16384, 0) };
    assert_eq!(nwb, 16384, "col_b O_DIRECT write failed");
    fb.sync_all().unwrap();
    drop(fb);

    let mut cols_after = cols_before;
    for _ in 0..100 {
        let s = std::fs::read_to_string(&stats).unwrap();
        cols_after = parse_stat_u64(&s, "dedup_collisions").unwrap_or(0);
        if cols_after > cols_before {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(
        cols_after > cols_before,
        "expected deterministic CRC32C collision rejection (before={cols_before} after={cols_after})"
    );
    assert_eq!(
        std::fs::read(&ca).unwrap(),
        col_a,
        "collision corrupted col_a!"
    );
    assert_eq!(
        std::fs::read(&cb).unwrap(),
        col_b,
        "collision corrupted col_b!"
    );
    assert_ne!(
        first_fiemap_phys_path(&ca),
        first_fiemap_phys_path(&cb),
        "colliding files MUST NOT share physical block!"
    );
    println!(
        "[OK] dedup byte-for-byte collision rejection verified (collisions={cols_before}->{cols_after})"
    );

    // 4. Overwrite candidate via O_DIRECT after dedup and assert target stays intact (especially under checksum=off!).
    let (ovbuf, ovoff) = alloc_aligned_4k(4096, 0xEE);
    let fd_ov = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_DIRECT)
        .open(&p1)
        .unwrap();
    let nw = unsafe { libc::pwrite(fd_ov.as_raw_fd(), ovbuf[ovoff..].as_ptr().cast(), 4096, 0) };
    assert_eq!(nw, 4096, "candidate O_DIRECT overwrite failed");
    fd_ov.sync_all().unwrap();
    drop(fd_ov);

    let got_p1 = std::fs::read(&p1).unwrap();
    let got_p2 = std::fs::read(&p2).unwrap();
    let got_p3 = std::fs::read(&p3).unwrap();
    assert!(got_p1[..4096].iter().all(|&b| b == 0xEE));
    assert_eq!(&got_p1[4096..], &payload[4096..]);
    assert_eq!(
        got_p2, payload,
        "overwriting dedup candidate corrupted dup_b!"
    );
    assert_eq!(
        got_p3, payload,
        "overwriting dedup candidate corrupted dup_dio!"
    );
    println!("[OK] dedup post-dedup O_DIRECT candidate overwrite CoW isolation verified");
}

fn main() {
    let args = Args::parse();
    let base = Path::new(&args.dir);

    if args.mode == "dedup_live" {
        let mnt = base.parent().unwrap_or(base);
        run_dedup_live(base, mnt, false);
        return;
    }

    if args.mode == "dedup_live_nocsum" {
        let mnt = base.parent().unwrap_or(base);
        run_dedup_live(base, mnt, true);
        return;
    }

    if args.mode == "hotpack_live" {
        let mnt = base.parent().unwrap_or(base);
        run_hotpack_live(base, mnt);
        return;
    }

    if args.mode == "hotpack_bench" {
        run_hotpack_bench(base);
        return;
    }

    if args.mode == "make_verity_fuzz" {
        make_verity_fuzz_images(base);
        return;
    }

    if args.mode == "tamper_verity_hash" {
        let leaf_hash = granfs_core::verity::blake3_keyed(
            &granfs_core::verity::VERITY_KEY_LEAF,
            &[0x7Cu8; 4096],
        );
        let mut pat = Vec::with_capacity(512);
        for _ in 0..16 {
            pat.extend_from_slice(&leaf_hash);
        }
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(base)
            .unwrap();
        let mut data = Vec::new();
        f.read_to_end(&mut data).unwrap();
        let start = 8 * 1024 * 1024usize;
        let idx = data[start..]
            .windows(pat.len())
            .position(|w| w == pat.as_slice())
            .map(|p| start + p)
            .expect("could not locate Level-0 Merkle hash block for 0x7C victim");
        // Verify this isn't inside the MetaTree item (it must be 4K-aligned).
        let mut blk_off = idx;
        if blk_off % 4096 != 0 {
            let mut found = None;
            let mut cur = idx + 1;
            while cur + pat.len() <= data.len() {
                if let Some(p) = data[cur..]
                    .windows(pat.len())
                    .position(|w| w == pat.as_slice())
                {
                    let cand = cur + p;
                    if cand % 4096 == 0 {
                        found = Some(cand);
                        break;
                    }
                    cur = cand + 1;
                } else {
                    break;
                }
            }
            blk_off = found.expect("could not locate 4K-aligned Level-0 Merkle hash block");
        }
        let orig = data[blk_off];
        f.seek(SeekFrom::Start(blk_off as u64)).unwrap();
        f.write_all(&[orig ^ 0x01]).unwrap();
        f.sync_all().unwrap();
        println!(
            "Flipped 1 bit in Level-0 Merkle hash block at {blk_off} ({orig:#x} -> {:#x})",
            orig ^ 0x01
        );
        return;
    }

    if args.mode == "verity_live" {
        std::fs::create_dir_all(base).expect("mkdir verity base");
        let inline_p = base.join("v_inline.bin");
        let exact4k_p = base.join("v_4k.bin");
        let multi_p = base.join("v_2m.bin");

        let inline_data: Vec<u8> = (0..1000usize).map(|i| (i * 37 + 11) as u8).collect();
        let exact4k_data: Vec<u8> = (0..4096usize).map(|i| (i * 19 + 7) as u8).collect();
        let multi_data: Vec<u8> = (0..(2 * 1024 * 1024usize))
            .map(|i| ((i >> 12).wrapping_mul(13) ^ (i & 0xFF)) as u8)
            .collect();
        std::fs::write(&inline_p, &inline_data).unwrap();
        std::fs::write(&exact4k_p, &exact4k_data).unwrap();
        std::fs::write(&multi_p, &multi_data).unwrap();

        // Reject enable when open for write (-ETXTBSY)
        let rw_hold = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&inline_p)
            .unwrap();
        let mut eb = GranfsVerityEnableArgs {
            version: 1,
            hash_alg: 1,
            block_size: 4096,
            flags: 0,
            data_size: 0,
            hash_blocks: 0,
            root_hash: [0; 32],
        };
        let rc_busy =
            unsafe { libc::ioctl(rw_hold.as_raw_fd(), GRANFS_IOC_ENABLE_VERITY, &mut eb) };
        let busy_err = std::io::Error::last_os_error().raw_os_error();
        assert!(
            rc_busy < 0 && busy_err == Some(libc::ETXTBSY),
            "expected ETXTBSY, got {busy_err:?}"
        );
        drop(rw_hold);

        // Reject enable on directory (-EISDIR)
        let dir_f = File::open(base).unwrap();
        let rc_dir = unsafe { libc::ioctl(dir_f.as_raw_fd(), GRANFS_IOC_ENABLE_VERITY, &mut eb) };
        assert!(rc_dir < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EISDIR));

        // Reject enable on ephemeral child (-EINVAL)
        let eph_dir = base.join("eph_verity_test");
        std::fs::create_dir_all(&eph_dir).unwrap();
        let ceph = cstr(eph_dir.to_str().unwrap());
        check(
            unsafe {
                libc::setxattr(
                    ceph.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    b"1".as_ptr().cast(),
                    1,
                    0,
                )
            },
            "setxattr ephemeral",
        );
        let eph_file = eph_dir.join("e.bin");
        std::fs::write(&eph_file, b"ephemeral").unwrap();
        let ef = File::open(&eph_file).unwrap();
        let rc_eph = unsafe { libc::ioctl(ef.as_raw_fd(), GRANFS_IOC_ENABLE_VERITY, &mut eb) };
        assert!(rc_eph < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL));
        drop(ef);
        let _ = std::fs::remove_dir_all(&eph_dir);

        for (label, p, expected_levels) in [
            ("inline", &inline_p, 0u32),
            ("4k", &exact4k_p, 0u32),
            ("2m", &multi_p, 2u32),
        ] {
            let exp_vr = granfs_core::verity::compute_verity_root_for_file(p).unwrap();
            let f = File::open(p).unwrap();
            let en = enable_verity(&f);
            assert_eq!(
                en.root_hash, exp_vr.root_hash,
                "enable root mismatch on {label}"
            );
            let ms = measure_verity(&f);
            assert_eq!(
                ms.root_hash, exp_vr.root_hash,
                "measure root mismatch on {label}"
            );
            assert_eq!(ms.levels, expected_levels, "levels mismatch on {label}");
            let mut fl: libc::c_long = 0;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut fl) },
                "GETFLAGS",
            );
            assert_ne!(fl & FS_VERITY_FL, 0, "FS_VERITY_FL missing on {label}");

            // statx STATX_ATTR_VERITY
            let mut stx: libc::statx = unsafe { std::mem::zeroed() };
            let cp = cstr(p.to_str().unwrap());
            check(
                unsafe {
                    libc::statx(
                        libc::AT_FDCWD,
                        cp.as_ptr(),
                        0,
                        libc::STATX_BASIC_STATS,
                        &mut stx,
                    )
                },
                "statx",
            );
            assert_ne!(
                stx.stx_attributes & STATX_ATTR_VERITY,
                0,
                "STATX_ATTR_VERITY missing on {label}"
            );

            // Re-enable -> EEXIST
            let rc_dup = unsafe { libc::ioctl(f.as_raw_fd(), GRANFS_IOC_ENABLE_VERITY, &mut eb) };
            assert!(
                rc_dup < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EEXIST)
            );

            // Toggle FS_VERITY_FL off -> EOPNOTSUPP
            let bad_fl = fl & !FS_VERITY_FL;
            let rc_fl = unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &bad_fl) };
            assert!(
                rc_fl < 0,
                "FS_IOC_SETFLAGS toggling verity must fail on {label}"
            );

            // Deny writes / truncate / fallocate / mmap PROT_WRITE MAP_SHARED
            assert!(
                OpenOptions::new().write(true).open(p).is_err(),
                "O_WRONLY must fail on {label}"
            );
            assert!(
                OpenOptions::new().read(true).write(true).open(p).is_err(),
                "O_RDWR must fail on {label}"
            );
            assert!(
                OpenOptions::new()
                    .write(true)
                    .truncate(true)
                    .open(p)
                    .is_err(),
                "O_TRUNC must fail on {label}"
            );
            assert!(
                unsafe { libc::truncate(cp.as_ptr(), 4) } < 0,
                "truncate must fail on {label}"
            );
            assert!(
                unsafe { libc::fallocate(f.as_raw_fd(), 0, 0, 8192) } < 0,
                "fallocate must fail on {label}"
            );
            let mptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    4096,
                    libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    f.as_raw_fd(),
                    0,
                )
            };
            assert_eq!(
                mptr,
                libc::MAP_FAILED,
                "mmap PROT_WRITE MAP_SHARED must fail on {label}"
            );

            // Read-only PROT_READ mmap must still succeed without promoting inline file!
            let rptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    4096,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    f.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(
                rptr,
                libc::MAP_FAILED,
                "mmap PROT_READ must succeed on {label}"
            );
            unsafe { libc::munmap(rptr, 4096) };
            assert_eq!(std::fs::read(p).unwrap().len(), exp_vr.data_size as usize);
        }

        // Deny FICLONE into sealed dst
        let unsealed_src = base.join("unsealed_src.bin");
        std::fs::write(&unsealed_src, vec![0x33u8; 8192]).unwrap();
        let src_f = File::open(&unsealed_src).unwrap();
        let dst_verity = File::open(&multi_p).unwrap();
        let rc_dst = unsafe { libc::ioctl(dst_verity.as_raw_fd(), FICLONE, src_f.as_raw_fd()) };
        assert!(rc_dst < 0, "FICLONE into verity dst must fail");
        drop(src_f);

        // Allow FICLONE as src (multi-block sealed file -> writable copy)
        let cloned_out = base.join("cloned_from_verity.bin");
        let out_f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&cloned_out)
            .unwrap();
        let rc_src = unsafe { libc::ioctl(out_f.as_raw_fd(), FICLONE, dst_verity.as_raw_fd()) };
        assert!(
            rc_src == 0,
            "FICLONE from verity src failed: {}",
            std::io::Error::last_os_error()
        );
        assert_eq!(std::fs::read(&cloned_out).unwrap(), multi_data);
        let _ = std::fs::remove_file(&cloned_out);
        let _ = std::fs::remove_file(&unsealed_src);

        // Allow link, rename, and unlink while open fd keeps reading verified data
        let linked = base.join("v_inline_link.bin");
        let renamed = base.join("v_inline_renamed.bin");
        std::fs::hard_link(&inline_p, &linked).unwrap();
        std::fs::rename(&linked, &renamed).unwrap();
        let keep_open = File::open(&renamed).unwrap();
        std::fs::remove_file(&renamed).unwrap();
        let mut rbuf = Vec::new();
        (&keep_open).read_to_end(&mut rbuf).unwrap();
        assert_eq!(rbuf, inline_data, "open fd read after unlink failed");
        drop(keep_open);
        drop(dst_verity);

        // Stage two distinct sealed victim files for offline 1-bit tamper tests
        let vd = base.join("verity_victim_data.bin");
        let vh = base.join("verity_victim_hash.bin");
        std::fs::write(&vd, vec![0x6Bu8; 64 * 1024]).unwrap();
        std::fs::write(&vh, vec![0x7Cu8; 64 * 1024]).unwrap();
        let f_vd = File::open(&vd).unwrap();
        let f_vh = File::open(&vh).unwrap();
        let _ = enable_verity(&f_vd);
        let _ = enable_verity(&f_vh);
        force_sync_ckpt(base);
        println!(
            "[OK] verity_live passed (inline, 4K, 2M, write-denials, link/rename/unlink, reflink-src)"
        );
        return;
    }

    if args.mode == "verity_tamper" {
        let vd = base.join("verity_victim_data.bin");
        let vh = base.join("verity_victim_hash.bin");
        for (label, p) in [("data_bitflip", &vd), ("hash_bitflip", &vh)] {
            // Buffered read -> EIO
            let err =
                std::fs::read(p).expect_err(&format!("expected EIO on buffered read ({label})"));
            assert_eq!(
                err.raw_os_error(),
                Some(libc::EIO),
                "wrong errno on buffered read ({label}): {err}"
            );
            // O_DIRECT read -> EIO
            assert_direct_read_eio(p);
            // mmap PROT_READ -> SIGBUS
            assert_mmap_read_sigbus(p);
            println!(
                "[OK] verity_tamper caught {label} across buffered/O_DIRECT/mmap under checksum=off"
            );
        }
        // Untouched sealed files must still read & measure cleanly under checksum=off
        for name in ["v_inline.bin", "v_4k.bin", "v_2m.bin"] {
            let p = base.join(name);
            let f = File::open(&p).unwrap();
            let _ = measure_verity(&f);
            let _ = std::fs::read(&p).unwrap();
        }
        println!("[OK] verity_tamper untouched sealed files verified cleanly under checksum=off");
        return;
    }

    if args.mode == "tx_live" {
        let d = base.join("tx_target");
        let sib = base.join("tx_sibling");
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&sib);
        std::fs::create_dir_all(d.join("empty_sub")).unwrap();
        std::fs::create_dir_all(d.join("merge_sub")).unwrap();
        std::fs::create_dir_all(&sib).unwrap();

        std::fs::write(d.join("keep.txt"), b"keep").unwrap();
        let old_rep = vec![0x11u8; 64 * 1024];
        std::fs::write(d.join("replace_me.bin"), &old_rep).unwrap();
        let old_del = b"old_deleted_payload".to_vec();
        std::fs::write(d.join("del_me.txt"), &old_del).unwrap();
        std::fs::write(d.join("merge_sub/old.txt"), b"merge_old").unwrap();
        let src_clone: Vec<u8> = (0..(128 * 1024usize)).map(|i| (i * 29 + 5) as u8).collect();
        std::fs::write(d.join("src_clone.bin"), &src_clone).unwrap();
        force_sync_ckpt(base);

        // Hold open FDs for H7 preservation across commit
        let mut h7_rep = File::open(d.join("replace_me.bin")).unwrap();
        let mut h7_del = File::open(d.join("del_me.txt")).unwrap();

        // Populate negative dentry for `new_from_tx.bin` BEFORE TX commit!
        assert!(!d.join("new_from_tx.bin").exists());

        let d_file = File::open(&d).unwrap();
        let (tx_fd, _tx_id) = tx_begin(&d_file);

        // Stage create + write (> 64 KiB) + ENABLE_VERITY
        let new_payload: Vec<u8> = (0..(96 * 1024usize)).map(|i| (i * 17 + 3) as u8).collect();
        {
            let mut nf = openat_file(
                tx_fd,
                "new_from_tx.bin",
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o644,
            );
            nf.write_all(&new_payload).unwrap();
            drop(nf);
            let nfro = openat_file(tx_fd, "new_from_tx.bin", libc::O_RDONLY, 0);
            let _ = enable_verity(&nfro);
        }
        // Stage replace_me.bin
        let new_rep = vec![0x99u8; 64 * 1024];
        {
            let mut rf = openat_file(
                tx_fd,
                "replace_me.bin",
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o644,
            );
            rf.write_all(&new_rep).unwrap();
        }
        // Stage overlay subdir + brand-new subdir
        check(
            unsafe { libc::mkdirat(tx_fd, c"merge_sub".as_ptr(), 0o755) },
            "mkdirat merge_sub",
        );
        {
            let mut mf = openat_file(
                tx_fd,
                "merge_sub/added.txt",
                libc::O_CREAT | libc::O_RDWR,
                0o644,
            );
            mf.write_all(b"merge_new").unwrap();
        }
        check(
            unsafe { libc::mkdirat(tx_fd, c"brand_new_sub".as_ptr(), 0o755) },
            "mkdirat brand_new_sub",
        );
        {
            let mut bf = openat_file(
                tx_fd,
                "brand_new_sub/nested.txt",
                libc::O_CREAT | libc::O_RDWR,
                0o644,
            );
            bf.write_all(b"nested_ok").unwrap();
        }
        // Stage FICLONERANGE from live `src_clone.bin` into tx_fd
        {
            let src_f = File::open(d.join("src_clone.bin")).unwrap();
            let cf = openat_file(
                tx_fd,
                "cloned_in_tx.bin",
                libc::O_CREAT | libc::O_RDWR,
                0o644,
            );
            let fcr = FileCloneRange {
                src_fd: src_f.as_raw_fd() as i64,
                src_offset: 0,
                src_length: src_clone.len() as u64,
                dest_offset: 0,
            };
            check(
                unsafe { libc::ioctl(cf.as_raw_fd(), FICLONERANGE, &fcr) },
                "FICLONERANGE live->TX",
            );
        }
        // Stage whiteouts
        tx_unlink(tx_fd, "del_me.txt", 0);
        tx_unlink(tx_fd, "empty_sub", TX_UNLINK_RMDIR);

        // Verify total invisibility BEFORE commit
        assert!(
            !d.join("new_from_tx.bin").exists(),
            "uncommitted file leaked before TX_COMMIT!"
        );
        assert_eq!(std::fs::read(d.join("replace_me.bin")).unwrap(), old_rep);
        assert!(d.join("del_me.txt").exists());
        assert!(d.join("empty_sub").exists());
        assert!(!d.join("merge_sub/added.txt").exists());

        // Commit atomically in 1 checkpoint + SB flip!
        let cinfo = tx_commit_raw(tx_fd).expect("TX_COMMIT failed");
        assert!(cinfo.committed_inodes >= 5);
        unsafe { libc::close(tx_fd) };

        // Verify instant visibility (incl. negative dentry invalidation!) & verity seal
        let got_new =
            std::fs::read(d.join("new_from_tx.bin")).expect("new_from_tx missing after commit");
        assert_eq!(got_new, new_payload);
        let nf_chk = File::open(d.join("new_from_tx.bin")).unwrap();
        let _ = measure_verity(&nf_chk);
        assert_eq!(std::fs::read(d.join("replace_me.bin")).unwrap(), new_rep);
        assert!(!d.join("del_me.txt").exists());
        assert!(!d.join("empty_sub").exists());
        assert_eq!(
            std::fs::read(d.join("merge_sub/old.txt")).unwrap(),
            b"merge_old"
        );
        assert_eq!(
            std::fs::read(d.join("merge_sub/added.txt")).unwrap(),
            b"merge_new"
        );
        assert_eq!(
            std::fs::read(d.join("brand_new_sub/nested.txt")).unwrap(),
            b"nested_ok"
        );
        assert_eq!(
            std::fs::read(d.join("cloned_in_tx.bin")).unwrap(),
            src_clone
        );

        // Verify H7 open-FD preservation across replace & whiteout
        let mut h7_rep_buf = Vec::new();
        h7_rep.read_to_end(&mut h7_rep_buf).unwrap();
        assert_eq!(h7_rep_buf, old_rep, "H7 replaced fd corrupted");
        let mut h7_del_buf = Vec::new();
        h7_del.read_to_end(&mut h7_del_buf).unwrap();
        assert_eq!(h7_del_buf, old_del, "H7 whiteout fd corrupted");
        drop(h7_rep);
        drop(h7_del);
        force_sync_ckpt(base);

        // Mandatory tx_pins live-source unlink edge case (keep sources in `base`, outside `d`,
        // so unlinking the live source does not trip optimistic conflict detection on `d`):
        // Subcase A: Abort after unlinking live reflink source -> zero leaked blocks
        force_sync_ckpt(base);
        let bfree_a0 = statfs_bfree(base);
        let pin_a_data = vec![0xA5u8; 256 * 1024];
        std::fs::write(base.join("src_pin_a.bin"), &pin_a_data).unwrap();
        force_sync_ckpt(base);
        let (tx_a, _) = tx_begin(&d_file);
        {
            let sf = File::open(base.join("src_pin_a.bin")).unwrap();
            let cf = openat_file(tx_a, "clone_a.bin", libc::O_CREAT | libc::O_RDWR, 0o644);
            let fcr = FileCloneRange {
                src_fd: sf.as_raw_fd() as i64,
                src_offset: 0,
                src_length: pin_a_data.len() as u64,
                dest_offset: 0,
            };
            check(
                unsafe { libc::ioctl(cf.as_raw_fd(), FICLONERANGE, &fcr) },
                "FICLONERANGE pin A",
            );
        }
        std::fs::remove_file(base.join("src_pin_a.bin")).unwrap();
        force_sync_ckpt(base);
        {
            let mut cf = openat_file(tx_a, "clone_a.bin", libc::O_RDONLY, 0);
            let mut got = Vec::new();
            cf.read_to_end(&mut got).unwrap();
            assert_eq!(
                got, pin_a_data,
                "tx_pin A staged clone unreadable after live unlink"
            );
        }
        tx_abort(tx_a);
        unsafe { libc::close(tx_a) };
        force_sync_ckpt(base);
        let bfree_a1 = statfs_bfree(base);
        assert_eq!(
            bfree_a0, bfree_a1,
            "tx_pins live-unlink ABORT leaked blocks: {bfree_a0} vs {bfree_a1}"
        );

        // Subcase B: Commit after unlinking live reflink source -> staged clone stays readable
        let pin_b_data = vec![0xB6u8; 256 * 1024];
        std::fs::write(base.join("src_pin_b.bin"), &pin_b_data).unwrap();
        force_sync_ckpt(base);
        let (tx_b, _) = tx_begin(&d_file);
        {
            let sf = File::open(base.join("src_pin_b.bin")).unwrap();
            let cf = openat_file(tx_b, "clone_b.bin", libc::O_CREAT | libc::O_RDWR, 0o644);
            let fcr = FileCloneRange {
                src_fd: sf.as_raw_fd() as i64,
                src_offset: 0,
                src_length: pin_b_data.len() as u64,
                dest_offset: 0,
            };
            check(
                unsafe { libc::ioctl(cf.as_raw_fd(), FICLONERANGE, &fcr) },
                "FICLONERANGE pin B",
            );
        }
        std::fs::remove_file(base.join("src_pin_b.bin")).unwrap();
        force_sync_ckpt(base);
        tx_commit_raw(tx_b).expect("tx_pins live-unlink COMMIT failed");
        unsafe { libc::close(tx_b) };
        assert_eq!(
            std::fs::read(d.join("clone_b.bin")).unwrap(),
            pin_b_data,
            "clone_b corrupted after commit"
        );

        // Conflict detection: sibling dir mutation must NOT conflict; target dir mutation MUST return EAGAIN
        let (tx_sib, _) = tx_begin(&d_file);
        std::fs::write(sib.join("unrelated.txt"), b"ok").unwrap();
        {
            let mut f = openat_file(tx_sib, "after_sib.txt", libc::O_CREAT | libc::O_RDWR, 0o644);
            f.write_all(b"sib_ok").unwrap();
        }
        tx_commit_raw(tx_sib).expect("sibling dir mutation caused false TX conflict!");
        unsafe { libc::close(tx_sib) };

        let (tx_cf, _) = tx_begin(&d_file);
        {
            let mut f = openat_file(
                tx_cf,
                "conflict_loser.txt",
                libc::O_CREAT | libc::O_RDWR,
                0o644,
            );
            f.write_all(b"nope").unwrap();
        }
        std::fs::write(d.join("concurrent_live.txt"), b"win").unwrap();
        let cerr = tx_commit_raw(tx_cf).expect_err("expected EAGAIN conflict on mutated D");
        assert_eq!(cerr, libc::EAGAIN, "expected EAGAIN, got errno {cerr}");
        tx_abort(tx_cf);
        unsafe { libc::close(tx_cf) };
        assert!(!d.join("conflict_loser.txt").exists());

        // Zero-leak TX_ABORT + SIGKILL reclamation
        force_sync_ckpt(base);
        let bfree_z0 = statfs_bfree(base);
        let (tx_ab, _) = tx_begin(&d_file);
        {
            let mut f = openat_file(tx_ab, "aborted_2m.bin", libc::O_CREAT | libc::O_RDWR, 0o644);
            f.write_all(&vec![0x55u8; 2 * 1024 * 1024]).unwrap();
        }
        tx_abort(tx_ab);
        unsafe { libc::close(tx_ab) };
        force_sync_ckpt(base);
        let bfree_z1 = statfs_bfree(base);
        assert_eq!(
            bfree_z0, bfree_z1,
            "TX_ABORT leaked blocks: {bfree_z0} vs {bfree_z1}"
        );

        // SIGKILL child holding open TX with 2 MiB + ENABLE_VERITY
        let mut pfd = [0i32; 2];
        check(unsafe { libc::pipe(pfd.as_mut_ptr()) }, "pipe");
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            unsafe { libc::close(pfd[0]) };
            let df = File::open(&d).unwrap();
            let (tfd, _) = tx_begin(&df);
            {
                let mut f = openat_file(tfd, "killed_2m.bin", libc::O_CREAT | libc::O_RDWR, 0o644);
                f.write_all(&vec![0x66u8; 2 * 1024 * 1024]).unwrap();
            }
            let fro = openat_file(tfd, "killed_2m.bin", libc::O_RDONLY, 0);
            let _ = enable_verity(&fro);
            drop(fro);
            let b = [1u8];
            unsafe { libc::write(pfd[1], b.as_ptr().cast(), 1) };
            loop {
                unsafe { libc::pause() };
            }
        }
        unsafe { libc::close(pfd[1]) };
        let mut ready = [0u8; 1];
        assert_eq!(
            unsafe { libc::read(pfd[0], ready.as_mut_ptr().cast(), 1) },
            1
        );
        unsafe { libc::close(pfd[0]) };
        check(unsafe { libc::kill(pid, libc::SIGKILL) }, "kill SIGKILL");
        let mut st = 0i32;
        check(unsafe { libc::waitpid(pid, &mut st, 0) }, "waitpid killed");
        force_sync_ckpt(base);
        let bfree_z2 = statfs_bfree(base);
        assert_eq!(
            bfree_z0, bfree_z2,
            "SIGKILL TX cleanup leaked blocks: {bfree_z0} vs {bfree_z2}"
        );

        println!(
            "[OK] tx_live passed (multi-file commit, neg-dentry, verity, H7, tx_pins abort+commit, EAGAIN, abort+SIGKILL zero-leak)"
        );
        return;
    }

    if args.mode == "tx_crash_open" {
        let d = base.join("tx_crash_dir");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("live.txt"), b"DURABLE_LIVE_OK").unwrap();
        force_sync_ckpt(base);
        let df = File::open(&d).unwrap();
        let (tx_fd, _) = tx_begin(&df);
        let mut f = openat_file(
            tx_fd,
            "uncommitted.bin",
            libc::O_CREAT | libc::O_RDWR,
            0o644,
        );
        f.write_all(&vec![0xCCu8; 1024 * 1024]).unwrap();
        f.sync_all().unwrap();
        drop(f);
        // Trigger concurrent durable checkpoint WHILE TX is open!
        force_sync_ckpt(base);
        println!("[OK] tx_crash_open staged 1 MiB + concurrent checkpoint while TX open");
        let _ = std::io::stdout().flush();
        // Trigger abrupt power-off directly while `tx_fd` is STILL open!
        let _ = std::fs::write("/proc/sys/kernel/sysrq", b"1");
        let _ = std::fs::write("/proc/sysrq-trigger", b"o");
        unsafe { libc::sleep(5) };
        let _ = tx_fd;
        let _ = df;
        return;
    }

    if args.mode == "verity_bench" {
        use std::time::Instant;
        let p = base.join("vbench_64m.bin");
        let sz = 64 * 1024 * 1024usize;
        let mut chunk = vec![0u8; 1024 * 1024];
        for (i, b) in chunk.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) ^ (i >> 8)) as u8;
        }
        {
            let mut f = File::create(&p).unwrap();
            for _ in 0..64 {
                f.write_all(&chunk).unwrap();
            }
            f.sync_all().unwrap();
        }
        let drop_c = || {
            unsafe { libc::sync() };
            let _ = std::fs::write("/proc/sys/vm/drop_caches", b"3");
        };
        let measure_seq_and_rand = |p: &Path| -> (f64, f64) {
            drop_c();
            let t0 = Instant::now();
            let mut f = File::open(p).unwrap();
            let mut buf = vec![0u8; 1024 * 1024];
            let mut tot = 0usize;
            loop {
                let n = f.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                tot += n;
            }
            assert_eq!(tot, sz);
            let seq_mbs = (sz as f64 / (1024.0 * 1024.0)) / t0.elapsed().as_secs_f64();

            drop_c();
            let mut f2 = File::open(p).unwrap();
            let mut r4 = [0u8; 4096];
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            let ops = 2000usize;
            let t1 = Instant::now();
            for _ in 0..ops {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let off = (x % ((sz / 4096) as u64)) * 4096;
                f2.seek(SeekFrom::Start(off)).unwrap();
                f2.read_exact(&mut r4).unwrap();
            }
            let rand_iops = (ops as f64) / t1.elapsed().as_secs_f64();
            (seq_mbs, rand_iops)
        };
        let (base_seq, base_rand) = measure_seq_and_rand(&p);
        let f = File::open(&p).unwrap();
        let t_en = Instant::now();
        let _ = enable_verity(&f);
        let en_ms = t_en.elapsed().as_secs_f64() * 1000.0;
        let t_ms = Instant::now();
        let _ = measure_verity(&f);
        let meas_us = t_ms.elapsed().as_secs_f64() * 1_000_000.0;
        drop(f);
        let (ver_seq, ver_rand) = measure_seq_and_rand(&p);
        let _ = std::fs::remove_file(&p);
        println!(
            "VERITY_BENCH|plain_seq_mbs={base_seq:.1}|verity_seq_mbs={ver_seq:.1}|plain_rand4k_iops={base_rand:.0}|verity_rand4k_iops={ver_rand:.0}|enable_ms={en_ms:.1}|measure_us={meas_us:.1}"
        );
        return;
    }

    if args.mode == "post_grow" {
        let root_fd = File::open("/").expect("open /");
        let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
        check(
            unsafe { libc::fstatfs(root_fd.as_raw_fd(), &mut sfs) },
            "fstatfs /",
        );
        // Original volume was 512 MiB (131072 total blocks, <131072 data blocks).
        // After 512 MiB -> 768 MiB grow, total data blocks must exceed 160,000.
        assert!(
            sfs.f_blocks > 160_000,
            "expected grown statfs f_blocks > 160000, got {}",
            sfs.f_blocks
        );

        // Verify ioctl validation (bad flags -> EINVAL, shrink -> EOPNOTSUPP, oversize -> EINVAL)
        let bad_flags = GranfsResizeArgs {
            new_total_blocks: 0,
            flags: 1,
        };
        let rc = unsafe { libc::ioctl(root_fd.as_raw_fd(), GRANFS_IOC_RESIZE_FS, &bad_flags) };
        assert!(rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL));

        let shrink = GranfsResizeArgs {
            new_total_blocks: 1024,
            flags: 0,
        };
        let rc = unsafe { libc::ioctl(root_fd.as_raw_fd(), GRANFS_IOC_RESIZE_FS, &shrink) };
        assert!(rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EOPNOTSUPP));

        let oversize = GranfsResizeArgs {
            new_total_blocks: 10_000_000,
            flags: 0,
        };
        let rc = unsafe { libc::ioctl(root_fd.as_raw_fd(), GRANFS_IOC_RESIZE_FS, &oversize) };
        assert!(rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL));

        // Allocate 1 MiB files until one lands past the original 512 MiB boundary, then keep it!
        let old_limit_bytes = 512u64 * 1024 * 1024;
        let payload = vec![0xD7u8; 1024 * 1024];
        let mut kept_idx: Option<usize> = None;
        let mut created = Vec::new();
        for i in 0..96usize {
            let p = base.join(format!("grow_probe_{i}.bin"));
            let mut f = File::create(&p).expect("create grow_probe");
            f.write_all(&payload).expect("write grow_probe");
            f.sync_all().expect("sync grow_probe");
            let phys = first_fiemap_phys(&f);
            created.push(p.clone());
            if phys >= old_limit_bytes {
                std::fs::rename(&p, base.join("post_grow_high.bin")).expect("rename high file");
                kept_idx = Some(i);
                println!(
                    "[OK] Allocated & synced 1 MiB file in grown region at phys_byte={phys} (>= 512 MiB)"
                );
                break;
            }
        }
        for (i, p) in created.iter().enumerate() {
            if Some(i) != kept_idx {
                let _ = std::fs::remove_file(p);
            }
        }
        assert!(
            kept_idx.is_some(),
            "failed to allocate file past original 512 MiB boundary"
        );
        println!(
            "[OK] Online grow statfs & ioctl validation passed (f_blocks={})",
            sfs.f_blocks
        );
        return;
    }

    if args.mode == "verify_grow" {
        let root_fd = File::open("/").expect("open /");
        let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
        check(
            unsafe { libc::fstatfs(root_fd.as_raw_fd(), &mut sfs) },
            "fstatfs /",
        );
        assert!(
            sfs.f_blocks > 160_000,
            "grown size lost after reboot: {}",
            sfs.f_blocks
        );

        let high_p = base.join("post_grow_high.bin");
        let f = File::open(&high_p).expect("open post_grow_high.bin");
        let phys = first_fiemap_phys(&f);
        assert!(
            phys >= 512u64 * 1024 * 1024,
            "unexpected phys offset {phys}"
        );
        drop(f);
        let data = std::fs::read(&high_p).expect("read post_grow_high.bin");
        assert_eq!(data.len(), 1024 * 1024);
        assert!(
            data.iter().all(|&b| b == 0xD7),
            "post_grow_high.bin payload corrupted"
        );
        println!(
            "[OK] Post-grow reboot persistence verified (f_blocks={}, high_phys={phys})",
            sfs.f_blocks
        );
        return;
    }

    if args.mode == "ephemeral_verify_empty" {
        let ep = base.join("crash_ephem");
        assert!(
            ep.is_dir(),
            "ephemeral root {} missing after reboot/crash",
            ep.display()
        );
        let mut xbuf = [0u8; 16];
        let cep = cstr(ep.to_str().unwrap());
        let xr = unsafe {
            libc::getxattr(
                cep.as_ptr(),
                c"user.granfs.ephemeral".as_ptr(),
                xbuf.as_mut_ptr().cast(),
                xbuf.len(),
            )
        };
        assert_eq!(xr, 1, "expected user.granfs.ephemeral xattr len 1");
        assert_eq!(xbuf[0], b'1', "expected user.granfs.ephemeral == '1'");
        let count = std::fs::read_dir(&ep).unwrap().count();
        assert_eq!(
            count,
            0,
            "ephemeral root {} was NOT empty after reboot/crash (had {count} entries)",
            ep.display()
        );
        let fresh = ep.join("post_boot_tmp.bin");
        std::fs::write(&fresh, vec![0x3Cu8; 16384]).unwrap();
        let rb = std::fs::read(&fresh).unwrap();
        assert_eq!(rb, vec![0x3Cu8; 16384]);
        std::fs::remove_file(&fresh).unwrap();
        println!("[OK] ephemeral root persisted empty with ephemeral flag intact and writable");
        return;
    }

    if args.mode == "ephemeral_live" {
        let _ = std::fs::remove_dir_all(base);
        std::fs::create_dir_all(base).unwrap();
        let ep_root = base.join("work");
        let dur_dir = base.join("durable");
        std::fs::create_dir_all(&ep_root).unwrap();
        std::fs::create_dir_all(&dur_dir).unwrap();

        // 1. Non-empty dir rejects user.granfs.ephemeral=1 with ENOTEMPTY
        let ne_dir = base.join("nonempty");
        std::fs::create_dir_all(&ne_dir).unwrap();
        std::fs::write(ne_dir.join("keep.txt"), b"x").unwrap();
        let c_ne = cstr(ne_dir.to_str().unwrap());
        let rc_ne = unsafe {
            libc::setxattr(
                c_ne.as_ptr(),
                c"user.granfs.ephemeral".as_ptr(),
                b"1".as_ptr().cast(),
                1,
                0,
            )
        };
        assert!(
            rc_ne < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOTEMPTY)
        );

        // 2. Enable ephemeral via xattr + verify getxattr & listxattr
        let c_ep = cstr(ep_root.to_str().unwrap());
        check(
            unsafe {
                libc::setxattr(
                    c_ep.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    b"1".as_ptr().cast(),
                    1,
                    0,
                )
            },
            "setxattr user.granfs.ephemeral=1",
        );
        let mut xbuf = [0u8; 16];
        let gx = unsafe {
            libc::getxattr(
                c_ep.as_ptr(),
                c"user.granfs.ephemeral".as_ptr(),
                xbuf.as_mut_ptr().cast(),
                xbuf.len(),
            )
        };
        assert_eq!(gx, 1);
        assert_eq!(xbuf[0], b'1');
        let mut lx_buf = [0u8; 512];
        let lx =
            unsafe { libc::listxattr(c_ep.as_ptr(), lx_buf.as_mut_ptr().cast(), lx_buf.len()) };
        assert!(lx > 0);
        let lx_str = String::from_utf8_lossy(&lx_buf[..lx as usize]);
        assert!(
            lx_str.contains("user.granfs.ephemeral"),
            "listxattr missing user.granfs.ephemeral: {lx_str:?}"
        );

        // 3. Test .granfs/ctl ephemeral toggle on another empty dir when .granfs/ctl exists
        let mnt_root = Path::new("/.granfs/ctl");
        if mnt_root.exists() {
            let ctl_dir = base.join("ctl_ephem");
            std::fs::create_dir_all(&ctl_dir).unwrap();
            let rel = ctl_dir.strip_prefix("/").unwrap().to_str().unwrap();
            std::fs::write(mnt_root, format!("ephemeral {rel} on\n")).unwrap();
            let c_ctl = cstr(ctl_dir.to_str().unwrap());
            let gx2 = unsafe {
                libc::getxattr(
                    c_ctl.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    xbuf.as_mut_ptr().cast(),
                    xbuf.len(),
                )
            };
            assert_eq!(gx2, 1);
            assert_eq!(xbuf[0], b'1');
            std::fs::write(mnt_root, format!("ephemeral {rel} off\n")).unwrap();
            let gx3 = unsafe {
                libc::getxattr(
                    c_ctl.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    xbuf.as_mut_ptr().cast(),
                    xbuf.len(),
                )
            };
            assert!(
                gx3 < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENODATA)
            );
            std::fs::remove_dir(&ctl_dir).unwrap();
        }

        // 4. Create inline, 2 MiB spilled extent file, subdir, hardlink, symlink, xattr inside ephemeral
        let sub = ep_root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let f_inline = sub.join("inline.txt");
        std::fs::write(&f_inline, b"ephem-inline").unwrap();
        assert_eq!(std::fs::read(&f_inline).unwrap(), b"ephem-inline");

        let f_spill = sub.join("spill.bin");
        let spill_payload: Vec<u8> = (0..(2 * 1024 * 1024))
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        {
            let mut f = File::create(&f_spill).unwrap();
            f.write_all(&spill_payload).unwrap();
            f.sync_all().unwrap();
        }
        assert_eq!(std::fs::read(&f_spill).unwrap(), spill_payload);

        let f_link = sub.join("spill_link.bin");
        std::fs::hard_link(&f_spill, &f_link).unwrap();
        assert_eq!(std::fs::read(&f_link).unwrap(), spill_payload);

        let f_sym = sub.join("spill_sym");
        std::os::unix::fs::symlink("spill.bin", &f_sym).unwrap();
        assert_eq!(std::fs::read_link(&f_sym).unwrap(), Path::new("spill.bin"));

        // Inherited xattr visible on child
        let c_spill = cstr(f_spill.to_str().unwrap());
        assert_eq!(
            unsafe {
                libc::getxattr(
                    c_spill.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    xbuf.as_mut_ptr().cast(),
                    xbuf.len(),
                )
            },
            1
        );

        // 5. Cross-boundary isolation: EXDEV for rename, link, FICLONE both directions
        let dur_file = dur_dir.join("dur.bin");
        std::fs::write(&dur_file, vec![0xD1u8; 32768]).unwrap();

        let err_r1 = std::fs::rename(&f_spill, dur_dir.join("escaped.bin")).unwrap_err();
        assert_eq!(
            err_r1.raw_os_error(),
            Some(libc::EXDEV),
            "rename ephem->durable must be EXDEV"
        );
        let err_r2 = std::fs::rename(&dur_file, sub.join("imported.bin")).unwrap_err();
        assert_eq!(
            err_r2.raw_os_error(),
            Some(libc::EXDEV),
            "rename durable->ephem must be EXDEV"
        );
        let err_l1 = std::fs::hard_link(&f_spill, dur_dir.join("escaped_lnk")).unwrap_err();
        assert_eq!(
            err_l1.raw_os_error(),
            Some(libc::EXDEV),
            "link ephem->durable must be EXDEV"
        );
        let err_l2 = std::fs::hard_link(&dur_file, sub.join("imported_lnk")).unwrap_err();
        assert_eq!(
            err_l2.raw_os_error(),
            Some(libc::EXDEV),
            "link durable->ephem must be EXDEV"
        );

        const FICLONE: libc::Ioctl = 0x4004_9409u32 as libc::Ioctl;
        {
            let src_f = File::open(&f_spill).unwrap();
            let dst_f = File::create(dur_dir.join("clone_dst.bin")).unwrap();
            let rc = unsafe { libc::ioctl(dst_f.as_raw_fd(), FICLONE, src_f.as_raw_fd()) };
            assert!(
                rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EXDEV),
                "FICLONE ephem->durable must fail with EXDEV"
            );
            let rc2 = unsafe {
                libc::ioctl(
                    src_f.as_raw_fd(),
                    FICLONE,
                    File::open(&dur_file).unwrap().as_raw_fd(),
                )
            };
            assert!(rc2 < 0);
        }

        // 6. Concurrent durable checkpoint & snapshot exclusion while ephemeral data is spilled!
        if mnt_root.exists() {
            let stats = std::fs::read_to_string("/.granfs/stats").unwrap();
            assert!(
                stats.contains("ephemeral_blocks="),
                "stats missing ephemeral counters: {stats}"
            );
            std::fs::write(mnt_root, "checkpoint\n").unwrap();
            std::fs::write(mnt_root, "snapshot create ephem_check_snap\n").unwrap();
            let snap_ep_path = Path::new("/.granfs/snapshots/ephem_check_snap")
                .join(ep_root.strip_prefix("/").unwrap());
            assert!(
                snap_ep_path.is_dir(),
                "ephemeral root missing from snapshot"
            );
            assert_eq!(
                std::fs::read_dir(&snap_ep_path).unwrap().count(),
                0,
                "snapshot MUST see ephemeral root as empty"
            );
            std::fs::write(mnt_root, "snapshot delete ephem_check_snap\n").unwrap();
            assert_eq!(std::fs::read(&f_spill).unwrap(), spill_payload);
            assert_eq!(std::fs::read(&dur_file).unwrap(), vec![0xD1u8; 32768]);
        }

        // 7. Delete work tree and check stats drop back to 0 ephemeral inodes/blocks
        std::fs::remove_dir_all(&ep_root).unwrap();
        if Path::new("/.granfs/stats").exists() {
            let stats = std::fs::read_to_string("/.granfs/stats").unwrap();
            assert!(
                stats.contains("ephemeral_inodes=0 ephemeral_blocks=0"),
                "ephemeral leak after remove_dir_all: {stats}"
            );
        }

        // 8. Leave populated crash_ephem for post-reboot / post-crash emptiness verification
        let crash_ep = base.join("crash_ephem");
        std::fs::create_dir_all(&crash_ep).unwrap();
        let c_crash = cstr(crash_ep.to_str().unwrap());
        check(
            unsafe {
                libc::setxattr(
                    c_crash.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    b"1".as_ptr().cast(),
                    1,
                    0,
                )
            },
            "setxattr crash_ephem",
        );
        std::fs::create_dir_all(crash_ep.join("volatile_sub")).unwrap();
        std::fs::write(
            crash_ep.join("volatile_sub/spill.bin"),
            vec![0xEEu8; 512 * 1024],
        )
        .unwrap();
        println!(
            "[OK] ephemeral_live verified (xattr/ctl, inline+2M spill, -EXDEV, checkpoint, snap exclusion, cleanup)"
        );
        return;
    }

    if args.mode == "send_autosnap_live" {
        use std::process::Command;

        let _ = std::fs::remove_dir_all(base);
        std::fs::create_dir_all(base.join("src/sub")).unwrap();
        std::fs::write(base.join("src/sub/inline.txt"), b"live-inline-v1").unwrap();
        let mut big = vec![0x41u8; 256 * 1024];
        {
            let mut f = File::create(base.join("src/big.bin")).unwrap();
            f.write_all(&big).unwrap();
            f.sync_all().unwrap();
        }
        std::os::unix::fs::symlink("sub/inline.txt", base.join("src/sym")).unwrap();
        std::fs::write(base.join("src/doomed.txt"), b"remove-me").unwrap();
        let c_doomed = cstr(base.join("src/doomed.txt").to_str().unwrap());
        check(
            unsafe {
                libc::lsetxattr(
                    c_doomed.as_ptr(),
                    c"user.send".as_ptr(),
                    b"v1".as_ptr().cast(),
                    2,
                    0,
                )
            },
            "setxattr doomed.txt",
        );

        let ephem_stage = Path::new("/var/tmp/granfs_send_ephem_stage");
        let _ = std::fs::remove_dir_all(ephem_stage);
        std::fs::create_dir_all(ephem_stage).unwrap();
        let c_ephem_stage = cstr(ephem_stage.to_str().unwrap());
        check(
            unsafe {
                libc::setxattr(
                    c_ephem_stage.as_ptr(),
                    c"user.granfs.ephemeral".as_ptr(),
                    b"1".as_ptr().cast(),
                    1,
                    0,
                )
            },
            "setxattr granfs_send_ephem_stage",
        );

        std::fs::write("/.granfs/ctl", "snapshot create send_s1\n").unwrap();

        // Full live send -> recv (artifacts kept in ephemeral stage so send_s2 only diffs src/)
        let full_gsnd = ephem_stage.join("live_full.gsnd");
        let full_out = Command::new("/usr/bin/granfs")
            .args(["send", "/.granfs/snapshots/send_s1"])
            .output()
            .expect("run granfs send full");
        assert!(
            full_out.status.success(),
            "granfs send full failed: {}",
            String::from_utf8_lossy(&full_out.stderr)
        );
        std::fs::write(&full_gsnd, &full_out.stdout).unwrap();

        let mirror = ephem_stage.join("mirror");
        let state_gmap = ephem_stage.join("live_recv.gmap");
        let mut recv_cmd = Command::new("/usr/bin/granfs")
            .args([
                "recv",
                "--state",
                state_gmap.to_str().unwrap(),
                mirror.to_str().unwrap(),
            ])
            .stdin(std::fs::File::open(&full_gsnd).unwrap())
            .output()
            .expect("run granfs recv full");
        assert!(
            recv_cmd.status.success(),
            "granfs recv full failed: {}",
            String::from_utf8_lossy(&recv_cmd.stderr)
        );
        assert!(state_gmap.exists(), "out-of-tree .gmap missing");

        let mirror_sub = mirror.join(base.strip_prefix("/").unwrap()).join("src");
        assert_eq!(std::fs::read(mirror_sub.join("big.bin")).unwrap(), big);
        assert_eq!(
            std::fs::read(mirror_sub.join("sub/inline.txt")).unwrap(),
            b"live-inline-v1"
        );
        assert_eq!(
            std::fs::read_link(mirror_sub.join("sym")).unwrap(),
            Path::new("sub/inline.txt")
        );

        // Mutate ONLY 12 KiB at offset 128 KiB + rename dir + delete doomed + add delta.txt
        {
            let mut f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(base.join("src/big.bin"))
                .unwrap();
            f.seek(SeekFrom::Start(128 * 1024)).unwrap();
            let patch = vec![0x7Eu8; 12 * 1024];
            f.write_all(&patch).unwrap();
            f.sync_all().unwrap();
            big[128 * 1024..140 * 1024].copy_from_slice(&patch);
        }
        std::fs::rename(base.join("src/sub"), base.join("src/sub_mv")).unwrap();
        std::fs::remove_file(base.join("src/doomed.txt")).unwrap();
        std::fs::write(base.join("src/delta.txt"), b"incremental-ok").unwrap();

        std::fs::write("/.granfs/ctl", "snapshot create send_s2\n").unwrap();

        let delta_gsnd = ephem_stage.join("live_delta.gsnd");
        let inc_out = Command::new("/usr/bin/granfs")
            .args(["send", "-p", "send_s1", "/", "send_s2"])
            .output()
            .expect("run granfs send incremental");
        assert!(
            inc_out.status.success(),
            "granfs send delta failed: {}",
            String::from_utf8_lossy(&inc_out.stderr)
        );
        assert!(
            inc_out.stdout.len() < 128 * 1024,
            "incremental birth_gen send too large ({} bytes vs 256K file)",
            inc_out.stdout.len()
        );
        std::fs::write(&delta_gsnd, &inc_out.stdout).unwrap();

        recv_cmd = Command::new("/usr/bin/granfs")
            .args([
                "recv",
                "--state",
                state_gmap.to_str().unwrap(),
                mirror.to_str().unwrap(),
            ])
            .stdin(std::fs::File::open(&delta_gsnd).unwrap())
            .output()
            .expect("run granfs recv delta");
        assert!(
            recv_cmd.status.success(),
            "granfs recv delta failed: {}",
            String::from_utf8_lossy(&recv_cmd.stderr)
        );

        assert!(!mirror_sub.join("sub").exists());
        assert!(!mirror_sub.join("doomed.txt").exists());
        assert_eq!(
            std::fs::read(mirror_sub.join("sub_mv/inline.txt")).unwrap(),
            b"live-inline-v1"
        );
        assert_eq!(
            std::fs::read(mirror_sub.join("delta.txt")).unwrap(),
            b"incremental-ok"
        );
        assert_eq!(std::fs::read(mirror_sub.join("big.bin")).unwrap(), big);

        // .granfs/ctl auto-snap creation + logarithmic retention pruning + cp undo
        let undo_file = base.join("important.txt");
        std::fs::write(&undo_file, b"v1-important-data").unwrap();
        let st = Command::new("/usr/bin/granfs")
            .args(["auto-snap", "/", "trigger"])
            .status()
            .expect("auto-snap trigger");
        assert!(st.success());

        std::fs::write(&undo_file, b"clobbered!").unwrap();
        let mut auto_snaps: Vec<String> = std::fs::read_dir("/.granfs/snapshots")
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("auto-"))
            .collect();
        auto_snaps.sort();
        assert!(!auto_snaps.is_empty(), "expected auto-* snapshot created");
        let latest_auto = auto_snaps.last().unwrap();
        let snap_undo_path = Path::new("/.granfs/snapshots")
            .join(latest_auto)
            .join(undo_file.strip_prefix("/").unwrap());
        assert_eq!(
            std::fs::read(&snap_undo_path).unwrap(),
            b"v1-important-data"
        );
        std::fs::copy(&snap_undo_path, &undo_file).unwrap();
        assert_eq!(std::fs::read(&undo_file).unwrap(), b"v1-important-data");

        // Rapid triggers to exercise live kernel retention pruning (<= 12 auto-5m-* snapshots)
        for _ in 0..15 {
            let s = Command::new("/usr/bin/granfs")
                .args(["auto-snap", "/", "trigger"])
                .status()
                .unwrap();
            assert!(s.success());
        }
        let cnt_5m = std::fs::read_dir("/.granfs/snapshots")
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("auto-5m-"))
            .count();
        assert!(
            cnt_5m <= 12,
            "expected <= 12 retained auto-5m-* snapshots, got {cnt_5m}"
        );

        // Periodic background timer on/off sanity
        assert!(
            Command::new("/usr/bin/granfs")
                .args(["auto-snap", "/", "on", "1"])
                .status()
                .unwrap()
                .success()
        );
        std::fs::write(base.join("tick.txt"), b"tick").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1200));
        assert!(
            Command::new("/usr/bin/granfs")
                .args(["auto-snap", "/", "off"])
                .status()
                .unwrap()
                .success()
        );

        // Cleanup temporary artifacts
        std::fs::write("/.granfs/ctl", "snapshot delete send_s1\n").unwrap();
        std::fs::write("/.granfs/ctl", "snapshot delete send_s2\n").unwrap();
        for e in std::fs::read_dir("/.granfs/snapshots").unwrap().flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with("auto-") {
                let _ = std::fs::write("/.granfs/ctl", format!("snapshot delete {n}\n"));
            }
        }
        let _ = std::fs::remove_dir_all(&mirror);
        let _ = std::fs::remove_file(&full_gsnd);
        let _ = std::fs::remove_file(&delta_gsnd);
        let _ = std::fs::remove_file(&state_gmap);
        let _ = std::fs::remove_dir_all(ephem_stage);
        let _ = std::fs::remove_dir_all(base);

        println!(
            "[OK] send_autosnap_live verified (live full/delta GSND send->recv, birth_gen skip, auto-snap + cp undo + 5m/1h/1d retention)"
        );
        return;
    }

    if args.mode == "corrupt_read" {
        let p = base.join("victim_crc.bin");
        let mut f = File::open(&p).expect("open victim_crc.bin");
        let mut buf = vec![0u8; 65536];
        let err = f.read(&mut buf).expect_err("expected EIO on bit-rot block");
        assert_eq!(
            err.raw_os_error(),
            Some(libc::EIO),
            "expected EIO, got {err}"
        );
        println!("[OK] bit-rot detected on read -> EIO (hw CRC32C)");

        // M8 post-reboot durability verification: snapshot & CoW target files persisted cleanly!
        let snap_data =
            std::fs::read("/.granfs/snapshots/m8_snap/var/tmp/granfs_verify/snap_orig.bin")
                .expect("read M8 snapshot after reboot");
        assert_eq!(snap_data.len(), 16384);
        assert!(
            snap_data.iter().all(|&b| b == 0x88),
            "M8 snapshot data corrupted after reboot"
        );
        let live_data = std::fs::read(base.join("snap_orig.bin")).expect("read live snap_orig.bin");
        assert_eq!(live_data.len(), 16384);
        assert!(
            live_data.iter().all(|&b| b == 0x99),
            "M8 live file corrupted after reboot"
        );
        println!("[OK] M8 WAL-durable snapshot persisted cleanly across reboot");
        return;
    }

    let _ = std::fs::remove_dir_all(base);
    std::fs::create_dir_all(base).unwrap();

    // 1. security.* extended attributes (file capabilities & LSM labels)
    {
        let p = base.join("cap_test");
        std::fs::write(&p, b"ping-binary-stub").unwrap();
        let cp = cstr(p.to_str().unwrap());
        let name = cstr("security.capability");
        let val = [
            1u8, 0, 0, 2, 0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let rc = unsafe {
            libc::lsetxattr(
                cp.as_ptr(),
                name.as_ptr(),
                val.as_ptr().cast(),
                val.len(),
                0,
            )
        };
        check(rc, "lsetxattr security.capability");
        let mut out = [0u8; 64];
        let got = unsafe {
            libc::lgetxattr(
                cp.as_ptr(),
                name.as_ptr(),
                out.as_mut_ptr().cast(),
                out.len(),
            )
        };
        assert_eq!(got as usize, val.len());
        assert_eq!(&out[..val.len()], &val);

        let se_name = cstr("security.selinux");
        let se_val = b"system_u:object_r:bin_t:s0\0";
        check(
            unsafe {
                libc::lsetxattr(
                    cp.as_ptr(),
                    se_name.as_ptr(),
                    se_val.as_ptr().cast(),
                    se_val.len(),
                    0,
                )
            },
            "lsetxattr security.selinux",
        );
        println!("[OK] security.capability + security.selinux xattrs");
    }

    // 2. POSIX ACLs (`system.posix_acl_access` + `system.posix_acl_default`)
    {
        let acl_dir = base.join("acl_dir");
        std::fs::create_dir(&acl_dir).unwrap();
        std::fs::set_permissions(&acl_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Standard POSIX ACL binary format (version 2):
        // entries: USER_OBJ(rwx=7), USER(uid=1000, r-x=5), GROUP_OBJ(r-x=5), MASK(r-x=5), OTHER(---=0)
        let mut acl_blob = Vec::new();
        acl_blob.extend_from_slice(&2u32.to_le_bytes()); // version 2
        for &(tag, perm, id) in &[
            (0x01u16, 7u16, u32::MAX), // ACL_USER_OBJ
            (0x02u16, 5u16, 1000u32),  // ACL_USER 1000 = r-x
            (0x04u16, 5u16, u32::MAX), // ACL_GROUP_OBJ
            (0x10u16, 5u16, u32::MAX), // ACL_MASK
            (0x20u16, 0u16, u32::MAX), // ACL_OTHER = ---
        ] {
            acl_blob.extend_from_slice(&tag.to_le_bytes());
            acl_blob.extend_from_slice(&perm.to_le_bytes());
            acl_blob.extend_from_slice(&id.to_le_bytes());
        }
        let cp = cstr(acl_dir.to_str().unwrap());
        let def_name = cstr("system.posix_acl_default");
        check(
            unsafe {
                libc::setxattr(
                    cp.as_ptr(),
                    def_name.as_ptr(),
                    acl_blob.as_ptr().cast(),
                    acl_blob.len(),
                    0,
                )
            },
            "set default posix ACL",
        );

        // Child file created under `acl_dir` must inherit ACL from `system.posix_acl_default`!
        let child = acl_dir.join("secret_for_1000.txt");
        std::fs::write(&child, b"acl_ok").unwrap();
        let child_c = cstr(child.to_str().unwrap());
        let acc_name = cstr("system.posix_acl_access");
        let mut got_acl = [0u8; 128];
        let got_len = unsafe {
            libc::getxattr(
                child_c.as_ptr(),
                acc_name.as_ptr(),
                got_acl.as_mut_ptr().cast(),
                got_acl.len(),
            )
        };
        assert!(got_len > 0, "expected inherited ACL on child file");

        // Fork child running as uid=1000 to verify ACL access + root-only .granfs/ctl restriction!
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            assert_eq!(unsafe { libc::setgid(1000) }, 0);
            assert_eq!(unsafe { libc::setuid(1000) }, 0);
            // uid=1000 allowed by ACL_USER(1000)=r-x even though OTHER=---!
            let s = std::fs::read_to_string(&child).expect("uid 1000 should read via POSIX ACL");
            assert_eq!(s, "acl_ok");
            // uid=1000 MUST be blocked from writing to `/.granfs/ctl`!
            let ctl_res = OpenOptions::new().write(true).open("/.granfs/ctl");
            assert!(
                ctl_res.is_err(),
                "unprivileged user must NOT open /.granfs/ctl for write!"
            );
            std::process::exit(0);
        }
        let mut st = 0;
        unsafe { libc::waitpid(pid, &mut st, 0) };
        assert!(
            libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0,
            "ACL/priv fork check failed"
        );
        println!("[OK] POSIX ACL inheritance/enforcement & non-root .granfs/ctl isolation");
    }

    // 3. Special nodes: FIFO, Unix domain socket, char/block mknod
    {
        let fifo_p = cstr(base.join("pipe1").to_str().unwrap());
        check(unsafe { libc::mkfifo(fifo_p.as_ptr(), 0o640) }, "mkfifo");
        let chr_p = cstr(base.join("null_dev").to_str().unwrap());
        check(
            unsafe { libc::mknod(chr_p.as_ptr(), libc::S_IFCHR | 0o666, libc::makedev(1, 3)) },
            "mknod S_IFCHR",
        );
        // Verify /dev/null-equivalent char device works!
        let mut nul = OpenOptions::new()
            .write(true)
            .open(base.join("null_dev"))
            .unwrap();
        nul.write_all(b"discarded_to_chrdev").unwrap();

        let sock_p = base.join("ipc.sock");
        let listener = UnixListener::bind(&sock_p).unwrap();
        let mut client = UnixStream::connect(&sock_p).unwrap();
        client.write_all(b"unix_sock_ok").unwrap();
        let (mut srv, _) = listener.accept().unwrap();
        let mut sbuf = [0u8; 32];
        let n = srv.read(&mut sbuf).unwrap();
        assert_eq!(&sbuf[..n], b"unix_sock_ok");
        println!("[OK] mknod (FIFO, S_IFCHR 1:3, AF_UNIX socket)");
    }

    // 4. O_TMPFILE + linkat materialization
    {
        let dir_c = cstr(base.to_str().unwrap());
        let fd = unsafe { libc::open(dir_c.as_ptr(), libc::O_TMPFILE | libc::O_RDWR, 0o600) };
        assert!(
            fd >= 0,
            "O_TMPFILE open failed: {}",
            std::io::Error::last_os_error()
        );
        let msg = b"granfs_tmpfile_payload";
        let nw = unsafe { libc::write(fd, msg.as_ptr().cast(), msg.len()) };
        assert_eq!(nw as usize, msg.len());

        let proc_fd = cstr(&format!("/proc/self/fd/{fd}"));
        let target = base.join("linked_tmpfile.txt");
        let target_c = cstr(target.to_str().unwrap());
        check(
            unsafe {
                libc::linkat(
                    libc::AT_FDCWD,
                    proc_fd.as_ptr(),
                    libc::AT_FDCWD,
                    target_c.as_ptr(),
                    libc::AT_SYMLINK_FOLLOW,
                )
            },
            "linkat O_TMPFILE",
        );
        unsafe { libc::close(fd) };
        assert_eq!(std::fs::read(&target).unwrap(), msg);
        println!("[OK] O_TMPFILE + linkat");
    }

    // 5. Immutable & Append-only file flags (FS_IOC_GETFLAGS / FS_IOC_SETFLAGS)
    {
        let p = base.join("imm.txt");
        std::fs::write(&p, b"locked_content").unwrap();
        {
            let f = File::open(&p).unwrap();
            let mut fl: libc::c_long = 0;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut fl) },
                "GETFLAGS",
            );
            fl |= FS_IMMUTABLE_FL;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) },
                "SETFLAGS +i",
            );
        }
        assert!(
            OpenOptions::new().write(true).open(&p).is_err(),
            "immutable file must reject open(O_WRONLY)"
        );
        assert!(
            std::fs::remove_file(&p).is_err(),
            "immutable file must reject unlink"
        );
        // Clear immutable bit & test append-only (+a)
        {
            let f = File::open(&p).unwrap();
            let mut fl: libc::c_long = 0;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) },
                "SETFLAGS -i",
            );
            fl = FS_APPEND_FL;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) },
                "SETFLAGS +a",
            );
        }
        assert!(
            OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&p)
                .is_err(),
            "append-only file must reject truncate"
        );
        {
            let mut f = OpenOptions::new().append(true).open(&p).unwrap();
            f.write_all(b"_appended").unwrap();
        }
        assert_eq!(std::fs::read(&p).unwrap(), b"locked_content_appended");
        {
            let f = File::open(&p).unwrap();
            let fl: libc::c_long = 0;
            check(
                unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_SETFLAGS, &fl) },
                "SETFLAGS -a",
            );
        }
        std::fs::remove_file(&p).unwrap();
        println!("[OK] chattr +i (immutable) / +a (append-only) enforcement");
    }

    // 6. Secure zero-on-alloc fallocate (no stale deleted-file data leak)
    {
        let dirty = base.join("dirty_victim.bin");
        {
            let mut f = File::create(&dirty).unwrap();
            f.write_all(&vec![0xA5u8; 64 * 1024]).unwrap();
            f.sync_all().unwrap();
        }
        std::fs::remove_file(&dirty).unwrap();

        let fresh = base.join("fresh_falloc.bin");
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&fresh)
            .unwrap();
        check(
            unsafe { libc::fallocate(f.as_raw_fd(), 0, 0, 64 * 1024) },
            "fallocate",
        );
        f.seek(SeekFrom::Start(0)).unwrap();
        let mut rbuf = vec![0xFFu8; 64 * 1024];
        f.read_exact(&mut rbuf).unwrap();
        assert!(
            rbuf.iter().all(|&b| b == 0),
            "SECURITY LEAK: fallocate exposed non-zero stale disk bytes!"
        );
        std::fs::remove_file(&fresh).unwrap();
        println!("[OK] secure fallocate zero-on-alloc (0 stale bytes leaked)");
    }

    // 7. FITRIM ioctl on root `/`
    {
        let root_f = File::open("/").unwrap();
        let mut range = FstrimRange {
            start: 0,
            len: u64::MAX,
            minlen: 4096,
        };
        check(
            unsafe { libc::ioctl(root_f.as_raw_fd(), FITRIM, &mut range) },
            "FITRIM ioctl on /",
        );
        println!("[OK] FITRIM ioctl on / (trimmed {} bytes)", range.len);
    }

    // 8. Bit-rot victim file setup (large enough to spill past inline -> extent + CRC32C)
    {
        let victim = base.join("victim_crc.bin");
        let mut f = File::create(&victim).unwrap();
        let pattern = vec![0x5Au8; 65536];
        f.write_all(&pattern).unwrap();
        f.sync_all().unwrap();
    }

    // 9. 24/7 WAL > 70 MiB auto-checkpoint storm without user `sync` calls
    {
        let storm_dir = base.join("wal_storm");
        std::fs::create_dir(&storm_dir).unwrap();
        let blob = vec![0x33u8; 3072];
        // ~24k * 3 KiB WAL entries = > 72 MiB of WAL traffic (> 64 MiB WAL ring!)
        for i in 0..24000usize {
            let fp = storm_dir.join(format!("w_{i:05}"));
            let mut f = File::create(&fp).unwrap();
            f.write_all(&blob).unwrap();
        }
        // Verify first & last survived intact across automatic ring checkpoint!
        assert_eq!(std::fs::read(storm_dir.join("w_00000")).unwrap(), blob);
        assert_eq!(std::fs::read(storm_dir.join("w_23999")).unwrap(), blob);
        std::fs::remove_dir_all(&storm_dir).unwrap();
        println!("[OK] 24/7 WAL >72 MiB wrap/auto-checkpoint storm with 0 data loss");
    }

    // 10. H2 Strict CoW + O_DIRECT (aligned & sub-4K unaligned RMW fallback) with CRC32C
    {
        let p = base.join("h2_dio_cow.bin");
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&vec![0x11u8; 65536]).unwrap();
            f.sync_all().unwrap();
        }
        // Aligned 8 KiB O_DIRECT overwrite at offset 4096 with pattern 0x22
        let dio_f = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_DIRECT)
            .open(&p)
            .unwrap();
        let backing = vec![0x22u8; 16384];
        let mis = (backing.as_ptr() as usize) & 4095;
        let off = if mis == 0 { 0 } else { 4096 - mis };
        let w1 = unsafe {
            libc::pwrite(
                dio_f.as_raw_fd(),
                backing[off..off + 8192].as_ptr().cast(),
                8192,
                4096,
            )
        };
        assert_eq!(
            w1,
            8192,
            "aligned DIO pwrite failed: {}",
            std::io::Error::last_os_error()
        );

        // Sub-4K (512-byte) O_DIRECT overwrite at offset 4096 -> must preserve sibling bytes [4608..8192)!
        let sub_back = vec![0x66u8; 8192];
        let smis = (sub_back.as_ptr() as usize) & 4095;
        let soff = if smis == 0 { 0 } else { 4096 - smis };
        let w2 = unsafe {
            libc::pwrite(
                dio_f.as_raw_fd(),
                sub_back[soff..soff + 512].as_ptr().cast(),
                512,
                4096,
            )
        };
        assert_eq!(
            w2,
            512,
            "sub-4K DIO pwrite failed: {}",
            std::io::Error::last_os_error()
        );
        dio_f.sync_all().unwrap();
        drop(dio_f);

        let verify = std::fs::read(&p).unwrap();
        assert_eq!(verify.len(), 65536);
        assert!(verify[..4096].iter().all(|&b| b == 0x11));
        assert!(verify[4096..4608].iter().all(|&b| b == 0x66));
        assert!(verify[4608..12288].iter().all(|&b| b == 0x22));
        assert!(verify[12288..].iter().all(|&b| b == 0x11));
        println!("[OK] H2 CoW + O_DIRECT (aligned + sub-4K sibling preservation)");
    }

    // 11. H3 ENOSPC / failure atomicity + H1 unaligned truncate tail CoW-zero
    {
        let p = base.join("h3_trunc.bin");
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&p)
            .unwrap();
        (&f).write_all(&vec![0xABu8; 16384]).unwrap();
        f.sync_all().unwrap();

        // Impossibly huge fallocate -> must fail with ENOSPC & keep i_size == 16384
        let rc = unsafe { libc::fallocate(f.as_raw_fd(), 0, 16384, 64 * 1024 * 1024 * 1024) };
        assert!(rc < 0, "huge fallocate unexpectedly succeeded");
        assert_eq!(
            f.metadata().unwrap().len(),
            16384,
            "i_size mutated on failed fallocate"
        );

        // Unaligned truncate down -> extend back -> tail past 5000 must be zero!
        f.set_len(5000).unwrap();
        f.sync_all().unwrap();
        f.set_len(12288).unwrap();
        f.sync_all().unwrap();
        let data = std::fs::read(&p).unwrap();
        assert_eq!(data.len(), 12288);
        assert!(data[..5000].iter().all(|&b| b == 0xAB));
        assert!(
            data[5000..].iter().all(|&b| b == 0),
            "stale bytes exposed after truncate down+up"
        );
        std::fs::remove_file(&p).unwrap();
        println!("[OK] H3 ENOSPC size atomicity + H1 unaligned truncate tail zeroing");
    }

    // 12. H4 / M2 copy_file_range partial-block non-clobbering + CoW isolation
    {
        let src_p = base.join("h4_src.bin");
        let dst_p = base.join("h4_dst.bin");
        {
            let mut s = File::create(&src_p).unwrap();
            s.write_all(&vec![0x33u8; 16384]).unwrap();
            s.sync_all().unwrap();
            let mut d = File::create(&dst_p).unwrap();
            d.write_all(&vec![0x44u8; 16384]).unwrap();
            d.sync_all().unwrap();
        }
        let s_f = File::open(&src_p).unwrap();
        let d_f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&dst_p)
            .unwrap();
        let mut off_in: libc::loff_t = 0;
        let mut off_out: libc::loff_t = 0;
        let mut rem = 5000usize;
        while rem > 0 {
            let copied = unsafe {
                libc::copy_file_range(
                    s_f.as_raw_fd(),
                    &mut off_in,
                    d_f.as_raw_fd(),
                    &mut off_out,
                    rem,
                    0,
                )
            };
            assert!(
                copied > 0,
                "copy_file_range failed: {}",
                std::io::Error::last_os_error()
            );
            rem -= copied as usize;
        }
        d_f.sync_all().unwrap();
        drop(s_f);
        drop(d_f);

        // Mutate src [0..8192) -> dst must remain isolated!
        let mut s_mut = OpenOptions::new().write(true).open(&src_p).unwrap();
        s_mut.write_all(&vec![0x55u8; 8192]).unwrap();
        s_mut.sync_all().unwrap();

        let d_bytes = std::fs::read(&dst_p).unwrap();
        assert!(d_bytes[..5000].iter().all(|&b| b == 0x33));
        assert!(
            d_bytes[5000..].iter().all(|&b| b == 0x44),
            "H4: tail block was clobbered!"
        );
        std::fs::remove_file(&src_p).unwrap();
        std::fs::remove_file(&dst_p).unwrap();
        println!("[OK] H4/M2 partial-block copy_file_range non-clobbering & CoW isolation");
    }

    // 13. M3 fallocate(PUNCH_HOLE | KEEP_SIZE) unaligned & past-EOF
    {
        let p = base.join("m3_punch.bin");
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&p)
            .unwrap();
        (&f).write_all(&vec![0x77u8; 32768]).unwrap();
        f.sync_all().unwrap();

        check(
            unsafe {
                libc::fallocate(
                    f.as_raw_fd(),
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    2000,
                    12000,
                )
            },
            "punch unaligned middle",
        );
        check(
            unsafe {
                libc::fallocate(
                    f.as_raw_fd(),
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    30000,
                    65536,
                )
            },
            "punch past EOF",
        );
        f.sync_all().unwrap();
        assert_eq!(f.metadata().unwrap().len(), 32768);
        let d = std::fs::read(&p).unwrap();
        assert!(d[..2000].iter().all(|&b| b == 0x77));
        assert!(
            d[2000..14000].iter().all(|&b| b == 0),
            "punched middle not zeroed"
        );
        assert!(d[14000..30000].iter().all(|&b| b == 0x77));
        assert!(
            d[30000..32768].iter().all(|&b| b == 0),
            "punched tail not zeroed"
        );
        std::fs::remove_file(&p).unwrap();
        println!("[OK] M3 fallocate PUNCH_HOLE|KEEP_SIZE unaligned & past-EOF");
    }

    // 14. M8 WAL-durable snapshot create + CoW overwrite isolation
    {
        let p = base.join("snap_orig.bin");
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&vec![0x88u8; 16384]).unwrap();
            f.sync_all().unwrap();
        }
        {
            let mut ctl = OpenOptions::new().write(true).open("/.granfs/ctl").unwrap();
            ctl.write_all(b"snapshot create m8_snap\n").unwrap();
        }
        {
            let mut f = OpenOptions::new().write(true).open(&p).unwrap();
            f.write_all(&vec![0x99u8; 16384]).unwrap();
            f.sync_all().unwrap();
        }
        let snap_read =
            std::fs::read("/.granfs/snapshots/m8_snap/var/tmp/granfs_verify/snap_orig.bin")
                .unwrap();
        assert!(
            snap_read.iter().all(|&b| b == 0x88),
            "M8 live CoW leaked into snapshot!"
        );
        println!("[OK] M8 snapshot create + live CoW isolation (persisted for reboot check)");
    }

    // 15. H7 open-unlinked file + unlinked O_TMPFILE lifetime & deferred block reclaim
    {
        let free_blks = || -> u64 {
            let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
            let root = cstr("/");
            check(unsafe { libc::statvfs(root.as_ptr(), &mut st) }, "statvfs");
            st.f_bfree as u64
        };
        let p = base.join("h7_orphan.bin");
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&p)
            .unwrap();
        f.write_all(&vec![0xC1u8; 1024 * 1024]).unwrap();
        f.sync_all().unwrap();
        std::fs::remove_file(&p).unwrap();

        // While fd stays open after unlink, data remains readable & writable and blocks stay held
        let free_while_open = free_blks();
        f.write_all(&vec![0xC2u8; 65536]).unwrap();
        f.sync_all().unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        let mut r = Vec::new();
        f.read_to_end(&mut r).unwrap();
        assert_eq!(r.len(), 1024 * 1024 + 65536);
        assert!(r[..1024 * 1024].iter().all(|&b| b == 0xC1));
        assert!(r[1024 * 1024..].iter().all(|&b| b == 0xC2));
        drop(f);

        // Once closed & synced, evict_inode frees blocks and fsync reaps deferred queue
        let root_f = File::open("/").unwrap();
        root_f.sync_all().unwrap();
        let free_after_close = free_blks();
        assert!(
            free_after_close > free_while_open,
            "H7: expected blocks freed after open-unlinked close (before={free_while_open}, after={free_after_close})"
        );
        println!(
            "[OK] H7 open-unlinked file I/O + evict_inode reclaim verified ({free_while_open} -> {free_after_close} free blocks)"
        );
    }

    // 16. Concurrent multi-threaded O_DIRECT CoW overwrite + CRC32C integrity check
    {
        const BLK: usize = 4096;
        const TOTAL_BLKS: usize = 128; // 512 KiB
        const HOT_BLKS: usize = 16;
        const DISJOINT_THREADS: usize = 4;
        const DISJOINT_BLKS_PER_T: usize = 16;

        let p = base.join("concurrent_dio_cow.bin");
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&vec![0xAAu8; TOTAL_BLKS * BLK]).unwrap();
            f.sync_all().unwrap();
        }

        // Aligned page-sized buffer allocator helper (no extra crate needed)
        let alloc_aligned = |nbytes: usize, fill: u8| -> (Vec<u8>, usize) {
            let v = vec![fill; nbytes + BLK];
            let mis = (v.as_ptr() as usize) & (BLK - 1);
            let off = if mis == 0 { 0 } else { BLK - mis };
            (v, off)
        };

        std::thread::scope(|s| {
            // 4 threads hammering the SAME 16 hot 4 KiB blocks concurrently (H2 non-torn + CRC32C)
            for tid in 0..4u8 {
                let p_ref = &p;
                s.spawn(move || {
                    let fd = OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(p_ref)
                        .unwrap();
                    let tag = 0x10u8 + tid;
                    let (buf, off) = alloc_aligned(BLK, tag);
                    for iter in 0..64usize {
                        let blk = (iter * 7 + tid as usize) % HOT_BLKS;
                        let pos = (blk * BLK) as libc::loff_t;
                        let nw = unsafe {
                            libc::pwrite(
                                fd.as_raw_fd(),
                                buf[off..off + BLK].as_ptr().cast(),
                                BLK,
                                pos,
                            )
                        };
                        assert_eq!(
                            nw,
                            BLK as isize,
                            "concurrent hot DIO pwrite failed: {}",
                            std::io::Error::last_os_error()
                        );
                    }
                    // Multi-block 16 KiB aligned overwrite across hot boundary
                    let (mbuf, moff) = alloc_aligned(4 * BLK, tag);
                    let mpos = (((tid as usize) % 3) * 4 * BLK) as libc::loff_t;
                    let nw = unsafe {
                        libc::pwrite(
                            fd.as_raw_fd(),
                            mbuf[moff..moff + 4 * BLK].as_ptr().cast(),
                            4 * BLK,
                            mpos,
                        )
                    };
                    assert_eq!(
                        nw,
                        (4 * BLK) as isize,
                        "concurrent multi-block DIO pwrite failed"
                    );
                });
            }

            // 4 threads writing DISJOINT 16-block regions concurrently
            for dt in 0..DISJOINT_THREADS {
                let p_ref = &p;
                s.spawn(move || {
                    let fd = OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(p_ref)
                        .unwrap();
                    let base_blk = HOT_BLKS + dt * DISJOINT_BLKS_PER_T;
                    for b in 0..DISJOINT_BLKS_PER_T {
                        let tag = 0x50u8 + ((dt as u8) << 4) + (b as u8);
                        let (buf, off) = alloc_aligned(BLK, tag);
                        let pos = ((base_blk + b) * BLK) as libc::loff_t;
                        let nw = unsafe {
                            libc::pwrite(
                                fd.as_raw_fd(),
                                buf[off..off + BLK].as_ptr().cast(),
                                BLK,
                                pos,
                            )
                        };
                        assert_eq!(nw, BLK as isize, "concurrent disjoint DIO pwrite failed");
                    }
                });
            }
        });

        let sync_f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
        sync_f.sync_all().unwrap();
        drop(sync_f);

        // Read back via BOTH buffered I/O (triggers per-4K CRC32C verification) AND O_DIRECT
        let buf_data = std::fs::read(&p).unwrap();
        assert_eq!(buf_data.len(), TOTAL_BLKS * BLK);

        let dio_r = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(&p)
            .unwrap();
        let (mut rback, roff) = alloc_aligned(TOTAL_BLKS * BLK, 0);
        let mut rdone = 0usize;
        while rdone < TOTAL_BLKS * BLK {
            let nr = unsafe {
                libc::pread(
                    dio_r.as_raw_fd(),
                    rback[roff + rdone..].as_mut_ptr().cast(),
                    TOTAL_BLKS * BLK - rdone,
                    rdone as libc::loff_t,
                )
            };
            assert!(
                nr > 0,
                "concurrent DIO pread failed: {}",
                std::io::Error::last_os_error()
            );
            rdone += nr as usize;
        }
        assert_eq!(
            &buf_data[..],
            &rback[roff..roff + TOTAL_BLKS * BLK],
            "buffered CRC-verified read diverged from O_DIRECT read!"
        );

        // Hot blocks [0..HOT_BLKS): each 4 KiB block must be strictly non-torn (uniform valid tag)
        for blk in 0..HOT_BLKS {
            let slice = &buf_data[blk * BLK..(blk + 1) * BLK];
            let first = slice[0];
            assert!(
                (0x10..=0x13).contains(&first) || first == 0xAA,
                "unexpected tag {first:#x} in hot block {blk}"
            );
            assert!(
                slice.iter().all(|&b| b == first),
                "TORN 4 KiB BLOCK detected in concurrent O_DIRECT block {blk}!"
            );
        }

        // Disjoint blocks: exact deterministic pattern
        for dt in 0..DISJOINT_THREADS {
            let base_blk = HOT_BLKS + dt * DISJOINT_BLKS_PER_T;
            for b in 0..DISJOINT_BLKS_PER_T {
                let expected = 0x50u8 + ((dt as u8) << 4) + (b as u8);
                let slice = &buf_data[(base_blk + b) * BLK..(base_blk + b + 1) * BLK];
                assert!(
                    slice.iter().all(|&byte| byte == expected),
                    "disjoint DIO block {} mismatch (got {:#x}, expected {expected:#x})",
                    base_blk + b,
                    slice[0]
                );
            }
        }

        // Untouched tail [80..128): still 0xAA
        let untouched_start = (HOT_BLKS + DISJOINT_THREADS * DISJOINT_BLKS_PER_T) * BLK;
        assert!(
            buf_data[untouched_start..].iter().all(|&b| b == 0xAA),
            "concurrent DIO corrupted untouched tail blocks!"
        );

        std::fs::remove_file(&p).unwrap();
        println!("[OK] Concurrent 8-thread O_DIRECT CoW overwrite + CRC32C + non-torn 4K verified");
    }

    println!("ALL ROOT_VERIFY SECURITY & POSIX CHECKS PASSED!");
}
