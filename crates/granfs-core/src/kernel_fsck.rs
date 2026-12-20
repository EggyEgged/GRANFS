//! Kernel-format (`GKCP` / `GKC2` + v1/v2 `GWAL`) offline checker, bit-rot scrubber,
//! and crash-safe repair engine for `fsck-granfs`.

use crate::error::{FsError, FsResult};
use crate::format::{
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, BinReader, BinWriter, INLINE_MAX_SIZE,
    MAX_CHECKPOINT_RAW_BYTES, MIN_ENCODED_INODE_BYTES, ROOT_INO, Superblock,
};
use crate::fs::{MAX_REAL_INO, MAX_SNAPSHOT_ID};
use crate::fsck_common::{
    FsckMode, FsckOptions, FsckReport, RepairNode, SuperblockPair, V2WalScan,
    inspect_superblock_pair, scan_v2_wal_ring, write_ping_pong_and_flip,
};
use crate::inode::Timestamp;
use crate::wal::{WAL_FRAME_HEADER_LEN, parse_frame_header};
use granfs_io::{BlockDevice, align_up};
use std::collections::{BTreeMap, HashMap};

const KERNEL_CKPT_MAGIC_V1: [u8; 4] = *b"GKCP";
const KERNEL_CKPT_MAGIC_V2: [u8; 4] = *b"GKC2";
const KERNEL_CKPT_HDR_LEN: usize = 32;
const KERNEL_WAL_MAGIC: u32 = 0x4C41_5747; // "GWAL"
const KERNEL_WAL_V1_HDR_LEN: usize = 32;
const MAX_DENSE_CKPT_CRC_BLKS: u64 = 262_144;
const MAX_SYMLINK_LEN: usize = 4096;
const MAX_XATTR_NAME_LEN: usize = 255;
const MAX_XATTR_VALUE_LEN: usize = 65_536;
const MAX_XATTRS_PER_INODE: usize = 128;
const MAX_SNAPSHOTS: usize = 256;
const KERNEL_SUPPORTED_FS_FLAGS: u32 = 0x0000_0008 // FS_SYNC_FL
    | 0x0000_0010 // FS_IMMUTABLE_FL
    | 0x0000_0020 // FS_APPEND_FL
    | 0x0000_0040 // FS_NODUMP_FL
    | 0x0000_0080 // FS_NOATIME_FL
    | crate::format::INODE_F_VERITY
    | crate::format::INODE_F_EPHEMERAL;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct KExtent {
    pub(crate) logical_offset: u64,
    pub(crate) logical_len: u64,
    pub(crate) phys_block: u64,
    pub(crate) phys_blocks: u64,
    pub(crate) birth_gen: u64,
}

#[derive(Clone)]
pub(crate) struct KInode {
    pub(crate) ino: u64,
    pub(crate) mode: u32,
    pub(crate) uid: u32,
    pub(crate) gid: u32,
    pub(crate) nlink: u32,
    pub(crate) rdev: u32,
    pub(crate) fs_flags: u32,
    pub(crate) size: u64,
    pub(crate) atime: Timestamp,
    pub(crate) mtime: Timestamp,
    pub(crate) ctime: Timestamp,
    pub(crate) is_inline: bool,
    pub(crate) inline_data: Vec<u8>,
    pub(crate) extents: Vec<KExtent>,
    pub(crate) block_crcs: BTreeMap<u64, u32>,
    pub(crate) entries: BTreeMap<Vec<u8>, (u64, u8)>,
    pub(crate) symlink: Vec<u8>,
    pub(crate) xattrs: Vec<(Vec<u8>, Vec<u8>)>,
    pub(crate) verity_root: Option<crate::verity::MetaVerityRootItem>,
    pub(crate) verity_extents: Vec<KExtent>,
    pub(crate) hot_pack: Option<crate::btree_v3::MetaHotPackItem>,
}

impl KInode {
    pub(crate) fn new_empty(
        ino: u64,
        mode: u32,
        uid: u32,
        gid: u32,
        nlink: u32,
        rdev: u32,
    ) -> Self {
        let now = Timestamp::now();
        let is_reg = (mode & libc::S_IFMT) == libc::S_IFREG;
        Self {
            ino,
            mode,
            uid,
            gid,
            nlink,
            rdev,
            fs_flags: 0,
            size: 0,
            atime: now,
            mtime: now,
            ctime: now,
            is_inline: is_reg,
            inline_data: Vec::new(),
            extents: Vec::new(),
            block_crcs: BTreeMap::new(),
            entries: BTreeMap::new(),
            symlink: Vec::new(),
            xattrs: Vec::new(),
            verity_root: None,
            verity_extents: Vec::new(),
            hot_pack: None,
        }
    }

    fn encode_gkc2(&self, w: &mut BinWriter) {
        w.write_u64(self.ino);
        w.write_u32(self.mode);
        w.write_u32(self.uid);
        w.write_u32(self.gid);
        w.write_u32(self.nlink);
        w.write_u32(self.rdev);
        w.write_u32(self.fs_flags);
        w.write_u64(self.size);
        self.atime.encode(w);
        self.mtime.encode(w);
        self.ctime.encode(w);
        w.write_u8(u8::from(self.is_inline));
        w.write_len_prefixed(&self.inline_data);
        w.write_u32(self.extents.len() as u32);
        for ext in &self.extents {
            w.write_u64(ext.logical_offset);
            w.write_u64(ext.logical_len);
            w.write_u64(ext.phys_block);
            w.write_u64(ext.phys_blocks);
        }
        let max_crc_blk = self
            .block_crcs
            .keys()
            .next_back()
            .map(|&k| k + 1)
            .unwrap_or(0);
        if max_crc_blk <= MAX_DENSE_CKPT_CRC_BLKS {
            w.write_u32(max_crc_blk as u32);
            for blk in 0..max_crc_blk {
                w.write_u32(self.block_crcs.get(&blk).copied().unwrap_or(0));
            }
        } else {
            w.write_u32(0);
        }
        w.write_u32(self.entries.len() as u32);
        for (name, &(ino, dt)) in &self.entries {
            w.write_len_prefixed(name);
            w.write_u64(ino);
            w.write_u8(dt);
        }
        w.write_len_prefixed(&self.symlink);
        w.write_u32(self.xattrs.len() as u32);
        for (k, v) in &self.xattrs {
            w.write_len_prefixed(k);
            w.write_len_prefixed(v);
        }
    }
}

impl RepairNode for KInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn mode(&self) -> u32 {
        self.mode
    }
    fn set_mode(&mut self, mode: u32) {
        self.mode = mode;
    }
    fn nlink(&self) -> u32 {
        self.nlink
    }
    fn set_nlink(&mut self, nlink: u32) {
        self.nlink = nlink;
    }
    fn is_dir(&self) -> bool {
        (self.mode & libc::S_IFMT) == libc::S_IFDIR
    }
    fn dir_entries(&self) -> Vec<(Vec<u8>, u64, u8)> {
        self.entries
            .iter()
            .map(|(n, &(ino, dt))| (n.clone(), ino, dt))
            .collect()
    }
    fn remove_dir_entry(&mut self, name: &[u8]) -> bool {
        self.entries.remove(name).is_some()
    }
    fn insert_dir_entry(&mut self, name: &[u8], child_ino: u64, d_type: u8) {
        self.entries.insert(name.to_vec(), (child_ino, d_type));
    }
    fn set_dir_entry_dtype(&mut self, name: &[u8], d_type: u8) -> bool {
        if let Some(ent) = self.entries.get_mut(name) {
            ent.1 = d_type;
            true
        } else {
            false
        }
    }
    fn clear_dir_entries(&mut self) {
        self.entries.clear();
    }
    fn new_dir(ino: u64, mode: u32) -> Self {
        Self::new_empty(ino, mode, 0, 0, 2, 0)
    }
}

#[derive(Clone)]
pub(crate) struct KSnapEntry {
    pub(crate) ino: u64,
    pub(crate) mode: u32,
    pub(crate) uid: u32,
    pub(crate) gid: u32,
    pub(crate) rdev: u32,
    pub(crate) size: u64,
    pub(crate) is_inline: bool,
    pub(crate) inline_data: Vec<u8>,
    pub(crate) extents: Vec<KExtent>,
    pub(crate) entries: BTreeMap<Vec<u8>, (u64, u8)>,
    pub(crate) symlink: Vec<u8>,
}

#[derive(Clone)]
pub(crate) struct KSnapshot {
    pub(crate) id: u64,
    pub(crate) name: Vec<u8>,
    pub(crate) entries: Vec<KSnapEntry>,
}

impl KSnapshot {
    fn decode(r: &mut BinReader<'_>, is_v2: bool) -> FsResult<Self> {
        let id = r.read_u64()?;
        let name = r.read_len_prefixed()?.to_vec();
        let count = r.read_u32()? as usize;
        let mut entries = Vec::with_capacity(r.bounded_capacity(count, 32));
        for _ in 0..count {
            let ino = r.read_u64()?;
            let mode = r.read_u32()?;
            let uid = r.read_u32()?;
            let gid = r.read_u32()?;
            let rdev = if is_v2 { r.read_u32()? } else { 0 };
            let size = r.read_u64()?;
            let is_inline = r.read_u8()? != 0;
            let inline_data = r.read_len_prefixed()?.to_vec();
            if inline_data.len() > INLINE_MAX_SIZE {
                return Err(FsError::Corrupt("snapshot inline size exceeds 3584".into()));
            }
            let ext_n = r.read_u32()? as usize;
            let mut extents = Vec::with_capacity(r.bounded_capacity(ext_n, 32));
            for _ in 0..ext_n {
                extents.push(KExtent {
                    logical_offset: r.read_u64()?,
                    logical_len: r.read_u64()?,
                    phys_block: r.read_u64()?,
                    phys_blocks: r.read_u64()?,
                    birth_gen: 0,
                });
            }
            let dir_n = r.read_u32()? as usize;
            let mut dentries = BTreeMap::new();
            for _ in 0..dir_n {
                let dname = r.read_len_prefixed()?.to_vec();
                let dino = r.read_u64()?;
                let dt = r.read_u8()?;
                dentries.insert(dname, (dino, dt));
            }
            let symlink = r.read_len_prefixed()?.to_vec();
            entries.push(KSnapEntry {
                ino,
                mode,
                uid,
                gid,
                rdev,
                size,
                is_inline,
                inline_data,
                extents,
                entries: dentries,
                symlink,
            });
        }
        entries.sort_unstable_by_key(|e| e.ino);
        Ok(Self { id, name, entries })
    }

    fn encode_gkc2(&self, w: &mut BinWriter) {
        w.write_u64(self.id);
        w.write_len_prefixed(&self.name);
        w.write_u32(self.entries.len() as u32);
        for e in &self.entries {
            w.write_u64(e.ino);
            w.write_u32(e.mode);
            w.write_u32(e.uid);
            w.write_u32(e.gid);
            w.write_u32(e.rdev);
            w.write_u64(e.size);
            w.write_u8(u8::from(e.is_inline));
            w.write_len_prefixed(&e.inline_data);
            w.write_u32(e.extents.len() as u32);
            for ext in &e.extents {
                w.write_u64(ext.logical_offset);
                w.write_u64(ext.logical_len);
                w.write_u64(ext.phys_block);
                w.write_u64(ext.phys_blocks);
            }
            w.write_u32(e.entries.len() as u32);
            for (dname, &(dino, dt)) in &e.entries {
                w.write_len_prefixed(dname);
                w.write_u64(dino);
                w.write_u8(dt);
            }
            w.write_len_prefixed(&e.symlink);
        }
    }
}

#[inline]
pub(crate) fn nonzero_crc(crc: u32) -> u32 {
    if crc == 0 { 1 } else { crc }
}

pub fn is_kernel_volume(dev: &BlockDevice, sb: &Superblock) -> FsResult<bool> {
    let dev_blocks = dev.total_blocks();
    let (cp_blk, cp_bytes) = sb.active_checkpoint_location();
    if cp_bytes >= KERNEL_CKPT_HDR_LEN as u64 && cp_blk < dev_blocks {
        let buf = dev.read_blocks(cp_blk, 1)?;
        if buf[0..4] == KERNEL_CKPT_MAGIC_V1 || buf[0..4] == KERNEL_CKPT_MAGIC_V2 {
            return Ok(true);
        }
    }
    // Fresh `mkfs-granfs` writes `GCKP` at gen==1; scan WAL ring for kernel `GWAL` (`KRNL` tag).
    if sb.wal_block_count >= 1
        && sb
            .wal_start_block
            .checked_add(sb.wal_block_count)
            .is_some_and(|e| e <= dev_blocks)
    {
        let total = sb.wal_block_count as usize;
        let mut blk = 0usize;
        while blk < total {
            let take = 256usize.min(total - blk);
            let chunk = dev.read_blocks(sb.wal_start_block + blk as u64, take)?;
            for i in 0..take {
                let off = i * BLOCK_SIZE_USIZE;
                let hdr_bytes = &chunk[off..off + WAL_FRAME_HEADER_LEN];
                if let Some(hdr) = parse_frame_header(hdr_bytes)
                    && hdr.uuid == sb.uuid
                    && &hdr_bytes[60..64] == b"KRNL"
                {
                    return Ok(true);
                }
                if blk == 0
                    && i == 0
                    && sb.version == 1
                    && u32::from_le_bytes(chunk[0..4].try_into().unwrap()) == KERNEL_WAL_MAGIC
                    && &chunk[28..32] == b"KRNL"
                {
                    let expected = u32::from_le_bytes(chunk[24..28].try_into().unwrap());
                    if crc32c::crc32c(&chunk[0..24]) == expected {
                        return Ok(true);
                    }
                }
            }
            blk += take;
        }
    }
    Ok(false)
}

struct LoadedKernelCkpt {
    next_ino: u64,
    inodes: BTreeMap<u64, KInode>,
    snapshots: Vec<KSnapshot>,
    was_legacy_v1: bool,
}

fn load_kernel_checkpoint_for_sb(
    dev: &BlockDevice,
    sb: &Superblock,
) -> FsResult<Result<LoadedKernelCkpt, String>> {
    let mut inodes: BTreeMap<u64, KInode> = BTreeMap::new();
    let mut snapshots: Vec<KSnapshot> = Vec::new();
    let mut next_ino = sb.next_ino.max(ROOT_INO + 1);

    let (cp_blk, cp_bytes) = sb.active_checkpoint_location();
    if cp_bytes < KERNEL_CKPT_HDR_LEN as u64 {
        return Ok(Ok(LoadedKernelCkpt {
            next_ino,
            inodes,
            snapshots,
            was_legacy_v1: false,
        }));
    }

    let nblks = align_up(cp_bytes as usize, BLOCK_SIZE_USIZE) / BLOCK_SIZE_USIZE;
    let buf = dev.read_blocks(cp_blk, nblks)?;
    let magic = &buf[0..4];
    if magic == b"GCKP" && sb.generation == 1 {
        return Ok(Ok(LoadedKernelCkpt {
            next_ino,
            inodes,
            snapshots,
            was_legacy_v1: false,
        }));
    }
    if magic != KERNEL_CKPT_MAGIC_V1 && magic != KERNEL_CKPT_MAGIC_V2 {
        return Ok(Err(format!(
            "unexpected kernel checkpoint magic {:?}",
            String::from_utf8_lossy(magic)
        )));
    }
    let is_v2 = magic == KERNEL_CKPT_MAGIC_V2;
    let expected_csum = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    let ckpt_gen = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let raw_len = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let comp_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    let payload_room = (buf.len() - KERNEL_CKPT_HDR_LEN) as u64;

    if ckpt_gen != sb.generation {
        return Ok(Err(format!(
            "kernel checkpoint generation {ckpt_gen} != superblock generation {}",
            sb.generation
        )));
    }
    if comp_len > payload_room {
        return Ok(Err("kernel checkpoint truncated".into()));
    }
    if raw_len == 0
        || raw_len > MAX_CHECKPOINT_RAW_BYTES
        || raw_len > comp_len.saturating_mul(255).saturating_add(64)
    {
        return Ok(Err(
            "kernel checkpoint uncompressed length out of range".into()
        ));
    }
    let (raw_len, comp_len) = (raw_len as usize, comp_len as usize);
    let comp = &buf[KERNEL_CKPT_HDR_LEN..KERNEL_CKPT_HDR_LEN + comp_len];
    if crc32c::crc32c(comp) != expected_csum {
        return Ok(Err("kernel checkpoint CRC32C mismatch".into()));
    }
    let raw = match lz4_flex::block::decompress(comp, raw_len) {
        Ok(r) if r.len() == raw_len => r,
        Ok(_) => return Ok(Err("kernel checkpoint decompressed size mismatch".into())),
        Err(e) => return Ok(Err(format!("kernel checkpoint LZ4 failed: {e}"))),
    };

    let mut r = BinReader::new(&raw);
    next_ino = r.read_u64()?.max(ROOT_INO + 1);
    let count = r.read_u32()? as usize;
    if count.saturating_mul(MIN_ENCODED_INODE_BYTES) > r.remaining() {
        return Ok(Err("kernel checkpoint inode_count exceeds stream".into()));
    }
    for _ in 0..count {
        let kin = decode_kernel_inode(&mut r, is_v2)?;
        next_ino = next_ino.max(kin.ino.saturating_add(1));
        inodes.insert(kin.ino, kin);
    }
    if r.remaining() >= 4 {
        let snap_cnt = r.read_u32()? as usize;
        for _ in 0..snap_cnt.min(MAX_SNAPSHOTS) {
            if r.remaining() < 16 {
                break;
            }
            snapshots.push(KSnapshot::decode(&mut r, is_v2)?);
        }
    }

    Ok(Ok(LoadedKernelCkpt {
        next_ino,
        inodes,
        snapshots,
        was_legacy_v1: !is_v2,
    }))
}

pub fn fsck_kernel_volume(
    dev: &BlockDevice,
    sb: &Superblock,
    scrub_data: bool,
) -> FsResult<FsckReport> {
    let sb_pair = inspect_superblock_pair(dev).unwrap_or(SuperblockPair {
        sb: sb.clone(),
        alt: None,
        issues: Vec::new(),
        sb_needs_rewrite: false,
    });
    fsck_kernel_volume_with_options(
        dev,
        sb_pair,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data,
            zero_corrupt_data: false,
        },
    )
}

pub fn fsck_kernel_volume_with_options(
    dev: &BlockDevice,
    sb_pair: SuperblockPair,
    opts: FsckOptions,
) -> FsResult<FsckReport> {
    let apply_fixes = opts.mode != FsckMode::CheckOnly;
    let mut sb = sb_pair.sb;
    let mut issues = sb_pair.issues;
    let mut uncorrected_errors = Vec::new();
    let mut needs_commit = sb_pair.sb_needs_rewrite;

    // 1. Validate Superblock region bounds
    let dev_blocks = dev.total_blocks();
    if let Err(e) = sb.validate_geometry(dev_blocks) {
        uncorrected_errors.push(format!("{e}"));
        return Ok(FsckReport {
            superblock_gen: sb.generation,
            wal_records_replayed: 0,
            live_inodes: 0,
            snapshots: 0,
            total_extents: 0,
            extents_scrubbed: 0,
            repairs: Vec::new(),
            errors: uncorrected_errors,
        });
    }

    // 2. Load & verify Kernel Checkpoint (`GKCP` or `GKC2`) with fallback to alternate SB copy
    let loaded = match load_kernel_checkpoint_for_sb(dev, &sb)? {
        Ok(ckpt) => ckpt,
        Err(primary_err) => {
            if let Some(alt_sb) = sb_pair.alt {
                match load_kernel_checkpoint_for_sb(dev, &alt_sb)? {
                    Ok(ckpt) => {
                        issues.push(format!(
                            "primary checkpoint invalid ({primary_err}); fell back to alternate SB gen {}",
                            alt_sb.generation
                        ));
                        sb = alt_sb;
                        needs_commit = true;
                        ckpt
                    }
                    Err(alt_err) => {
                        uncorrected_errors
                            .push(format!("{primary_err}; fallback failed: {alt_err}"));
                        return Ok(FsckReport {
                            superblock_gen: sb.generation,
                            wal_records_replayed: 0,
                            live_inodes: 0,
                            snapshots: 0,
                            total_extents: 0,
                            extents_scrubbed: 0,
                            repairs: Vec::new(),
                            errors: uncorrected_errors,
                        });
                    }
                }
            } else {
                uncorrected_errors.push(primary_err);
                return Ok(FsckReport {
                    superblock_gen: sb.generation,
                    wal_records_replayed: 0,
                    live_inodes: 0,
                    snapshots: 0,
                    total_extents: 0,
                    extents_scrubbed: 0,
                    repairs: Vec::new(),
                    errors: uncorrected_errors,
                });
            }
        }
    };

    if loaded.was_legacy_v1 {
        issues.push("volume uses legacy v1 GKCP checkpoint".into());
    }
    let mut next_ino = loaded.next_ino;
    let mut inodes = loaded.inodes;
    let mut snapshots = loaded.snapshots;

    // Ensure root exists before WAL replay if freshly mkfs'd
    inodes
        .entry(ROOT_INO)
        .or_insert_with(|| KInode::new_empty(ROOT_INO, libc::S_IFDIR | 0o755, 0, 0, 2, 0));

    // 3. Replay Kernel `GWAL` frames newer than `sb.wal_head_seq`
    let mut wal_records_replayed = 0usize;
    let mut corrupt_wal_blocks: Vec<u64> = Vec::new();
    let mut new_wal_head_seq = sb.wal_head_seq;
    let mut new_wal_epoch = sb.wal_epoch;

    if sb.version >= 2 {
        let V2WalScan {
            raw: wal_bytes,
            chain,
            corrupt_header_blocks,
            max_epoch_seen,
            max_seq_seen,
            issues: wal_issues,
            needs_truncation,
        } = scan_v2_wal_ring(dev, &sb)?;

        corrupt_wal_blocks = corrupt_header_blocks;
        if !wal_issues.is_empty() {
            issues.extend(wal_issues);
        }
        if needs_truncation {
            needs_commit = true;
        }
        new_wal_epoch = max_epoch_seen.saturating_add(1);
        new_wal_head_seq = max_seq_seen;

        for (ci_pos, c) in chain.iter().enumerate() {
            let p_start = c.start * BLOCK_SIZE_USIZE + WAL_FRAME_HEADER_LEN;
            let p_len = c.hdr.payload_len as usize;
            let mut r = BinReader::new(&wal_bytes[p_start..p_start + p_len]);
            let mut frame_bad = false;
            let mut staged: Vec<&[u8]> = Vec::new();
            while r.remaining() > 0 {
                let Ok(rec_len) = r.read_u32() else {
                    frame_bad = true;
                    break;
                };
                let Ok(rec) = r.read_bytes(rec_len as usize) else {
                    frame_bad = true;
                    break;
                };
                staged.push(rec);
            }
            if !frame_bad {
                // Pre-validate every record in the frame so malformed frames truncate
                // cleanly without cloning the entire inode/snapshot tables per frame.
                for &rec in &staged {
                    let mut rr = BinReader::new(rec);
                    let Ok(tag) = rr.read_u8() else {
                        frame_bad = true;
                        break;
                    };
                    if validate_wal_record(tag, &mut rr).is_err() {
                        frame_bad = true;
                        break;
                    }
                }
            }
            if !frame_bad {
                for &rec in &staged {
                    let mut rr = BinReader::new(rec);
                    let tag = rr.read_u8()?;
                    apply_wal_record(tag, &mut rr, &mut inodes, &mut snapshots, &mut next_ino)?;
                    wal_records_replayed += 1;
                }
                new_wal_head_seq = new_wal_head_seq.max(c.hdr.batch_seq);
                continue;
            }
            issues.push(format!(
                "WAL frame at wal_block {} contains malformed record; truncating tail",
                c.start
            ));
            needs_commit = true;
            for tail in &chain[ci_pos..] {
                corrupt_wal_blocks.push(tail.start as u64);
            }
            break;
        }
    } else {
        // Legacy v1 32-byte GWAL read-only inspection
        let wal_bytes = dev.read_blocks(sb.wal_start_block, sb.wal_block_count as usize)?;
        let mut frames: Vec<(u64, usize, usize)> = Vec::new();
        let mut idx = 0usize;
        let total_wal_blks = sb.wal_block_count as usize;
        while idx < total_wal_blks {
            let off = idx * BLOCK_SIZE_USIZE;
            let hdr = &wal_bytes[off..off + KERNEL_WAL_V1_HDR_LEN];
            let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
            if magic != KERNEL_WAL_MAGIC {
                idx += 1;
                continue;
            }
            let hdr_csum = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
            if crc32c::crc32c(&hdr[0..24]) != hdr_csum {
                idx += 1;
                continue;
            }
            let frame_blocks = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
            let batch_seq = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
            let payload_len = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
            let payload_csum = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
            if frame_blocks == 0
                || idx + frame_blocks > total_wal_blks
                || KERNEL_WAL_V1_HDR_LEN + payload_len > frame_blocks * BLOCK_SIZE_USIZE
            {
                idx += 1;
                continue;
            }
            let p_start = off + KERNEL_WAL_V1_HDR_LEN;
            if crc32c::crc32c(&wal_bytes[p_start..p_start + payload_len]) != payload_csum {
                issues.push(format!("WAL frame at wal_block {idx} failed CRC32C"));
                idx += frame_blocks;
                continue;
            }
            if batch_seq > sb.wal_head_seq {
                frames.push((batch_seq, p_start, payload_len));
            }
            idx += frame_blocks;
        }
        frames.sort_unstable_by_key(|f| f.0);
        for (_, p_start, p_len) in frames {
            let mut r = BinReader::new(&wal_bytes[p_start..p_start + p_len]);
            while r.remaining() > 0 {
                let rec_len = r.read_u32()? as usize;
                let rec = r.read_bytes(rec_len)?;
                let mut rr = BinReader::new(rec);
                let tag = rr.read_u8()?;
                apply_wal_record(tag, &mut rr, &mut inodes, &mut snapshots, &mut next_ino)?;
                wal_records_replayed += 1;
            }
        }
    }

    if apply_fixes && sb.version < 2 {
        uncorrected_errors
            .push("cannot repair legacy v1 volume in-place; upgrade/recreate as v2".into());
        return Ok(FsckReport {
            superblock_gen: sb.generation,
            wal_records_replayed,
            live_inodes: inodes.len(),
            snapshots: snapshots.len(),
            total_extents: 0,
            extents_scrubbed: 0,
            repairs: Vec::new(),
            errors: uncorrected_errors,
        });
    }

    // 4. Pass 3: Sanitize inode fields, extent bounds, intra-inode overlaps, and CoW collisions.
    let bad_inos: Vec<u64> = inodes
        .keys()
        .copied()
        .filter(|&ino| ino == 0 || ino > MAX_REAL_INO)
        .collect();
    for ino in bad_inos {
        issues.push(format!("inode number {ino} out of range"));
        if apply_fixes {
            inodes.remove(&ino);
            needs_commit = true;
        }
    }

    let ino_keys: Vec<u64> = inodes.keys().copied().collect();
    for ino in ino_keys {
        let Some(ki) = inodes.get_mut(&ino) else {
            continue;
        };
        next_ino = next_ino.max(ino.saturating_add(1));
        if ki.inline_data.len() > INLINE_MAX_SIZE {
            issues.push(format!(
                "inode {ino} inline data exceeds {INLINE_MAX_SIZE} bytes"
            ));
            if apply_fixes {
                ki.inline_data.truncate(INLINE_MAX_SIZE);
                needs_commit = true;
            }
        }
        if ki.is_inline && (!ki.extents.is_empty() || !ki.block_crcs.is_empty()) {
            issues.push(format!("inline inode {ino} carries stray block extents"));
            if apply_fixes {
                ki.extents.clear();
                ki.block_crcs.clear();
                needs_commit = true;
            }
        }
        if !ki.is_inline && !ki.inline_data.is_empty() {
            issues.push(format!("extent inode {ino} carries stray inline data"));
            if apply_fixes {
                ki.inline_data.clear();
                needs_commit = true;
            }
        }
        if ki.symlink.len() > MAX_SYMLINK_LEN {
            issues.push(format!(
                "inode {ino} symlink exceeds {MAX_SYMLINK_LEN} bytes"
            ));
            if apply_fixes {
                ki.symlink.truncate(MAX_SYMLINK_LEN);
                needs_commit = true;
            }
        }
        let bad_xattr = ki.xattrs.iter().any(|(k, v)| {
            k.is_empty() || k.len() > MAX_XATTR_NAME_LEN || v.len() > MAX_XATTR_VALUE_LEN
        }) || ki.xattrs.len() > MAX_XATTRS_PER_INODE;
        if bad_xattr {
            issues.push(format!("inode {ino} has malformed or excessive xattrs"));
            if apply_fixes {
                ki.xattrs.retain(|(k, v)| {
                    !k.is_empty() && k.len() <= MAX_XATTR_NAME_LEN && v.len() <= MAX_XATTR_VALUE_LEN
                });
                ki.xattrs.truncate(MAX_XATTRS_PER_INODE);
                needs_commit = true;
            }
        }

        if (ki.mode & libc::S_IFMT) == libc::S_IFREG && !ki.is_inline {
            let (fixed_exts, ext_issues) = sanitize_kernel_extents(
                ino,
                &ki.extents,
                &mut ki.block_crcs,
                sb.data_start_block,
                sb.total_blocks,
                apply_fixes,
            );
            if !ext_issues.is_empty() {
                issues.extend(ext_issues);
                if apply_fixes {
                    ki.extents = fixed_exts;
                    needs_commit = true;
                }
            }
        }
    }

    // Sanitize snapshot entries so mount's `Snapshot::decode_validated` never rejects repaired image.
    for snap in &mut snapshots {
        for se in &mut snap.entries {
            if !se.is_inline {
                let mut dummy_crcs = BTreeMap::new();
                let (fixed_exts, ext_issues) = sanitize_kernel_extents(
                    se.ino,
                    &se.extents,
                    &mut dummy_crcs,
                    sb.data_start_block,
                    sb.total_blocks,
                    apply_fixes,
                );
                if !ext_issues.is_empty() {
                    issues.extend(
                        ext_issues
                            .into_iter()
                            .map(|m| format!("snapshot {}: {m}", snap.id)),
                    );
                    if apply_fixes {
                        se.extents = fixed_exts;
                        needs_commit = true;
                    }
                }
            }
        }
    }

    // CoW-aware physical collision check across live regular inodes (preserves valid CoW reflinks).
    if check_kernel_cow_collisions(
        dev,
        &mut inodes,
        opts.mode,
        &mut issues,
        &mut uncorrected_errors,
        &mut needs_commit,
    )? {
        needs_commit = true;
    }

    // Pass 4: Directory graph, cycle/multi-parent break, orphan reap, /lost+found, nlink recount.
    let graph_res =
        crate::fsck_common::repair_namespace_graph(&mut inodes, &mut next_ino, apply_fixes);
    issues.extend(graph_res.issues);
    if apply_fixes {
        if !graph_res.reaped_orphans.is_empty() {
            for o in &graph_res.reaped_orphans {
                issues.push(format!("reaped orphan inode {o} (nlink=0)"));
            }
        }
        if graph_res.mutated {
            needs_commit = true;
        }
    }

    // Scrub surviving data extents if `--scrub` was requested.
    let mut total_extents = 0usize;
    let mut extents_scrubbed = 0usize;
    let scrub_inos: Vec<u64> = inodes.keys().copied().collect();
    for ino in scrub_inos {
        let Some(ki) = inodes.get_mut(&ino) else {
            continue;
        };
        if (ki.mode & libc::S_IFMT) != libc::S_IFREG || ki.is_inline {
            continue;
        }
        let exts = ki.extents.clone();
        for ext in exts {
            total_extents += 1;
            if ext.phys_block < sb.data_start_block
                || ext
                    .phys_block
                    .checked_add(ext.phys_blocks)
                    .is_none_or(|e| e > sb.total_blocks)
                || ext.logical_len != ext.phys_blocks.saturating_mul(BLOCK_SIZE_U64)
            {
                continue;
            }
            if opts.scrub_data {
                let mut blk_off = 0u64;
                let start_blk = ext.logical_offset / BLOCK_SIZE_U64;
                while blk_off < ext.phys_blocks {
                    let take = 256u64.min(ext.phys_blocks - blk_off);
                    let data = dev.read_blocks(ext.phys_block + blk_off, take as usize)?;
                    for b in 0..take {
                        let lblk = start_blk + blk_off + b;
                        if let Some(&expected) = ki.block_crcs.get(&lblk)
                            && expected != 0
                        {
                            let off = (b as usize) * BLOCK_SIZE_USIZE;
                            let slice = &data[off..off + BLOCK_SIZE_USIZE];
                            let actual = nonzero_crc(crc32c::crc32c(slice));
                            if actual != expected {
                                if opts.zero_corrupt_data && opts.mode == FsckMode::YesRepair {
                                    let lo = lblk * BLOCK_SIZE_U64;
                                    splice_kextent(&mut ki.extents, lo, lo + BLOCK_SIZE_U64, None);
                                    ki.block_crcs.remove(&lblk);
                                    issues.push(format!(
                                        "zeroed/punched corrupt block {lblk} in inode {ino}"
                                    ));
                                    needs_commit = true;
                                } else {
                                    uncorrected_errors.push(format!(
                                            "inode {ino} bit-rot at blk {lblk}: expected {expected:#x}, got {actual:#x}"
                                        ));
                                }
                            }
                        }
                    }
                    blk_off += take;
                }
                extents_scrubbed += 1;
            }
        }
    }

    // 5. Pass 5: Atomic ping-pong checkpoint + SB rewrite ONLY when repair mode is active & dirty.
    let mut repairs = Vec::new();
    let mut final_gen = sb.generation;
    if apply_fixes && needs_commit {
        let mut w = BinWriter::with_capacity(inodes.len() * 128 + 1024);
        w.write_u64(next_ino);
        w.write_u32(inodes.len() as u32);
        for ki in inodes.values() {
            ki.encode_gkc2(&mut w);
        }
        w.write_u32(snapshots.len() as u32);
        for snap in &snapshots {
            snap.encode_gkc2(&mut w);
        }
        let raw_cp = w.into_vec();
        let new_sb = write_ping_pong_and_flip(
            dev,
            &sb,
            KERNEL_CKPT_MAGIC_V2,
            &raw_cp,
            new_wal_head_seq,
            new_wal_epoch,
            next_ino,
            &corrupt_wal_blocks,
        )?;
        final_gen = new_sb.generation;
        repairs = issues;
    } else {
        uncorrected_errors.extend(issues);
    }

    Ok(FsckReport {
        superblock_gen: final_gen,
        wal_records_replayed,
        live_inodes: inodes.len(),
        snapshots: snapshots.len(),
        total_extents,
        extents_scrubbed,
        repairs,
        errors: uncorrected_errors,
    })
}

pub(crate) fn sanitize_kernel_extents(
    ino: u64,
    extents: &[KExtent],
    block_crcs: &mut BTreeMap<u64, u32>,
    data_start: u64,
    total_blocks: u64,
    apply_fixes: bool,
) -> (Vec<KExtent>, Vec<String>) {
    let mut issues = Vec::new();
    let mut valid = Vec::with_capacity(extents.len());
    for &ext in extents {
        let bad_geom = ext.phys_blocks == 0
            || ext.logical_len == 0
            || (ext.logical_offset & (BLOCK_SIZE_U64 - 1)) != 0
            || ext.logical_len != ext.phys_blocks.saturating_mul(BLOCK_SIZE_U64)
            || ext.logical_offset.checked_add(ext.logical_len).is_none()
            || ext.phys_block < data_start
            || ext
                .phys_block
                .checked_add(ext.phys_blocks)
                .is_none_or(|e| e > total_blocks);
        if bad_geom {
            issues.push(format!(
                "inode {ino} extent out of bounds: phys_block={} len_blks={}",
                ext.phys_block, ext.phys_blocks
            ));
            if apply_fixes && (ext.logical_offset & (BLOCK_SIZE_U64 - 1)) == 0 {
                let s_blk = ext.logical_offset / BLOCK_SIZE_U64;
                let n_blk = ext.logical_len / BLOCK_SIZE_U64;
                for b in s_blk..s_blk.saturating_add(n_blk) {
                    block_crcs.remove(&b);
                }
            }
        } else {
            valid.push(ext);
        }
    }

    let was_unsorted = valid
        .windows(2)
        .any(|w| w[0].logical_offset > w[1].logical_offset);
    if was_unsorted {
        issues.push(format!("inode {ino} extents out of logical order"));
    }
    valid.sort_unstable_by_key(|e| (e.logical_offset, e.phys_block));

    let mut clean: Vec<KExtent> = Vec::with_capacity(valid.len());
    let mut prev_end = 0u64;
    for mut ext in valid {
        if ext.logical_offset < prev_end {
            issues.push(format!(
                "inode {ino} overlapping extent at logical_offset {}",
                ext.logical_offset
            ));
            let ext_end = ext.logical_offset + ext.logical_len;
            if ext_end <= prev_end {
                continue;
            }
            let skip_blks = (prev_end - ext.logical_offset) / BLOCK_SIZE_U64;
            ext.logical_offset = prev_end;
            ext.phys_block += skip_blks;
            ext.phys_blocks -= skip_blks;
            ext.logical_len = ext.phys_blocks * BLOCK_SIZE_U64;
        }
        prev_end = ext.logical_offset + ext.logical_len;
        clean.push(ext);
    }

    (clean, issues)
}

pub(crate) fn check_kernel_cow_collisions(
    dev: &BlockDevice,
    inodes: &mut BTreeMap<u64, KInode>,
    mode: FsckMode,
    issues: &mut Vec<String>,
    uncorrected_errors: &mut Vec<String>,
    needs_commit: &mut bool,
) -> FsResult<bool> {
    let apply_fixes = mode != FsckMode::CheckOnly;
    // Map phys_block -> (first_ino, first_lblk, first_crc)
    let mut owners: HashMap<u64, (u64, u64, u32)> = HashMap::new();
    let mut removals: Vec<(u64, u64)> = Vec::new(); // (ino, logical_offset)

    let ino_list: Vec<u64> = inodes.keys().copied().collect();
    for ino in ino_list {
        let Some(ki) = inodes.get(&ino) else {
            continue;
        };
        if (ki.mode & libc::S_IFMT) != libc::S_IFREG || ki.is_inline {
            continue;
        }
        for ext in &ki.extents {
            let start_lblk = ext.logical_offset / BLOCK_SIZE_U64;
            for b in 0..ext.phys_blocks {
                let pblk = ext.phys_block + b;
                let lblk = start_lblk + b;
                let crc = ki.block_crcs.get(&lblk).copied().unwrap_or(0);
                if let Some(&(o_ino, o_lblk, o_crc)) = owners.get(&pblk) {
                    if o_ino == ino {
                        // Same inode referencing the same physical block twice is a duplicate/conflict
                        // unless it's an intentional intra-file reflink with identical CRC.
                        if crc != 0 && o_crc != 0 && crc != o_crc {
                            issues.push(format!(
                                "inode {ino} self-collides on phys_block {pblk} with conflicting CRCs"
                            ));
                            removals.push((ino, lblk * BLOCK_SIZE_U64));
                        }
                        continue;
                    }
                    // Different live inodes sharing `pblk`: CoW reflink if CRCs agree or one is unset.
                    if crc != 0 && o_crc != 0 && crc != o_crc {
                        let raw = dev.read_blocks(pblk, 1)?;
                        let actual = nonzero_crc(crc32c::crc32c(&raw));
                        if o_crc == actual && crc != actual {
                            issues.push(format!(
                                "phys_block {pblk} claimed by inodes {o_ino} and {ino}; quarantining mismatching block from inode {ino}"
                            ));
                            removals.push((ino, lblk * BLOCK_SIZE_U64));
                        } else if crc == actual && o_crc != actual {
                            issues.push(format!(
                                "phys_block {pblk} claimed by inodes {o_ino} and {ino}; quarantining mismatching block from inode {o_ino}"
                            ));
                            removals.push((o_ino, o_lblk * BLOCK_SIZE_U64));
                            owners.insert(pblk, (ino, lblk, crc));
                        } else if mode == FsckMode::YesRepair {
                            issues.push(format!(
                                "phys_block {pblk} CRC-conflicted across inodes {o_ino} and {ino} (neither matches disk); dropping from inode {ino}"
                            ));
                            removals.push((ino, lblk * BLOCK_SIZE_U64));
                        } else {
                            let msg = format!(
                                "phys_block {pblk} CRC-conflicted across inodes {o_ino} and {ino} (neither matches disk; pass -y to drop)"
                            );
                            if apply_fixes {
                                uncorrected_errors.push(msg);
                            } else {
                                issues.push(msg);
                            }
                        }
                    }
                } else {
                    owners.insert(pblk, (ino, lblk, crc));
                }
            }
        }
    }

    if apply_fixes && !removals.is_empty() {
        for (ino, loff) in removals {
            if let Some(ki) = inodes.get_mut(&ino) {
                splice_kextent(&mut ki.extents, loff, loff + BLOCK_SIZE_U64, None);
                ki.block_crcs.remove(&(loff / BLOCK_SIZE_U64));
                *needs_commit = true;
            }
        }
        return Ok(true);
    }
    Ok(false)
}

pub(crate) fn splice_kextent(
    extents: &mut Vec<KExtent>,
    range_start: u64,
    range_end: u64,
    new_ext: Option<KExtent>,
) {
    let mut out = Vec::with_capacity(extents.len() + 2);
    for ext in extents.iter().copied() {
        let ext_s = ext.logical_offset;
        let ext_e = ext_s + ext.logical_len;
        if ext_e <= range_start || ext_s >= range_end {
            out.push(ext);
            continue;
        }
        if range_start > ext_s {
            let left_blks = (range_start - ext_s) / BLOCK_SIZE_U64;
            if left_blks > 0 {
                out.push(KExtent {
                    logical_offset: ext_s,
                    logical_len: left_blks * BLOCK_SIZE_U64,
                    phys_block: ext.phys_block,
                    phys_blocks: left_blks,
                    birth_gen: ext.birth_gen,
                });
            }
        }
        if range_end < ext_e {
            let skip_blks = (range_end - ext_s) / BLOCK_SIZE_U64;
            let right_blks = ext.phys_blocks.saturating_sub(skip_blks);
            if right_blks > 0 {
                out.push(KExtent {
                    logical_offset: range_end,
                    logical_len: right_blks * BLOCK_SIZE_U64,
                    phys_block: ext.phys_block + skip_blks,
                    phys_blocks: right_blks,
                    birth_gen: ext.birth_gen,
                });
            }
        }
    }
    if let Some(ne) = new_ext {
        out.push(ne);
    }
    out.sort_unstable_by_key(|e| e.logical_offset);
    *extents = out;
}

fn decode_kernel_inode(r: &mut BinReader<'_>, is_v2: bool) -> FsResult<KInode> {
    let ino = r.read_u64()?;
    let mode = r.read_u32()?;
    let uid = r.read_u32()?;
    let gid = r.read_u32()?;
    let nlink = r.read_u32()?;
    let (rdev, fs_flags) = if is_v2 {
        (r.read_u32()?, r.read_u32()?)
    } else {
        (0, 0)
    };
    let size = r.read_u64()?;
    let atime = Timestamp::decode(r)?;
    let mtime = Timestamp::decode(r)?;
    let ctime = Timestamp::decode(r)?;
    let is_inline = r.read_u8()? != 0;
    let inline_data = r.read_len_prefixed()?.to_vec();
    if inline_data.len() > INLINE_MAX_SIZE {
        return Err(FsError::Corrupt("inline size exceeds 3584".into()));
    }
    let ext_cnt = r.read_u32()? as usize;
    let mut extents = Vec::with_capacity(r.bounded_capacity(ext_cnt, 32));
    for _ in 0..ext_cnt {
        extents.push(KExtent {
            logical_offset: r.read_u64()?,
            logical_len: r.read_u64()?,
            phys_block: r.read_u64()?,
            phys_blocks: r.read_u64()?,
            birth_gen: 0,
        });
    }
    let mut block_crcs = BTreeMap::new();
    if is_v2 {
        let crc_cnt = r.read_u32()? as usize;
        if crc_cnt.saturating_mul(4) > r.remaining() {
            return Err(FsError::Corrupt("block_crcs count exceeds stream".into()));
        }
        for blk in 0..crc_cnt {
            let c = r.read_u32()?;
            if c != 0 {
                block_crcs.insert(blk as u64, c);
            }
        }
    }
    let dir_cnt = r.read_u32()? as usize;
    let mut entries = BTreeMap::new();
    if dir_cnt.saturating_mul(13) > r.remaining() {
        return Err(FsError::Corrupt("dir_cnt exceeds stream".into()));
    }
    for _ in 0..dir_cnt {
        let name = r.read_len_prefixed()?.to_vec();
        let child = r.read_u64()?;
        let dt = r.read_u8()?;
        entries.insert(name, (child, dt));
    }
    let symlink = r.read_len_prefixed()?.to_vec();
    let xa_cnt = r.read_u32()? as usize;
    if xa_cnt.saturating_mul(8) > r.remaining() {
        return Err(FsError::Corrupt("xattr count exceeds stream".into()));
    }
    let mut xattrs = Vec::with_capacity(xa_cnt.min(MAX_XATTRS_PER_INODE));
    for _ in 0..xa_cnt {
        let n = r.read_len_prefixed()?.to_vec();
        let v = r.read_len_prefixed()?.to_vec();
        xattrs.push((n, v));
    }
    Ok(KInode {
        ino,
        mode,
        uid,
        gid,
        nlink,
        rdev,
        fs_flags,
        size,
        atime,
        mtime,
        ctime,
        is_inline,
        inline_data,
        extents,
        block_crcs,
        entries,
        symlink,
        xattrs,
        verity_root: None,
        verity_extents: Vec::new(),
        hot_pack: None,
    })
}

pub(crate) fn validate_wal_record(tag: u8, r: &mut BinReader<'_>) -> FsResult<()> {
    match tag {
        1 => {
            let ino = r.read_u64()?;
            if ino == 0 || ino > MAX_REAL_INO {
                return Err(FsError::Corrupt("WAL CreateInode ino out of range".into()));
            }
            let _ = (
                r.read_u32()?,
                r.read_u32()?,
                r.read_u32()?,
                r.read_u32()?,
                r.read_u64()?,
            );
            let _ = Timestamp::decode(r)?;
        }
        2 => {
            let _ = r.read_u64()?;
        }
        3 => {
            let _ = (
                r.read_u64()?,
                r.read_u32()?,
                r.read_u32()?,
                r.read_u32()?,
                r.read_u32()?,
                r.read_u64()?,
            );
            let _ = Timestamp::decode(r)?;
        }
        4 => {
            let _ = r.read_u64()?;
            let _ = r.read_len_prefixed()?;
            let _ = r.read_u64()?;
            let _ = Timestamp::decode(r)?;
        }
        5 => {
            let _ = r.read_u64()?;
            let _ = r.read_len_prefixed()?;
            let _ = Timestamp::decode(r)?;
        }
        6 => {
            let _ = r.read_u64()?;
            let data = r.read_len_prefixed()?;
            if data.len() > INLINE_MAX_SIZE {
                return Err(FsError::Corrupt("WAL SetInlineData exceeds 3584".into()));
            }
            let _ = r.read_u64()?;
            let _ = Timestamp::decode(r)?;
        }
        7 | 18 => {
            let _ = (
                r.read_u64()?,
                r.read_u64()?,
                r.read_u64()?,
                r.read_u64()?,
                r.read_u64()?,
                r.read_u64()?,
            );
            let _ = Timestamp::decode(r)?;
        }
        8 => {
            let _ = (r.read_u64()?, r.read_u64()?);
            let _ = Timestamp::decode(r)?;
        }
        9 => {
            let _ = r.read_u64()?;
            let target = r.read_len_prefixed()?;
            if target.len() > MAX_SYMLINK_LEN {
                return Err(FsError::Corrupt("WAL SetSymlink exceeds 4096".into()));
            }
        }
        10 => {
            let _ = r.read_u64()?;
            let name = r.read_len_prefixed()?;
            let val = r.read_len_prefixed()?;
            if name.len() > MAX_XATTR_NAME_LEN || val.len() > MAX_XATTR_VALUE_LEN {
                return Err(FsError::Corrupt("WAL SetXattr exceeds limit".into()));
            }
        }
        11 => {
            let _ = r.read_u64()?;
            let _ = r.read_len_prefixed()?;
        }
        12 => {
            let ino = r.read_u64()?;
            if ino == 0 || ino > MAX_REAL_INO {
                return Err(FsError::Corrupt(
                    "WAL CreateSpecial ino out of range".into(),
                ));
            }
            let _ = (
                r.read_u32()?,
                r.read_u32()?,
                r.read_u32()?,
                r.read_u32()?,
                r.read_u32()?,
            );
            let _ = Timestamp::decode(r)?;
        }
        13 => {
            let _ = (r.read_u64()?, r.read_u32()?);
            let _ = Timestamp::decode(r)?;
        }
        14 => {
            let _ = (r.read_u64()?, r.read_u64()?);
            let cnt = r.read_u32()? as usize;
            let bytes = cnt
                .checked_mul(4)
                .ok_or_else(|| FsError::Corrupt("WAL SetBlockCrcs count overflow".into()))?;
            let _ = r.read_bytes(bytes)?;
        }
        15 => {
            let _ = (r.read_u64()?, r.read_u64()?, r.read_u64()?, r.read_u64()?);
            let _ = Timestamp::decode(r)?;
        }
        16 => {
            let snap_id = r.read_u64()?;
            let _ = r.read_len_prefixed()?;
            if snap_id == 0 || snap_id > MAX_SNAPSHOT_ID {
                return Err(FsError::Corrupt(
                    "WAL CreateSnapshot id out of range".into(),
                ));
            }
        }
        17 => {
            let _ = r.read_u64()?;
            let _ = (
                Timestamp::decode(r)?,
                Timestamp::decode(r)?,
                Timestamp::decode(r)?,
            );
        }
        19 => {
            let _ = r.read_u64()?;
            let raw_vr = r.read_bytes(crate::verity::VERITY_ROOT_ENCODED_LEN)?;
            let _ = crate::verity::MetaVerityRootItem::decode(raw_vr)?;
            let cnt = r.read_u32()? as usize;
            if cnt > 8192 {
                return Err(FsError::Corrupt(
                    "WAL SetVerity extent count too large".into(),
                ));
            }
            let bytes = cnt
                .checked_mul(32)
                .ok_or_else(|| FsError::Corrupt("WAL SetVerity extent overflow".into()))?;
            let _ = r.read_bytes(bytes)?;
            let _ = Timestamp::decode(r)?;
        }
        _ => return Err(FsError::Corrupt(format!("unknown kernel WAL tag {tag}"))),
    }
    Ok(())
}

pub(crate) fn apply_wal_record(
    tag: u8,
    r: &mut BinReader<'_>,
    inodes: &mut BTreeMap<u64, KInode>,
    snapshots: &mut Vec<KSnapshot>,
    next_ino: &mut u64,
) -> FsResult<()> {
    match tag {
        1 => {
            let ino = r.read_u64()?;
            if ino == 0 || ino > MAX_REAL_INO {
                return Err(FsError::Corrupt("WAL CreateInode ino out of range".into()));
            }
            let mode = r.read_u32()?;
            let uid = r.read_u32()?;
            let gid = r.read_u32()?;
            let nlink = r.read_u32()?;
            let size = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            *next_ino = (*next_ino).max(ino.saturating_add(1));
            let mut ki = KInode::new_empty(ino, mode, uid, gid, nlink, 0);
            ki.size = size;
            ki.atime = mtime;
            ki.mtime = mtime;
            ki.ctime = mtime;
            inodes.insert(ino, ki);
        }
        2 => {
            let ino = r.read_u64()?;
            inodes.remove(&ino);
        }
        3 => {
            let ino = r.read_u64()?;
            let mode = r.read_u32()?;
            let uid = r.read_u32()?;
            let gid = r.read_u32()?;
            let nlink = r.read_u32()?;
            let size = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.mode = mode;
                ki.uid = uid;
                ki.gid = gid;
                ki.nlink = nlink;
                ki.size = size;
                ki.mtime = mtime;
                ki.ctime = mtime;
            }
        }
        4 => {
            let dir_ino = r.read_u64()?;
            let name = r.read_len_prefixed()?.to_vec();
            let child_ino = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&dir_ino) {
                ki.entries.insert(name, (child_ino, libc::DT_UNKNOWN));
                ki.mtime = mtime;
            }
        }
        5 => {
            let dir_ino = r.read_u64()?;
            let name = r.read_len_prefixed()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&dir_ino) {
                ki.entries.remove(name);
                ki.mtime = mtime;
            }
        }
        6 => {
            let ino = r.read_u64()?;
            let data = r.read_len_prefixed()?;
            if data.len() > INLINE_MAX_SIZE {
                return Err(FsError::Corrupt("WAL SetInlineData exceeds 3584".into()));
            }
            let size = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.is_inline = true;
                ki.inline_data = data.to_vec();
                ki.size = size;
                ki.mtime = mtime;
                ki.ctime = mtime;
            }
        }
        7 | 18 => {
            let ino = r.read_u64()?;
            let loff = r.read_u64()?;
            let llen = r.read_u64()?;
            let pblk = r.read_u64()?;
            let pblks = r.read_u64()?;
            let size = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.is_inline = false;
                ki.inline_data.clear();
                splice_kextent(
                    &mut ki.extents,
                    loff,
                    loff.saturating_add(llen),
                    Some(KExtent {
                        logical_offset: loff,
                        logical_len: llen,
                        phys_block: pblk,
                        phys_blocks: pblks,
                        birth_gen: 0,
                    }),
                );
                ki.size = ki.size.max(size);
                ki.mtime = mtime;
                ki.ctime = mtime;
            }
        }
        8 => {
            let ino = r.read_u64()?;
            let new_size = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                if ki.is_inline && new_size <= INLINE_MAX_SIZE as u64 {
                    ki.inline_data.resize(new_size as usize, 0);
                } else {
                    if ki.is_inline {
                        ki.is_inline = false;
                        ki.inline_data.clear();
                    }
                    let cut = align_up(new_size as usize, BLOCK_SIZE_USIZE) as u64;
                    let keep_blks = new_size.div_ceil(BLOCK_SIZE_U64);
                    splice_kextent(&mut ki.extents, cut, u64::MAX, None);
                    ki.block_crcs.split_off(&keep_blks);
                }
                ki.size = new_size;
                ki.mtime = mtime;
                ki.ctime = mtime;
            }
        }
        9 => {
            let ino = r.read_u64()?;
            let target = r.read_len_prefixed()?;
            if target.len() > MAX_SYMLINK_LEN {
                return Err(FsError::Corrupt("WAL SetSymlink exceeds 4096".into()));
            }
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.symlink = target.to_vec();
                ki.size = target.len() as u64;
            }
        }
        10 => {
            let ino = r.read_u64()?;
            let name = r.read_len_prefixed()?;
            let val = r.read_len_prefixed()?;
            if name.len() > MAX_XATTR_NAME_LEN || val.len() > MAX_XATTR_VALUE_LEN {
                return Err(FsError::Corrupt("WAL SetXattr exceeds limit".into()));
            }
            if let Some(ki) = inodes.get_mut(&ino) {
                if let Some((_, existing_val)) = ki.xattrs.iter_mut().find(|(n, _)| n == name) {
                    *existing_val = val.to_vec();
                } else if ki.xattrs.len() < MAX_XATTRS_PER_INODE {
                    ki.xattrs.push((name.to_vec(), val.to_vec()));
                }
            }
        }
        11 => {
            let ino = r.read_u64()?;
            let name = r.read_len_prefixed()?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.xattrs.retain(|(n, _)| n != name);
            }
        }
        12 => {
            let ino = r.read_u64()?;
            if ino == 0 || ino > MAX_REAL_INO {
                return Err(FsError::Corrupt(
                    "WAL CreateSpecial ino out of range".into(),
                ));
            }
            let mode = r.read_u32()?;
            let uid = r.read_u32()?;
            let gid = r.read_u32()?;
            let nlink = r.read_u32()?;
            let rdev = r.read_u32()?;
            let mtime = Timestamp::decode(r)?;
            *next_ino = (*next_ino).max(ino.saturating_add(1));
            let mut ki = KInode::new_empty(ino, mode, uid, gid, nlink, rdev);
            ki.is_inline = false;
            ki.atime = mtime;
            ki.mtime = mtime;
            ki.ctime = mtime;
            inodes.insert(ino, ki);
        }
        13 => {
            let ino = r.read_u64()?;
            let fs_flags =
                r.read_u32()? & (KERNEL_SUPPORTED_FS_FLAGS & !crate::format::INODE_F_VERITY);
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.fs_flags = (ki.fs_flags & crate::format::INODE_F_VERITY) | fs_flags;
                ki.mtime = mtime;
            }
        }
        14 => {
            let ino = r.read_u64()?;
            let start_blk = r.read_u64()?;
            let cnt = r.read_u32()? as usize;
            if cnt.saturating_mul(4) > r.remaining() {
                return Err(FsError::Corrupt(
                    "WAL SetBlockCrcs count exceeds stream".into(),
                ));
            }
            let mut crcs = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                crcs.push(r.read_u32()?);
            }
            if let Some(ki) = inodes.get_mut(&ino) {
                for (i, &c) in crcs.iter().enumerate() {
                    let b = start_blk.saturating_add(i as u64);
                    if c == 0 {
                        ki.block_crcs.remove(&b);
                    } else {
                        ki.block_crcs.insert(b, c);
                    }
                }
            }
        }
        15 => {
            let ino = r.read_u64()?;
            let start = r.read_u64()?;
            let end = r.read_u64()?;
            let new_size = r.read_u64()?;
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                if ki.is_inline {
                    ki.is_inline = false;
                    ki.inline_data.clear();
                }
                let mid_s = align_up(start as usize, BLOCK_SIZE_USIZE) as u64;
                let mid_e = (end / BLOCK_SIZE_U64) * BLOCK_SIZE_U64;
                if mid_e > mid_s {
                    splice_kextent(&mut ki.extents, mid_s, mid_e, None);
                    let s_blk = mid_s / BLOCK_SIZE_U64;
                    let n_blk = (mid_e - mid_s) / BLOCK_SIZE_U64;
                    for b in s_blk..s_blk.saturating_add(n_blk) {
                        ki.block_crcs.remove(&b);
                    }
                }
                ki.size = new_size;
                ki.mtime = mtime;
                ki.ctime = mtime;
            }
        }
        16 => {
            let snap_id = r.read_u64()?;
            let name = r.read_len_prefixed()?.to_vec();
            if snap_id == 0 || snap_id > MAX_SNAPSHOT_ID {
                return Err(FsError::Corrupt(
                    "WAL CreateSnapshot id out of range".into(),
                ));
            }
            if snapshots.len() < MAX_SNAPSHOTS
                && !snapshots.iter().any(|s| s.name == name || s.id == snap_id)
            {
                let entries: Vec<KSnapEntry> = inodes
                    .values()
                    .map(|ki| KSnapEntry {
                        ino: ki.ino,
                        mode: ki.mode,
                        uid: ki.uid,
                        gid: ki.gid,
                        rdev: ki.rdev,
                        size: ki.size,
                        is_inline: ki.is_inline,
                        inline_data: ki.inline_data.clone(),
                        extents: ki.extents.clone(),
                        entries: ki.entries.clone(),
                        symlink: ki.symlink.clone(),
                    })
                    .collect();
                snapshots.push(KSnapshot {
                    id: snap_id,
                    name,
                    entries,
                });
            }
        }
        17 => {
            let ino = r.read_u64()?;
            let atime = Timestamp::decode(r)?;
            let mtime = Timestamp::decode(r)?;
            let ctime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.atime = atime;
                ki.mtime = mtime;
                ki.ctime = ctime;
            }
        }
        19 => {
            let ino = r.read_u64()?;
            let raw_vr = r.read_bytes(crate::verity::VERITY_ROOT_ENCODED_LEN)?;
            let vr = crate::verity::MetaVerityRootItem::decode(raw_vr)?;
            let cnt = r.read_u32()? as usize;
            if cnt > 8192 || cnt.saturating_mul(32) > r.remaining() {
                return Err(FsError::Corrupt(
                    "WAL SetVerity extents out of bounds".into(),
                ));
            }
            let mut vexts = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                vexts.push(KExtent {
                    logical_offset: r.read_u64()?,
                    logical_len: r.read_u64()?,
                    phys_block: r.read_u64()?,
                    phys_blocks: r.read_u64()?,
                    birth_gen: 0,
                });
            }
            let mtime = Timestamp::decode(r)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.verity_root = Some(vr);
                ki.verity_extents = vexts;
                ki.fs_flags |= crate::format::INODE_F_VERITY;
                ki.mtime = mtime;
                ki.ctime = mtime;
            }
        }
        _ => return Err(FsError::Corrupt(format!("unknown kernel WAL tag {tag}"))),
    }
    Ok(())
}
