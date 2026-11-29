//! Kernel-format (`GKCP` / `GKC2` + `GWAL`) offline checker & bit-rot scrubber for `fsck-granfs`.

use crate::error::{FsError, FsResult};
use crate::format::{
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, BinReader, INLINE_MAX_SIZE, ROOT_INO, Superblock,
};
use crate::fs::FsckReport;
use granfs_io::{BlockDevice, align_up};
use std::collections::{BTreeMap, HashMap};

const KERNEL_CKPT_MAGIC_V1: [u8; 4] = *b"GKCP";
const KERNEL_CKPT_MAGIC_V2: [u8; 4] = *b"GKC2";
const KERNEL_CKPT_HDR_LEN: usize = 32;
const KERNEL_WAL_MAGIC: u32 = 0x4C41_5747; // "GWAL"
const KERNEL_WAL_HDR_LEN: usize = 32;

#[derive(Clone, Copy)]
struct KExtent {
    logical_offset: u64,
    logical_len: u64,
    phys_block: u64,
    phys_blocks: u64,
}

struct KInode {
    ino: u64,
    mode: u32,
    is_inline: bool,
    extents: Vec<KExtent>,
    block_crcs: Vec<u32>,
    entries: HashMap<Vec<u8>, u64>,
}

#[inline]
fn nonzero_crc(crc: u32) -> u32 {
    if crc == 0 { 1 } else { crc }
}

pub fn is_kernel_volume(dev: &BlockDevice, sb: &Superblock) -> FsResult<bool> {
    let (cp_blk, cp_bytes) = sb.active_checkpoint_location();
    if cp_bytes >= KERNEL_CKPT_HDR_LEN as u64 {
        let buf = dev.read_blocks(cp_blk, 1)?;
        if &buf[0..4] == KERNEL_CKPT_MAGIC_V1 || &buf[0..4] == KERNEL_CKPT_MAGIC_V2 {
            return Ok(true);
        }
    }
    // Check if any valid kernel `GWAL` (`KRNL` tag in reserved header bytes) frame sits at WAL block 0
    if sb.wal_block_count >= 1 {
        let wal_blk = dev.read_blocks(sb.wal_start_block, 1)?;
        if u32::from_le_bytes(wal_blk[0..4].try_into().unwrap()) == KERNEL_WAL_MAGIC
            && &wal_blk[28..32] == b"KRNL"
        {
            let expected = u32::from_le_bytes(wal_blk[24..28].try_into().unwrap());
            if crc32c::crc32c(&wal_blk[0..24]) == expected {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub fn fsck_kernel_volume(
    dev: &BlockDevice,
    sb: &Superblock,
    scrub_data: bool,
) -> FsResult<FsckReport> {
    let mut errors = Vec::new();
    let mut inodes: BTreeMap<u64, KInode> = BTreeMap::new();
    let mut snapshots = 0usize;

    // 1. Validate Superblock region bounds
    let dev_blocks = dev.total_blocks();
    if sb.total_blocks < 64 || sb.total_blocks > dev_blocks {
        errors.push(format!(
            "superblock total_blocks={} invalid for device blocks={dev_blocks}",
            sb.total_blocks
        ));
    }
    let wal_end = sb.wal_start_block.saturating_add(sb.wal_block_count);
    let cp_a_end = sb.checkpoint_a_block.saturating_add(sb.checkpoint_max_blocks);
    let cp_b_end = sb.checkpoint_b_block.saturating_add(sb.checkpoint_max_blocks);
    if sb.data_start_block < wal_end
        || sb.data_start_block < cp_a_end
        || sb.data_start_block < cp_b_end
        || sb.data_start_block >= sb.total_blocks
    {
        errors.push("superblock region layout overlaps data region".into());
    }

    // 2. Load & verify Kernel Checkpoint (`GKCP` or `GKC2`)
    let (cp_blk, cp_bytes) = sb.active_checkpoint_location();
    if cp_bytes >= KERNEL_CKPT_HDR_LEN as u64 {
        let nblks = align_up(cp_bytes as usize, BLOCK_SIZE_USIZE) / BLOCK_SIZE_USIZE;
        let buf = dev.read_blocks(cp_blk, nblks)?;
        let magic = &buf[0..4];
        if magic == KERNEL_CKPT_MAGIC_V1 || magic == KERNEL_CKPT_MAGIC_V2 {
            let is_v2 = magic == KERNEL_CKPT_MAGIC_V2;
            let expected_csum = u32::from_le_bytes(buf[4..8].try_into().unwrap());
            let raw_len = u64::from_le_bytes(buf[16..24].try_into().unwrap()) as usize;
            let comp_len = u64::from_le_bytes(buf[24..32].try_into().unwrap()) as usize;
            if KERNEL_CKPT_HDR_LEN + comp_len > buf.len() {
                errors.push("kernel checkpoint truncated".into());
            } else {
                let comp = &buf[KERNEL_CKPT_HDR_LEN..KERNEL_CKPT_HDR_LEN + comp_len];
                if crc32c::crc32c(comp) != expected_csum {
                    errors.push("kernel checkpoint CRC32C mismatch".into());
                } else {
                    match lz4_flex::block::decompress(comp, raw_len) {
                        Err(e) => errors.push(format!("kernel checkpoint LZ4 failed: {e}")),
                        Ok(raw) => {
                            let mut r = BinReader::new(&raw);
                            let _next_ino = r.read_u64()?;
                            let count = r.read_u32()? as usize;
                            for _ in 0..count {
                                let kin = decode_kernel_inode(&mut r, is_v2)?;
                                inodes.insert(kin.ino, kin);
                            }
                            if r.remaining() >= 4 {
                                snapshots = r.read_u32()? as usize;
                            }
                        }
                    }
                }
            }
        }
    }

    // Ensure root exists if freshly mkfs'd
    inodes.entry(ROOT_INO).or_insert_with(|| KInode {
        ino: ROOT_INO,
        mode: 0o040755,
        is_inline: false,
        extents: Vec::new(),
        block_crcs: Vec::new(),
        entries: HashMap::new(),
    });

    // 3. Replay Kernel `GWAL` frames newer than `sb.wal_head_seq`
    let wal_bytes = dev.read_blocks(sb.wal_start_block, sb.wal_block_count as usize)?;
    let mut frames: Vec<(u64, usize, usize)> = Vec::new();
    let mut idx = 0usize;
    let total_wal_blks = sb.wal_block_count as usize;
    while idx < total_wal_blks {
        let off = idx * BLOCK_SIZE_USIZE;
        let hdr = &wal_bytes[off..off + KERNEL_WAL_HDR_LEN];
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
            || KERNEL_WAL_HDR_LEN + payload_len > frame_blocks * BLOCK_SIZE_USIZE
        {
            idx += 1;
            continue;
        }
        let p_start = off + KERNEL_WAL_HDR_LEN;
        if crc32c::crc32c(&wal_bytes[p_start..p_start + payload_len]) != payload_csum {
            errors.push(format!("WAL frame at wal_block {idx} failed CRC32C"));
            idx += frame_blocks;
            continue;
        }
        if batch_seq > sb.wal_head_seq {
            frames.push((batch_seq, p_start, payload_len));
        }
        idx += frame_blocks;
    }

    frames.sort_unstable_by_key(|f| f.0);
    let mut wal_records_replayed = 0usize;
    for (_, p_start, p_len) in frames {
        let mut r = BinReader::new(&wal_bytes[p_start..p_start + p_len]);
        while r.remaining() > 0 {
            let rec_len = r.read_u32()? as usize;
            let rec = r.read_bytes(rec_len)?;
            let mut rr = BinReader::new(rec);
            let tag = rr.read_u8()?;
            apply_wal_record(tag, &mut rr, &mut inodes)?;
            wal_records_replayed += 1;
        }
    }

    // 4. Verify directory integrity, extent bounds, and optional per-4K data CRC32C scrub!
    let mut total_extents = 0usize;
    let mut extents_scrubbed = 0usize;
    let all_inos: std::collections::HashSet<u64> = inodes.keys().copied().collect();

    for (&ino, ki) in &inodes {
        for (name, &child) in &ki.entries {
            if !all_inos.contains(&child) {
                errors.push(format!(
                    "dangling dirent {:?} in dir {ino} -> missing ino {child}",
                    String::from_utf8_lossy(name)
                ));
            }
        }
        if (ki.mode & 0o170000) == 0o100000 && !ki.is_inline {
            for ext in &ki.extents {
                total_extents += 1;
                if ext.phys_block < sb.data_start_block
                    || ext.phys_block.saturating_add(ext.phys_blocks) > sb.total_blocks
                    || ext.logical_len != ext.phys_blocks * BLOCK_SIZE_U64
                {
                    errors.push(format!(
                        "inode {ino} extent out of bounds: phys_block={} len_blks={}",
                        ext.phys_block, ext.phys_blocks
                    ));
                    continue;
                }
                if scrub_data {
                    let data = dev.read_blocks(ext.phys_block, ext.phys_blocks as usize)?;
                    let start_blk = (ext.logical_offset / BLOCK_SIZE_U64) as usize;
                    for b in 0..ext.phys_blocks as usize {
                        let blk_idx = start_blk + b;
                        if let Some(&expected) = ki.block_crcs.get(blk_idx) {
                            if expected != 0 {
                                let slice = &data[b * BLOCK_SIZE_USIZE..(b + 1) * BLOCK_SIZE_USIZE];
                                let actual = nonzero_crc(crc32c::crc32c(slice));
                                if actual != expected {
                                    errors.push(format!(
                                        "inode {ino} bit-rot at blk {blk_idx}: expected {expected:#x}, got {actual:#x}"
                                    ));
                                }
                            }
                        }
                    }
                    extents_scrubbed += 1;
                }
            }
        }
    }

    Ok(FsckReport {
        superblock_gen: sb.generation,
        wal_records_replayed,
        live_inodes: inodes.len(),
        snapshots,
        total_extents,
        extents_scrubbed,
        errors,
    })
}

fn decode_kernel_inode(r: &mut BinReader<'_>, is_v2: bool) -> FsResult<KInode> {
    let ino = r.read_u64()?;
    let mode = r.read_u32()?;
    let _uid = r.read_u32()?;
    let _gid = r.read_u32()?;
    let _nlink = r.read_u32()?;
    if is_v2 {
        let _rdev = r.read_u32()?;
        let _fs_flags = r.read_u32()?;
    }
    let _size = r.read_u64()?;
    for _ in 0..3 {
        let _sec = r.read_bytes(8)?;
        let _nsec = r.read_u32()?;
    }
    let is_inline = r.read_u8()? != 0;
    let inl = r.read_len_prefixed()?;
    if inl.len() > INLINE_MAX_SIZE {
        return Err(FsError::Corrupt("inline size exceeds 3584".into()));
    }
    let ext_cnt = r.read_u32()? as usize;
    let mut extents = Vec::with_capacity(ext_cnt);
    for _ in 0..ext_cnt {
        extents.push(KExtent {
            logical_offset: r.read_u64()?,
            logical_len: r.read_u64()?,
            phys_block: r.read_u64()?,
            phys_blocks: r.read_u64()?,
        });
    }
    let mut block_crcs = Vec::new();
    if is_v2 {
        let crc_cnt = r.read_u32()? as usize;
        block_crcs.reserve(crc_cnt);
        for _ in 0..crc_cnt {
            block_crcs.push(r.read_u32()?);
        }
    }
    let dir_cnt = r.read_u32()? as usize;
    let mut entries = HashMap::with_capacity(dir_cnt);
    for _ in 0..dir_cnt {
        let name = r.read_len_prefixed()?.to_vec();
        let child = r.read_u64()?;
        let _dt = r.read_u8()?;
        entries.insert(name, child);
    }
    let _sym = r.read_len_prefixed()?;
    let xa_cnt = r.read_u32()? as usize;
    for _ in 0..xa_cnt {
        let _n = r.read_len_prefixed()?;
        let _v = r.read_len_prefixed()?;
    }
    Ok(KInode {
        ino,
        mode,
        is_inline,
        extents,
        block_crcs,
        entries,
    })
}

fn apply_wal_record(
    tag: u8,
    r: &mut BinReader<'_>,
    inodes: &mut BTreeMap<u64, KInode>,
) -> FsResult<()> {
    match tag {
        1 => {
            let ino = r.read_u64()?;
            let mode = r.read_u32()?;
            let _uid = r.read_u32()?;
            let _gid = r.read_u32()?;
            let _nlink = r.read_u32()?;
            let _size = r.read_u64()?;
            let _ = r.read_bytes(12)?;
            inodes.insert(
                ino,
                KInode {
                    ino,
                    mode,
                    is_inline: (mode & 0o170000) == 0o100000,
                    extents: Vec::new(),
                    block_crcs: Vec::new(),
                    entries: HashMap::new(),
                },
            );
        }
        2 => {
            let ino = r.read_u64()?;
            inodes.remove(&ino);
        }
        3 => {
            let ino = r.read_u64()?;
            let mode = r.read_u32()?;
            let _ = r.read_bytes(8 + 4 + 8 + 12)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.mode = mode;
            }
        }
        4 => {
            let dir_ino = r.read_u64()?;
            let name = r.read_len_prefixed()?.to_vec();
            let child_ino = r.read_u64()?;
            let _ = r.read_bytes(12)?;
            if let Some(ki) = inodes.get_mut(&dir_ino) {
                ki.entries.insert(name, child_ino);
            }
        }
        5 => {
            let dir_ino = r.read_u64()?;
            let name = r.read_len_prefixed()?;
            let _ = r.read_bytes(12)?;
            if let Some(ki) = inodes.get_mut(&dir_ino) {
                ki.entries.remove(name);
            }
        }
        6 => {
            let ino = r.read_u64()?;
            let _data = r.read_len_prefixed()?;
            let _ = r.read_bytes(8 + 12)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.is_inline = true;
            }
        }
        7 => {
            let ino = r.read_u64()?;
            let loff = r.read_u64()?;
            let llen = r.read_u64()?;
            let pblk = r.read_u64()?;
            let pblks = r.read_u64()?;
            let _ = r.read_bytes(8 + 12)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                ki.is_inline = false;
                ki.extents.push(KExtent {
                    logical_offset: loff,
                    logical_len: llen,
                    phys_block: pblk,
                    phys_blocks: pblks,
                });
            }
        }
        8 => {
            let ino = r.read_u64()?;
            let new_size = r.read_u64()?;
            let _ = r.read_bytes(12)?;
            if let Some(ki) = inodes.get_mut(&ino) {
                let cut = ((new_size + BLOCK_SIZE_U64 - 1) / BLOCK_SIZE_U64) * BLOCK_SIZE_U64;
                ki.extents.retain(|e| e.logical_offset < cut);
                let keep_blks = ((new_size + BLOCK_SIZE_U64 - 1) / BLOCK_SIZE_U64) as usize;
                ki.block_crcs.truncate(keep_blks);
            }
        }
        12 => {
            let ino = r.read_u64()?;
            let mode = r.read_u32()?;
            let _ = r.read_bytes(4 * 4 + 12)?;
            inodes.insert(
                ino,
                KInode {
                    ino,
                    mode,
                    is_inline: false,
                    extents: Vec::new(),
                    block_crcs: Vec::new(),
                    entries: HashMap::new(),
                },
            );
        }
        14 => {
            let ino = r.read_u64()?;
            let start_blk = r.read_u64()? as usize;
            let cnt = r.read_u32()? as usize;
            let mut crcs = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                crcs.push(r.read_u32()?);
            }
            if let Some(ki) = inodes.get_mut(&ino) {
                let need = start_blk.saturating_add(cnt);
                if ki.block_crcs.len() < need {
                    ki.block_crcs.resize(need, 0);
                }
                ki.block_crcs[start_blk..need].copy_from_slice(&crcs);
            }
        }
        _ => {}
    }
    Ok(())
}
