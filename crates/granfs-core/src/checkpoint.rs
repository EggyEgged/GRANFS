use crate::error::{FsError, FsResult};
use crate::format::{
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, BinReader, BinWriter, MAX_CHECKPOINT_RAW_BYTES,
    MIN_ENCODED_INODE_BYTES, Superblock,
};
use crate::inode::{Inode, Snapshot};
use granfs_io::{BlockDevice, WriteSliceOp, align_up};

const CHECKPOINT_MAGIC: [u8; 4] = *b"GCKP";
const CHECKPOINT_HEADER_LEN: usize = 32;

pub struct CheckpointData {
    pub next_ino: u64,
    pub inodes: Vec<Inode>,
    pub snapshots: Vec<Snapshot>,
}

/// Write a compressed, CRC32C-verified CoW checkpoint into the inactive checkpoint slot
/// and atomically flip Superblock Primary (block 0) and Mirror (block 1).
///
/// `sb` is only updated once the new superblock is durable: on any error (including
/// `FsError::NoSpace` when the checkpoint does not fit its slot) `*sb` is left untouched, so the
/// in-memory superblock never runs ahead of what is on disk.
pub fn encode_checkpoint_payload(data: &CheckpointData) -> Vec<u8> {
    let mut w = BinWriter::with_capacity(data.inodes.len() * 128 + 1024);
    w.write_u64(data.next_ino);
    w.write_u32(data.inodes.len() as u32);
    for inode in &data.inodes {
        inode.encode(&mut w);
    }
    w.write_u32(data.snapshots.len() as u32);
    for snap in &data.snapshots {
        snap.encode(&mut w);
    }
    w.into_vec()
}

pub fn write_checkpoint(
    dev: &BlockDevice,
    sb: &mut Superblock,
    data: &CheckpointData,
    new_wal_head_seq: u64,
    wal_epoch: u64,
) -> FsResult<()> {
    let raw = encode_checkpoint_payload(data);
    let compressed = lz4_flex::block::compress(&raw);
    let total_len = CHECKPOINT_HEADER_LEN + compressed.len();
    let aligned_len = align_up(total_len, BLOCK_SIZE_USIZE);
    let needed_blocks = (aligned_len / BLOCK_SIZE_USIZE) as u64;

    if needed_blocks > sb.checkpoint_max_blocks {
        return Err(FsError::NoSpace);
    }

    let target_block = sb.inactive_checkpoint_block();
    let new_gen = sb.generation + 1;
    let payload_csum = crc32c::crc32c(&compressed);

    let mut buf = dev.alloc_buf(aligned_len);
    buf[0..4].copy_from_slice(&CHECKPOINT_MAGIC);
    buf[4..8].copy_from_slice(&payload_csum.to_le_bytes());
    buf[8..16].copy_from_slice(&new_gen.to_le_bytes());
    buf[16..24].copy_from_slice(&(raw.len() as u64).to_le_bytes());
    buf[24..32].copy_from_slice(&(compressed.len() as u64).to_le_bytes());
    buf[CHECKPOINT_HEADER_LEN..CHECKPOINT_HEADER_LEN + compressed.len()]
        .copy_from_slice(&compressed);
    buf.zero_tail(CHECKPOINT_HEADER_LEN + compressed.len(), aligned_len);

    // 1. Write checkpoint data to inactive slot and flush durably BEFORE flipping superblock.
    dev.write_aligned(target_block * BLOCK_SIZE_U64, &buf)?;
    dev.fdatasync()?;

    // 2. Atomically flip active checkpoint + generation + WAL head in Superblock Primary & Mirror.
    let mut new_sb = sb.clone();
    new_sb.generation = new_gen;
    new_sb.wal_head_seq = new_wal_head_seq;
    new_sb.wal_epoch = wal_epoch;
    new_sb.next_ino = data.next_ino;
    if new_sb.active_checkpoint == 0 {
        new_sb.active_checkpoint = 1;
        new_sb.checkpoint_b_bytes = total_len as u64;
    } else {
        new_sb.active_checkpoint = 0;
        new_sb.checkpoint_a_bytes = total_len as u64;
    }

    let sb_bytes = new_sb.encode();
    let mut sb_buf = dev.alloc_buf(BLOCK_SIZE_USIZE);
    sb_buf[..BLOCK_SIZE_USIZE].copy_from_slice(&sb_bytes);
    dev.write_batch_slices(&[
        WriteSliceOp {
            offset: 0,
            src: &sb_buf[..],
        },
        WriteSliceOp {
            offset: BLOCK_SIZE_U64,
            src: &sb_buf[..],
        },
    ])?;
    dev.fdatasync()?;
    *sb = new_sb;
    Ok(())
}

/// Load and verify the active CoW checkpoint referenced by `sb`.
pub fn load_checkpoint(dev: &BlockDevice, sb: &Superblock) -> FsResult<CheckpointData> {
    let (block, byte_len) = sb.active_checkpoint_location();
    if byte_len == 0 {
        return Ok(CheckpointData {
            next_ino: sb.next_ino,
            inodes: Vec::new(),
            snapshots: Vec::new(),
        });
    }
    // `sb` was geometry-validated at mount, so `byte_len` is bounded by the slot size; re-check
    // here because this function is public.
    if byte_len < CHECKPOINT_HEADER_LEN as u64
        || byte_len > sb.checkpoint_max_blocks.saturating_mul(BLOCK_SIZE_U64)
    {
        return Err(FsError::Corrupt(
            "checkpoint byte length out of range".into(),
        ));
    }
    let num_blocks = align_up(byte_len as usize, BLOCK_SIZE_USIZE) / BLOCK_SIZE_USIZE;
    let buf = dev.read_blocks(block, num_blocks)?;

    if &buf[0..4] != CHECKPOINT_MAGIC {
        return Err(FsError::Corrupt("invalid checkpoint magic".into()));
    }
    let expected_csum = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    let generation = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let uncompressed_len = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let compressed_len = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    if generation != sb.generation {
        return Err(FsError::Corrupt(format!(
            "checkpoint generation {generation} does not match superblock generation {}",
            sb.generation
        )));
    }
    // No arithmetic on untrusted lengths before they are bounded: the payload must fit the bytes
    // we actually read, and an LZ4 block cannot expand by more than 255x (nor beyond a hard cap),
    // so a crafted `uncompressed_len` can never become a multi-gigabyte allocation.
    let payload_room = (buf.len() - CHECKPOINT_HEADER_LEN) as u64;
    if compressed_len > payload_room {
        return Err(FsError::Corrupt("checkpoint payload truncated".into()));
    }
    if uncompressed_len > MAX_CHECKPOINT_RAW_BYTES
        || uncompressed_len > compressed_len.saturating_mul(255).saturating_add(64)
    {
        return Err(FsError::Corrupt(
            "checkpoint uncompressed length out of range".into(),
        ));
    }
    let (uncompressed_len, compressed_len) = (uncompressed_len as usize, compressed_len as usize);
    let compressed = &buf[CHECKPOINT_HEADER_LEN..CHECKPOINT_HEADER_LEN + compressed_len];
    let actual_csum = crc32c::crc32c(compressed);
    if actual_csum != expected_csum {
        return Err(FsError::Corrupt(format!(
            "checkpoint CRC32C mismatch: expected {expected_csum:#x}, got {actual_csum:#x}"
        )));
    }

    let raw = lz4_flex::block::decompress(compressed, uncompressed_len)
        .map_err(|e| FsError::Corrupt(format!("checkpoint LZ4 decompress failed: {e}")))?;
    if raw.len() != uncompressed_len {
        return Err(FsError::Corrupt(
            "checkpoint decompressed to an unexpected size".into(),
        ));
    }

    let mut r = BinReader::new(&raw);
    let next_ino = r.read_u64()?;
    let inode_count = r.read_u32()? as usize;
    let mut inodes = Vec::with_capacity(r.bounded_capacity(inode_count, MIN_ENCODED_INODE_BYTES));
    for _ in 0..inode_count {
        inodes.push(Inode::decode(&mut r)?);
    }
    let snap_count = r.read_u32()? as usize;
    let mut snapshots = Vec::with_capacity(r.bounded_capacity(snap_count, 40));
    for _ in 0..snap_count {
        snapshots.push(Snapshot::decode(&mut r)?);
    }

    Ok(CheckpointData {
        next_ino,
        inodes,
        snapshots,
    })
}
