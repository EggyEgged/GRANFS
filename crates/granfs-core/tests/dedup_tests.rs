use granfs_core::btree_v3::{
    ALLOC_ITEM_AG_DESC, ALLOC_ITEM_FREE_RUN, AllocAgDescItem, BTreeKey, META_ITEM_DIR_HASH,
    META_ITEM_DIR_INDEX, META_ITEM_EXTENT, META_ITEM_INODE, MetaDirHashEntry, MetaDirIndexItem,
    MetaExtentItem, MetaInodeItem, bulk_load_nodes, encode_dir_hash_bucket, fnv1a_64,
};
use granfs_core::format::{
    BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, NODE_TYPE_ALLOC, NODE_TYPE_META, NODE_TYPE_SNAP, ROOT_INO,
};
use granfs_core::wal::{WAL_FRAME_HEADER_LEN, WAL_FRAME_MAGIC};
use granfs_core::{
    ChecksumMode, CompressionMode, FsckMode, FsckOptions, GranFs, MkfsOptions, Timestamp,
};
use granfs_io::BlockDevice;
use std::path::PathBuf;

// Mirrors `kernel/fs-granfs/dedup.rs` pure-Rust logic for unit validation.
const DEDUP_SHARDS: usize = 64;
const DEDUP_CHUNK_BLOCKS: usize = 4;
const DEDUP_MAX_COALESCE_BLOCKS: usize = 32;

fn is_valid_dedup_mb(mb: u32) -> bool {
    matches!(mb, 1 | 2 | 4 | 8 | 16)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn chunk_fingerprint(crcs: &[u32]) -> u64 {
    let mut h = splitmix64(crcs.len() as u64);
    for &c in crcs {
        h = splitmix64(h ^ (c as u64));
    }
    if h == 0 { 1 } else { h }
}

#[derive(Clone, Copy, Default)]
struct Slot {
    hash64: u64,
    ino: u64,
    len_blocks: u16,
    phys_block: u64,
}

struct ModelRing {
    shards: Vec<Vec<[Slot; 2]>>,
    rr: Vec<u64>,
    mask: usize,
}

impl ModelRing {
    fn new(mb: u32) -> Self {
        assert!(is_valid_dedup_mb(mb));
        let total_slots = (mb as usize) * 1024 * 1024 / 32;
        let buckets_per_shard = (total_slots / DEDUP_SHARDS) / 2;
        assert!(buckets_per_shard.is_power_of_two());
        Self {
            shards: vec![vec![[Slot::default(); 2]; buckets_per_shard]; DEDUP_SHARDS],
            rr: vec![0; DEDUP_SHARDS],
            mask: buckets_per_shard - 1,
        }
    }

    fn probe(&mut self, ino: u64, phys: u64, crcs: &[u32]) -> Option<(u64, u64)> {
        let h = chunk_fingerprint(crcs);
        let s = (h as usize) & (DEDUP_SHARDS - 1);
        let b = ((h >> 6) as usize) & self.mask;
        let len = crcs.len() as u16;
        let bucket = &mut self.shards[s][b];
        for slot in bucket.iter() {
            if slot.hash64 == h && slot.len_blocks == len && slot.phys_block != phys {
                return Some((slot.ino, slot.phys_block));
            }
        }
        let new_slot = Slot {
            hash64: h,
            ino,
            len_blocks: len,
            phys_block: phys,
        };
        if bucket[0].hash64 == 0 {
            bucket[0] = new_slot;
        } else if bucket[1].hash64 == 0 {
            bucket[1] = new_slot;
        } else {
            let idx = (self.rr[s] & 1) as usize;
            self.rr[s] ^= 1;
            bucket[idx] = new_slot;
        }
        None
    }
}

fn crc32c_table() -> [u32; 256] {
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

fn forge_crc32c_collision(orig: &[u8; 4096], flip_pos: usize) -> [u8; 4096] {
    assert!(flip_pos < 4092);
    let tbl = crc32c_table();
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
    let mut patch = [0u8; 4];
    for i in (0..4).rev() {
        let k = inv[(cur >> 24) as usize];
        cur = ((cur ^ tbl[k as usize]) << 8) ^ (k as u32);
        patch[i] = k;
    }
    let _ = patch;
    let tail_val = cur ^ before_tail;
    out[4092..4096].copy_from_slice(&tail_val.to_le_bytes());
    out
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(name: &str) -> (TempDirGuard, PathBuf) {
    let p = std::env::temp_dir().join(format!(
        "granfs_dedup_{name}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    (TempDirGuard(p.clone()), p)
}

#[test]
fn test_dedup_ring_bounds_and_2way_eviction() {
    for valid in [1, 2, 4, 8, 16] {
        let ring = ModelRing::new(valid);
        let total_bytes = ring.shards.len() * ring.shards[0].len() * 2 * 32;
        assert_eq!(total_bytes, (valid as usize) * 1024 * 1024);
    }
    for invalid in [0, 3, 5, 6, 7, 12, 17, 32, 64] {
        assert!(!is_valid_dedup_mb(invalid));
    }

    let mut ring = ModelRing::new(1);
    let c1 = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    let c2 = [0xAAAA_BBBBu32, 0xCCCC_DDDD, 0xEEEE_FFFF, 0x1234_5678];
    assert_eq!(chunk_fingerprint(&c1), chunk_fingerprint(&c1));
    assert_ne!(chunk_fingerprint(&c1), 0);
    assert_ne!(chunk_fingerprint(&c1), chunk_fingerprint(&c2));
    assert_ne!(
        chunk_fingerprint(&c1[..DEDUP_CHUNK_BLOCKS]),
        chunk_fingerprint(&c1[..2])
    );

    assert!(ring.probe(2, 100, &c1).is_none());
    assert_eq!(ring.probe(3, 200, &c1), Some((2, 100)));
    // Same physical block never self-matches.
    assert!(ring.probe(2, 100, &c1).is_none());
    const {
        assert!(DEDUP_MAX_COALESCE_BLOCKS == 32);
    }

    // Fill one bucket with 3 colliding hashes (synthetic via direct bucket test)
    let mut bucket = [Slot::default(); 2];
    let mut rr = 0u64;
    for i in 1u64..=3 {
        let new_s = Slot {
            hash64: i,
            ino: i,
            len_blocks: 4,
            phys_block: i * 10,
        };
        if bucket[0].hash64 == 0 {
            bucket[0] = new_s;
        } else if bucket[1].hash64 == 0 {
            bucket[1] = new_s;
        } else {
            bucket[(rr & 1) as usize] = new_s;
            rr ^= 1;
        }
    }
    assert_eq!(bucket[0].hash64, 3);
    assert_eq!(bucket[1].hash64, 2);
}

#[test]
fn test_crc32c_collision_forger_produces_exact_collision() {
    let orig = [0x5Au8; 4096];
    let forged = forge_crc32c_collision(&orig, 17);
    assert_ne!(orig, forged);
    assert_eq!(crc32c::crc32c(&orig), crc32c::crc32c(&forged));
}

#[test]
fn test_clone_extent_wal_replay_and_fsck_shared_refcount() {
    let (_guard, dir) = temp_dir("clone_wal_fsck");
    let img = dir.join("dedup_wal.img");
    let dev = BlockDevice::create_image(&img, 16 * 1024 * 1024, true).unwrap();
    let mut sb = GranFs::mkfs_v3(
        dev.clone(),
        MkfsOptions {
            label: "DDUPTEST".into(),
            wal_mb: 2,
            compression: CompressionMode::Off,
            checksum: ChecksumMode::Crc32c,
            alloc_groups: 4,
        },
    )
    .unwrap();
    let ts = Timestamp { sec: 100, nsec: 0 };
    let data_phys = sb.data_start_block;
    let payload = vec![0xABu8; 4 * BLOCK_SIZE_USIZE];
    dev.write_blocks(data_phys, &payload).unwrap();
    let mut next_blk = data_phys + 4;
    let tgt_old_phys = next_blk;
    dev.write_blocks(tgt_old_phys, &payload).unwrap();
    next_blk += 4;

    let mut meta_items: Vec<(BTreeKey, Vec<u8>)> = Vec::new();
    let mut buckets: std::collections::BTreeMap<u64, Vec<MetaDirHashEntry>> =
        std::collections::BTreeMap::new();
    meta_items.push((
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
            dir_next_seq: 2,
            extent_count_hint: 0,
        }
        .encode(),
    ));
    for (seq, name, ino) in [
        (0u64, b"cand".as_slice(), 2u64),
        (1u64, b"tgt".as_slice(), 3u64),
    ] {
        meta_items.push((
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_INDEX, seq),
            MetaDirIndexItem {
                child_ino: ino,
                d_type: 8,
                name: name.to_vec(),
            }
            .encode()
            .unwrap(),
        ));
        buckets
            .entry(fnv1a_64(name))
            .or_default()
            .push(MetaDirHashEntry {
                child_ino: ino,
                d_type: 8,
                dir_seq: seq,
                name: name.to_vec(),
            });
    }
    for (h, ents) in buckets {
        meta_items.push((
            BTreeKey::new(ROOT_INO, META_ITEM_DIR_HASH, h),
            encode_dir_hash_bucket(&ents).unwrap(),
        ));
    }
    for (ino, phys) in [(2u64, data_phys), (3u64, tgt_old_phys)] {
        meta_items.push((
            BTreeKey::new(ino, META_ITEM_INODE, 0),
            MetaInodeItem {
                mode: 0o100644,
                uid: 0,
                gid: 0,
                nlink: 1,
                rdev: 0,
                fs_flags: 0,
                size: 4 * BLOCK_SIZE_U64,
                atime: ts,
                mtime: ts,
                ctime: ts,
                inline_flags: 0,
                dir_next_seq: 0,
                extent_count_hint: 1,
            }
            .encode(),
        ));
        meta_items.push((
            BTreeKey::new(ino, META_ITEM_EXTENT, 0),
            MetaExtentItem {
                logical_len: 4 * BLOCK_SIZE_U64,
                phys_block: phys,
                phys_blocks: 4,
                birth_gen: 2,
            }
            .encode(),
        ));
    }

    let (mr, mh, mnodes) = bulk_load_nodes(meta_items, NODE_TYPE_META, 2, sb.uuid, &mut || {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    })
    .unwrap();
    for (b, buf) in mnodes {
        dev.write_blocks(b, &buf).unwrap();
    }
    let (sr, sh, snodes) = bulk_load_nodes(Vec::new(), NODE_TYPE_SNAP, 2, sb.uuid, &mut || {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    })
    .unwrap();
    for (b, buf) in snodes {
        dev.write_blocks(b, &buf).unwrap();
    }
    let free_start = next_blk + 4;
    let total_data = sb.total_blocks - sb.data_start_block;
    let ag_items = vec![
        (
            BTreeKey::new(0, ALLOC_ITEM_AG_DESC, 0),
            AllocAgDescItem {
                start_block: sb.data_start_block,
                total_blocks: total_data,
            }
            .encode(),
        ),
        (
            BTreeKey::new(0, ALLOC_ITEM_FREE_RUN, free_start),
            (sb.total_blocks - free_start).to_le_bytes().to_vec(),
        ),
    ];
    let (ar, ah, anodes) = bulk_load_nodes(ag_items, NODE_TYPE_ALLOC, 2, sb.uuid, &mut || {
        let b = next_blk;
        next_blk += 1;
        Ok(b)
    })
    .unwrap();
    for (b, buf) in anodes {
        dev.write_blocks(b, &buf).unwrap();
    }

    sb.generation = 2;
    sb.num_alloc_groups = 1;
    sb.ag_size_blocks = total_data;
    sb.meta_root_block = mr;
    sb.meta_tree_height = mh;
    sb.alloc_root_block = ar;
    sb.alloc_tree_height = ah;
    sb.snap_root_block = sr;
    sb.snap_tree_height = sh;
    sb.next_ino = 4;
    sb.live_inode_count = 3;
    sb.wal_head_seq = 0;
    sb.wal_epoch = 1;
    let sb_bytes = sb.encode();
    dev.write_blocks(0, &sb_bytes).unwrap();
    dev.write_blocks(1, &sb_bytes).unwrap();

    // Append a WAL frame with tag 18 (CloneExtent): ino=3 shares `data_phys` (4 blocks) with ino=2!
    let mut rec = Vec::new();
    rec.push(18u8);
    rec.extend_from_slice(&3u64.to_le_bytes()); // ino
    rec.extend_from_slice(&0u64.to_le_bytes()); // logical_offset
    rec.extend_from_slice(&(4 * BLOCK_SIZE_U64).to_le_bytes()); // logical_len
    rec.extend_from_slice(&data_phys.to_le_bytes()); // phys_block
    rec.extend_from_slice(&4u64.to_le_bytes()); // phys_blocks
    rec.extend_from_slice(&(4 * BLOCK_SIZE_U64).to_le_bytes()); // size
    rec.extend_from_slice(&100i64.to_le_bytes()); // mtime.sec
    rec.extend_from_slice(&0u32.to_le_bytes()); // mtime.nsec

    let mut payload_buf = Vec::new();
    payload_buf.extend_from_slice(&(rec.len() as u32).to_le_bytes());
    payload_buf.extend_from_slice(&rec);

    let mut frame = vec![0u8; BLOCK_SIZE_USIZE];
    frame[0..4].copy_from_slice(&WAL_FRAME_MAGIC.to_le_bytes());
    frame[4..8].copy_from_slice(&1u32.to_le_bytes());
    frame[8..16].copy_from_slice(&1u64.to_le_bytes()); // batch_seq
    frame[16..24].copy_from_slice(&0u64.to_le_bytes()); // prev_seq
    frame[24..32].copy_from_slice(&2u64.to_le_bytes()); // epoch
    frame[32..48].copy_from_slice(&sb.uuid);
    frame[48..52].copy_from_slice(&(payload_buf.len() as u32).to_le_bytes());
    frame[52..56].copy_from_slice(&crc32c::crc32c(&payload_buf).to_le_bytes());
    let hdr_crc = crc32c::crc32c(&frame[0..56]);
    frame[56..60].copy_from_slice(&hdr_crc.to_le_bytes());
    frame[60..64].copy_from_slice(b"KRNL");
    frame[WAL_FRAME_HEADER_LEN..WAL_FRAME_HEADER_LEN + payload_buf.len()]
        .copy_from_slice(&payload_buf);
    dev.write_blocks(sb.wal_start_block, &frame).unwrap();
    drop(dev);

    let dev_r = BlockDevice::open(&img, true).unwrap();
    let rep = GranFs::fsck_with_options(
        dev_r.clone(),
        FsckOptions {
            mode: FsckMode::AutoRepair,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(rep.errors.is_empty(), "unexpected errors: {:?}", rep.errors);
    assert_eq!(rep.wal_records_replayed, 1);

    let rep2 = GranFs::fsck_with_options(
        dev_r,
        FsckOptions {
            mode: FsckMode::CheckOnly,
            scrub_data: true,
            zero_corrupt_data: false,
        },
    )
    .unwrap();
    assert!(
        rep2.errors.is_empty() && rep2.repairs.is_empty(),
        "expected clean after repair: {rep2:?}"
    );
}

#[test]
fn test_dedup_logical_16k_boundary_realignment() {
    let mut ring = ModelRing::new(1);
    let mut crcs = Vec::with_capacity(1024);
    for i in 0u32..1024 {
        let v = splitmix64(i as u64 + 1) as u32;
        crcs.push(if v == 0 { 1 } else { v });
    }

    let probe_aligned = |ring: &mut ModelRing,
                         ino: u64,
                         logical_start_blk: usize,
                         phys_start: u64,
                         slice: &[u32]|
     -> usize {
        let mut matched_blks = 0usize;
        let mut off = 0usize;
        while off < slice.len() {
            let cur_lblk = logical_start_blk + off;
            let rem_to_align = DEDUP_CHUNK_BLOCKS - (cur_lblk & (DEDUP_CHUNK_BLOCKS - 1));
            let take = (slice.len() - off).min(rem_to_align);
            if ring
                .probe(ino, phys_start + off as u64, &slice[off..off + take])
                .is_some()
            {
                matched_blks += take;
            }
            off += take;
        }
        matched_blks
    };

    // Contiguous baseline file (ino 2) inserts all 256 aligned 4-block chunks.
    assert_eq!(probe_aligned(&mut ring, 2, 0, 1000, &crcs), 0);

    // Split second file (ino 3) at a non-multiple-of-4 boundary: [0..5) + [5..1024).
    // Chunks [0..4) and [8..1024) realign on 16 KiB boundaries -> 1020 / 1024 blocks match!
    let m1 = probe_aligned(&mut ring, 3, 0, 3000, &crcs[..5]);
    let m2 = probe_aligned(&mut ring, 3, 5, 3005, &crcs[5..]);
    assert_eq!(m1, 4);
    assert_eq!(m2, 1016);
    assert_eq!(m1 + m2, 1020);
}
