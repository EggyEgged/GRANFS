//! Shared crash-safe offline `fsck` & repair primitives for both kernel (`GKC2`) and
//! userspace (`GCKP`) GRANFS volumes.

use crate::error::{FsError, FsResult};
use crate::format::{Superblock, BLOCK_SIZE_U64, BLOCK_SIZE_USIZE, ROOT_INO};
use crate::wal::{parse_frame_header, FrameHeader, WAL_FRAME_HEADER_LEN};
use granfs_io::{align_up, BlockDevice, WriteSliceOp};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

pub const WAL_FRAME_MAGIC_BYTES: [u8; 4] = *b"GWAL";

/// Offline `fsck` execution mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsckMode {
    /// Read-only check (`-n`): guaranteed zero writes to the backing device.
    CheckOnly,
    /// Automatic safe repair (`-a` / `-p`): crash-safe metadata repair + `/lost+found`.
    AutoRepair,
    /// Aggressive repair (`-y`): repairs everything `AutoRepair` fixes plus ambiguous extent collisions.
    YesRepair,
}

/// Options controlling `GranFs::fsck_with_options`.
#[derive(Clone, Copy, Debug)]
pub struct FsckOptions {
    pub mode: FsckMode,
    pub scrub_data: bool,
    pub zero_corrupt_data: bool,
}

impl Default for FsckOptions {
    fn default() -> Self {
        Self {
            mode: FsckMode::CheckOnly,
            scrub_data: false,
            zero_corrupt_data: false,
        }
    }
}

/// Summary report returned by `GranFs::fsck` and `GranFs::fsck_with_options`.
#[derive(Clone, Debug)]
pub struct FsckReport {
    pub superblock_gen: u64,
    pub wal_records_replayed: usize,
    pub live_inodes: usize,
    pub snapshots: usize,
    pub total_extents: usize,
    pub extents_scrubbed: usize,
    pub repairs: Vec<String>,
    pub errors: Vec<String>,
}

/// Result of inspecting both Primary (block 0) and Mirror (block 1) superblocks.
pub struct SuperblockPair {
    pub sb: Superblock,
    pub alt: Option<Superblock>,
    pub issues: Vec<String>,
    pub sb_needs_rewrite: bool,
}

pub fn inspect_superblock_pair(dev: &BlockDevice) -> FsResult<SuperblockPair> {
    let dev_blocks = dev.total_blocks();
    if dev_blocks < 2 {
        return Err(FsError::Corrupt(
            "device smaller than 2 blocks (cannot hold superblocks)".into(),
        ));
    }
    let raw0 = dev.read_blocks(0, 1)?;
    let raw1 = dev.read_blocks(1, 1)?;

    let dec0 = Superblock::decode(&raw0).and_then(|s| s.validate_geometry(dev_blocks).map(|()| s));
    let dec1 = Superblock::decode(&raw1).and_then(|s| s.validate_geometry(dev_blocks).map(|()| s));

    let mut issues = Vec::new();
    match (dec0, dec1) {
        (Ok(s0), Ok(s1)) => {
            if s0.generation == s1.generation {
                let sb_needs_rewrite = raw0[..] != raw1[..];
                if sb_needs_rewrite {
                    issues.push(
                        "primary and mirror superblocks differ at identical generation".into(),
                    );
                }
                Ok(SuperblockPair {
                    sb: s0,
                    alt: None,
                    issues,
                    sb_needs_rewrite,
                })
            } else if s0.generation > s1.generation {
                issues.push(format!(
                    "mirror superblock stale (gen {} < primary gen {})",
                    s1.generation, s0.generation
                ));
                Ok(SuperblockPair {
                    sb: s0,
                    alt: Some(s1),
                    issues,
                    sb_needs_rewrite: true,
                })
            } else {
                issues.push(format!(
                    "primary superblock stale (gen {} < mirror gen {})",
                    s0.generation, s1.generation
                ));
                Ok(SuperblockPair {
                    sb: s1,
                    alt: Some(s0),
                    issues,
                    sb_needs_rewrite: true,
                })
            }
        }
        (Ok(s0), Err(e1)) => {
            issues.push(format!(
                "mirror superblock invalid ({e1}); recovered from primary"
            ));
            Ok(SuperblockPair {
                sb: s0,
                alt: None,
                issues,
                sb_needs_rewrite: true,
            })
        }
        (Err(e0), Ok(s1)) => {
            issues.push(format!(
                "primary superblock invalid ({e0}); recovered from mirror"
            ));
            Ok(SuperblockPair {
                sb: s1,
                alt: None,
                issues,
                sb_needs_rewrite: true,
            })
        }
        (Err(e0), Err(e1)) => Err(FsError::Corrupt(format!(
            "both primary ({e0}) and mirror ({e1}) superblocks are invalid"
        ))),
    }
}

#[derive(Clone, Copy)]
pub struct WalCandidate {
    pub hdr: FrameHeader,
    pub start: usize,
}

pub struct V2WalScan {
    pub raw: Vec<u8>,
    pub chain: Vec<WalCandidate>,
    pub corrupt_header_blocks: Vec<u64>,
    pub max_epoch_seen: u64,
    pub max_seq_seen: u64,
    pub issues: Vec<String>,
    pub needs_truncation: bool,
}

/// Scan a v2 WAL ring (`GWAL` 64-byte chained headers) without mutating disk.
/// Identifies the longest strict `prev_seq`-chained prefix after `sb.wal_head_seq` at
/// `epoch >= sb.wal_epoch`, plus any torn/corrupt/unchained tail frames to truncate.
pub fn scan_v2_wal_ring(dev: &BlockDevice, sb: &Superblock) -> FsResult<V2WalScan> {
    let total_wal_blks = usize::try_from(sb.wal_block_count)
        .map_err(|_| FsError::Corrupt("wal_block_count overflows usize".into()))?;
    let total_bytes = total_wal_blks
        .checked_mul(BLOCK_SIZE_USIZE)
        .ok_or_else(|| FsError::Corrupt("WAL ring size overflows".into()))?;

    let mut raw = vec![0u8; total_bytes];
    let mut blk = 0usize;
    while blk < total_wal_blks {
        let take = 256usize.min(total_wal_blks - blk);
        let abuf = dev.read_blocks(sb.wal_start_block + blk as u64, take)?;
        let byte_off = blk * BLOCK_SIZE_USIZE;
        raw[byte_off..byte_off + take * BLOCK_SIZE_USIZE].copy_from_slice(&abuf);
        blk += take;
    }

    let mut all: Vec<WalCandidate> = Vec::new();
    let mut corrupt_header_blocks: Vec<u64> = Vec::new();
    let mut issues: Vec<String> = Vec::new();
    let mut needs_truncation = false;

    let mut idx = 0usize;
    while idx < total_wal_blks {
        let off = idx * BLOCK_SIZE_USIZE;
        let hdr_slice = &raw[off..off + WAL_FRAME_HEADER_LEN];
        let Some(hdr) = parse_frame_header(hdr_slice) else {
            // Detect torn GWAL header belonging to this volume's UUID.
            if hdr_slice[0..4] == WAL_FRAME_MAGIC_BYTES && hdr_slice[32..48] == sb.uuid {
                issues.push(format!("torn WAL frame header at wal_block {idx}"));
                corrupt_header_blocks.push(idx as u64);
                needs_truncation = true;
            }
            idx += 1;
            continue;
        };
        if hdr.uuid != sb.uuid {
            idx += 1;
            continue;
        }
        let fb = hdr.frame_blocks as usize;
        let plen = hdr.payload_len as usize;
        if fb == 0
            || idx.checked_add(fb).is_none_or(|e| e > total_wal_blks)
            || WAL_FRAME_HEADER_LEN
                .checked_add(plen)
                .is_none_or(|e| e > fb * BLOCK_SIZE_USIZE)
        {
            issues.push(format!(
                "WAL frame at wal_block {idx} has out-of-bounds frame_blocks/payload_len"
            ));
            corrupt_header_blocks.push(idx as u64);
            needs_truncation = true;
            idx += 1;
            continue;
        }
        let p_start = off + WAL_FRAME_HEADER_LEN;
        if crc32c::crc32c(&raw[p_start..p_start + plen]) != hdr.payload_crc {
            if hdr.batch_seq > sb.wal_head_seq && hdr.epoch >= sb.wal_epoch {
                issues.push(format!(
                    "WAL frame at wal_block {idx} failed payload CRC32C"
                ));
            }
            corrupt_header_blocks.push(idx as u64);
            needs_truncation = true;
            idx += fb;
            continue;
        }
        all.push(WalCandidate { hdr, start: idx });
        idx += fb;
    }

    let max_epoch_seen = all
        .iter()
        .map(|c| c.hdr.epoch)
        .max()
        .unwrap_or(0)
        .max(sb.wal_epoch);
    let max_seq_seen = all
        .iter()
        .filter(|c| c.hdr.epoch >= sb.wal_epoch)
        .map(|c| c.hdr.batch_seq)
        .max()
        .unwrap_or(sb.wal_head_seq)
        .max(sb.wal_head_seq);

    let cands: Vec<WalCandidate> = all
        .iter()
        .copied()
        .filter(|c| c.hdr.batch_seq > sb.wal_head_seq && c.hdr.epoch >= sb.wal_epoch)
        .collect();

    let mut by_prev: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, c) in cands.iter().enumerate() {
        by_prev.entry(c.hdr.prev_seq).or_default().push(i);
    }
    let first = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| c.hdr.prev_seq <= sb.wal_head_seq)
        .max_by(|(_, a), (_, b)| {
            a.hdr
                .epoch
                .cmp(&b.hdr.epoch)
                .then(b.hdr.batch_seq.cmp(&a.hdr.batch_seq))
        })
        .map(|(i, _)| i);

    let mut chain_indices: Vec<usize> = Vec::new();
    let mut in_chain = vec![false; cands.len()];
    if let Some(mut cur) = first {
        chain_indices.push(cur);
        in_chain[cur] = true;
        loop {
            let c = &cands[cur].hdr;
            let next: Vec<usize> = by_prev
                .get(&c.batch_seq)
                .map(|v| {
                    v.iter()
                        .copied()
                        .filter(|&j| {
                            cands[j].hdr.batch_seq > c.batch_seq && cands[j].hdr.epoch >= c.epoch
                        })
                        .collect()
                })
                .unwrap_or_default();
            if next.len() != 1 {
                if next.len() > 1 {
                    issues.push(format!(
                        "WAL chain fork after batch_seq {} ({} candidates); truncating tail",
                        c.batch_seq,
                        next.len()
                    ));
                    needs_truncation = true;
                }
                break;
            }
            cur = next[0];
            chain_indices.push(cur);
            in_chain[cur] = true;
        }
    }

    // Any valid post-checkpoint frames left outside the strict chain indicate a WAL gap/fork.
    for (i, c) in cands.iter().enumerate() {
        if !in_chain[i] {
            issues.push(format!(
                "unchained post-checkpoint WAL frame seq={} (prev={}) at wal_block {}",
                c.hdr.batch_seq, c.hdr.prev_seq, c.start
            ));
            corrupt_header_blocks.push(c.start as u64);
            needs_truncation = true;
        }
    }

    let chain = chain_indices.into_iter().map(|i| cands[i]).collect();
    Ok(V2WalScan {
        raw,
        chain,
        corrupt_header_blocks,
        max_epoch_seen,
        max_seq_seen,
        issues,
        needs_truncation,
    })
}

#[inline]
pub fn is_valid_posix_name(name: &[u8]) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && name != b"."
        && name != b".."
        && !name.iter().any(|&b| b == 0 || b == b'/')
}

#[inline]
pub fn mode_to_dtype(mode: u32) -> u8 {
    match mode & libc::S_IFMT {
        libc::S_IFREG => libc::DT_REG as u8,
        libc::S_IFDIR => libc::DT_DIR as u8,
        libc::S_IFLNK => libc::DT_LNK as u8,
        libc::S_IFIFO => libc::DT_FIFO as u8,
        libc::S_IFCHR => libc::DT_CHR as u8,
        libc::S_IFBLK => libc::DT_BLK as u8,
        libc::S_IFSOCK => libc::DT_SOCK as u8,
        _ => libc::DT_UNKNOWN as u8,
    }
}

/// Minimal adapter trait allowing Pass 4 directory/graph/`nlink`/orphan/`/lost+found` repair
/// to operate identically on both kernel `KInode` and userspace `Inode` maps.
pub trait RepairNode {
    fn ino(&self) -> u64;
    fn mode(&self) -> u32;
    fn set_mode(&mut self, mode: u32);
    fn nlink(&self) -> u32;
    fn set_nlink(&mut self, nlink: u32);
    fn is_dir(&self) -> bool;
    /// Snapshot of `(name, child_ino, d_type)` for a directory (empty for non-dirs).
    fn dir_entries(&self) -> Vec<(Vec<u8>, u64, u8)>;
    fn remove_dir_entry(&mut self, name: &[u8]) -> bool;
    fn insert_dir_entry(&mut self, name: &[u8], child_ino: u64, d_type: u8);
    fn set_dir_entry_dtype(&mut self, name: &[u8], d_type: u8) -> bool;
    fn clear_dir_entries(&mut self);
    fn new_dir(ino: u64, mode: u32) -> Self;
}

pub struct GraphRepairResult {
    pub issues: Vec<String>,
    pub reaped_orphans: Vec<u64>,
    pub mutated: bool,
}

/// Pass 4: Validate & repair the directory graph, break cycles/multi-parent dir links,
/// reap unreferenced `nlink == 0` crash orphans, reconnect valid unreachable inodes to
/// `/lost+found`, and recompute exact `nlink` counts for every inode.
pub fn repair_namespace_graph<N: RepairNode>(
    inodes: &mut BTreeMap<u64, N>,
    next_ino: &mut u64,
    apply_fixes: bool,
) -> GraphRepairResult {
    let mut issues = Vec::new();
    let mut reaped_orphans = Vec::new();
    let mut mutated = false;

    // 1. Ensure root inode exists and is a directory.
    if let Some(root) = inodes.get_mut(&ROOT_INO) {
        if !root.is_dir() {
            issues.push("root inode 1 does not have S_IFDIR mode".into());
            if apply_fixes {
                root.set_mode(libc::S_IFDIR | 0o755);
                mutated = true;
            }
        }
    } else {
        issues.push("missing root inode 1".into());
        if apply_fixes {
            inodes.insert(ROOT_INO, N::new_dir(ROOT_INO, libc::S_IFDIR | 0o755));
            mutated = true;
        }
    }

    // 2. Sanitize directory entries (invalid names, dangling targets, self-loops, root links, d_type).
    let dir_inos: Vec<u64> = inodes.keys().copied().collect();
    for d_ino in dir_inos {
        let is_dir = inodes.get(&d_ino).is_some_and(RepairNode::is_dir);
        let entries = match inodes.get(&d_ino) {
            Some(n) => n.dir_entries(),
            None => continue,
        };
        if !is_dir {
            if !entries.is_empty() {
                issues.push(format!("non-directory inode {d_ino} has directory entries"));
                if apply_fixes {
                    if let Some(n) = inodes.get_mut(&d_ino) {
                        n.clear_dir_entries();
                        mutated = true;
                    }
                }
            }
            continue;
        }
        for (name, child_ino, stored_dt) in entries {
            if !is_valid_posix_name(&name) {
                issues.push(format!(
                    "invalid dirent {:?} in dir {d_ino}",
                    String::from_utf8_lossy(&name)
                ));
                if apply_fixes {
                    if let Some(n) = inodes.get_mut(&d_ino) {
                        n.remove_dir_entry(&name);
                        mutated = true;
                    }
                }
                continue;
            }
            if child_ino == ROOT_INO || child_ino == d_ino {
                issues.push(format!(
                    "invalid self/root dirent {:?} in dir {d_ino} -> {child_ino}",
                    String::from_utf8_lossy(&name)
                ));
                if apply_fixes {
                    if let Some(n) = inodes.get_mut(&d_ino) {
                        n.remove_dir_entry(&name);
                        mutated = true;
                    }
                }
                continue;
            }
            let Some(child_mode) = inodes.get(&child_ino).map(RepairNode::mode) else {
                issues.push(format!(
                    "dangling dirent {:?} in dir {d_ino} -> missing ino {child_ino}",
                    String::from_utf8_lossy(&name)
                ));
                if apply_fixes {
                    if let Some(n) = inodes.get_mut(&d_ino) {
                        n.remove_dir_entry(&name);
                        mutated = true;
                    }
                }
                continue;
            };
            let expected_dt = mode_to_dtype(child_mode);
            if stored_dt != (libc::DT_UNKNOWN as u8) && stored_dt != expected_dt {
                issues.push(format!(
                    "dirent {:?} in dir {d_ino} has mismatched d_type ({stored_dt} != {expected_dt})",
                    String::from_utf8_lossy(&name)
                ));
                if apply_fixes {
                    if let Some(n) = inodes.get_mut(&d_ino) {
                        n.set_dir_entry_dtype(&name, expected_dt);
                        mutated = true;
                    }
                }
            }
        }
    }

    // 3. BFS from ROOT_INO to verify reachability and detect/break directory cycles & multi-parents.
    let mut visited: HashSet<u64> = HashSet::new();
    let mut dir_parent: HashMap<u64, u64> = HashMap::new();
    let mut queue: VecDeque<u64> = VecDeque::new();

    if inodes.contains_key(&ROOT_INO) {
        visited.insert(ROOT_INO);
        queue.push_back(ROOT_INO);
    }

    let bfs_visit = |start_inos: Vec<u64>,
                     inodes: &mut BTreeMap<u64, N>,
                     visited: &mut HashSet<u64>,
                     dir_parent: &mut HashMap<u64, u64>,
                     issues: &mut Vec<String>,
                     mutated: &mut bool| {
        let mut q = VecDeque::from(start_inos);
        while let Some(d_ino) = q.pop_front() {
            let mut entries = match inodes.get(&d_ino) {
                Some(n) if n.is_dir() => n.dir_entries(),
                _ => continue,
            };
            entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            for (name, child_ino, _) in entries {
                let Some(child_is_dir) = inodes.get(&child_ino).map(RepairNode::is_dir) else {
                    continue;
                };
                if child_is_dir {
                    if child_ino == ROOT_INO || dir_parent.contains_key(&child_ino) {
                        issues.push(format!(
                            "directory cycle or multiple parent links to dir {child_ino} via dir {d_ino} entry {:?}",
                            String::from_utf8_lossy(&name)
                        ));
                        if apply_fixes {
                            if let Some(n) = inodes.get_mut(&d_ino) {
                                n.remove_dir_entry(&name);
                                *mutated = true;
                            }
                        }
                    } else {
                        dir_parent.insert(child_ino, d_ino);
                        visited.insert(child_ino);
                        q.push_back(child_ino);
                    }
                } else {
                    visited.insert(child_ino);
                }
            }
        }
    };

    let initial: Vec<u64> = queue.drain(..).collect();
    bfs_visit(
        initial,
        inodes,
        &mut visited,
        &mut dir_parent,
        &mut issues,
        &mut mutated,
    );

    // 4. Classify unreachable inodes:
    //    - nlink == 0 with no incoming references: true crash orphans (reaped in repair mode;
    //      benign under CheckOnly so crashed tmpfiles don't fail read-only checks).
    //    - valid disconnected inodes / subtrees (nlink > 0 or referenced): reconnect to /lost+found.
    let unreachable: Vec<u64> = inodes
        .keys()
        .copied()
        .filter(|ino| *ino != ROOT_INO && !visited.contains(ino))
        .collect();

    if !unreachable.is_empty() {
        let unreachable_set: HashSet<u64> = unreachable.iter().copied().collect();
        // Count incoming references among unreachable directories to find subtree roots.
        let mut unreach_dir_in_deg: HashMap<u64, usize> = HashMap::new();
        for &u_ino in &unreachable {
            if let Some(n) = inodes.get(&u_ino) {
                if n.is_dir() {
                    unreach_dir_in_deg.entry(u_ino).or_insert(0);
                    for (_, c_ino, _) in n.dir_entries() {
                        if unreachable_set.contains(&c_ino)
                            && inodes.get(&c_ino).is_some_and(RepairNode::is_dir)
                        {
                            *unreach_dir_in_deg.entry(c_ino).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        // First collect disconnected directories (roots first, then any isolated dir cycles).
        let mut unreach_dirs: Vec<u64> = unreachable
            .iter()
            .copied()
            .filter(|ino| inodes.get(ino).is_some_and(RepairNode::is_dir))
            .collect();
        unreach_dirs
            .sort_unstable_by_key(|ino| (unreach_dir_in_deg.get(ino).copied().unwrap_or(0), *ino));

        let mut lost_found_ino: Option<u64> = None;
        let mut ensure_lost_found = |inodes: &mut BTreeMap<u64, N>,
                                     next_ino: &mut u64,
                                     visited: &mut HashSet<u64>,
                                     dir_parent: &mut HashMap<u64, u64>,
                                     mutated: &mut bool|
         -> Option<u64> {
            if let Some(lf) = lost_found_ino {
                return Some(lf);
            }
            let existing = inodes.get(&ROOT_INO).and_then(|r| {
                r.dir_entries()
                    .into_iter()
                    .find(|(n, c, _)| {
                        n.as_slice() == b"lost+found"
                            && inodes.get(c).is_some_and(RepairNode::is_dir)
                    })
                    .map(|(_, c, _)| c)
            });
            if let Some(lf) = existing {
                lost_found_ino = Some(lf);
                return Some(lf);
            }
            if !apply_fixes {
                return None;
            }
            let lf_name = if inodes.get(&ROOT_INO).is_some_and(|r| {
                r.dir_entries()
                    .iter()
                    .any(|(n, _, _)| n.as_slice() == b"lost+found")
            }) {
                b"lost+found.fsck".as_slice()
            } else {
                b"lost+found".as_slice()
            };
            while inodes.contains_key(next_ino) {
                *next_ino += 1;
            }
            let lf_ino = *next_ino;
            *next_ino += 1;
            inodes.insert(lf_ino, N::new_dir(lf_ino, libc::S_IFDIR | 0o700));
            if let Some(root) = inodes.get_mut(&ROOT_INO) {
                root.insert_dir_entry(lf_name, lf_ino, libc::DT_DIR as u8);
            }
            visited.insert(lf_ino);
            dir_parent.insert(lf_ino, ROOT_INO);
            lost_found_ino = Some(lf_ino);
            *mutated = true;
            Some(lf_ino)
        };

        let link_into_lost_found = |target_ino: u64,
                                    target_mode: u32,
                                    lf_ino: u64,
                                    inodes: &mut BTreeMap<u64, N>,
                                    mutated: &mut bool| {
            let Some(lf) = inodes.get_mut(&lf_ino) else {
                return;
            };
            let existing: HashSet<Vec<u8>> =
                lf.dir_entries().into_iter().map(|(n, _, _)| n).collect();
            let mut name = format!("ino_{target_ino}").into_bytes();
            let mut suffix = 1u32;
            while existing.contains(&name) {
                name = format!("ino_{target_ino}_{suffix}").into_bytes();
                suffix += 1;
            }
            lf.insert_dir_entry(&name, target_ino, mode_to_dtype(target_mode));
            *mutated = true;
        };

        for d_ino in unreach_dirs {
            if visited.contains(&d_ino) {
                continue;
            }
            let nlink = inodes.get(&d_ino).map_or(0, RepairNode::nlink);
            let has_children = inodes
                .get(&d_ino)
                .is_some_and(|n| !n.dir_entries().is_empty());
            if nlink == 0 && !has_children {
                reaped_orphans.push(d_ino);
                if apply_fixes {
                    inodes.remove(&d_ino);
                    mutated = true;
                }
                continue;
            }
            issues.push(format!("unreachable directory inode {d_ino}"));
            if apply_fixes {
                if let Some(lf_ino) = ensure_lost_found(
                    inodes,
                    next_ino,
                    &mut visited,
                    &mut dir_parent,
                    &mut mutated,
                ) {
                    let mode = inodes
                        .get(&d_ino)
                        .map_or(libc::S_IFDIR | 0o755, RepairNode::mode);
                    link_into_lost_found(d_ino, mode, lf_ino, inodes, &mut mutated);
                    visited.insert(d_ino);
                    dir_parent.insert(d_ino, lf_ino);
                    bfs_visit(
                        vec![d_ino],
                        inodes,
                        &mut visited,
                        &mut dir_parent,
                        &mut issues,
                        &mut mutated,
                    );
                }
            }
        }

        // Now handle remaining unvisited non-directory inodes.
        for u_ino in unreachable {
            if visited.contains(&u_ino) {
                continue;
            }
            let Some((nlink, mode, is_dir)) = inodes
                .get(&u_ino)
                .map(|n| (n.nlink(), n.mode(), n.is_dir()))
            else {
                continue;
            };
            if is_dir {
                continue;
            }
            if nlink == 0 {
                reaped_orphans.push(u_ino);
                if apply_fixes {
                    inodes.remove(&u_ino);
                    mutated = true;
                }
            } else {
                issues.push(format!("unreachable inode {u_ino} (nlink={nlink})"));
                if apply_fixes {
                    if let Some(lf_ino) = ensure_lost_found(
                        inodes,
                        next_ino,
                        &mut visited,
                        &mut dir_parent,
                        &mut mutated,
                    ) {
                        link_into_lost_found(u_ino, mode, lf_ino, inodes, &mut mutated);
                        visited.insert(u_ino);
                    }
                }
            }
        }
    }

    // 5. Recompute exact `nlink` for every surviving inode.
    let mut incoming: HashMap<u64, u32> = HashMap::new();
    let mut dir_child_dirs: HashMap<u64, u32> = HashMap::new();
    for (&d_ino, node) in inodes.iter() {
        if !node.is_dir() {
            continue;
        }
        for (_, child_ino, _) in node.dir_entries() {
            if let Some(child) = inodes.get(&child_ino) {
                *incoming.entry(child_ino).or_insert(0) += 1;
                if child.is_dir() {
                    *dir_child_dirs.entry(d_ino).or_insert(0) += 1;
                }
            }
        }
    }

    let all_inos: Vec<u64> = inodes.keys().copied().collect();
    for ino in all_inos {
        let Some(node) = inodes.get_mut(&ino) else {
            continue;
        };
        let expected = if node.is_dir() {
            2u32.saturating_add(dir_child_dirs.get(&ino).copied().unwrap_or(0))
        } else {
            incoming.get(&ino).copied().unwrap_or(0)
        };
        if node.nlink() != expected {
            issues.push(format!(
                "inode {ino} nlink mismatch (on-disk {}, expected {expected})",
                node.nlink()
            ));
            if apply_fixes {
                node.set_nlink(expected);
                mutated = true;
            }
        }
    }

    GraphRepairResult {
        issues,
        reaped_orphans,
        mutated,
    }
}

/// Crash-safe Pass 5 commit:
/// 1. Compress `raw_checkpoint` with LZ4 and validate it fits `sb.checkpoint_max_blocks`.
/// 2. Write `[magic(4) | crc32c(4) | new_gen(8) | raw_len(8) | comp_len(8) | compressed]`
///    into the INACTIVE ping-pong slot and `fdatasync`.
/// 3. Write identical Primary (block 0) and Mirror (block 1) superblocks with `new_gen`,
///    flipped `active_checkpoint`, updated `wal_head_seq`, `wal_epoch`, and `next_ino`, then `fdatasync`.
/// 4. Post-flip cleanup: zero any corrupt WAL header blocks and `fdatasync`.
pub fn write_ping_pong_and_flip(
    dev: &BlockDevice,
    sb: &Superblock,
    magic: [u8; 4],
    raw_checkpoint: &[u8],
    new_wal_head_seq: u64,
    new_wal_epoch: u64,
    new_next_ino: u64,
    corrupt_wal_blocks: &[u64],
) -> FsResult<Superblock> {
    const HDR_LEN: usize = 32;
    let compressed = lz4_flex::block::compress(raw_checkpoint);
    let total_len = HDR_LEN + compressed.len();
    let aligned_len = align_up(total_len, BLOCK_SIZE_USIZE);
    let needed_blocks = (aligned_len / BLOCK_SIZE_USIZE) as u64;
    if needed_blocks > sb.checkpoint_max_blocks {
        return Err(FsError::NoSpace);
    }

    let target_block = sb.inactive_checkpoint_block();
    let new_gen = sb
        .generation
        .checked_add(1)
        .ok_or_else(|| FsError::Corrupt("superblock generation overflow".into()))?;
    let payload_csum = crc32c::crc32c(&compressed);

    let mut cp_buf = dev.alloc_buf(aligned_len);
    cp_buf[0..4].copy_from_slice(&magic);
    cp_buf[4..8].copy_from_slice(&payload_csum.to_le_bytes());
    cp_buf[8..16].copy_from_slice(&new_gen.to_le_bytes());
    cp_buf[16..24].copy_from_slice(&(raw_checkpoint.len() as u64).to_le_bytes());
    cp_buf[24..32].copy_from_slice(&(compressed.len() as u64).to_le_bytes());
    cp_buf[HDR_LEN..HDR_LEN + compressed.len()].copy_from_slice(&compressed);
    cp_buf.zero_tail(HDR_LEN + compressed.len(), aligned_len);

    // Step 1: Persist inactive checkpoint durably BEFORE touching superblocks.
    dev.write_aligned(target_block * BLOCK_SIZE_U64, &cp_buf)?;
    dev.fdatasync()?;

    // Step 2: Atomically flip active checkpoint + generation + WAL head/epoch in SB 0 and SB 1.
    let mut new_sb = sb.clone();
    new_sb.generation = new_gen;
    new_sb.wal_head_seq = new_wal_head_seq;
    new_sb.wal_epoch = new_wal_epoch;
    new_sb.next_ino = new_next_ino;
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

    // Step 3: Post-flip zeroing of corrupt/torn WAL frame headers.
    if !corrupt_wal_blocks.is_empty() {
        let zero_blk = dev.alloc_buf(BLOCK_SIZE_USIZE);
        let mut ops = Vec::with_capacity(corrupt_wal_blocks.len());
        for &rel_blk in corrupt_wal_blocks {
            if rel_blk < sb.wal_block_count {
                ops.push(WriteSliceOp {
                    offset: (sb.wal_start_block + rel_blk) * BLOCK_SIZE_U64,
                    src: &zero_blk[..],
                });
            }
        }
        if !ops.is_empty() {
            dev.write_batch_slices(&ops)?;
            dev.fdatasync()?;
        }
    }

    Ok(new_sb)
}
