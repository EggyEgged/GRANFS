// SPDX-License-Identifier: GPL-2.0
//! Pure `no_std`, zero-heap, zero-recursion, `< 512 B`-stack BLAKE3-256 keyed hash
//! and 4 KiB Merkle tree geometry for GRANFS `ITEM_VERITY_ROOT`.
//!
//! Bit-for-bit aligned with `crates/granfs-core/src/verity.rs` (`blake3::Hasher::new_keyed`).

pub const VERITY_VERSION: u8 = 1;
pub const VERITY_HASH_ALG_BLAKE3: u8 = 1;
pub const VERITY_LOG_BLOCK_SIZE: u8 = 12;
pub const VERITY_BLOCK_SIZE: usize = 4096;
pub const VERITY_BLOCK_SIZE_U64: u64 = 4096;
pub const VERITY_HASH_SIZE: usize = 32;
pub const VERITY_FANOUT: u64 = 128; // 4096 / 32
pub const VERITY_MAX_LEVELS: usize = 6;
pub const VERITY_ROOT_DESC_LEN: usize = 56;
pub const VERITY_ROOT_ENCODED_LEN: usize = 88;

/// Domain-separation keys (32 bytes each), matching userspace `verity.rs` verbatim.
pub const VERITY_KEY_LEAF: [u8; 32] = *b"GRANFS-V1-VERITY-LEAF-4K-BLOCK!!";
pub const VERITY_KEY_NODE: [u8; 32] = *b"GRANFS-V1-VERITY-NODE-4K-BLOCK!!";
pub const VERITY_KEY_DESC: [u8; 32] = *b"GRANFS-V1-VERITY-ROOT-DESCRIPT!!";

const CHUNK_LEN: usize = 1024;
const BLOCK_LEN: usize = 64;

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const KEYED_HASH: u32 = 1 << 4;

const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    // Columns
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    // Diagonals
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    let mut i = 0usize;
    while i < 16 {
        permuted[i] = m[MSG_PERMUTATION[i]];
        i += 1;
    }
    *m = permuted;
}

#[inline(never)]
fn compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 8] {
    let mut m = *block_words;
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];

    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);
    permute(&mut m);
    round(&mut state, &m);

    let mut out = [0u32; 8];
    let mut i = 0usize;
    while i < 8 {
        out[i] = state[i] ^ state[i + 8];
        i += 1;
    }
    out
}

#[inline]
fn words_from_key(key: &[u8; 32]) -> [u32; 8] {
    let mut out = [0u32; 8];
    let mut i = 0usize;
    while i < 8 {
        let off = i * 4;
        out[i] = u32::from_le_bytes([key[off], key[off + 1], key[off + 2], key[off + 3]]);
        i += 1;
    }
    out
}

#[inline]
fn bytes_from_words(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut i = 0usize;
    while i < 8 {
        let le = words[i].to_le_bytes();
        let off = i * 4;
        out[off] = le[0];
        out[off + 1] = le[1];
        out[off + 2] = le[2];
        out[off + 3] = le[3];
        i += 1;
    }
    out
}

#[inline]
fn block_words_from_slice(slice: &[u8]) -> [u32; 16] {
    let mut buf = [0u8; BLOCK_LEN];
    let copy_len = slice.len().min(BLOCK_LEN);
    buf[..copy_len].copy_from_slice(&slice[..copy_len]);
    let mut out = [0u32; 16];
    let mut i = 0usize;
    while i < 16 {
        let off = i * 4;
        out[i] = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        i += 1;
    }
    out
}

#[inline(never)]
fn hash_chunk(key_words: &[u32; 8], chunk_index: u64, chunk: &[u8], is_only_chunk: bool) -> [u32; 8] {
    let mut cv = *key_words;
    let total = chunk.len();
    if total == 0 {
        let zeros = [0u32; 16];
        let mut flags = KEYED_HASH | CHUNK_START | CHUNK_END;
        if is_only_chunk {
            flags |= ROOT;
        }
        return compress(&cv, &zeros, chunk_index, 0, flags);
    }

    let mut off = 0usize;
    let mut first = true;
    while off < total {
        let rem = total - off;
        let take = rem.min(BLOCK_LEN);
        let is_last = off + take == total;
        let mut flags = KEYED_HASH;
        if first {
            flags |= CHUNK_START;
            first = false;
        }
        if is_last {
            flags |= CHUNK_END;
            if is_only_chunk {
                flags |= ROOT;
            }
        }
        let words = block_words_from_slice(&chunk[off..off + take]);
        cv = compress(&cv, &words, chunk_index, take as u32, flags);
        off += take;
    }
    cv
}

#[inline]
fn parent_cv(key_words: &[u32; 8], left: &[u32; 8], right: &[u32; 8], is_root: bool) -> [u32; 8] {
    let mut words = [0u32; 16];
    let mut i = 0usize;
    while i < 8 {
        words[i] = left[i];
        words[i + 8] = right[i];
        i += 1;
    }
    let mut flags = KEYED_HASH | PARENT;
    if is_root {
        flags |= ROOT;
    }
    compress(key_words, &words, 0, BLOCK_LEN as u32, flags)
}

/// Compute BLAKE3-256 keyed hash for any input `<= 4096` bytes with zero heap allocation
/// and strictly `< 512 B` kernel stack usage.
#[inline(never)]
pub fn blake3_keyed_le4k(key: &[u8; 32], input: &[u8]) -> [u8; 32] {
    let key_words = words_from_key(key);
    let len = input.len();
    if len <= CHUNK_LEN {
        let root = hash_chunk(&key_words, 0, input, true);
        return bytes_from_words(&root);
    }

    let c0_end = CHUNK_LEN.min(len);
    let c0 = hash_chunk(&key_words, 0, &input[0..c0_end], false);
    let c1_end = (CHUNK_LEN * 2).min(len);
    let c1 = hash_chunk(&key_words, 1, &input[CHUNK_LEN..c1_end], false);

    if len <= CHUNK_LEN * 2 {
        let root = parent_cv(&key_words, &c0, &c1, true);
        return bytes_from_words(&root);
    }

    let c2_end = (CHUNK_LEN * 3).min(len);
    let c2 = hash_chunk(&key_words, 2, &input[CHUNK_LEN * 2..c2_end], false);

    if len <= CHUNK_LEN * 3 {
        let p01 = parent_cv(&key_words, &c0, &c1, false);
        let root = parent_cv(&key_words, &p01, &c2, true);
        return bytes_from_words(&root);
    }

    let c3_end = (CHUNK_LEN * 4).min(len);
    let c3 = hash_chunk(&key_words, 3, &input[CHUNK_LEN * 3..c3_end], false);
    let p01 = parent_cv(&key_words, &c0, &c1, false);
    let p23 = parent_cv(&key_words, &c2, &c3, false);
    let root = parent_cv(&key_words, &p01, &p23, true);
    bytes_from_words(&root)
}

#[inline(never)]
fn hash_zero_chunk(key_words: &[u32; 8], chunk_index: u64) -> [u32; 8] {
    let zeros = [0u32; 16];
    let mut cv = *key_words;
    let mut bi = 0usize;
    while bi < CHUNK_LEN / BLOCK_LEN {
        let mut flags = KEYED_HASH;
        if bi == 0 {
            flags |= CHUNK_START;
        }
        if bi + 1 == CHUNK_LEN / BLOCK_LEN {
            flags |= CHUNK_END;
        }
        cv = compress(&cv, &zeros, chunk_index, BLOCK_LEN as u32, flags);
        bi += 1;
    }
    cv
}

/// Compute `blake3_keyed_le4k(&VERITY_KEY_LEAF, &[0u8; 4096])` with zero 4 KiB buffer.
#[inline(never)]
pub fn zero_data_leaf_hash() -> [u8; 32] {
    let key_words = words_from_key(&VERITY_KEY_LEAF);
    let c0 = hash_zero_chunk(&key_words, 0);
    let c1 = hash_zero_chunk(&key_words, 1);
    let c2 = hash_zero_chunk(&key_words, 2);
    let c3 = hash_zero_chunk(&key_words, 3);
    let p01 = parent_cv(&key_words, &c0, &c1, false);
    let p23 = parent_cv(&key_words, &c2, &c3, false);
    let root = parent_cv(&key_words, &p01, &p23, true);
    bytes_from_words(&root)
}

/// Compute the self-authenticating 32-byte `root_hash` over the 56-byte `META_ITEM_VERITY_ROOT` header.
#[inline]
pub fn compute_verity_root_hash(header_56: &[u8; VERITY_ROOT_DESC_LEN]) -> [u8; 32] {
    blake3_keyed_le4k(&VERITY_KEY_DESC, header_56)
}

/// Bottom-up 128-way fanout Merkle tree layout for a sealed file of length `data_size`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MerkleGeometry {
    pub levels: u8,
    pub total_hash_blocks: u64,
    pub level_counts: [u64; VERITY_MAX_LEVELS],
    pub level_offsets: [u64; VERITY_MAX_LEVELS],
}

impl MerkleGeometry {
    /// Compute Merkle geometry for `data_size` bytes.
    /// Returns `None` only if `data_size` would exceed `VERITY_MAX_LEVELS` (unreachable under 16 EiB).
    pub fn compute(data_size: u64) -> Option<Self> {
        if data_size <= VERITY_BLOCK_SIZE_U64 {
            return Some(Self {
                levels: 0,
                total_hash_blocks: 0,
                level_counts: [0; VERITY_MAX_LEVELS],
                level_offsets: [0; VERITY_MAX_LEVELS],
            });
        }
        let mut nodes = data_size.div_ceil(VERITY_BLOCK_SIZE_U64);
        let mut levels = 0usize;
        let mut total = 0u64;
        let mut level_counts = [0u64; VERITY_MAX_LEVELS];
        let mut level_offsets = [0u64; VERITY_MAX_LEVELS];

        while nodes > 1 {
            if levels >= VERITY_MAX_LEVELS {
                return None;
            }
            let level_blks = nodes.div_ceil(VERITY_FANOUT);
            level_counts[levels] = level_blks;
            level_offsets[levels] = total;
            total = total.checked_add(level_blks)?;
            nodes = level_blks;
            levels += 1;
        }

        Some(Self {
            levels: levels as u8,
            total_hash_blocks: total,
            level_counts,
            level_offsets,
        })
    }

    /// Logical 4 KiB hash block index holding the pointer to `data_blk_idx` at Merkle `level`.
    /// Level `0` indexes 128 data blocks per hash block; level `L` indexes 128 level `L-1` blocks.
    #[inline]
    pub fn block_and_slot_for_level(&self, data_blk_idx: u64, level: u8) -> Option<(u64, usize)> {
        let lvl = level as usize;
        if lvl >= self.levels as usize {
            return None;
        }
        let mut pos = data_blk_idx;
        let mut cur = 0usize;
        while cur < lvl {
            pos /= VERITY_FANOUT;
            cur += 1;
        }
        let slot = (pos % VERITY_FANOUT) as usize;
        let idx_in_level = pos / VERITY_FANOUT;
        if idx_in_level >= self.level_counts[lvl] {
            return None;
        }
        Some((self.level_offsets[lvl].checked_add(idx_in_level)?, slot))
    }
}
