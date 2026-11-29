use crate::error::{FsError, FsResult};
use crate::format::{BLOCK_SIZE_USIZE, CompressionMode};
use granfs_io::align_up;

/// Try compressing an extent according to `CompressionMode`.
/// Returns `Some(compressed_bytes)` ONLY if compression actually saves at least 1 whole 4 KiB disk block!
/// Otherwise returns `None` so the caller writes the raw uncompressed payload with zero decompression penalty.
pub fn maybe_compress_extent(mode: CompressionMode, raw: &[u8]) -> Option<Vec<u8>> {
    match mode {
        CompressionMode::Off => None,
        CompressionMode::AdaptiveLz4 => {
            if raw.len() < BLOCK_SIZE_USIZE * 2 {
                return None;
            }
            // Fast 4 KiB entropy/compressibility probe on larger chunks to skip random/encrypted data immediately.
            if raw.len() >= 16 * 1024 {
                let probe = lz4_flex::block::compress(&raw[..4096]);
                if probe.len() > 3584 {
                    return None;
                }
            }
            let comp = lz4_flex::block::compress(raw);
            let raw_phys = align_up(raw.len(), BLOCK_SIZE_USIZE);
            let comp_phys = align_up(comp.len(), BLOCK_SIZE_USIZE);
            if comp_phys < raw_phys {
                Some(comp)
            } else {
                None
            }
        }
        CompressionMode::AlwaysLz4 => {
            if raw.len() < BLOCK_SIZE_USIZE * 2 {
                return None;
            }
            let comp = lz4_flex::block::compress(raw);
            let raw_phys = align_up(raw.len(), BLOCK_SIZE_USIZE);
            let comp_phys = align_up(comp.len(), BLOCK_SIZE_USIZE);
            if comp_phys < raw_phys {
                Some(comp)
            } else {
                None
            }
        }
    }
}

/// Decompress an LZ4-compressed extent payload into exact `expected_len` uncompressed bytes.
pub fn decompress_extent(compressed: &[u8], expected_len: usize) -> FsResult<Vec<u8>> {
    lz4_flex::block::decompress(compressed, expected_len)
        .map_err(|e| FsError::Corrupt(format!("LZ4 decompression failed: {e}")))
}
