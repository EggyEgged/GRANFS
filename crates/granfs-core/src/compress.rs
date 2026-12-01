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
///
/// `expected_len` is the extent's logical length (callers validate it against `MAX_RAW_EXTENT`
/// first), so the output allocation is bounded and a "decompression bomb" cannot exceed it; a
/// payload that decodes to any other length is corrupt.
pub fn decompress_extent(compressed: &[u8], expected_len: usize) -> FsResult<Vec<u8>> {
    let out = lz4_flex::block::decompress(compressed, expected_len)
        .map_err(|e| FsError::Corrupt(format!("LZ4 decompression failed: {e}")))?;
    if out.len() != expected_len {
        return Err(FsError::Corrupt(format!(
            "LZ4 extent decoded to {} bytes, expected {expected_len}",
            out.len()
        )));
    }
    Ok(out)
}

thread_local! {
    static TL_DECOMP_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Decompress an LZ4-compressed extent payload into a reusable thread-local buffer and pass the
/// exact `expected_len` slice to `f`, eliminating per-read heap allocations on compressed extents.
pub fn with_decompressed_extent<R>(
    compressed: &[u8],
    expected_len: usize,
    f: impl FnOnce(&[u8]) -> FsResult<R>,
) -> FsResult<R> {
    TL_DECOMP_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < expected_len {
            buf.resize(expected_len, 0);
        }
        let n = lz4_flex::block::decompress_into(compressed, &mut buf[..expected_len])
            .map_err(|e| FsError::Corrupt(format!("LZ4 decompression failed: {e}")))?;
        if n != expected_len {
            return Err(FsError::Corrupt(format!(
                "LZ4 extent decoded to {n} bytes, expected {expected_len}"
            )));
        }
        f(&buf[..expected_len])
    })
}
