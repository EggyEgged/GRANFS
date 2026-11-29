use crate::format::ChecksumMode;

/// Compute hardware-accelerated CRC32C (SSE4.2) or BLAKE3-64 integrity checksum.
#[inline]
pub fn compute_checksum(mode: ChecksumMode, data: &[u8]) -> u64 {
    match mode {
        ChecksumMode::Crc32c => crc32c::crc32c(data) as u64,
        ChecksumMode::Blake3 => {
            let hash = blake3::hash(data);
            u64::from_le_bytes(hash.as_bytes()[..8].try_into().unwrap())
        }
    }
}

/// Fast 32-bit block checksum (always SSE4.2 hardware CRC32C for sub-extent 4 KiB blocks).
#[inline]
pub fn block_crc32c(block: &[u8]) -> u32 {
    crc32c::crc32c(block)
}

#[inline]
pub fn verify_checksum(mode: ChecksumMode, data: &[u8], expected: u64) -> bool {
    compute_checksum(mode, data) == expected
}
