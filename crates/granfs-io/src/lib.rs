pub mod device;
pub mod slab;

pub use device::{BlockDevice, IoError, IoResult};
pub use slab::{ALIGNMENT, AlignedBuf, AlignedSlabPool, align_down, align_up};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aligned_io_and_batch() {
        let path = std::env::temp_dir().join(format!("granfs_io_test_{}.img", std::process::id()));
        let dev = BlockDevice::create_image(&path, 4 * 1024 * 1024, true).expect("create image");

        let mut wbuf = dev.alloc_buf(8192);
        for (i, b) in wbuf.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) ^ 0xA5) as u8;
        }
        dev.write_aligned(4096, &wbuf).expect("write aligned");
        dev.fdatasync().expect("fdatasync");

        let mut rbuf = dev.alloc_buf(8192);
        dev.read_aligned(4096, &mut rbuf).expect("read aligned");
        assert_eq!(&*wbuf, &*rbuf);

        // Unaligned read-modify-write test
        let payload = b"GRANFS Granola Filesystem unaligned test payload!";
        dev.write_all_at(16384 + 137, payload)
            .expect("unaligned write");
        let mut read_back = vec![0u8; payload.len()];
        dev.read_exact_at(16384 + 137, &mut read_back)
            .expect("unaligned read");
        assert_eq!(&read_back, payload);

        // Batched io_uring read test
        let mut b1 = dev.alloc_buf(4096);
        let mut b2 = dev.alloc_buf(4096);
        let mut ops = [(4096u64, &mut b1), (8192u64, &mut b2)];
        dev.read_batch_aligned(&mut ops).expect("batch read");
        assert_eq!(&b1[..], &wbuf[..4096]);
        assert_eq!(&b2[..], &wbuf[4096..8192]);

        drop(dev);
        let _ = std::fs::remove_file(&path);
    }
}
