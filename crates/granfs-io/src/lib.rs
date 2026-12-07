pub mod device;
pub mod slab;

pub use device::{
    BlockDevice, IoError, IoResult, IoTraceEvent, OrderedWriteError, ReadSliceOp, WriteSliceOp,
};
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

        // Batched slice write & read + ordered barrier test
        let mut s1 = dev.alloc_buf(4096);
        let mut s2 = dev.alloc_buf(4096);
        s1.fill(0x11);
        s2.fill(0x22);
        dev.write_batch_slices(&[
            WriteSliceOp {
                offset: 32768,
                src: &s1,
            },
            WriteSliceOp {
                offset: 40960,
                src: &s2,
            },
        ])
        .expect("batch slice write");
        dev.note_data_write();

        let mut r1 = dev.alloc_buf(4096);
        let mut r2 = dev.alloc_buf(4096);
        dev.read_batch_slices(&mut [
            ReadSliceOp {
                offset: 32768,
                dst: &mut r1,
            },
            ReadSliceOp {
                offset: 40960,
                dst: &mut r2,
            },
        ])
        .expect("batch slice read");
        assert_eq!(&r1[..], &s1[..]);
        assert_eq!(&r2[..], &s2[..]);

        dev.start_trace();
        let mut wal_buf = dev.alloc_buf(4096);
        wal_buf.fill(0x99);
        dev.write_ordered_with_barriers(65536, &wal_buf, dev.data_dirty(), true)
            .expect("ordered write with barriers");
        let trace = dev.take_trace();
        assert_eq!(
            trace,
            vec![
                IoTraceEvent::Fdatasync,
                IoTraceEvent::Write {
                    offset: 65536,
                    len: 4096
                },
                IoTraceEvent::Fdatasync,
            ]
        );

        drop(dev);
        let _ = std::fs::remove_file(&path);
    }
}
