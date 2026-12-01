use parking_lot::Mutex;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;

pub const ALIGNMENT: usize = 4096;

/// Size classes for pooled 4 KiB-aligned O_DIRECT buffers.
const SIZE_CLASSES: [usize; 6] = [
    4 * 1024,        // 4 KiB
    16 * 1024,       // 16 KiB
    64 * 1024,       // 64 KiB
    256 * 1024,      // 256 KiB
    1024 * 1024,     // 1 MiB
    2 * 1024 * 1024, // 2 MiB
];

const MAX_POOLED_PER_CLASS: [usize; 6] = [256, 128, 64, 32, 16, 8];

#[inline]
pub const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

#[inline]
pub const fn align_down(val: u64, align: u64) -> u64 {
    val & !(align - 1)
}

struct RawSlab {
    ptr: NonNull<u8>,
    cap: usize,
}

unsafe impl Send for RawSlab {}

impl RawSlab {
    /// Fallible allocation: `None` on size overflow or out-of-memory (never panics/aborts).
    fn try_alloc(cap: usize) -> Option<Self> {
        let cap = cap.max(ALIGNMENT).checked_add(ALIGNMENT - 1)? & !(ALIGNMENT - 1);
        let layout = Layout::from_size_align(cap, ALIGNMENT).ok()?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)?;
        Some(Self { ptr, cap })
    }

    fn alloc(cap: usize) -> Self {
        Self::try_alloc(cap).expect("OOM allocating aligned slab")
    }

    unsafe fn free(self) {
        let layout = Layout::from_size_align(self.cap, ALIGNMENT).expect("valid aligned layout");
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}

/// Lock-free/low-contention slab pool for 4 KiB-aligned O_DIRECT I/O buffers.
pub struct AlignedSlabPool {
    buckets: [Mutex<Vec<RawSlab>>; 6],
}

impl AlignedSlabPool {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            buckets: std::array::from_fn(|_| Mutex::new(Vec::new())),
        })
    }

    #[inline]
    fn class_index(min_size: usize) -> Option<usize> {
        SIZE_CLASSES.iter().position(|&sz| sz >= min_size)
    }

    /// Acquire a 4 KiB-aligned buffer of at least `len` bytes (usable slice length is `len`).
    ///
    /// Panics on out-of-memory; use `try_acquire` for any size that derives from untrusted data.
    pub fn acquire(self: &Arc<Self>, len: usize) -> AlignedBuf {
        self.try_acquire(len).expect("OOM allocating aligned slab")
    }

    /// Fallible `acquire`: `None` if `len` overflows or the allocation fails.
    pub fn try_acquire(self: &Arc<Self>, len: usize) -> Option<AlignedBuf> {
        let needed = len.max(ALIGNMENT).checked_add(ALIGNMENT - 1)? & !(ALIGNMENT - 1);
        if let Some(idx) = Self::class_index(needed) {
            let pooled = {
                let mut bucket = self.buckets[idx].lock();
                bucket.pop()
            };
            let slab = match pooled {
                Some(s) => s,
                None => RawSlab::try_alloc(SIZE_CLASSES[idx])?,
            };
            Some(AlignedBuf {
                ptr: slab.ptr,
                cap: slab.cap,
                len,
                pool: Some(Arc::clone(self)),
            })
        } else {
            let slab = RawSlab::try_alloc(needed)?;
            Some(AlignedBuf {
                ptr: slab.ptr,
                cap: slab.cap,
                len,
                pool: None,
            })
        }
    }

    fn recycle(&self, slab: RawSlab) {
        if let Some(idx) = SIZE_CLASSES.iter().position(|&sz| sz == slab.cap) {
            let mut bucket = self.buckets[idx].lock();
            if bucket.len() < MAX_POOLED_PER_CLASS[idx] {
                bucket.push(slab);
                return;
            }
        }
        unsafe { slab.free() };
    }
}

impl Drop for AlignedSlabPool {
    fn drop(&mut self) {
        for bucket in &self.buckets {
            let mut guard = bucket.lock();
            while let Some(slab) = guard.pop() {
                unsafe { slab.free() };
            }
        }
    }
}

/// Owned 4 KiB-aligned buffer that automatically returns to its `AlignedSlabPool` on drop.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    cap: usize,
    len: usize,
    pool: Option<Arc<AlignedSlabPool>>,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new_unpooled(len: usize) -> Self {
        let slab = RawSlab::alloc(len);
        Self {
            ptr: slab.ptr,
            cap: slab.cap,
            len,
            pool: None,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn set_len(&mut self, new_len: usize) {
        assert!(new_len <= self.cap, "AlignedBuf::set_len exceeds capacity");
        self.len = new_len;
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn zero_tail(&mut self, from: usize, to: usize) {
        let end = to.min(self.cap);
        if from < end {
            unsafe {
                std::ptr::write_bytes(self.ptr.as_ptr().add(from), 0, end - from);
            }
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let slab = RawSlab {
            ptr: self.ptr,
            cap: self.cap,
        };
        if let Some(pool) = self.pool.take() {
            pool.recycle(slab);
        } else {
            unsafe { slab.free() };
        }
    }
}
