use crate::error::{FsError, FsResult};
use crate::format::{BinReader, BinWriter};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Timestamp {
    pub sec: i64,
    pub nsec: u32,
}

impl Timestamp {
    #[inline]
    pub fn now() -> Self {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => Self {
                sec: d.as_secs() as i64,
                nsec: d.subsec_nanos(),
            },
            Err(_) => Self::default(),
        }
    }

    #[inline]
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i64(self.sec);
        w.write_u32(self.nsec);
    }

    #[inline]
    pub fn decode(r: &mut BinReader<'_>) -> FsResult<Self> {
        Ok(Self {
            sec: r.read_i64()?,
            nsec: r.read_u32()?,
        })
    }
}

/// On-disk / in-memory data extent descriptor.
/// Uncompressed extents carry per-4 KiB-block CRC32C checksums enabling O(1) sub-extent splitting
/// (1.0x write amplification on random 4 KiB overwrites) with full bit-rot detection!
/// Compressed extents carry an extent-level checksum over the stored LZ4 payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extent {
    pub logical_offset: u64,
    pub logical_len: u32,
    pub phys_block: u64,
    pub phys_blocks: u32,
    pub stored_len: u32,
    pub compressed: bool,
    pub extent_checksum: u64,
    pub block_crcs: Vec<u32>,
}

impl Extent {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u64(self.logical_offset);
        w.write_u32(self.logical_len);
        w.write_u64(self.phys_block);
        w.write_u32(self.phys_blocks);
        w.write_u32(self.stored_len);
        w.write_u8(u8::from(self.compressed));
        w.write_u64(self.extent_checksum);
        w.write_u32(self.block_crcs.len() as u32);
        for &c in &self.block_crcs {
            w.write_u32(c);
        }
    }

    pub fn decode(r: &mut BinReader<'_>) -> FsResult<Self> {
        let logical_offset = r.read_u64()?;
        let logical_len = r.read_u32()?;
        let phys_block = r.read_u64()?;
        let phys_blocks = r.read_u32()?;
        let stored_len = r.read_u32()?;
        let compressed = r.read_u8()? != 0;
        let extent_checksum = r.read_u64()?;
        let crc_count = r.read_u32()? as usize;
        let mut block_crcs = Vec::with_capacity(r.bounded_capacity(crc_count, 4));
        for _ in 0..crc_count {
            block_crcs.push(r.read_u32()?);
        }
        Ok(Self {
            logical_offset,
            logical_len,
            phys_block,
            phys_blocks,
            stored_len,
            compressed,
            extent_checksum,
            block_crcs,
        })
    }
}

/// O(1) lookup, O(1) insert/remove directory table with stable POSIX `readdir` slot offsets.
#[derive(Clone, Debug, Default)]
pub struct FastDir {
    slots: Vec<Option<(Box<[u8]>, u64)>>,
    index: FxHashMap<Box<[u8]>, usize>,
    free_slots: Vec<usize>,
}

impl FastDir {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    pub fn get(&self, name: &[u8]) -> Option<u64> {
        let &slot = self.index.get(name)?;
        self.slots[slot].as_ref().map(|(_, ino)| *ino)
    }

    pub fn insert(&mut self, name: &[u8], ino: u64) -> Option<u64> {
        if let Some(&slot) = self.index.get(name) {
            let prev = self.slots[slot].as_mut().map(|(_, old)| {
                let o = *old;
                *old = ino;
                o
            });
            return prev;
        }
        let boxed: Box<[u8]> = name.into();
        let slot = if let Some(s) = self.free_slots.pop() {
            self.slots[s] = Some((boxed.clone(), ino));
            s
        } else {
            let s = self.slots.len();
            self.slots.push(Some((boxed.clone(), ino)));
            s
        };
        self.index.insert(boxed, slot);
        None
    }

    pub fn remove(&mut self, name: &[u8]) -> Option<u64> {
        let slot = self.index.remove(name)?;
        let removed = self.slots[slot].take().map(|(_, ino)| ino);
        self.free_slots.push(slot);
        removed
    }

    /// Iterate directory entries starting from `slot_offset`, yielding `(next_offset, name, ino)`.
    /// Offset 0 = `.`, offset 1 = `..`, offset >= 2 maps directly to `slots[offset - 2]`.
    pub fn iter_from(&self, slot_offset: usize) -> impl Iterator<Item = (u64, &[u8], u64)> {
        let start = slot_offset.min(self.slots.len());
        self.slots[start..]
            .iter()
            .enumerate()
            .filter_map(move |(rel_idx, entry)| {
                let (name, ino) = entry.as_ref()?;
                let next_off = (start + rel_idx + 1 + 2) as u64;
                Some((next_off, name.as_ref(), *ino))
            })
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], u64)> {
        self.slots
            .iter()
            .filter_map(|e| e.as_ref().map(|(n, ino)| (n.as_ref(), *ino)))
    }

    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u32(self.index.len() as u32);
        for (name, ino) in self.iter() {
            w.write_len_prefixed(name);
            w.write_u64(ino);
        }
    }

    pub fn decode(r: &mut BinReader<'_>) -> FsResult<Self> {
        let count = r.read_u32()? as usize;
        let cap = r.bounded_capacity(count, 12); // >= 4 (name len) + 8 (ino) bytes per entry
        let mut dir = Self {
            slots: Vec::with_capacity(cap),
            index: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            free_slots: Vec::new(),
        };
        for _ in 0..count {
            let name = r.read_len_prefixed()?;
            let ino = r.read_u64()?;
            dir.insert(name, ino);
        }
        Ok(dir)
    }
}

#[derive(Clone, Debug)]
pub enum FileContent {
    Inline(Vec<u8>),
    Extents(BTreeMap<u64, Extent>),
}

impl FileContent {
    pub fn is_inline(&self) -> bool {
        matches!(self, Self::Inline(_))
    }

    pub fn physical_blocks(&self) -> u64 {
        match self {
            Self::Inline(_) => 0,
            Self::Extents(map) => map.values().map(|e| e.phys_blocks as u64).sum(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum InodeKind {
    Regular(FileContent),
    Directory(FastDir),
    Symlink(Vec<u8>),
    Special, // FIFO, char/block device, socket
}

#[derive(Clone, Debug)]
pub struct Inode {
    pub ino: u64,
    pub generation: u64,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub rdev: u32,
    pub nlink: u32,
    pub size: u64,
    pub atime: Timestamp,
    pub mtime: Timestamp,
    pub ctime: Timestamp,
    pub btime: Timestamp,
    #[allow(clippy::type_complexity)]
    pub xattrs: Option<Box<FxHashMap<Box<[u8]>, Box<[u8]>>>>,
    /// In-memory only (never serialized): set under the inode lock when the inode has been
    /// destroyed and its extents handed back. Any operation that would attach new extents to it
    /// must notice this under the same lock and roll back instead of leaking them.
    pub reclaimed: bool,
    /// In-memory only (never serialized): bumped whenever `kind`'s `FileContent` changes,
    /// allowing `read_into` to detect concurrent CoW overwrites/truncates without cloning `Extent`s.
    pub extent_gen: u64,
    pub kind: InodeKind,
}

impl Inode {
    pub fn new_dir(
        ino: u64,
        parent_ino: u64,
        mode: u32,
        uid: u32,
        gid: u32,
        generation: u64,
    ) -> Self {
        let now = Timestamp::now();
        let _ = parent_ino;
        Self {
            ino,
            generation,
            mode: libc::S_IFDIR | (mode & 0o7777),
            uid,
            gid,
            rdev: 0,
            nlink: 2,
            size: 0,
            atime: now,
            mtime: now,
            ctime: now,
            btime: now,
            xattrs: None,
            reclaimed: false,
            extent_gen: 0,
            kind: InodeKind::Directory(FastDir::new()),
        }
    }

    pub fn new_regular(ino: u64, mode: u32, uid: u32, gid: u32, generation: u64) -> Self {
        let now = Timestamp::now();
        Self {
            ino,
            generation,
            mode: libc::S_IFREG | (mode & 0o7777),
            uid,
            gid,
            rdev: 0,
            nlink: 1,
            size: 0,
            atime: now,
            mtime: now,
            ctime: now,
            btime: now,
            xattrs: None,
            reclaimed: false,
            extent_gen: 0,
            kind: InodeKind::Regular(FileContent::Inline(Vec::new())),
        }
    }

    pub fn new_symlink(ino: u64, target: Vec<u8>, uid: u32, gid: u32, generation: u64) -> Self {
        let now = Timestamp::now();
        let len = target.len() as u64;
        Self {
            ino,
            generation,
            mode: libc::S_IFLNK | 0o777,
            uid,
            gid,
            rdev: 0,
            nlink: 1,
            size: len,
            atime: now,
            mtime: now,
            ctime: now,
            btime: now,
            xattrs: None,
            reclaimed: false,
            extent_gen: 0,
            kind: InodeKind::Symlink(target),
        }
    }

    pub fn new_special(
        ino: u64,
        mode: u32,
        rdev: u32,
        uid: u32,
        gid: u32,
        generation: u64,
    ) -> Self {
        let now = Timestamp::now();
        Self {
            ino,
            generation,
            mode,
            uid,
            gid,
            rdev,
            nlink: 1,
            size: 0,
            atime: now,
            mtime: now,
            ctime: now,
            btime: now,
            xattrs: None,
            reclaimed: false,
            extent_gen: 0,
            kind: InodeKind::Special,
        }
    }

    #[inline]
    pub fn is_dir(&self) -> bool {
        matches!(self.kind, InodeKind::Directory(_))
    }

    #[inline]
    pub fn is_reg(&self) -> bool {
        matches!(self.kind, InodeKind::Regular(_))
    }

    /// 512-byte blocks reported to `stat(2)` (`st_blocks`).
    #[inline]
    pub fn stat_blocks(&self) -> u64 {
        match &self.kind {
            InodeKind::Regular(FileContent::Inline(v)) => {
                if v.is_empty() {
                    0
                } else {
                    v.len().div_ceil(512) as u64
                }
            }
            InodeKind::Regular(FileContent::Extents(_)) => match &self.kind {
                InodeKind::Regular(fc) => fc.physical_blocks() * 8,
                _ => 0,
            },
            _ => 0,
        }
    }

    /// Dirent `d_type` value for `readdir`/`readdirplus`.
    #[inline]
    pub fn dirent_type(&self) -> u32 {
        match self.mode & libc::S_IFMT {
            libc::S_IFREG => libc::DT_REG as u32,
            libc::S_IFDIR => libc::DT_DIR as u32,
            libc::S_IFLNK => libc::DT_LNK as u32,
            libc::S_IFIFO => libc::DT_FIFO as u32,
            libc::S_IFCHR => libc::DT_CHR as u32,
            libc::S_IFBLK => libc::DT_BLK as u32,
            libc::S_IFSOCK => libc::DT_SOCK as u32,
            _ => libc::DT_UNKNOWN as u32,
        }
    }

    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u64(self.ino);
        w.write_u64(self.generation);
        w.write_u32(self.mode);
        w.write_u32(self.uid);
        w.write_u32(self.gid);
        w.write_u32(self.rdev);
        w.write_u32(self.nlink);
        w.write_u64(self.size);
        self.atime.encode(w);
        self.mtime.encode(w);
        self.ctime.encode(w);
        self.btime.encode(w);

        if let Some(xattrs) = &self.xattrs {
            w.write_u32(xattrs.len() as u32);
            for (k, v) in xattrs.iter() {
                w.write_len_prefixed(k);
                w.write_len_prefixed(v);
            }
        } else {
            w.write_u32(0);
        }

        match &self.kind {
            InodeKind::Regular(FileContent::Inline(data)) => {
                w.write_u8(1);
                w.write_len_prefixed(data);
            }
            InodeKind::Regular(FileContent::Extents(map)) => {
                w.write_u8(2);
                w.write_u32(map.len() as u32);
                for ext in map.values() {
                    ext.encode(w);
                }
            }
            InodeKind::Directory(dir) => {
                w.write_u8(3);
                dir.encode(w);
            }
            InodeKind::Symlink(target) => {
                w.write_u8(4);
                w.write_len_prefixed(target);
            }
            InodeKind::Special => {
                w.write_u8(5);
            }
        }
    }

    pub fn decode(r: &mut BinReader<'_>) -> FsResult<Self> {
        let ino = r.read_u64()?;
        let generation = r.read_u64()?;
        let mode = r.read_u32()?;
        let uid = r.read_u32()?;
        let gid = r.read_u32()?;
        let rdev = r.read_u32()?;
        let nlink = r.read_u32()?;
        let size = r.read_u64()?;
        let atime = Timestamp::decode(r)?;
        let mtime = Timestamp::decode(r)?;
        let ctime = Timestamp::decode(r)?;
        let btime = Timestamp::decode(r)?;

        let xattr_count = r.read_u32()? as usize;
        let xattrs = if xattr_count > 0 {
            let mut map = FxHashMap::with_capacity_and_hasher(
                r.bounded_capacity(xattr_count, 8),
                Default::default(),
            );
            for _ in 0..xattr_count {
                let k: Box<[u8]> = r.read_len_prefixed()?.into();
                let v: Box<[u8]> = r.read_len_prefixed()?.into();
                map.insert(k, v);
            }
            Some(Box::new(map))
        } else {
            None
        };

        let kind_tag = r.read_u8()?;
        let kind = match kind_tag {
            1 => InodeKind::Regular(FileContent::Inline(r.read_len_prefixed()?.to_vec())),
            2 => {
                let ext_count = r.read_u32()? as usize;
                let mut map = BTreeMap::new();
                for _ in 0..ext_count {
                    let ext = Extent::decode(r)?;
                    map.insert(ext.logical_offset, ext);
                }
                InodeKind::Regular(FileContent::Extents(map))
            }
            3 => InodeKind::Directory(FastDir::decode(r)?),
            4 => InodeKind::Symlink(r.read_len_prefixed()?.to_vec()),
            5 => InodeKind::Special,
            _ => {
                return Err(FsError::Corrupt(format!(
                    "unknown inode kind tag {kind_tag}"
                )));
            }
        };

        Ok(Self {
            ino,
            generation,
            mode,
            uid,
            gid,
            rdev,
            nlink,
            size,
            atime,
            mtime,
            ctime,
            btime,
            xattrs,
            reclaimed: false,
            extent_gen: 0,
            kind,
        })
    }
}

/// Immutable point-in-time CoW snapshot of the filesystem metadata.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub id: u64,
    pub name: String,
    pub created_at: Timestamp,
    pub root_ino: u64,
    pub inodes: FxHashMap<u64, Inode>,
}

impl Snapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u64(self.id);
        w.write_len_prefixed(self.name.as_bytes());
        self.created_at.encode(w);
        w.write_u64(self.root_ino);
        w.write_u32(self.inodes.len() as u32);
        for inode in self.inodes.values() {
            inode.encode(w);
        }
    }

    pub fn decode(r: &mut BinReader<'_>) -> FsResult<Self> {
        let id = r.read_u64()?;
        let name = String::from_utf8_lossy(r.read_len_prefixed()?).into_owned();
        let created_at = Timestamp::decode(r)?;
        let root_ino = r.read_u64()?;
        let count = r.read_u32()? as usize;
        let mut inodes = FxHashMap::with_capacity_and_hasher(
            r.bounded_capacity(count, crate::format::MIN_ENCODED_INODE_BYTES),
            Default::default(),
        );
        for _ in 0..count {
            let inode = Inode::decode(r)?;
            inodes.insert(inode.ino, inode);
        }
        Ok(Self {
            id,
            name,
            created_at,
            root_ino,
            inodes,
        })
    }
}

/// Lightweight attribute snapshot returned across FUSE/API boundaries.
#[derive(Clone, Copy, Debug)]
pub struct FileAttr {
    pub ino: u64,
    pub generation: u64,
    pub size: u64,
    pub blocks: u64,
    pub atime: Timestamp,
    pub mtime: Timestamp,
    pub ctime: Timestamp,
    pub btime: Timestamp,
    pub mode: u32,
    pub nlink: u32,
    pub uid: u32,
    pub gid: u32,
    pub rdev: u32,
    pub blksize: u32,
}

impl FileAttr {
    #[inline]
    pub fn from_inode(inode: &Inode) -> Self {
        Self {
            ino: inode.ino,
            generation: inode.generation,
            size: inode.size,
            blocks: inode.stat_blocks(),
            atime: inode.atime,
            mtime: inode.mtime,
            ctime: inode.ctime,
            btime: inode.btime,
            mode: inode.mode,
            nlink: inode.nlink,
            uid: inode.uid,
            gid: inode.gid,
            rdev: inode.rdev,
            blksize: crate::format::BLOCK_SIZE,
        }
    }
}
