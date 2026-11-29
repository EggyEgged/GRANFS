use granfs_io::IoError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FsError {
    #[error("no such file or directory")]
    NotFound,
    #[error("file exists")]
    AlreadyExists,
    #[error("not a directory")]
    NotDir,
    #[error("is a directory")]
    IsDir,
    #[error("directory not empty")]
    NotEmpty,
    #[error("no space left on device")]
    NoSpace,
    #[error("invalid argument: {0}")]
    InvalidArg(&'static str),
    #[error("permission denied")]
    PermissionDenied,
    #[error("read-only filesystem or snapshot")]
    ReadOnly,
    #[error("name too long")]
    NameTooLong,
    #[error("no data available")]
    NoData,
    #[error("result too large")]
    Range,
    #[error("cross-device link")]
    CrossDevice,
    #[error("operation not supported")]
    NotSupported,
    #[error("no such device or address")]
    NoSuchDeviceOrAddr,
    #[error("corrupted data or checksum mismatch: {0}")]
    Corrupt(String),
    #[error("block I/O error: {0}")]
    Io(#[from] IoError),
}

pub type FsResult<T> = Result<T, FsError>;

impl FsError {
    /// Convert to a positive Linux errno code.
    #[inline]
    pub fn to_errno(&self) -> i32 {
        match self {
            FsError::NotFound => libc::ENOENT,
            FsError::AlreadyExists => libc::EEXIST,
            FsError::NotDir => libc::ENOTDIR,
            FsError::IsDir => libc::EISDIR,
            FsError::NotEmpty => libc::ENOTEMPTY,
            FsError::NoSpace => libc::ENOSPC,
            FsError::InvalidArg(_) => libc::EINVAL,
            FsError::PermissionDenied => libc::EACCES,
            FsError::ReadOnly => libc::EROFS,
            FsError::NameTooLong => libc::ENAMETOOLONG,
            FsError::NoData => libc::ENODATA,
            FsError::Range => libc::ERANGE,
            FsError::CrossDevice => libc::EXDEV,
            FsError::NotSupported => libc::EOPNOTSUPP,
            FsError::NoSuchDeviceOrAddr => libc::ENXIO,
            FsError::Corrupt(_) => libc::EIO,
            FsError::Io(e) => match e {
                IoError::Os(os) => os.raw_os_error().unwrap_or(libc::EIO),
                _ => libc::EIO,
            },
        }
    }
}
