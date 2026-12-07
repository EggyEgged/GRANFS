use std::ffi::CString;
use std::io;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug)]
pub struct MountConfig {
    pub fs_name: String,
    pub allow_other: bool,
    pub default_permissions: bool,
    pub max_read: u32,
}

impl Default for MountConfig {
    fn default() -> Self {
        Self {
            fs_name: "granfs".to_string(),
            allow_other: true,
            default_permissions: true,
            max_read: 1024 * 1024,
        }
    }
}

pub struct FuseMount {
    pub dev_fd: RawFd,
    pub mountpoint: PathBuf,
    used_direct_mount: bool,
}

impl FuseMount {
    /// Mount GRANFS onto `mountpoint`.
    /// When running as root / CAP_SYS_ADMIN, uses Linux `mount(2)` directly (zero external helper!).
    /// Otherwise falls back cleanly to `fusermount3` via UNIX socketpair SCM_RIGHTS.
    pub fn mount(mountpoint: impl AsRef<Path>, cfg: &MountConfig) -> io::Result<Self> {
        let mountpoint = mountpoint.as_ref().to_path_buf();
        if unsafe { libc::geteuid() } == 0 {
            Self::mount_direct(mountpoint, cfg)
        } else {
            Self::mount_via_fusermount(mountpoint, cfg)
        }
    }

    fn mount_direct(mountpoint: PathBuf, cfg: &MountConfig) -> io::Result<Self> {
        let dev_path = CString::new("/dev/fuse").unwrap();
        let dev_fd = unsafe { libc::open(dev_path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if dev_fd < 0 {
            return Err(io::Error::last_os_error());
        }

        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let c_mp = CString::new(mountpoint.as_os_str().as_encoded_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in mountpoint"))?;
        if unsafe { libc::stat(c_mp.as_ptr(), &mut st) } < 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(dev_fd) };
            return Err(err);
        }

        let uid = unsafe { libc::getuid() };
        let gid = unsafe { libc::getgid() };
        let mut opts = format!(
            "fd={},rootmode={:o},user_id={},group_id={},max_read={}",
            dev_fd,
            st.st_mode & libc::S_IFMT,
            uid,
            gid,
            cfg.max_read
        );
        if cfg.allow_other {
            opts.push_str(",allow_other");
        }
        if cfg.default_permissions {
            opts.push_str(",default_permissions");
        }

        let c_source = CString::new(cfg.fs_name.as_str()).unwrap();
        let c_fstype = CString::new("fuse.granfs").unwrap();
        let c_opts = CString::new(opts).unwrap();

        let rc = unsafe {
            libc::mount(
                c_source.as_ptr(),
                c_mp.as_ptr(),
                c_fstype.as_ptr(),
                (libc::MS_NOSUID | libc::MS_NODEV) as libc::c_ulong,
                c_opts.as_ptr() as *const libc::c_void,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(dev_fd) };
            return Err(err);
        }

        Ok(Self {
            dev_fd,
            mountpoint,
            used_direct_mount: true,
        })
    }

    fn mount_via_fusermount(mountpoint: PathBuf, cfg: &MountConfig) -> io::Result<Self> {
        let mut fds = [0i32; 2];
        if unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }

        let mut opts = format!(
            "fsname={},subtype=granfs,max_read={}",
            cfg.fs_name, cfg.max_read
        );
        if cfg.default_permissions {
            opts.push_str(",default_permissions");
        }

        let helper = if Path::new("/usr/bin/fusermount3").exists() {
            "fusermount3"
        } else {
            "fusermount"
        };

        let status = Command::new(helper)
            .arg("-o")
            .arg(&opts)
            .arg("--")
            .arg(&mountpoint)
            .env("_FUSE_COMMFD", fds[1].to_string())
            .status()?;

        unsafe { libc::close(fds[1]) };
        if !status.success() {
            unsafe { libc::close(fds[0]) };
            return Err(io::Error::other(format!("{helper} exited with {status}")));
        }

        let dev_fd = recv_fd(fds[0]);
        unsafe { libc::close(fds[0]) };
        let dev_fd = dev_fd?;

        Ok(Self {
            dev_fd,
            mountpoint,
            used_direct_mount: false,
        })
    }

    pub fn unmount(&self) {
        if self.used_direct_mount {
            if let Ok(c_mp) = CString::new(self.mountpoint.as_os_str().as_encoded_bytes()) {
                unsafe {
                    if libc::umount2(c_mp.as_ptr(), 0) < 0 {
                        libc::umount2(c_mp.as_ptr(), libc::MNT_DETACH);
                    }
                }
            }
        } else {
            let helper = if Path::new("/usr/bin/fusermount3").exists() {
                "fusermount3"
            } else {
                "fusermount"
            };
            let _ = Command::new(helper)
                .arg("-u")
                .arg(&self.mountpoint)
                .status();
        }
    }
}

impl Drop for FuseMount {
    fn drop(&mut self) {
        self.unmount();
        unsafe {
            libc::close(self.dev_fd);
        }
    }
}

fn recv_fd(sock: RawFd) -> io::Result<RawFd> {
    let mut buf = [0u8; 1];
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr() as *mut libc::c_void,
        iov_len: buf.len(),
    };
    let mut cmsg_space = [0u8; 64];
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_space.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = cmsg_space.len();

    let n = unsafe { libc::recvmsg(sock, &mut msg, 0) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }

    let cmsg = unsafe { libc::CMSG_FIRSTHDR(&msg) };
    if cmsg.is_null() {
        return Err(io::Error::other("fusermount did not send /dev/fuse fd"));
    }
    let fd_ptr = unsafe { libc::CMSG_DATA(cmsg) as *const RawFd };
    Ok(unsafe { std::ptr::read_unaligned(fd_ptr) })
}
