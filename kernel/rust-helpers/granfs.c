// SPDX-License-Identifier: GPL-2.0
/*
 * Minimal C inline/macro wrappers for the in-kernel Rust GRANFS (Granola Filesystem).
 * All filesystem logic, metadata, allocator, WAL, CoW reflinks, and snapshots live in Rust (fs/granfs/).
 */

#include <linux/bio.h>
#include <linux/blkdev.h>
#include <linux/capability.h>
#include <linux/completion.h>
#include <linux/crc32.h>
#include <linux/cred.h>
#include <linux/dcache.h>
#include <linux/err.h>
#include <linux/falloc.h>
#include <linux/file.h>
#include <linux/fileattr.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <linux/fs_context.h>
#include <linux/highmem.h>
#include <linux/iomap.h>
#include <linux/jiffies.h>
#include <linux/lockdep_types.h>
#include <linux/lz4.h>
#include <linux/mm.h>
#include <linux/mount.h>
#include <linux/namei.h>
#include <linux/pagemap.h>
#include <linux/posix_acl.h>
#include <linux/posix_acl_xattr.h>
#include <linux/rwsem.h>
#include <linux/sched/mm.h>
#include <linux/security.h>
#include <linux/shrinker.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/splice.h>
#include <linux/statfs.h>
#include <linux/uaccess.h>
#include <linux/uio.h>
#include <linux/vmalloc.h>
#include <linux/workqueue.h>
#include <linux/xattr.h>

/* ---- Error pointer helpers ---- */
void *rust_helper_granfs_err_ptr(long err)
{
	return ERR_PTR(err);
}

bool rust_helper_granfs_is_err(const void *ptr)
{
	return IS_ERR(ptr);
}

long rust_helper_granfs_ptr_err(const void *ptr)
{
	return PTR_ERR(ptr);
}

/* ---- Inode & VFS inline helpers ---- */
loff_t rust_helper_granfs_i_size_read(const struct inode *inode)
{
	return i_size_read(inode);
}

void rust_helper_granfs_i_size_write(struct inode *inode, loff_t size)
{
	i_size_write(inode, size);
}

void rust_helper_granfs_set_nlink(struct inode *inode, unsigned int nlink)
{
	if (nlink == 0 && S_ISDIR(inode->i_mode)) {
		clear_nlink(inode);
		inode->i_flags |= S_DEAD;
	} else {
		set_nlink(inode, nlink);
	}
}

void rust_helper_granfs_inc_nlink(struct inode *inode)
{
	inc_nlink(inode);
}

void rust_helper_granfs_drop_nlink(struct inode *inode)
{
	drop_nlink(inode);
}

void rust_helper_granfs_clear_nlink(struct inode *inode)
{
	clear_nlink(inode);
}

void rust_helper_granfs_inode_lock(struct inode *inode)
{
	inode_lock(inode);
}

void rust_helper_granfs_inode_unlock(struct inode *inode)
{
	inode_unlock(inode);
}

void rust_helper_granfs_inode_lock_shared(struct inode *inode)
{
	inode_lock_shared(inode);
}

void rust_helper_granfs_inode_unlock_shared(struct inode *inode)
{
	inode_unlock_shared(inode);
}

bool rust_helper_granfs_inode_trylock_shared(struct inode *inode)
{
	return inode_trylock_shared(inode) != 0;
}

void rust_helper_granfs_lock_two_nondirectories(struct inode *inode1, struct inode *inode2)
{
	lock_two_nondirectories(inode1, inode2);
}

bool rust_helper_granfs_trylock_two_nondirectories(struct inode *inode1, struct inode *inode2)
{
	if (!inode1 || !inode2)
		return false;
	if (inode1 == inode2)
		return inode_trylock(inode1) != 0;
	if (inode1 > inode2)
		swap(inode1, inode2);
	if (!inode_trylock(inode1))
		return false;
	if (!inode_trylock(inode2)) {
		inode_unlock(inode1);
		return false;
	}
	return true;
}

void rust_helper_granfs_unlock_two_nondirectories(struct inode *inode1, struct inode *inode2)
{
	unlock_two_nondirectories(inode1, inode2);
}

void rust_helper_granfs_inode_dio_wait(struct inode *inode)
{
	inode_dio_wait(inode);
}

void rust_helper_granfs_inode_init_owner(struct mnt_idmap *idmap,
					 struct inode *inode,
					 const struct inode *dir,
					 umode_t mode)
{
	inode_init_owner(idmap, inode, dir, mode);
}

void rust_helper_granfs_inode_init_ts(struct inode *inode)
{
	simple_inode_init_ts(inode);
}

void rust_helper_granfs_inode_touch_ctime(struct inode *inode)
{
	inode_set_ctime_current(inode);
}

void rust_helper_granfs_inode_touch_mtime_ctime(struct inode *inode)
{
	struct timespec64 now = inode_set_ctime_current(inode);
	inode_set_mtime_to_ts(inode, now);
}

void rust_helper_granfs_inode_set_uid_gid(struct inode *inode, u32 uid, u32 gid)
{
	inode->i_uid = make_kuid(&init_user_ns, uid);
	inode->i_gid = make_kgid(&init_user_ns, gid);
}

u32 rust_helper_granfs_inode_uid(const struct inode *inode)
{
	return from_kuid(&init_user_ns, inode->i_uid);
}

u32 rust_helper_granfs_inode_gid(const struct inode *inode)
{
	return from_kgid(&init_user_ns, inode->i_gid);
}

u32 rust_helper_granfs_current_uid(void)
{
	return from_kuid(&init_user_ns, current_fsuid());
}

u32 rust_helper_granfs_current_gid(void)
{
	return from_kgid(&init_user_ns, current_fsgid());
}

void rust_helper_granfs_inode_set_times(struct inode *inode,
					s64 a_sec, u32 a_nsec,
					s64 m_sec, u32 m_nsec,
					s64 c_sec, u32 c_nsec)
{
	inode_set_atime(inode, a_sec, a_nsec);
	inode_set_mtime(inode, m_sec, m_nsec);
	inode_set_ctime(inode, c_sec, c_nsec);
}

void rust_helper_granfs_inode_get_mtime(const struct inode *inode, s64 *sec, u32 *nsec)
{
	struct timespec64 ts = inode_get_mtime(inode);
	*sec = ts.tv_sec;
	*nsec = ts.tv_nsec;
}

void rust_helper_granfs_inode_get_atime(const struct inode *inode, s64 *sec, u32 *nsec)
{
	struct timespec64 ts = inode_get_atime(inode);
	*sec = ts.tv_sec;
	*nsec = ts.tv_nsec;
}

void rust_helper_granfs_inode_get_ctime(const struct inode *inode, s64 *sec, u32 *nsec)
{
	struct timespec64 ts = inode_get_ctime(inode);
	*sec = ts.tv_sec;
	*nsec = ts.tv_nsec;
}

void rust_helper_granfs_now_ts(s64 *sec, u32 *nsec)
{
	struct timespec64 ts;
	ktime_get_real_ts64(&ts);
	*sec = ts.tv_sec;
	*nsec = ts.tv_nsec;
}

/* ---- Dentry & Directory helpers ---- */
struct inode *rust_helper_granfs_d_inode(const struct dentry *dentry)
{
	return d_inode(dentry);
}

struct inode *rust_helper_granfs_file_inode(const struct file *file)
{
	return file_inode(file);
}

bool rust_helper_granfs_dir_emit(struct dir_context *ctx, const char *name,
				 int namelen, u64 ino, unsigned int type)
{
	return dir_emit(ctx, name, namelen, ino, type);
}

bool rust_helper_granfs_dir_emit_dots(struct file *file, struct dir_context *ctx)
{
	return dir_emit_dots(file, ctx);
}

/* ---- iov_iter & kiocb helpers ---- */
bool rust_helper_granfs_kiocb_is_direct(const struct kiocb *iocb)
{
	return (iocb->ki_flags & IOCB_DIRECT) != 0;
}

bool rust_helper_granfs_kiocb_is_nowait(const struct kiocb *iocb)
{
	return (iocb->ki_flags & IOCB_NOWAIT) != 0;
}

bool rust_helper_granfs_kiocb_is_append(const struct kiocb *iocb)
{
	return (iocb->ki_flags & IOCB_APPEND) != 0;
}

void *rust_helper_granfs_iomap_iter_private(const struct iomap *iomap)
{
	return container_of(iomap, struct iomap_iter, iomap)->private;
}

size_t rust_helper_granfs_iov_iter_count(const struct iov_iter *i)
{
	return iov_iter_count(i);
}

size_t rust_helper_granfs_copy_to_iter(const void *addr, size_t bytes, struct iov_iter *i)
{
	return copy_to_iter(addr, bytes, i);
}

size_t rust_helper_granfs_copy_from_iter(void *addr, size_t bytes, struct iov_iter *i)
{
	return copy_from_iter(addr, bytes, i);
}

void rust_helper_granfs_file_accessed(struct file *file)
{
	file_accessed(file);
}

int rust_helper_granfs_file_modified(struct file *file)
{
	return file_modified(file);
}

/* ---- Page cache & iomap helpers ---- */
void rust_helper_granfs_truncate_pagecache(struct inode *inode, loff_t newsize)
{
	truncate_pagecache(inode, newsize);
}

void rust_helper_granfs_truncate_inode_pages_final(struct address_space *mapping)
{
	truncate_inode_pages_final(mapping);
}

int rust_helper_granfs_invalidate_inode_pages2(struct address_space *mapping)
{
	return invalidate_inode_pages2(mapping);
}

int rust_helper_granfs_file_write_and_wait(struct file *file)
{
	return file_write_and_wait(file);
}

int rust_helper_granfs_file_write_and_wait_range(struct file *file, loff_t start, loff_t end)
{
	return file_write_and_wait_range(file, start, end);
}

/* ---- Block device synchronous & FUA bio I/O (handles arbitrarily large vmalloc/kmalloc buffers!) ---- */
u64 rust_helper_granfs_bdev_nr_bytes(struct block_device *bdev)
{
	return bdev_nr_bytes(bdev);
}

int rust_helper_granfs_sb_set_blocksize(struct super_block *sb, int size)
{
	return sb_set_blocksize(sb, size);
}

static int granfs_bdev_rw_pages(struct block_device *bdev, u64 byte_offset,
				void *buf, size_t len, blk_opf_t opf)
{
	size_t done = 0;
	bool is_vm = is_vmalloc_addr(buf);

	while (done < len) {
		size_t chunk = min_t(size_t, len - done, 1024 * 1024);
		unsigned int nr_vecs = DIV_ROUND_UP(chunk + offset_in_page((unsigned long)buf + done), PAGE_SIZE);
		struct bio *bio = bio_alloc(bdev, min_t(unsigned int, nr_vecs, BIO_MAX_VECS), opf, GFP_NOIO);
		size_t added = 0;
		int ret;

		if (!bio)
			return -ENOMEM;

		bio->bi_iter.bi_sector = (byte_offset + done) >> SECTOR_SHIFT;

		while (added < chunk) {
			unsigned long addr = (unsigned long)buf + done + added;
			unsigned int pg_off = offset_in_page(addr);
			unsigned int seg = min_t(size_t, chunk - added, PAGE_SIZE - pg_off);
			struct page *page = is_vm ? vmalloc_to_page((void *)addr) : virt_to_page((void *)addr);

			if (bio_add_page(bio, page, seg, pg_off) != seg)
				break;
			added += seg;
		}

		ret = submit_bio_wait(bio);
		bio_put(bio);
		if (ret)
			return ret;
		done += added;
	}
	return 0;
}

int rust_helper_granfs_bdev_read(struct block_device *bdev, u64 byte_offset,
				 void *buf, size_t len)
{
	return granfs_bdev_rw_pages(bdev, byte_offset, buf, len, REQ_OP_READ);
}

int rust_helper_granfs_bdev_write(struct block_device *bdev, u64 byte_offset,
				  const void *buf, size_t len, bool sync_fua)
{
	blk_opf_t opf = REQ_OP_WRITE | (sync_fua ? (REQ_SYNC | REQ_FUA) : 0);
	return granfs_bdev_rw_pages(bdev, byte_offset, (void *)buf, len, opf);
}

struct granfs_plug_batch {
	atomic_t remaining;
	atomic_t err;
	struct completion done;
};

struct granfs_plug_ctx {
	struct granfs_plug_batch *batch;
	int *seg_err;
};

static void granfs_plug_bio_end_io(struct bio *bio)
{
	struct granfs_plug_ctx *ctx = bio->bi_private;
	struct granfs_plug_batch *batch = ctx->batch;
	int err = blk_status_to_errno(bio->bi_status);

	if (err) {
		cmpxchg(ctx->seg_err, 0, err);
		atomic_cmpxchg(&batch->err, 0, err);
	}
	bio_put(bio);
	if (atomic_dec_and_test(&batch->remaining))
		complete(&batch->done);
}

#define GRANFS_MAX_PLUG_SEGS 16

int rust_helper_granfs_bdev_write_segs(struct block_device *bdev,
				       const u64 *disk_offsets,
				       const void *const *bufs,
				       const size_t *lens,
				       int *out_errs,
				       size_t count,
				       bool sync_fua)
{
	blk_opf_t opf = REQ_OP_WRITE | (sync_fua ? (REQ_SYNC | REQ_FUA) : 0);
	size_t base = 0;

	if (count == 0)
		return 0;
	if (count == 1) {
		out_errs[0] = granfs_bdev_rw_pages(bdev, disk_offsets[0],
						   (void *)bufs[0], lens[0], opf);
		return out_errs[0];
	}

	while (base < count) {
		size_t n = min_t(size_t, count - base, GRANFS_MAX_PLUG_SEGS);
		struct granfs_plug_batch batch;
		struct granfs_plug_ctx ctxs[GRANFS_MAX_PLUG_SEGS];
		struct blk_plug plug;
		size_t i;

		atomic_set(&batch.remaining, 1);
		atomic_set(&batch.err, 0);
		init_completion(&batch.done);

		blk_start_plug(&plug);
		for (i = 0; i < n; i++) {
			size_t idx = base + i;
			const void *buf = bufs[idx];
			u64 byte_offset = disk_offsets[idx];
			size_t len = lens[idx];
			size_t done = 0;
			bool is_vm = is_vmalloc_addr(buf);

			out_errs[idx] = 0;
			ctxs[i].batch = &batch;
			ctxs[i].seg_err = &out_errs[idx];

			while (done < len) {
				size_t chunk = min_t(size_t, len - done, 1024 * 1024);
				unsigned long start_addr = (unsigned long)buf + done;
				unsigned int nr_vecs = DIV_ROUND_UP(chunk + offset_in_page(start_addr), PAGE_SIZE);
				struct bio *bio = bio_alloc(bdev, min_t(unsigned int, nr_vecs, BIO_MAX_VECS), opf, GFP_NOIO);
				size_t added = 0;

				if (!bio) {
					cmpxchg(&out_errs[idx], 0, -ENOMEM);
					atomic_cmpxchg(&batch.err, 0, -ENOMEM);
					while (++i < n)
						out_errs[base + i] = -ENOMEM;
					goto finish_plug;
				}

				bio->bi_iter.bi_sector = (byte_offset + done) >> SECTOR_SHIFT;
				bio->bi_private = &ctxs[i];
				bio->bi_end_io = granfs_plug_bio_end_io;

				while (added < chunk) {
					unsigned long addr = start_addr + added;
					unsigned int pg_off = offset_in_page(addr);
					unsigned int seg = min_t(size_t, chunk - added, PAGE_SIZE - pg_off);
					struct page *page = is_vm ? vmalloc_to_page((void *)addr) : virt_to_page((void *)addr);

					if (bio_add_page(bio, page, seg, pg_off) != seg)
						break;
					added += seg;
				}

				atomic_inc(&batch.remaining);
				submit_bio(bio);
				done += added;
			}
		}
finish_plug:
		blk_finish_plug(&plug);
		if (atomic_dec_and_test(&batch.remaining))
			complete(&batch.done);
		wait_for_completion_io(&batch.done);

		if (atomic_read(&batch.err) != 0) {
			for (i = base + n; i < count; i++)
				out_errs[i] = -EIO;
			return atomic_read(&batch.err);
		}
		base += n;
	}
	return 0;
}

int rust_helper_granfs_bdev_flush(struct block_device *bdev)
{
	return blkdev_issue_flush(bdev);
}

/* ---- Locking helpers (rw_semaphore & spinlock & mutex) ---- */
static struct lock_class_key granfs_rwsem_keys[6];
static const char *const granfs_rwsem_names[6] = {
	"granfs_shard_rwsem",
	"granfs_quiesce_rwsem",
	"granfs_snap_rwsem",
	"granfs_inode_rwsem",
	"granfs_treeroot_rwsem",
	"granfs_tx_op_rwsem",
};

void rust_helper_granfs_rwsem_init(struct rw_semaphore *sem)
{
	init_rwsem(sem);
}

void rust_helper_granfs_rwsem_init_class(struct rw_semaphore *sem, unsigned int cls)
{
	unsigned int idx = cls < 6 ? cls : 0;

	__init_rwsem(sem, granfs_rwsem_names[idx], &granfs_rwsem_keys[idx]);
}

void rust_helper_granfs_rwsem_down_read(struct rw_semaphore *sem)
{
	down_read(sem);
}

void rust_helper_granfs_rwsem_up_read(struct rw_semaphore *sem)
{
	up_read(sem);
}

void rust_helper_granfs_rwsem_down_write(struct rw_semaphore *sem)
{
	down_write(sem);
}

void rust_helper_granfs_rwsem_up_write(struct rw_semaphore *sem)
{
	up_write(sem);
}

void rust_helper_granfs_spin_init(spinlock_t *lock)
{
	spin_lock_init(lock);
}

#ifdef CONFIG_DEBUG_SPINLOCK
static struct lock_class_key granfs_spin_keys[3];
static const char *const granfs_spin_names[3] = {
	"granfs_dio_spinlock",
	"granfs_dedup_shard_spinlock",
	"granfs_dedup_queue_spinlock",
};
#endif

void rust_helper_granfs_spin_init_class(spinlock_t *lock, unsigned int cls)
{
#ifdef CONFIG_DEBUG_SPINLOCK
	unsigned int idx = cls < 3 ? cls : 0;

	__raw_spin_lock_init(spinlock_check(lock), granfs_spin_names[idx],
			     &granfs_spin_keys[idx], LD_WAIT_CONFIG);
#else
	(void)cls;
	spin_lock_init(lock);
#endif
}

void rust_helper_granfs_spin_lock(spinlock_t *lock)
{
	spin_lock(lock);
}

void rust_helper_granfs_spin_unlock(spinlock_t *lock)
{
	spin_unlock(lock);
}

static struct lock_class_key granfs_mutex_keys[8];
static const char *const granfs_mutex_names[8] = {
	"granfs_ag_mutex",
	"granfs_reap_mutex",
	"granfs_sbmeta_mutex",
	"granfs_wal_mutex",
	"granfs_metacache_mutex",
	"granfs_tx_table_mutex",
	"granfs_dedup_ctrl_mutex",
	"granfs_hotpack_cache_mutex",
};

void rust_helper_granfs_mutex_init(struct mutex *lock)
{
	mutex_init(lock);
}

void rust_helper_granfs_mutex_init_class(struct mutex *lock, unsigned int cls)
{
	unsigned int idx = cls < 8 ? cls : 0;

	__mutex_init(lock, granfs_mutex_names[idx], &granfs_mutex_keys[idx]);
}

void rust_helper_granfs_mutex_lock(struct mutex *lock)
{
	mutex_lock(lock);
}

void rust_helper_granfs_mutex_unlock(struct mutex *lock)
{
	mutex_unlock(lock);
}

bool rust_helper_granfs_mutex_trylock(struct mutex *lock)
{
	return mutex_trylock(lock) != 0;
}

void rust_helper_granfs_wq_init(wait_queue_head_t *wq)
{
	init_waitqueue_head(wq);
}

void rust_helper_granfs_wq_wake_all(wait_queue_head_t *wq)
{
	wake_up_all(wq);
}

void rust_helper_granfs_wq_wait_timeout(wait_queue_head_t *wq, struct mutex *lock,
					unsigned long timeout_ms)
{
	DEFINE_WAIT(wait);

	prepare_to_wait(wq, &wait, TASK_UNINTERRUPTIBLE);
	mutex_unlock(lock);
	schedule_timeout(msecs_to_jiffies(timeout_ms));
	finish_wait(wq, &wait);
	mutex_lock(lock);
}

unsigned int rust_helper_granfs_nofs_save(void)
{
	return memalloc_nofs_save();
}

void rust_helper_granfs_nofs_restore(unsigned int flags)
{
	memalloc_nofs_restore(flags);
}

unsigned long rust_helper_granfs_jiffies(void)
{
	return jiffies;
}

unsigned long rust_helper_granfs_msecs_to_jiffies(unsigned long ms)
{
	return msecs_to_jiffies(ms);
}

bool rust_helper_granfs_time_after_eq(unsigned long a, unsigned long b)
{
	return time_after_eq(a, b);
}

/* ---- Hardware CRC32C & LZ4 & Memory helpers ---- */
u32 rust_helper_granfs_crc32c(u32 seed, const void *buf, size_t len)
{
	return crc32c(seed, buf, len);
}

void *rust_helper_granfs_vzalloc(unsigned long size)
{
	return vzalloc(size);
}

void rust_helper_granfs_vfree(const void *addr)
{
	vfree(addr);
}

unsigned int rust_helper_granfs_lz4_mem_compress(void)
{
	return LZ4_MEM_COMPRESS;
}

unsigned int rust_helper_granfs_lz4_compress_bound(unsigned int isize)
{
	return LZ4_COMPRESSBOUND(isize);
}

/* ---- Kernel setattr/getattr helpers ---- */
int rust_helper_granfs_setattr_prepare(struct mnt_idmap *idmap,
				       struct dentry *dentry,
				       struct iattr *attr)
{
	return setattr_prepare(idmap, dentry, attr);
}

void rust_helper_granfs_setattr_copy(struct mnt_idmap *idmap,
				     struct inode *inode,
				     const struct iattr *attr)
{
	setattr_copy(idmap, inode, attr);
}

void rust_helper_granfs_generic_fillattr(struct mnt_idmap *idmap,
					 u32 request_mask,
					 struct inode *inode,
					 struct kstat *stat)
{
	generic_fillattr(idmap, request_mask, inode, stat);
}

void rust_helper_granfs_statx_set_fs_flags(struct kstat *stat, u32 fs_flags)
{
	stat->attributes_mask |=
		STATX_ATTR_IMMUTABLE | STATX_ATTR_APPEND | STATX_ATTR_NODUMP |
		STATX_ATTR_VERITY;
	if (fs_flags & FS_IMMUTABLE_FL)
		stat->attributes |= STATX_ATTR_IMMUTABLE;
	if (fs_flags & FS_APPEND_FL)
		stat->attributes |= STATX_ATTR_APPEND;
	if (fs_flags & FS_NODUMP_FL)
		stat->attributes |= STATX_ATTR_NODUMP;
	if (fs_flags & FS_VERITY_FL)
		stat->attributes |= STATX_ATTR_VERITY;
}

int rust_helper_granfs_deny_write_access(struct file *file)
{
	return deny_write_access(file);
}

void rust_helper_granfs_allow_write_access(struct file *file)
{
	allow_write_access(file);
}

bool rust_helper_granfs_file_is_write(const struct file *file)
{
	return (file->f_mode & FMODE_WRITE) != 0;
}

bool rust_helper_granfs_inode_owner_or_capable(struct file *file)
{
	return inode_owner_or_capable(file_mnt_idmap(file), file_inode(file));
}

void rust_helper_granfs_folio_copy_out(struct folio *folio, void *dst, size_t len)
{
	size_t fsize = folio_size(folio);
	size_t copy_n = min(len, fsize);
	void *kaddr = kmap_local_folio(folio, 0);

	if (copy_n > 0)
		memcpy(dst, kaddr, copy_n);
	if (copy_n < len)
		memset((u8 *)dst + copy_n, 0, len - copy_n);
	kunmap_local(kaddr);
}

int rust_helper_granfs_vfs_remap_file_range_prep(struct file *file_in, loff_t pos_in,
						 struct file *file_out, loff_t pos_out,
						 loff_t *len, unsigned int remap_flags)
{
	return generic_remap_file_range_prep(file_in, pos_in, file_out, pos_out, len, remap_flags);
}

bool rust_helper_granfs_inode_is_new(const struct inode *inode)
{
	return (inode->i_state & I_NEW) != 0;
}

void rust_helper_granfs_insert_inode_hash(struct inode *inode)
{
	insert_inode_hash(inode);
}

const unsigned char *rust_helper_granfs_dentry_name(const struct dentry *dentry,
						    unsigned int *len)
{
	*len = dentry->d_name.len;
	return dentry->d_name.name;
}

ssize_t rust_helper_granfs_splice_copy_file_range(struct file *file_in, loff_t pos_in,
						  struct file *file_out, loff_t pos_out,
						  size_t len)
{
	return splice_copy_file_range(file_in, pos_in, file_out, pos_out, len);
}

void *rust_helper_granfs_kmalloc(size_t size)
{
	return kmalloc(size, GFP_KERNEL);
}

loff_t rust_helper_granfs_max_lfs_filesize(void)
{
	return MAX_LFS_FILESIZE;
}

/* ---- Security, Capabilities, Read-Only, Usercopy, and RAM limits ---- */
bool rust_helper_granfs_capable_sys_admin(void)
{
	return capable(CAP_SYS_ADMIN);
}

bool rust_helper_granfs_sb_rdonly(const struct super_block *sb)
{
	return sb_rdonly(sb);
}

int rust_helper_granfs_sync_filesystem(struct super_block *sb)
{
	return sync_filesystem(sb);
}

unsigned long rust_helper_granfs_copy_from_user(void *to, const void __user *from, unsigned long n)
{
	return copy_from_user(to, from, n);
}

unsigned long rust_helper_granfs_copy_to_user(void __user *to, const void *from, unsigned long n)
{
	return copy_to_user(to, from, n);
}

unsigned long rust_helper_granfs_totalram_pages(void)
{
	return totalram_pages();
}

/* ---- Discard (FITRIM / -o discard) & Secure Zero-on-Alloc ---- */
bool rust_helper_granfs_bdev_discard_supported(struct block_device *bdev)
{
	return bdev_max_discard_sectors(bdev) != 0;
}

int rust_helper_granfs_bdev_discard(struct block_device *bdev, u64 byte_offset, u64 byte_len)
{
	if (!bdev_max_discard_sectors(bdev) || byte_len < SECTOR_SIZE)
		return 0;
	return blkdev_issue_discard(bdev, byte_offset >> SECTOR_SHIFT,
				    byte_len >> SECTOR_SHIFT, GFP_NOFS);
}

int rust_helper_granfs_bdev_zeroout(struct block_device *bdev, u64 byte_offset, u64 byte_len)
{
	if (byte_len < SECTOR_SIZE)
		return 0;
	return blkdev_issue_zeroout(bdev, byte_offset >> SECTOR_SHIFT,
				    byte_len >> SECTOR_SHIFT, GFP_NOFS, 0);
}

/* ---- File Attributes (chattr +i/+a / FS_IOC_GETFLAGS / FS_IOC_SETFLAGS) ---- */
void rust_helper_granfs_fileattr_fill_flags(struct file_kattr *fa, u32 flags)
{
	fileattr_fill_flags(fa, flags);
}

bool rust_helper_granfs_fileattr_has_fsx(const struct file_kattr *fa)
{
	return fileattr_has_fsx(fa);
}

void rust_helper_granfs_inode_set_flags(struct inode *inode, unsigned int flags, unsigned int mask)
{
	inode_set_flags(inode, flags, mask);
}

/* ---- O_TMPFILE & Special Nodes ---- */
void rust_helper_granfs_d_tmpfile(struct file *file, struct inode *inode)
{
	d_tmpfile(file, inode);
}

int rust_helper_granfs_finish_open_simple(struct file *file, int error)
{
	return finish_open_simple(file, error);
}

/* ---- LSM Security xattr initialization ---- */
int rust_helper_granfs_security_inode_init_security(struct inode *inode,
						    struct inode *dir,
						    const struct dentry *dentry,
						    initxattrs initxattrs_cb,
						    void *fs_data)
{
	return security_inode_init_security(inode, dir, &dentry->d_name,
					    initxattrs_cb, fs_data);
}

/* ---- POSIX ACLs (SB_POSIXACL) ---- */
struct posix_acl *rust_helper_granfs_posix_acl_from_xattr(const void *value, size_t size)
{
	return posix_acl_from_xattr(&init_user_ns, value, size);
}

int rust_helper_granfs_posix_acl_to_xattr(const struct posix_acl *acl, void *buffer, size_t size)
{
	return posix_acl_to_xattr(&init_user_ns, acl, buffer, size);
}

int rust_helper_granfs_posix_acl_create(struct inode *dir, umode_t *mode,
					struct posix_acl **default_acl,
					struct posix_acl **acl)
{
	return posix_acl_create(dir, mode, default_acl, acl);
}

int rust_helper_granfs_posix_acl_chmod(struct mnt_idmap *idmap, struct dentry *dentry, umode_t mode)
{
	return posix_acl_chmod(idmap, dentry, mode);
}

int rust_helper_granfs_posix_acl_update_mode(struct mnt_idmap *idmap, struct inode *inode,
					     umode_t *mode_p, struct posix_acl **acl)
{
	return posix_acl_update_mode(idmap, inode, mode_p, acl);
}

void rust_helper_granfs_set_cached_acl(struct inode *inode, int type, struct posix_acl *acl)
{
	set_cached_acl(inode, type, acl);
}

void rust_helper_granfs_forget_cached_acl(struct inode *inode, int type)
{
	forget_cached_acl(inode, type);
}

void rust_helper_granfs_posix_acl_release(struct posix_acl *acl)
{
	posix_acl_release(acl);
}

/* ---- Per-4 KiB Folio Hardware CRC32C & Batched Verified Readahead ---- */
u32 rust_helper_granfs_folio_crc32c(struct folio *folio, size_t offset, size_t len)
{
	u32 crc = ~0U;
	size_t done = 0;

	while (done < len) {
		size_t cur = offset + done;
		size_t pg_off = cur & (PAGE_SIZE - 1);
		size_t chunk = min_t(size_t, len - done, PAGE_SIZE - pg_off);
		void *kaddr = kmap_local_folio(folio, cur);

		crc = crc32c(crc, kaddr, chunk);
		kunmap_local(kaddr);
		done += chunk;
	}
	return crc ^ ~0U;
}

void rust_helper_granfs_folio_zero(struct folio *folio)
{
	folio_zero_range(folio, 0, folio_size(folio));
}

int rust_helper_granfs_bdev_read_folios(struct block_device *bdev, u64 byte_offset,
					struct folio **folios, unsigned int count)
{
	unsigned int idx = 0;
	u64 off = byte_offset;

	while (idx < count) {
		unsigned int batch = min_t(unsigned int, count - idx, BIO_MAX_VECS);
		struct bio *bio = bio_alloc(bdev, batch, REQ_OP_READ, GFP_NOIO);
		unsigned int added = 0;
		int ret;

		if (!bio)
			return -ENOMEM;

		bio->bi_iter.bi_sector = off >> SECTOR_SHIFT;
		while (added < batch) {
			struct folio *f = folios[idx + added];
			size_t fsz = folio_size(f);

			if (!bio_add_folio(bio, f, fsz, 0))
				break;
			off += fsz;
			added++;
		}
		ret = submit_bio_wait(bio);
		bio_put(bio);
		if (ret)
			return ret;
		idx += added;
	}
	return 0;
}

struct granfs_read_bio_ctx {
	u64 ino;
	u32 count;
	u32 crcs[];
};

static void granfs_verify_read_end_io(struct bio *bio)
{
	struct granfs_read_bio_ctx *ctx = bio->bi_private;
	int err = blk_status_to_errno(bio->bi_status);
	struct folio_iter fi;
	u32 i = 0;

	bio_for_each_folio_all(fi, bio) {
		bool ok = (err == 0);
		if (ok && ctx && i < ctx->count && ctx->crcs[i] != 0) {
			u32 actual = rust_helper_granfs_folio_crc32c(fi.folio, fi.offset, fi.length);
			if (actual == 0)
				actual = 1;
			if (actual != ctx->crcs[i]) {
				pr_err("granfs: DATA CORRUPTION detected in readahead ino=%llu expected=0x%x actual=0x%x\n",
				       ctx->ino, ctx->crcs[i], actual);
				ok = false;
			}
		}
		folio_end_read(fi.folio, ok);
		i++;
	}
	kfree(ctx);
	bio_put(bio);
}

void rust_helper_granfs_bdev_read_folios_async(struct block_device *bdev,
					       u64 byte_offset,
					       u64 ino,
					       struct folio **folios,
					       const u32 *crcs,
					       unsigned int count)
{
	unsigned int idx = 0;
	u64 off = byte_offset;

	while (idx < count) {
		unsigned int batch = min_t(unsigned int, count - idx, BIO_MAX_VECS);
		struct granfs_read_bio_ctx *ctx = NULL;
		struct bio *bio;
		unsigned int added = 0;

		if (crcs) {
			ctx = kmalloc(struct_size(ctx, crcs, batch), GFP_NOIO);
			if (!ctx) {
				while (idx < count)
					folio_end_read(folios[idx++], false);
				return;
			}
			ctx->ino = ino;
			ctx->count = 0;
		}

		bio = bio_alloc(bdev, batch, REQ_OP_READ, GFP_NOIO);
		if (!bio) {
			kfree(ctx);
			while (idx < count)
				folio_end_read(folios[idx++], false);
			return;
		}
		bio->bi_iter.bi_sector = off >> SECTOR_SHIFT;
		bio->bi_end_io = granfs_verify_read_end_io;
		bio->bi_private = ctx;

		while (added < batch) {
			struct folio *f = folios[idx + added];
			size_t fsz = folio_size(f);

			if (!bio_add_folio(bio, f, fsz, 0))
				break;
			if (ctx)
				ctx->crcs[added] = crcs[idx + added];
			off += fsz;
			added++;
		}
		if (ctx)
			ctx->count = added;
		submit_bio(bio);
		idx += added;
	}
}

void rust_helper_granfs_folio_end_read(struct folio *folio, bool success)
{
	folio_end_read(folio, success);
}

void rust_helper_granfs_folio_mark_uptodate(struct folio *folio)
{
	folio_mark_uptodate(folio);
}

void rust_helper_granfs_folio_clear_uptodate(struct folio *folio)
{
	folio_clear_uptodate(folio);
}

void rust_helper_granfs_folio_unlock(struct folio *folio)
{
	folio_unlock(folio);
}

void rust_helper_granfs_folio_put(struct folio *folio)
{
	folio_put(folio);
}

loff_t rust_helper_granfs_folio_pos(const struct folio *folio)
{
	return folio_pos(folio);
}

size_t rust_helper_granfs_folio_size(const struct folio *folio)
{
	return folio_size(folio);
}

struct folio *rust_helper_granfs_readahead_folio(struct readahead_control *rac)
{
	return readahead_folio(rac);
}

/* ---- Background Auto-Checkpoint Delayed Workqueue ---- */
void rust_helper_granfs_delayed_work_init(struct delayed_work *dwork, work_func_t func)
{
	INIT_DELAYED_WORK(dwork, func);
}

bool rust_helper_granfs_schedule_delayed_work(struct delayed_work *dwork, unsigned long delay_ms)
{
	return schedule_delayed_work(dwork, msecs_to_jiffies(delay_ms));
}

bool rust_helper_granfs_cancel_delayed_work_sync(struct delayed_work *dwork)
{
	return cancel_delayed_work_sync(dwork);
}

bool rust_helper_granfs_queue_delayed_work(struct workqueue_struct *wq,
					   struct delayed_work *dwork,
					   unsigned long delay_ms)
{
	return queue_delayed_work(wq, dwork, msecs_to_jiffies(delay_ms));
}

struct workqueue_struct *rust_helper_granfs_alloc_ioend_wq(void)
{
	return alloc_workqueue("granfs-ioend", WQ_UNBOUND | WQ_MEM_RECLAIM, 0);
}

struct workqueue_struct *rust_helper_granfs_alloc_dedup_wq(void)
{
	return alloc_workqueue("granfs-dedup", WQ_UNBOUND | WQ_CPU_INTENSIVE, 1);
}

bool rust_helper_granfs_cancel_work_sync(struct work_struct *work)
{
	return cancel_work_sync(work);
}

int rust_helper_granfs_filemap_write_and_wait_range(struct address_space *mapping,
						    loff_t lstart, loff_t lend)
{
	return filemap_write_and_wait_range(mapping, lstart, lend);
}

bool rust_helper_granfs_sb_active(const struct super_block *sb)
{
	return (sb->s_flags & SB_ACTIVE) != 0;
}

void rust_helper_granfs_destroy_wq(struct workqueue_struct *wq)
{
	if (wq)
		destroy_workqueue(wq);
}

void rust_helper_granfs_flush_wq(struct workqueue_struct *wq)
{
	if (wq)
		flush_workqueue(wq);
}

void rust_helper_granfs_init_work(struct work_struct *work, work_func_t func)
{
	INIT_WORK(work, func);
}

bool rust_helper_granfs_queue_work(struct workqueue_struct *wq, struct work_struct *work)
{
	return queue_work(wq, work);
}

void rust_helper_granfs_iomap_finish_ioends(struct iomap_ioend *ioend, int error)
{
	iomap_finish_ioends(ioend, error);
}

void rust_helper_granfs_iomap_dio_bio_end_io(struct bio *bio)
{
	iomap_dio_bio_end_io(bio);
}

struct iomap_ioend *rust_helper_granfs_iomap_ioend_from_bio(struct bio *bio)
{
	return iomap_ioend_from_bio(bio);
}

int rust_helper_granfs_blk_status_to_errno(const struct bio *bio)
{
	return blk_status_to_errno(bio->bi_status);
}

void rust_helper_granfs_bio_crc32c_blocks(struct bio *bio, u32 *out_crcs,
					  size_t max_blocks, size_t *out_count)
{
	static const u8 zero_tail[64] = { 0 };
	struct bio_vec bv;
	struct bvec_iter iter;
	u32 crc = ~0U;
	size_t blk_bytes = 0;
	size_t idx = 0;

	bio_for_each_segment(bv, bio, iter) {
		size_t done = 0;
		while (done < bv.bv_len && idx < max_blocks) {
			size_t take = min_t(size_t, bv.bv_len - done, 4096 - blk_bytes);
			void *kaddr = kmap_local_page(bv.bv_page);

			crc = crc32c(crc, (const u8 *)kaddr + bv.bv_offset + done, take);
			kunmap_local(kaddr);
			done += take;
			blk_bytes += take;
			if (blk_bytes == 4096) {
				u32 val = crc ^ ~0U;
				out_crcs[idx++] = val ? val : 1;
				crc = ~0U;
				blk_bytes = 0;
			}
		}
		if (idx >= max_blocks)
			break;
	}
	if (blk_bytes > 0 && idx < max_blocks) {
		size_t rem = 4096 - blk_bytes;
		while (rem > 0) {
			size_t z = min_t(size_t, rem, sizeof(zero_tail));
			crc = crc32c(crc, zero_tail, z);
			rem -= z;
		}
		u32 val = crc ^ ~0U;
		out_crcs[idx++] = val ? val : 1;
	}
	*out_count = idx;
}

void rust_helper_granfs_ioend_phys_info(const struct iomap_ioend *ioend,
					u64 *phys_block, u64 *blks, u64 *logical_offset)
{
	*phys_block = (u64)((ioend->io_bio.bi_iter.bi_sector << SECTOR_SHIFT) >> 12);
	*blks = DIV_ROUND_UP(ioend->io_size, 4096);
	*logical_offset = (u64)ioend->io_offset;
}

void rust_helper_granfs_folio_copy_inline(struct folio *folio, const u8 *data, size_t data_len)
{
	size_t fsize = folio_size(folio);
	size_t copy_n = min(data_len, fsize);
	void *kaddr = kmap_local_folio(folio, 0);

	if (copy_n > 0)
		memcpy(kaddr, data, copy_n);
	if (copy_n < fsize)
		memset((u8 *)kaddr + copy_n, 0, fsize - copy_n);
	flush_dcache_folio(folio);
	kunmap_local(kaddr);
}

bool rust_helper_granfs_vma_is_shared_write(const struct vm_area_struct *vma)
{
	return (vma->vm_flags & VM_SHARED) && (vma->vm_flags & (VM_WRITE | VM_MAYWRITE));
}

vm_fault_t rust_helper_granfs_filemap_fault(struct vm_fault *vmf)
{
	return filemap_fault(vmf);
}

vm_fault_t rust_helper_granfs_filemap_map_pages(struct vm_fault *vmf, pgoff_t start_pgoff,
						pgoff_t end_pgoff)
{
	return filemap_map_pages(vmf, start_pgoff, end_pgoff);
}

vm_fault_t rust_helper_granfs_page_mkwrite_iomap(struct vm_fault *vmf,
						 const struct iomap_ops *ops)
{
	struct file *file = vmf->vma->vm_file;
	struct inode *inode = file_inode(file);
	vm_fault_t ret;

	sb_start_pagefault(inode->i_sb);
	file_update_time(file);
	ret = iomap_page_mkwrite(vmf, ops, NULL);
	sb_end_pagefault(inode->i_sb);
	return ret;
}

int rust_helper_granfs_iomap_fiemap(struct inode *inode, struct fiemap_extent_info *fieinfo,
				    u64 start, u64 len, const struct iomap_ops *ops)
{
	return iomap_fiemap(inode, fieinfo, start, len, ops);
}

int rust_helper_granfs_fiemap_inline(struct inode *inode, struct fiemap_extent_info *fieinfo,
				     u64 start, u64 len, u64 size)
{
	int ret = fiemap_prep(inode, fieinfo, start, &len, 0);
	if (ret)
		return ret;
	if (size == 0 || start >= size)
		return 0;
	return fiemap_fill_next_extent(fieinfo, 0, 0, min(len, size),
				       FIEMAP_EXTENT_DATA_INLINE | FIEMAP_EXTENT_LAST);
}

int rust_helper_granfs_inode_newsize_ok(const struct inode *inode, loff_t offset)
{
	return inode_newsize_ok(inode, offset);
}

ssize_t rust_helper_granfs_generic_write_sync(struct kiocb *iocb, ssize_t count)
{
	return generic_write_sync(iocb, count);
}

loff_t rust_helper_granfs_vfs_setpos(struct file *file, loff_t offset, loff_t maxsize)
{
	return vfs_setpos(file, offset, maxsize);
}

bool rust_helper_granfs_folio_test_dirty(const struct folio *folio)
{
	return folio_test_dirty(folio);
}

bool rust_helper_granfs_iomap_dirty_folio(struct address_space *mapping, struct folio *folio)
{
	return iomap_dirty_folio(mapping, folio);
}

void rust_helper_granfs_iomap_invalidate_folio(struct folio *folio, size_t offset, size_t len)
{
	iomap_invalidate_folio(folio, offset, len);
}

void rust_helper_granfs_submit_bio(struct bio *bio)
{
	submit_bio(bio);
}

void rust_helper_granfs_statfs_set_fsid(struct kstatfs *buf, const u8 *uuid)
{
	buf->f_fsid = uuid_to_fsid((__u8 *)uuid);
}

void rust_helper_granfs_sb_set_time_limits(struct super_block *sb, s64 tmin, s64 tmax)
{
	sb->s_time_min = tmin;
	sb->s_time_max = tmax;
}

void rust_helper_granfs_filemap_invalidate_lock(struct address_space *mapping)
{
	filemap_invalidate_lock(mapping);
}

void rust_helper_granfs_filemap_invalidate_unlock(struct address_space *mapping)
{
	filemap_invalidate_unlock(mapping);
}

void rust_helper_granfs_truncate_setsize(struct inode *inode, loff_t newsize)
{
	truncate_setsize(inode, newsize);
}

void rust_helper_granfs_truncate_pagecache_range(struct inode *inode, loff_t lstart, loff_t lend)
{
	truncate_pagecache_range(inode, lstart, lend);
}

int rust_helper_granfs_migrate_folio(struct address_space *mapping, struct folio *dst,
				     struct folio *src, enum migrate_mode mode)
{
	return filemap_migrate_folio(mapping, dst, src, mode);
}

void rust_helper_granfs_inode_set_dead(struct inode *inode)
{
	inode->i_flags |= S_DEAD;
}

bool rust_helper_granfs_bdev_read_only(struct block_device *bdev)
{
	return bdev_read_only(bdev);
}

bool rust_helper_granfs_inode_is_sync(const struct inode *inode)
{
	return IS_SYNC(inode);
}

int rust_helper_granfs_filemap_write_and_wait(struct address_space *mapping)
{
	return filemap_write_and_wait(mapping);
}

ssize_t rust_helper_granfs_iomap_kvec_write(struct kiocb *iocb, const void *buf, size_t len,
					    const struct iomap_ops *ops,
					    const struct iomap_write_ops *wops)
{
	struct kvec iov = { .iov_base = (void *)buf, .iov_len = len };
	struct iov_iter iter;

	iov_iter_kvec(&iter, ITER_SOURCE, &iov, 1, len);
	return iomap_file_buffered_write(iocb, &iter, ops, wops, NULL);
}

/* ---- Linux 6.18 dynamic shrinker trampoline for MetaCache ---- */
typedef unsigned long (*granfs_shrink_count_fn)(void *priv);
typedef unsigned long (*granfs_shrink_scan_fn)(void *priv, unsigned long nr_to_scan);

struct granfs_shrinker_wrap {
	struct shrinker *shrinker;
	void *priv;
	granfs_shrink_count_fn count_cb;
	granfs_shrink_scan_fn scan_cb;
};

static unsigned long granfs_shrink_count_trampoline(struct shrinker *s, struct shrink_control *sc)
{
	struct granfs_shrinker_wrap *w = s->private_data;
	(void)sc;
	if (!w || !w->count_cb)
		return SHRINK_EMPTY;
	return w->count_cb(w->priv);
}

static unsigned long granfs_shrink_scan_trampoline(struct shrinker *s, struct shrink_control *sc)
{
	struct granfs_shrinker_wrap *w = s->private_data;
	if (!w || !w->scan_cb)
		return SHRINK_STOP;
	return w->scan_cb(w->priv, sc->nr_to_scan);
}

void *rust_helper_granfs_shrinker_create(
	const char *name, void *priv,
	unsigned long (*count_cb)(void *),
	unsigned long (*scan_cb)(void *, unsigned long))
{
	struct granfs_shrinker_wrap *w;
	struct shrinker *s;

	w = kzalloc(sizeof(*w), GFP_KERNEL);
	if (!w)
		return NULL;
	s = shrinker_alloc(0, "%s", name ? name : "granfs-meta");
	if (!s) {
		kfree(w);
		return NULL;
	}
	w->shrinker = s;
	w->priv = priv;
	w->count_cb = count_cb;
	w->scan_cb = scan_cb;
	s->private_data = w;
	s->count_objects = granfs_shrink_count_trampoline;
	s->scan_objects = granfs_shrink_scan_trampoline;
	shrinker_register(s);
	return w;
}

void rust_helper_granfs_shrinker_destroy(void *wrap_ptr)
{
	struct granfs_shrinker_wrap *w = wrap_ptr;
	if (!w)
		return;
	if (w->shrinker)
		shrinker_free(w->shrinker);
	kfree(w);
}

/* ---- Arbitrary-directory atomic transaction (GRANFS_IOC_TX_*) helpers ---- */
u64 rust_helper_granfs_totalram_bytes(void)
{
	return (u64)totalram_pages() * (u64)PAGE_SIZE;
}

int rust_helper_granfs_inode_permission_write(struct file *file, struct inode *inode)
{
	return inode_permission(file_mnt_idmap(file), inode, MAY_WRITE);
}

int rust_helper_granfs_tx_prep_dir_fd(struct file *dir_file,
				      struct inode *staging_inode,
				      const struct file_operations *tx_fops,
				      struct file **out_file,
				      struct dentry **out_dentry)
{
	struct dentry *d;
	struct path path;
	struct file *f;
	int fd;

	d = d_make_root(igrab(staging_inode));
	if (!d)
		return -ENOMEM;

	fd = get_unused_fd_flags(O_CLOEXEC);
	if (fd < 0) {
		dput(d);
		return fd;
	}

	path.mnt = dir_file->f_path.mnt;
	path.dentry = d;
	f = dentry_open(&path, O_RDONLY | O_DIRECTORY | O_CLOEXEC, current_cred());
	if (IS_ERR(f)) {
		put_unused_fd(fd);
		dput(d);
		return PTR_ERR(f);
	}

	/* Install TX root fops ONLY on the owning tx_fd (so child openat(".") never aborts TX). */
	if (tx_fops)
		replace_fops(f, fops_get(tx_fops));

	*out_file = f;
	*out_dentry = d;
	return fd;
}

void rust_helper_granfs_tx_install_fd(int fd, struct file *f)
{
	fd_install(fd, f);
}

void rust_helper_granfs_tx_abort_fd(int fd, struct file *f, struct dentry *d)
{
	if (f)
		fput(f);
	if (fd >= 0)
		put_unused_fd(fd);
	if (d)
		dput(d);
}

void rust_helper_granfs_dput(struct dentry *dentry)
{
	if (dentry)
		dput(dentry);
}

/* ---- Hot-pack (GRANFS_IOC_PACK_HOT) helpers ---- */
struct file *rust_helper_granfs_fget(unsigned int fd)
{
	return fget(fd);
}

void rust_helper_granfs_fput(struct file *file)
{
	if (file)
		fput(file);
}

bool rust_helper_granfs_inode_has_dirty_pages(struct inode *inode)
{
	return mapping_tagged(inode->i_mapping, PAGECACHE_TAG_DIRTY);
}

void rust_helper_granfs_shrink_dcache_parent(struct dentry *dentry)
{
	if (dentry)
		shrink_dcache_parent(dentry);
}

int rust_helper_granfs_filemap_flush_if_cached(struct super_block *sb, u64 ino)
{
	struct inode *inode = ilookup(sb, (unsigned long)ino);
	int rc = 0;

	if (!inode)
		return 0;
	rc = filemap_write_and_wait(inode->i_mapping);
	inode_dio_wait(inode);
	iput(inode);
	return rc;
}

void rust_helper_granfs_tx_discard_pagecache_if_cached(struct super_block *sb, u64 ino)
{
	struct inode *inode = ilookup(sb, (unsigned long)ino);

	if (!inode)
		return;
	inode_dio_wait(inode);
	truncate_inode_pages(inode->i_mapping, 0);
	iput(inode);
}

void rust_helper_granfs_dcache_invalidate_child(struct super_block *sb,
						u64 parent_ino,
						const char *name,
						size_t name_len)
{
	struct inode *parent_inode;
	struct dentry *parent_dentry;
	struct dentry *child;
	struct qstr qname;

	if (!name || name_len == 0 || name_len > NAME_MAX)
		return;
	parent_inode = ilookup(sb, (unsigned long)parent_ino);
	if (!parent_inode)
		return;
	parent_dentry = d_find_alias(parent_inode);
	if (!parent_dentry) {
		iput(parent_inode);
		return;
	}
	qname = QSTR_LEN(name, (unsigned int)name_len);
	qname.hash = full_name_hash(parent_dentry, qname.name, qname.len);
	child = d_lookup(parent_dentry, &qname);
	if (!IS_ERR_OR_NULL(child)) {
		if (d_is_positive(child))
			d_invalidate(child);
		else
			d_drop(child);
		dput(child);
	}
	dput(parent_dentry);
	iput(parent_inode);
}

void rust_helper_granfs_icache_sync_nlink(struct super_block *sb, u64 ino, u32 nlink)
{
	struct inode *inode = ilookup(sb, (unsigned long)ino);

	if (!inode)
		return;
	if (nlink == 0 && S_ISDIR(inode->i_mode)) {
		clear_nlink(inode);
		inode->i_flags |= S_DEAD;
	} else {
		set_nlink(inode, nlink);
	}
	iput(inode);
}

void rust_helper_granfs_icache_sync_dir_attr(struct super_block *sb,
					     u64 ino,
					     u64 size,
					     s64 mtime_sec,
					     u32 mtime_nsec)
{
	struct inode *inode = ilookup(sb, (unsigned long)ino);

	if (!inode)
		return;
	i_size_write(inode, (loff_t)size);
	inode_set_mtime(inode, mtime_sec, mtime_nsec);
	inode_set_ctime(inode, mtime_sec, mtime_nsec);
	iput(inode);
}
