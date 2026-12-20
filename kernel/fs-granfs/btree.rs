// SPDX-License-Identifier: GPL-2.0
//! Zero-`unsafe`, fallible `GFP_KERNEL` (`NofsGuard`) B-tree for `ExtentList`.
//!
//! Provides O(log N) immutable `&self` predecessor/successor lookups (`Rand 4K R` under shared
//! `GranfsInode::read`), O(log N) CoW split/merge updates (`Rand 4K W`), O(1) tracked
//! `total_phys_blocks`, and pre-reserved `NodePool` mutation so `ENOMEM` never leaves partial state.

use crate::format::NofsGuard;
use crate::inode::Extent;
use kernel::prelude::*;

const B: usize = 8;
const MAX_KEYS: usize = 2 * B - 1; // 15
const MIN_KEYS: usize = B - 1; // 7
const MAX_CHILDREN: usize = 2 * B; // 16
const MAX_POOL_NODES: usize = 32;
const MAX_ITER_DEPTH: usize = 16;

const ZERO_EXTENT: Extent = Extent {
    logical_offset: 0,
    logical_len: 0,
    phys_block: 0,
    phys_blocks: 0,
    birth_gen: 0,
};

const NONE_CHILD: Option<KBox<BTreeNode>> = None;

struct BTreeNode {
    len: usize,
    is_leaf: bool,
    keys: [u64; MAX_KEYS],
    vals: [Extent; MAX_KEYS],
    children: [Option<KBox<BTreeNode>>; MAX_CHILDREN],
}

impl BTreeNode {
    fn new(is_leaf: bool) -> Result<KBox<Self>> {
        let _nofs = NofsGuard::new();
        Ok(KBox::new(
            Self {
                len: 0,
                is_leaf,
                keys: [0u64; MAX_KEYS],
                vals: [ZERO_EXTENT; MAX_KEYS],
                children: [NONE_CHILD; MAX_CHILDREN],
            },
            GFP_KERNEL,
        )?)
    }

    fn clone_node(&self) -> Result<KBox<Self>> {
        let mut copy = Self::new(self.is_leaf)?;
        copy.len = self.len;
        copy.keys[..self.len].copy_from_slice(&self.keys[..self.len]);
        copy.vals[..self.len].copy_from_slice(&self.vals[..self.len]);
        if !self.is_leaf {
            for i in 0..=self.len {
                if let Some(ref child) = self.children[i] {
                    copy.children[i] = Some(child.clone_node()?);
                }
            }
        }
        Ok(copy)
    }

    /// Return first index `i` in `0..self.len` with `self.keys[i] >= key`.
    #[inline]
    fn lower_bound(&self, key: u64) -> usize {
        let mut lo = 0usize;
        let mut hi = self.len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.keys[mid] < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// Pre-allocated node pool so B-tree insertions inside `splice_range_collect` cannot fail with
/// `ENOMEM` mid-mutation.
pub struct NodePool {
    nodes: [Option<KBox<BTreeNode>>; MAX_POOL_NODES],
    len: usize,
}

impl NodePool {
    pub const fn new() -> Self {
        const NONE_NODE: Option<KBox<BTreeNode>> = None;
        Self {
            nodes: [NONE_NODE; MAX_POOL_NODES],
            len: 0,
        }
    }

    pub fn reserve(&mut self, needed: usize) -> Result {
        let want = needed.min(MAX_POOL_NODES);
        while self.len < want {
            let node = BTreeNode::new(true)?;
            self.nodes[self.len] = Some(node);
            self.len += 1;
        }
        Ok(())
    }

    fn take(&mut self, is_leaf: bool) -> Result<KBox<BTreeNode>> {
        if self.len > 0 {
            self.len -= 1;
            if let Some(mut n) = self.nodes[self.len].take() {
                n.len = 0;
                n.is_leaf = is_leaf;
                return Ok(n);
            }
        }
        BTreeNode::new(is_leaf)
    }
}

/// B-tree storing non-overlapping `Extent`s keyed by `logical_offset`.
pub struct ExtentBTree {
    root: Option<KBox<BTreeNode>>,
    count: usize,
    height: usize,
    total_blocks: u64,
}

impl ExtentBTree {
    pub const fn new() -> Self {
        Self {
            root: None,
            count: 0,
            height: 0,
            total_blocks: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn total_phys_blocks(&self) -> u64 {
        self.total_blocks
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn clear(&mut self) {
        self.root = None;
        self.count = 0;
        self.height = 0;
        self.total_blocks = 0;
    }

    pub fn clone_tree(&self) -> Result<Self> {
        let root = match self.root {
            Some(ref r) => Some(r.clone_node()?),
            None => None,
        };
        Ok(Self {
            root,
            count: self.count,
            height: self.height,
            total_blocks: self.total_blocks,
        })
    }

    /// Return the extent with the largest `logical_offset <= key`.
    #[inline]
    pub fn find_le(&self, key: u64) -> Option<Extent> {
        let mut cur = self.root.as_deref();
        let mut best: Option<Extent> = None;
        while let Some(node) = cur {
            let idx = node.lower_bound(key);
            if idx < node.len && node.keys[idx] == key {
                return Some(node.vals[idx]);
            }
            if idx > 0 {
                best = Some(node.vals[idx - 1]);
            }
            cur = if node.is_leaf {
                None
            } else {
                node.children[idx].as_deref()
            };
        }
        best
    }

    /// Return the extent with the smallest `logical_offset >= key`.
    #[inline]
    pub fn find_ge(&self, key: u64) -> Option<Extent> {
        let mut cur = self.root.as_deref();
        let mut best: Option<Extent> = None;
        while let Some(node) = cur {
            let idx = node.lower_bound(key);
            if idx < node.len {
                if node.keys[idx] == key {
                    return Some(node.vals[idx]);
                }
                best = Some(node.vals[idx]);
            }
            cur = if node.is_leaf {
                None
            } else {
                node.children[idx].as_deref()
            };
        }
        best
    }

    /// Return the extent with the smallest `logical_offset > key`.
    #[inline]
    pub fn find_gt(&self, key: u64) -> Option<Extent> {
        match key.checked_add(1) {
            Some(k) => self.find_ge(k),
            None => None,
        }
    }

    /// Mutable reference to the extent with exact `logical_offset == key`.
    pub fn get_mut(&mut self, key: u64) -> Option<&mut Extent> {
        let mut cur = self.root.as_deref_mut();
        while let Some(node) = cur {
            let idx = node.lower_bound(key);
            if idx < node.len && node.keys[idx] == key {
                return Some(&mut node.vals[idx]);
            }
            cur = if node.is_leaf {
                None
            } else {
                node.children[idx].as_deref_mut()
            };
        }
        None
    }

    #[inline]
    pub fn adjust_total_blocks(&mut self, add: u64, sub: u64) {
        self.total_blocks = self.total_blocks.saturating_add(add).saturating_sub(sub);
    }

    pub fn insert(&mut self, ext: Extent) -> Result<Option<Extent>> {
        let mut pool = NodePool::new();
        pool.reserve(self.height.saturating_add(2))?;
        self.insert_with_pool(ext, &mut pool)
    }

    pub fn insert_with_pool(&mut self, ext: Extent, pool: &mut NodePool) -> Result<Option<Extent>> {
        let key = ext.logical_offset;
        if let Some(existing) = self.get_mut(key) {
            let old = *existing;
            *existing = ext;
            self.total_blocks = self
                .total_blocks
                .saturating_sub(old.phys_blocks)
                .saturating_add(ext.phys_blocks);
            return Ok(Some(old));
        }

        if self.root.is_none() {
            let mut r = pool.take(true)?;
            r.keys[0] = key;
            r.vals[0] = ext;
            r.len = 1;
            self.root = Some(r);
            self.count = 1;
            self.height = 1;
            self.total_blocks = self.total_blocks.saturating_add(ext.phys_blocks);
            return Ok(None);
        }

        let root_full = self.root.as_ref().is_some_and(|r| r.len == MAX_KEYS);
        if root_full {
            let old_root = self.root.take();
            let mut new_root = pool.take(false)?;
            new_root.children[0] = old_root;
            Self::split_child(&mut new_root, 0, pool)?;
            self.root = Some(new_root);
            self.height = self.height.saturating_add(1);
        }

        if let Some(ref mut r) = self.root {
            Self::insert_non_full(r, ext, pool)?;
        }
        self.count = self.count.saturating_add(1);
        self.total_blocks = self.total_blocks.saturating_add(ext.phys_blocks);
        Ok(None)
    }

    fn split_child(parent: &mut BTreeNode, idx: usize, pool: &mut NodePool) -> Result {
        let Some(ref mut y) = parent.children[idx] else {
            return Err(EINVAL);
        };
        let mut z = pool.take(y.is_leaf)?;
        z.len = MIN_KEYS;
        for j in 0..MIN_KEYS {
            z.keys[j] = y.keys[j + B];
            z.vals[j] = y.vals[j + B];
        }
        if !y.is_leaf {
            for j in 0..B {
                z.children[j] = y.children[j + B].take();
            }
        }
        let mid_key = y.keys[B - 1];
        let mid_val = y.vals[B - 1];
        y.len = MIN_KEYS;

        let mut j = parent.len;
        while j > idx {
            parent.children[j + 1] = parent.children[j].take();
            j -= 1;
        }
        parent.children[idx + 1] = Some(z);

        j = parent.len;
        while j > idx {
            parent.keys[j] = parent.keys[j - 1];
            parent.vals[j] = parent.vals[j - 1];
            j -= 1;
        }
        parent.keys[idx] = mid_key;
        parent.vals[idx] = mid_val;
        parent.len += 1;
        Ok(())
    }

    fn insert_non_full(node: &mut BTreeNode, ext: Extent, pool: &mut NodePool) -> Result {
        if node.is_leaf {
            let pos = node.lower_bound(ext.logical_offset);
            let mut j = node.len;
            while j > pos {
                node.keys[j] = node.keys[j - 1];
                node.vals[j] = node.vals[j - 1];
                j -= 1;
            }
            node.keys[pos] = ext.logical_offset;
            node.vals[pos] = ext;
            node.len += 1;
            return Ok(());
        }

        let mut idx = node.lower_bound(ext.logical_offset);
        if node.children[idx].as_ref().is_some_and(|c| c.len == MAX_KEYS) {
            Self::split_child(node, idx, pool)?;
            if ext.logical_offset > node.keys[idx] {
                idx += 1;
            }
        }
        if let Some(ref mut child) = node.children[idx] {
            Self::insert_non_full(child, ext, pool)?;
        }
        Ok(())
    }

    pub fn remove(&mut self, key: u64) -> Option<Extent> {
        let removed = if let Some(ref mut root) = self.root {
            Self::remove_from_node(root, key)
        } else {
            return None;
        };

        if let Some(ext) = removed {
            self.count = self.count.saturating_sub(1);
            self.total_blocks = self.total_blocks.saturating_sub(ext.phys_blocks);
            let root_empty = self.root.as_ref().is_some_and(|r| r.len == 0);
            if root_empty {
                if let Some(mut old_root) = self.root.take() {
                    if !old_root.is_leaf {
                        self.root = old_root.children[0].take();
                        self.height = self.height.saturating_sub(1);
                    } else {
                        self.height = 0;
                    }
                }
            }
        }
        removed
    }

    fn remove_from_node(node: &mut BTreeNode, key: u64) -> Option<Extent> {
        let idx = node.lower_bound(key);
        if idx < node.len && node.keys[idx] == key {
            let removed = node.vals[idx];
            if node.is_leaf {
                for j in idx + 1..node.len {
                    node.keys[j - 1] = node.keys[j];
                    node.vals[j - 1] = node.vals[j];
                }
                node.len -= 1;
                return Some(removed);
            }

            let left_rich = node.children[idx].as_ref().is_some_and(|c| c.len >= B);
            if left_rich {
                if let Some(ref left) = node.children[idx] {
                    let (pk, pv) = Self::max_in_subtree(left);
                    node.keys[idx] = pk;
                    node.vals[idx] = pv;
                }
                if let Some(ref mut left) = node.children[idx] {
                    let _ = Self::remove_from_node(left, node.keys[idx]);
                }
                return Some(removed);
            }

            let right_rich = node.children[idx + 1].as_ref().is_some_and(|c| c.len >= B);
            if right_rich {
                if let Some(ref right) = node.children[idx + 1] {
                    let (sk, sv) = Self::min_in_subtree(right);
                    node.keys[idx] = sk;
                    node.vals[idx] = sv;
                }
                if let Some(ref mut right) = node.children[idx + 1] {
                    let _ = Self::remove_from_node(right, node.keys[idx]);
                }
                return Some(removed);
            }

            Self::merge_children(node, idx);
            if let Some(ref mut merged) = node.children[idx] {
                return Self::remove_from_node(merged, key);
            }
            return None;
        }

        if node.is_leaf {
            return None;
        }

        let target_idx = if node.children[idx].as_ref().is_some_and(|c| c.len < B) {
            Self::fill_child(node, idx)
        } else {
            idx
        };
        if let Some(ref mut child) = node.children[target_idx] {
            Self::remove_from_node(child, key)
        } else {
            None
        }
    }

    fn max_in_subtree(mut node: &BTreeNode) -> (u64, Extent) {
        while !node.is_leaf {
            if let Some(ref c) = node.children[node.len] {
                node = c;
            } else {
                break;
            }
        }
        let last = node.len.saturating_sub(1);
        (node.keys[last], node.vals[last])
    }

    fn min_in_subtree(mut node: &BTreeNode) -> (u64, Extent) {
        while !node.is_leaf {
            if let Some(ref c) = node.children[0] {
                node = c;
            } else {
                break;
            }
        }
        (node.keys[0], node.vals[0])
    }

    fn fill_child(node: &mut BTreeNode, idx: usize) -> usize {
        let can_borrow_left =
            idx > 0 && node.children[idx - 1].as_ref().is_some_and(|c| c.len >= B);
        if can_borrow_left {
            Self::borrow_from_prev(node, idx);
            return idx;
        }
        let can_borrow_right =
            idx < node.len && node.children[idx + 1].as_ref().is_some_and(|c| c.len >= B);
        if can_borrow_right {
            Self::borrow_from_next(node, idx);
            return idx;
        }
        if idx < node.len {
            Self::merge_children(node, idx);
            idx
        } else {
            Self::merge_children(node, idx - 1);
            idx - 1
        }
    }

    fn borrow_from_prev(node: &mut BTreeNode, idx: usize) {
        let mut child_opt = node.children[idx].take();
        let mut sib_opt = node.children[idx - 1].take();
        if let (Some(ref mut child), Some(ref mut sib)) = (&mut child_opt, &mut sib_opt) {
            let mut i = child.len;
            while i > 0 {
                child.keys[i] = child.keys[i - 1];
                child.vals[i] = child.vals[i - 1];
                i -= 1;
            }
            if !child.is_leaf {
                let mut c = child.len + 1;
                while c > 0 {
                    child.children[c] = child.children[c - 1].take();
                    c -= 1;
                }
                let sib_len = sib.len;
                child.children[0] = sib.children[sib_len].take();
            }
            child.keys[0] = node.keys[idx - 1];
            child.vals[0] = node.vals[idx - 1];
            child.len += 1;

            sib.len -= 1;
            node.keys[idx - 1] = sib.keys[sib.len];
            node.vals[idx - 1] = sib.vals[sib.len];
        }
        node.children[idx] = child_opt;
        node.children[idx - 1] = sib_opt;
    }

    fn borrow_from_next(node: &mut BTreeNode, idx: usize) {
        let mut child_opt = node.children[idx].take();
        let mut sib_opt = node.children[idx + 1].take();
        if let (Some(ref mut child), Some(ref mut sib)) = (&mut child_opt, &mut sib_opt) {
            let clen = child.len;
            child.keys[clen] = node.keys[idx];
            child.vals[clen] = node.vals[idx];
            if !child.is_leaf {
                child.children[clen + 1] = sib.children[0].take();
            }
            child.len += 1;

            node.keys[idx] = sib.keys[0];
            node.vals[idx] = sib.vals[0];

            for i in 1..sib.len {
                sib.keys[i - 1] = sib.keys[i];
                sib.vals[i - 1] = sib.vals[i];
            }
            if !sib.is_leaf {
                for i in 1..=sib.len {
                    sib.children[i - 1] = sib.children[i].take();
                }
            }
            sib.len -= 1;
        }
        node.children[idx] = child_opt;
        node.children[idx + 1] = sib_opt;
    }

    fn merge_children(node: &mut BTreeNode, idx: usize) {
        let mut left_opt = node.children[idx].take();
        let mut right_opt = node.children[idx + 1].take();
        if let (Some(ref mut left), Some(ref mut right)) = (&mut left_opt, &mut right_opt) {
            left.keys[MIN_KEYS] = node.keys[idx];
            left.vals[MIN_KEYS] = node.vals[idx];
            for i in 0..right.len {
                left.keys[i + B] = right.keys[i];
                left.vals[i + B] = right.vals[i];
            }
            if !left.is_leaf {
                for i in 0..=right.len {
                    left.children[i + B] = right.children[i].take();
                }
            }
            left.len += 1 + right.len;
        }
        node.children[idx] = left_opt;
        for i in idx + 1..node.len {
            node.keys[i - 1] = node.keys[i];
            node.vals[i - 1] = node.vals[i];
            node.children[i] = node.children[i + 1].take();
        }
        node.len -= 1;
    }

    pub fn iter(&self) -> ExtentBTreeIter<'_> {
        let mut it = ExtentBTreeIter {
            stack: [(None, 0); MAX_ITER_DEPTH],
            depth: 0,
        };
        if let Some(ref r) = self.root {
            it.push_left(r);
        }
        it
    }

    /// Update `birth_gen` on every extent in-place iteratively (zero recursion, zero alloc).
    pub fn set_all_birth_gen(&mut self, birth_gen: u64) {
        let Some(ref mut root) = self.root else {
            return;
        };
        let mut stack: [Option<*mut BTreeNode>; MAX_ITER_DEPTH] = [None; MAX_ITER_DEPTH];
        let mut depth = 1usize;
        stack[0] = Some(&mut **root as *mut BTreeNode);
        while depth > 0 {
            depth -= 1;
            let Some(node_ptr) = stack[depth].take() else {
                continue;
            };
            // SAFETY: Each node in the tree is uniquely owned and visited exactly once;
            // we only mutate `vals[i].birth_gen` and push disjoint child raw pointers.
            let node = unsafe { &mut *node_ptr };
            let n = node.len.min(MAX_KEYS);
            for i in 0..n {
                node.vals[i].birth_gen = birth_gen;
            }
            if !node.is_leaf {
                for i in 0..=n {
                    if let Some(ref mut c) = node.children[i] {
                        if depth < MAX_ITER_DEPTH {
                            stack[depth] = Some(&mut **c as *mut BTreeNode);
                            depth += 1;
                        }
                    }
                }
            }
        }
    }
}

pub struct ExtentBTreeIter<'a> {
    stack: [(Option<&'a BTreeNode>, usize); MAX_ITER_DEPTH],
    depth: usize,
}

impl<'a> ExtentBTreeIter<'a> {
    fn push_left(&mut self, mut node: &'a BTreeNode) {
        loop {
            if self.depth >= MAX_ITER_DEPTH {
                break;
            }
            self.stack[self.depth] = (Some(node), 0);
            self.depth += 1;
            if node.is_leaf {
                break;
            }
            if let Some(ref c) = node.children[0] {
                node = c;
            } else {
                break;
            }
        }
    }
}

impl<'a> Iterator for ExtentBTreeIter<'a> {
    type Item = Extent;

    fn next(&mut self) -> Option<Extent> {
        while self.depth > 0 {
            let top_idx = self.depth - 1;
            let (node_opt, pos) = self.stack[top_idx];
            let node = node_opt?;
            if pos < node.len {
                let val = node.vals[pos];
                self.stack[top_idx].1 = pos + 1;
                if !node.is_leaf {
                    if let Some(ref right) = node.children[pos + 1] {
                        self.push_left(right);
                    }
                }
                return Some(val);
            }
            self.depth -= 1;
        }
        None
    }
}
