//! Zero-copy CAS shard (`.ridx`) and merged routing super-index (`world.ridx`) storage engine.

pub mod format;
pub mod io_util;
pub mod mem;
pub mod shard;
pub mod world;

pub use format::*;
pub use io_util::{
    CasFileLock, HashingWriter, LineIndex, align_up, atomic_replace_file, canonicalize_clean,
    clean_rust_doc, default_global_shards_dir, publish_cas_shard, publish_world_atomic,
    publish_world_via_pointer, read_doc_comment, read_file_slice, resolve_world_data_path,
    stat_file_sig, strip_windows_verbatim, world_file_sig,
};
pub use mem::{
    MemSnapshot, configure_low_memory_allocator, disable_linux_thp, mimalloc_collect, snapshot,
};
pub use shard::{MmapShard, ShardSliceView, SiblingModRebinds};
pub use world::{MmapWorld, ShardCache, WorldHeaderInfo, inspect_world_header};

/// Compact, zero-allocation, worst-case `O(N log N)` unstable sort (iterative heapsort) via a
/// type-erased comparator reference. Avoids Rust stdlib's ~6 KiB per-type `ipnsort`
/// monomorphization bloat on cold/UI/result arrays while guaranteeing `O(N log N)` worst-case
/// time on adversarial inputs.
#[inline]
pub fn sort_unstable_by_cmp<T>(slice: &mut [T], mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering) {
    #[inline(never)]
    fn heapsort<T>(slice: &mut [T], cmp: &mut dyn FnMut(&T, &T) -> std::cmp::Ordering) {
        let len = slice.len();
        if len < 2 {
            return;
        }
        #[inline]
        fn sift_down<T>(
            slice: &mut [T],
            mut root: usize,
            end: usize,
            cmp: &mut dyn FnMut(&T, &T) -> std::cmp::Ordering,
        ) {
            loop {
                let left = root * 2 + 1;
                if left >= end {
                    break;
                }
                let mut largest = left;
                let right = left + 1;
                if right < end && cmp(&slice[left], &slice[right]) == std::cmp::Ordering::Less {
                    largest = right;
                }
                if cmp(&slice[root], &slice[largest]) == std::cmp::Ordering::Less {
                    slice.swap(root, largest);
                    root = largest;
                } else {
                    break;
                }
            }
        }
        let mut start = len / 2;
        while start > 0 {
            start -= 1;
            sift_down(slice, start, len, cmp);
        }
        let mut end = len;
        while end > 1 {
            end -= 1;
            slice.swap(0, end);
            sift_down(slice, 0, end, cmp);
        }
    }
    heapsort(slice, &mut cmp);
}

#[cfg(test)]
mod sort_tests {
    use super::sort_unstable_by_cmp;

    #[test]
    fn sort_unstable_by_cmp_edge_cases_and_permutations() {
        let mut empty: Vec<i32> = vec![];
        sort_unstable_by_cmp(&mut empty, i32::cmp);
        assert!(empty.is_empty());

        let mut single = vec![42];
        sort_unstable_by_cmp(&mut single, i32::cmp);
        assert_eq!(single, vec![42]);

        for n in [2usize, 3, 7, 16, 100, 513] {
            let mut asc: Vec<u32> = (0..n as u32).collect();
            let mut desc: Vec<u32> = (0..n as u32).rev().collect();
            let mut dups: Vec<u32> = (0..n as u32).map(|x| x % 7).collect();
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
            let mut rand_vals: Vec<u32> = (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 32) as u32
                })
                .collect();
            for v in [&mut asc, &mut desc, &mut dups, &mut rand_vals] {
                let mut expected = v.clone();
                expected.sort_unstable();
                sort_unstable_by_cmp(v, u32::cmp);
                assert_eq!(*v, expected);
            }
        }
    }
}
