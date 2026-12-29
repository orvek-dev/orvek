//! Real OS memory telemetry (`proc_pid_rusage` on macOS, `/proc/self/statm` on Linux,
//! `K32GetProcessMemoryInfo` on Windows) and `mimalloc v2` explicit purge helper.

#[cfg(any(unix, target_os = "windows"))]
use std::mem::MaybeUninit;

// Ensure `libmimalloc-sys` static library (`mi_collect`) stays linked even in unit tests.
use libmimalloc_sys as _;

#[derive(Debug, Clone, Copy, Default)]
pub struct MemSnapshot {
    /// macOS `ri_phys_footprint` / Linux private RSS (dirty physical memory).
    pub phys_footprint: u64,
    /// macOS `ri_lifetime_max_phys_footprint` / Linux peak RSS.
    pub peak_phys_footprint: u64,
    /// Total resident memory INCLUDING clean shared `mmap` file pages (`ps` RSS).
    pub resident_size: u64,
    /// POSIX `getrusage(RUSAGE_SELF).ru_maxrss` in bytes.
    pub ru_maxrss: u64,
}

impl MemSnapshot {
    pub fn phys_mb(&self) -> f64 {
        self.phys_footprint as f64 / (1024.0 * 1024.0)
    }
    pub fn peak_phys_mb(&self) -> f64 {
        self.peak_phys_footprint as f64 / (1024.0 * 1024.0)
    }
    pub fn rss_mb(&self) -> f64 {
        self.resident_size as f64 / (1024.0 * 1024.0)
    }
    pub fn maxrss_mb(&self) -> f64 {
        self.ru_maxrss as f64 / (1024.0 * 1024.0)
    }
}

pub fn snapshot() -> MemSnapshot {
    let mut snap = MemSnapshot::default();

    #[cfg(target_os = "macos")]
    unsafe {
        let pid = libc::getpid();
        let mut info = MaybeUninit::<libc::rusage_info_v4>::zeroed();
        let rc = libc::proc_pid_rusage(
            pid,
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr() as *mut libc::rusage_info_t,
        );
        if rc == 0 {
            let info = info.assume_init();
            snap.phys_footprint = info.ri_phys_footprint;
            snap.peak_phys_footprint = info.ri_lifetime_max_phys_footprint;
            snap.resident_size = info.ri_resident_size;
        }

        let mut ru = MaybeUninit::<libc::rusage>::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) == 0 {
            let ru = ru.assume_init();
            snap.ru_maxrss = ru.ru_maxrss as u64;
        }
    }

    #[cfg(target_os = "linux")]
    unsafe {
        let mut ru = MaybeUninit::<libc::rusage>::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) == 0 {
            let ru = ru.assume_init();
            snap.ru_maxrss = (ru.ru_maxrss as u64) * 1024;
            snap.peak_phys_footprint = snap.ru_maxrss;
        }
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            let mut it = statm.split_whitespace();
            let _size = it.next();
            if let (Some(res), Some(shared)) = (it.next(), it.next())
                && let (Ok(res_pages), Ok(shared_pages)) =
                    (res.parse::<u64>(), shared.parse::<u64>())
            {
                let page_sz = libc::sysconf(libc::_SC_PAGESIZE).max(4096) as u64;
                snap.resident_size = res_pages * page_sz;
                snap.phys_footprint = res_pages.saturating_sub(shared_pages) * page_sz;
            }
        }
    }

    #[cfg(all(unix, not(any(target_os = "macos", target_os = "linux"))))]
    unsafe {
        let mut ru = MaybeUninit::<libc::rusage>::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) == 0 {
            let ru = ru.assume_init();
            snap.ru_maxrss = (ru.ru_maxrss as u64) * 1024;
            snap.resident_size = snap.ru_maxrss;
            snap.phys_footprint = snap.ru_maxrss;
            snap.peak_phys_footprint = snap.ru_maxrss;
        }
    }

    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct ProcessMemoryCountersEx {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
            private_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCountersEx,
                cb: u32,
            ) -> i32;
        }
        unsafe {
            let mut pmc = MaybeUninit::<ProcessMemoryCountersEx>::zeroed();
            let cb = std::mem::size_of::<ProcessMemoryCountersEx>() as u32;
            (*pmc.as_mut_ptr()).cb = cb;
            if K32GetProcessMemoryInfo(GetCurrentProcess(), pmc.as_mut_ptr(), cb) != 0 {
                let pmc = pmc.assume_init();
                snap.resident_size = pmc.working_set_size as u64;
                snap.ru_maxrss = pmc.peak_working_set_size as u64;
                snap.peak_phys_footprint = pmc.peak_working_set_size as u64;
                snap.phys_footprint = pmc.private_usage as u64;
            }
        }
    }

    snap
}

/// Ask Windows to trim clean resident pages from the process working set on idle.
#[cfg(target_os = "windows")]
pub(crate) fn trim_windows_working_set() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32EmptyWorkingSet(process: *mut core::ffi::c_void) -> i32;
    }
    unsafe {
        let _ = K32EmptyWorkingSet(GetCurrentProcess());
    }
}

unsafe extern "C" {
    fn mi_collect(force: bool);
    fn mi_option_set(option: std::ffi::c_int, value: std::ffi::c_long);
}

/// Configure `mimalloc v2` for minimal resident & idle physical memory in long-lived daemons:
/// - disables eager 4 MiB segment / arena commits,
/// - enables immediate OS page decommit (`purge_delay = 0`, `arena_purge_mult = 1`),
/// - purges abandoned thread segments immediately when short-lived worker threads exit, and
/// - disables transparent huge pages.
pub fn configure_low_memory_allocator() {
    // Discriminants match `enum mi_option_e` in `libmimalloc-sys` v2 (`mimalloc.h`).
    const MI_OPTION_EAGER_COMMIT: std::ffi::c_int = 3;
    const MI_OPTION_ARENA_EAGER_COMMIT: std::ffi::c_int = 4;
    const MI_OPTION_PURGE_DECOMMITS: std::ffi::c_int = 5;
    const MI_OPTION_ABANDONED_PAGE_PURGE: std::ffi::c_int = 12;
    const MI_OPTION_PURGE_DELAY: std::ffi::c_int = 15;
    const MI_OPTION_MAX_SEGMENT_RECLAIM: std::ffi::c_int = 21;
    const MI_OPTION_ARENA_PURGE_MULT: std::ffi::c_int = 24;
    const MI_OPTION_ALLOW_THP: std::ffi::c_int = 37;
    unsafe {
        mi_option_set(MI_OPTION_EAGER_COMMIT, 0);
        mi_option_set(MI_OPTION_ARENA_EAGER_COMMIT, 0);
        mi_option_set(MI_OPTION_PURGE_DECOMMITS, 1);
        mi_option_set(MI_OPTION_ABANDONED_PAGE_PURGE, 1);
        mi_option_set(MI_OPTION_PURGE_DELAY, 0);
        mi_option_set(MI_OPTION_MAX_SEGMENT_RECLAIM, 100);
        mi_option_set(MI_OPTION_ARENA_PURGE_MULT, 1);
        mi_option_set(MI_OPTION_ALLOW_THP, 0);
    }
}

/// Force mimalloc to reclaim and purge freed pages back to the OS immediately.
#[inline]
pub fn mimalloc_collect() {
    unsafe {
        mi_collect(true);
    }
}

/// Disable Linux Transparent Huge Pages (2 MiB) for the current process so `mimalloc v2`
/// segments do not round small daemon heap allocations up into multi-MiB huge pages.
pub fn disable_linux_thp() {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::prctl(libc::PR_SET_THP_DISABLE, 1, 0, 0, 0);
    }
}
