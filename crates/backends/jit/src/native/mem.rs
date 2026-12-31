//! Zero-dependency W^X executable memory arena for the native JIT.
//!
//! Maps page-aligned executable memory directly through the OS:
//! - macOS AArch64: `mmap(MAP_JIT)` + per-thread `pthread_jit_write_protect_np`
//!   + `sys_icache_invalidate`;
//! - macOS x86-64 & Linux (AArch64/x86-64): `mmap(PROT_READ|PROT_WRITE)` -> copy
//!   -> `mprotect(PROT_READ|PROT_EXEC)` (+ `__clear_cache` on AArch64 Linux);
//! - Windows (x86-64/AArch64): `VirtualAlloc(PAGE_READWRITE)` -> copy ->
//!   `VirtualProtect(PAGE_EXECUTE_READ)` + `FlushInstructionCache`.
//!
//! Unmaps cleanly on [`Drop`].

use std::ffi::c_void;
use std::ptr::NonNull;

/// Immutable, thread-safe executable code and read-only data buffer.
///
/// Function pointers derived from [`Self::ptr_at`] remain valid for the
/// lifetime of this arena.
pub(crate) struct CodeArena {
    base: NonNull<u8>,
    mapped_len: usize,
    code_len: usize,
}

// Once finalized, the mapped pages are strictly read-only and executable;
// any thread may invoke entry points concurrently.
unsafe impl Send for CodeArena {}
unsafe impl Sync for CodeArena {}

impl CodeArena {
    /// Copies `bytes` (machine code followed by any inline read-only tables)
    /// into a freshly mapped executable W^X region and flushes the icache.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let page = page_size();
        let len = bytes.len().max(1);
        let mapped_len = len
            .checked_add(page - 1)
            .map(|n| n & !(page - 1))
            .ok_or_else(|| "executable arena size overflow".to_owned())?;

        let raw = unsafe { alloc_rx_buffer(mapped_len, bytes)? };
        let base = NonNull::new(raw)
            .ok_or_else(|| "OS returned null pointer for executable arena".to_owned())?;
        Ok(Self {
            base,
            mapped_len,
            code_len: bytes.len(),
        })
    }

    /// Returns the runtime address of byte offset `offset` inside the arena.
    #[inline]
    pub(crate) fn addr_at(&self, offset: usize) -> usize {
        debug_assert!(offset < self.code_len);
        (self.base.as_ptr() as usize) + offset
    }

    /// Total bytes emitted (code + read-only data) before page rounding.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.code_len
    }
}

impl Drop for CodeArena {
    fn drop(&mut self) {
        unsafe {
            free_rx_buffer(self.base.as_ptr(), self.mapped_len);
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod os {
    use super::c_void;

    const PROT_READ: i32 = 0x01;
    const PROT_WRITE: i32 = 0x02;
    const PROT_EXEC: i32 = 0x04;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_JIT: i32 = 0x0800;
    const MAP_ANON: i32 = 0x1000;
    const SC_PAGESIZE: i32 = 29;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
        fn pthread_jit_write_protect_np(enabled: i32);
        fn sys_icache_invalidate(start: *mut c_void, len: usize);
    }

    struct JitWriteGuard;

    impl JitWriteGuard {
        #[inline]
        fn enter() -> Self {
            unsafe { pthread_jit_write_protect_np(0) };
            Self
        }
    }

    impl Drop for JitWriteGuard {
        #[inline]
        fn drop(&mut self) {
            unsafe { pthread_jit_write_protect_np(1) };
        }
    }

    pub(super) fn page_size() -> usize {
        let sz = unsafe { sysconf(SC_PAGESIZE) };
        if sz > 0 { sz as usize } else { 16384 }
    }

    pub(super) unsafe fn alloc_rx_buffer(
        mapped_len: usize,
        bytes: &[u8],
    ) -> Result<*mut u8, String> {
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                mapped_len,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANON | MAP_JIT,
                -1,
                0,
            )
        };
        if ptr as usize == usize::MAX {
            return Err(format!(
                "mmap(MAP_JIT, {mapped_len} bytes) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        {
            let _guard = JitWriteGuard::enter();
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            }
        }
        unsafe {
            sys_icache_invalidate(ptr, bytes.len());
        }
        Ok(ptr.cast::<u8>())
    }

    pub(super) unsafe fn free_rx_buffer(ptr: *mut u8, mapped_len: usize) {
        let _ = unsafe { munmap(ptr.cast::<c_void>(), mapped_len) };
    }
}

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
mod os {
    use super::c_void;

    const PROT_READ: i32 = 0x01;
    const PROT_WRITE: i32 = 0x02;
    const PROT_EXEC: i32 = 0x04;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_ANON: i32 = 0x1000;
    const SC_PAGESIZE: i32 = 29;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
    }

    pub(super) fn page_size() -> usize {
        let sz = unsafe { sysconf(SC_PAGESIZE) };
        if sz > 0 { sz as usize } else { 4096 }
    }

    pub(super) unsafe fn alloc_rx_buffer(
        mapped_len: usize,
        bytes: &[u8],
    ) -> Result<*mut u8, String> {
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                mapped_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        if ptr as usize == usize::MAX {
            return Err(format!(
                "mmap({mapped_len} bytes) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            if mprotect(ptr, mapped_len, PROT_READ | PROT_EXEC) != 0 {
                let err = std::io::Error::last_os_error();
                let _ = munmap(ptr, mapped_len);
                return Err(format!("mprotect(PROT_READ|PROT_EXEC) failed: {err}"));
            }
        }
        Ok(ptr.cast::<u8>())
    }

    pub(super) unsafe fn free_rx_buffer(ptr: *mut u8, mapped_len: usize) {
        let _ = unsafe { munmap(ptr.cast::<c_void>(), mapped_len) };
    }
}

#[cfg(target_os = "linux")]
mod os {
    use super::c_void;

    const PROT_READ: i32 = 0x01;
    const PROT_WRITE: i32 = 0x02;
    const PROT_EXEC: i32 = 0x04;
    const MAP_PRIVATE: i32 = 0x0002;
    const MAP_ANONYMOUS: i32 = 0x0020;
    const SC_PAGESIZE: i32 = 30;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn sysconf(name: i32) -> isize;
        #[cfg(target_arch = "aarch64")]
        fn __clear_cache(start: *mut c_void, end: *mut c_void);
    }

    pub(super) fn page_size() -> usize {
        let sz = unsafe { sysconf(SC_PAGESIZE) };
        if sz > 0 { sz as usize } else { 4096 }
    }

    pub(super) unsafe fn alloc_rx_buffer(
        mapped_len: usize,
        bytes: &[u8],
    ) -> Result<*mut u8, String> {
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                mapped_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr as usize == usize::MAX {
            return Err(format!(
                "mmap({mapped_len} bytes) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            if mprotect(ptr, mapped_len, PROT_READ | PROT_EXEC) != 0 {
                let err = std::io::Error::last_os_error();
                let _ = munmap(ptr, mapped_len);
                return Err(format!("mprotect(PROT_READ|PROT_EXEC) failed: {err}"));
            }
            #[cfg(target_arch = "aarch64")]
            __clear_cache(ptr, ptr.cast::<u8>().add(bytes.len()).cast::<c_void>());
        }
        Ok(ptr.cast::<u8>())
    }

    pub(super) unsafe fn free_rx_buffer(ptr: *mut u8, mapped_len: usize) {
        let _ = unsafe { munmap(ptr.cast::<c_void>(), mapped_len) };
    }
}

#[cfg(target_os = "windows")]
mod os {
    use super::c_void;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        fn VirtualProtect(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn FlushInstructionCache(
            h_process: *mut c_void,
            lp_base_address: *const c_void,
            dw_size: usize,
        ) -> i32;
    }

    pub(super) fn page_size() -> usize {
        4096
    }

    pub(super) unsafe fn alloc_rx_buffer(
        mapped_len: usize,
        bytes: &[u8],
    ) -> Result<*mut u8, String> {
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                mapped_len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        if ptr.is_null() {
            return Err(format!(
                "VirtualAlloc({mapped_len} bytes) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            let mut old_protect = 0u32;
            if VirtualProtect(ptr, mapped_len, PAGE_EXECUTE_READ, &mut old_protect) == 0 {
                let err = std::io::Error::last_os_error();
                let _ = VirtualFree(ptr, 0, MEM_RELEASE);
                return Err(format!("VirtualProtect(PAGE_EXECUTE_READ) failed: {err}"));
            }
            let _ = FlushInstructionCache(GetCurrentProcess(), ptr, bytes.len());
        }
        Ok(ptr.cast::<u8>())
    }

    pub(super) unsafe fn free_rx_buffer(ptr: *mut u8, _mapped_len: usize) {
        let _ = unsafe { VirtualFree(ptr.cast::<c_void>(), 0, MEM_RELEASE) };
    }
}

#[cfg(not(any(
    all(
        target_os = "macos",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ),
    target_os = "linux",
    target_os = "windows"
)))]
mod os {
    pub(super) fn page_size() -> usize {
        4096
    }

    pub(super) unsafe fn alloc_rx_buffer(
        _mapped_len: usize,
        _bytes: &[u8],
    ) -> Result<*mut u8, String> {
        Err("native executable arena is not implemented on this OS".into())
    }

    pub(super) unsafe fn free_rx_buffer(_ptr: *mut u8, _mapped_len: usize) {}
}

use os::{alloc_rx_buffer, free_rx_buffer, page_size};
