//! Exercise each crate's FFI allocation boundary without a GPU runtime.
//! Compile separately because the two backends have different native ABIs.
#[cfg_attr(tp2, path = "../tp2/src/ffi.rs")]
#[cfg_attr(not(tp2), path = "../src/ffi.rs")]
mod ffi;

use std::ffi::{c_char, c_int, c_void};

// Simulate a backend that reports success without a usable pointer.
#[no_mangle]
unsafe extern "C" fn fc_malloc_host(out: *mut *mut c_void, bytes: usize) -> c_int {
    if bytes == 17 {
        static STORAGE: [i32; 5] = [0; 5];
        // Deliberately misaligned. The constructor must reject it before use.
        unsafe { *out = STORAGE.as_ptr().cast::<u8>().add(1).cast_mut().cast() };
    }
    0
}

#[no_mangle]
extern "C" fn fc_free_host(_: *mut c_void) -> c_int {
    0
}

#[no_mangle]
extern "C" fn fc_last_error_string() -> *const c_char {
    c"mock backend".as_ptr()
}

#[test]
#[should_panic(expected = "host allocation returned null")]
fn rejects_null_pinned_memory() {
    let _ = ffi::PinnedHostBuf::alloc(16);
}

#[test]
#[should_panic(expected = "misaligned host allocation")]
fn rejects_misaligned_pinned_memory() {
    let _ = ffi::PinnedHostBuf::alloc(17);
}

#[test]
fn host_pages_are_aligned_zeroed_and_bounded() {
    extern "C" {
        fn free(ptr: *mut c_void);
    }
    for invalid in [0, 4095, isize::MAX as usize + 1, usize::MAX] {
        assert!(std::panic::catch_unwind(|| ffi::alloc_page_aligned_zeroed(invalid)).is_err());
    }
    for size in [4096, 8192] {
        let ptr = ffi::alloc_page_aligned_zeroed(size).as_ptr();
        assert_eq!(ptr as usize % 4096, 0);
        // SAFETY: alloc initializes the full region and uses posix_memalign.
        unsafe {
            assert!(std::slice::from_raw_parts(ptr, size)
                .iter()
                .all(|&b| b == 0));
            free(ptr.cast());
        }
    }
}
