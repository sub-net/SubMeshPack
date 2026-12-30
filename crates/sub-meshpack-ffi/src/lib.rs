//! Panic-safe C ABI for packing GLB bytes and unpacking SMP bytes to GLB.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_meshpack_core::{
    pack_glb, pack_glb_with_options, unpack_glb, EncodeOptions, IndexMode, NormalPrecision,
};

pub const SUB_MESHPACK_OK: i32 = 0;
pub const SUB_MESHPACK_ERR_NULL: i32 = -1;
pub const SUB_MESHPACK_ERR_ARG: i32 = -2;
pub const SUB_MESHPACK_ERR_CODEC: i32 = -3;
pub const SUB_MESHPACK_ERR_PANIC: i32 = -4;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_CSTR: &[u8] = b"internal panic\0";

enum Slot {
    Empty,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<Slot> = const { RefCell::new(Slot::Empty) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(0) };
}

fn clear_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = Slot::Empty;
        }
    });
    set_code(SUB_MESHPACK_OK);
}

fn set_code(code: i32) {
    let _ = LAST_CODE.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = code;
        }
    });
}

fn set_static(msg: &'static [u8]) {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut g) = slot.try_borrow_mut() {
            *g = Slot::Static(msg);
        }
    });
}

fn set_error(code: i32, msg: impl Into<String>) {
    set_code(code);
    let mut text = msg.into();
    if text.as_bytes().contains(&0) {
        text = text.replace('\0', " ");
    }
    let slot = match CString::new(text) {
        Ok(c) => Slot::Owned(c),
        Err(_) => Slot::Static(b"codec error\0"),
    };
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut g) = cell.try_borrow_mut() {
            *g = slot;
        }
    });
}

fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_code(SUB_MESHPACK_ERR_PANIC);
    set_static(PANIC_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        set_error(SUB_MESHPACK_ERR_PANIC, msg);
        drop(payload);
    }));
}

unsafe fn copy_in(data: *const u8, len: usize) -> Result<Vec<u8>, (i32, &'static str)> {
    if data.is_null() {
        return Err((SUB_MESHPACK_ERR_NULL, "null input pointer"));
    }
    if len == 0 {
        return Err((SUB_MESHPACK_ERR_ARG, "empty input"));
    }
    if len > isize::MAX as usize {
        return Err((SUB_MESHPACK_ERR_ARG, "input length too large"));
    }
    Ok(unsafe { slice::from_raw_parts(data, len) }.to_vec())
}

fn leak_buf(bytes: Vec<u8>, out: *mut *mut u8, out_len: *mut usize) -> i32 {
    if out.is_null() || out_len.is_null() {
        set_error(SUB_MESHPACK_ERR_NULL, "null output pointer");
        return SUB_MESHPACK_ERR_NULL;
    }
    let mut boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    core::mem::forget(boxed);
    unsafe {
        out.write(ptr);
        out_len.write(len);
    }
    clear_error();
    SUB_MESHPACK_OK
}

fn run_codec(
    input: *const u8,
    input_len: usize,
    out: *mut *mut u8,
    out_len: *mut usize,
    op: fn(&[u8]) -> Result<Vec<u8>, &'static str>,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out.is_null() || out_len.is_null() {
            set_error(SUB_MESHPACK_ERR_NULL, "null output pointer");
            return SUB_MESHPACK_ERR_NULL;
        }
        let owned = match unsafe { copy_in(input, input_len) } {
            Ok(v) => v,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        match op(&owned) {
            Ok(bytes) => leak_buf(bytes, out, out_len),
            Err(msg) => {
                set_error(SUB_MESHPACK_ERR_CODEC, msg);
                SUB_MESHPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_MESHPACK_ERR_PANIC
        }
    }
}

#[no_mangle]
pub extern "C" fn sub_meshpack_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[no_mangle]
pub extern "C" fn sub_meshpack_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(g) => match &*g {
                    Slot::Empty => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    Slot::Static(b) => b.as_ptr().cast::<c_char>(),
                    Slot::Owned(c) => c.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(p) => p,
        Err(payload) => {
            record_panic(payload);
            PANIC_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

#[no_mangle]
pub extern "C" fn sub_meshpack_error_code() -> i32 {
    LAST_CODE
        .try_with(|slot| {
            slot.try_borrow()
                .map(|g| *g)
                .unwrap_or(SUB_MESHPACK_ERR_PANIC)
        })
        .unwrap_or(SUB_MESHPACK_ERR_PANIC)
}

/// # Safety
/// `glb` must be readable for `glb_len` bytes. `out` and `out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_meshpack_pack(
    glb: *const u8,
    glb_len: usize,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_codec(glb, glb_len, out, out_len, pack_glb)
}

/// # Safety
/// `glb` must be readable for `glb_len` bytes. `out` and `out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_meshpack_pack_profile(
    glb: *const u8,
    glb_len: usize,
    pos_bits: u8,
    normal_bits: u8,
    meshlets: u8,
    global_grid: u8,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_error();
        if out.is_null() || out_len.is_null() {
            set_error(SUB_MESHPACK_ERR_NULL, "null output pointer");
            return SUB_MESHPACK_ERR_NULL;
        }
        let pb = if pos_bits == 0 { 16 } else { pos_bits };
        if !(12..=16).contains(&pb) {
            set_error(SUB_MESHPACK_ERR_ARG, "pos_bits must be 12..=16 or 0");
            return SUB_MESHPACK_ERR_ARG;
        }
        let nb = if normal_bits == 0 { 10 } else { normal_bits };
        let normal_precision = match NormalPrecision::from_bits(nb) {
            Ok(p) => p,
            Err(_) => {
                set_error(SUB_MESHPACK_ERR_ARG, "normal_bits must be 8, 10, or 0");
                return SUB_MESHPACK_ERR_ARG;
            }
        };
        let owned = match unsafe { copy_in(glb, glb_len) } {
            Ok(v) => v,
            Err((code, msg)) => {
                set_error(code, msg);
                return code;
            }
        };
        let opts = EncodeOptions {
            pos_bits: pb,
            normal_precision,
            index_mode: if meshlets != 0 {
                IndexMode::Meshlets
            } else {
                IndexMode::Auto
            },
            global_grid: global_grid != 0,
            ..EncodeOptions::default()
        };
        match pack_glb_with_options(&owned, &opts) {
            Ok(bytes) => leak_buf(bytes, out, out_len),
            Err(msg) => {
                set_error(SUB_MESHPACK_ERR_CODEC, msg);
                SUB_MESHPACK_ERR_CODEC
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_MESHPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `smp` must be readable for `smp_len` bytes. `out` and `out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_meshpack_unpack(
    smp: *const u8,
    smp_len: usize,
    out: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_codec(smp, smp_len, out, out_len, unpack_glb)
}

/// # Safety
/// If `buf` is non-null it must be a buffer previously returned by pack or unpack
/// with the same `len`, and must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_meshpack_free(buf: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.is_null() {
            return;
        }
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len)));
        }
    }));
}
