//! Centralized standard-library primitive, smart-pointer wrapper, and format-macro tables
//! preserving exact per-category variant semantics across `rsym-resolve`.

/// Signed integer primitive names (`i8`..=`i128`, `isize`).
#[inline]
pub(crate) fn is_signed_int_prim(name: &str) -> bool {
    matches!(name, "i8" | "i16" | "i32" | "i64" | "i128" | "isize")
}

/// Unsigned integer primitive names (`u8`..=`u128`, `usize`).
#[inline]
pub(crate) fn is_unsigned_int_prim(name: &str) -> bool {
    matches!(name, "u8" | "u16" | "u32" | "u64" | "u128" | "usize")
}

/// Any integer primitive name (`i8`..=`isize`, `u8`..=`usize`).
#[inline]
pub(crate) fn is_int_prim(name: &str) -> bool {
    is_signed_int_prim(name) || is_unsigned_int_prim(name)
}

/// Stable floating-point primitive names (`f32`, `f64`).
#[inline]
pub(crate) fn is_float_prim(name: &str) -> bool {
    matches!(name, "f32" | "f64")
}

/// Extended floating-point primitive names including `f16` and `f128`.
#[inline]
pub(crate) fn is_float_prim_ext(name: &str) -> bool {
    matches!(name, "f16" | "f32" | "f64" | "f128")
}

#[inline]
fn is_valid_radix_mantissa(body: &str, radix: u8) -> bool {
    let mut has_digit = false;
    for &b in body.as_bytes() {
        let ok = match radix {
            16 => b.is_ascii_hexdigit(),
            8 => matches!(b, b'0'..=b'7'),
            2 => matches!(b, b'0' | b'1'),
            _ => false,
        };
        if ok {
            has_digit = true;
        } else if b != b'_' {
            return false;
        }
    }
    has_digit
}

#[inline]
fn is_valid_decimal_mantissa(body: &str) -> Option<bool> {
    let bytes = body.as_bytes();
    if !bytes.first().is_some_and(u8::is_ascii_digit) {
        return None;
    }
    let mut i = 0usize;
    let mut is_float = false;
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        is_float = true;
        i += 1;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        is_float = true;
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let mut has_exp_digit = false;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            if bytes[i].is_ascii_digit() {
                has_exp_digit = true;
            }
            i += 1;
        }
        if !has_exp_digit {
            return None;
        }
    }
    (i == bytes.len()).then_some(is_float)
}

#[inline]
fn strip_radix_prefix(s: &str) -> Option<(u8, &str)> {
    s.strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .map(|b| (16, b))
        .or_else(|| {
            s.strip_prefix("0b")
                .or_else(|| s.strip_prefix("0B"))
                .map(|b| (2, b))
        })
        .or_else(|| {
            s.strip_prefix("0o")
                .or_else(|| s.strip_prefix("0O"))
                .map(|b| (8, b))
        })
}

/// Extract an explicit Rust numeric literal type suffix (`u32`, `i64`, `usize`, `f32`, `f64`, ...)
/// from a single numeric literal token (optionally prefixed with unary `-`), respecting radix
/// prefixes (`0x`, `0b`, `0o`) so hex literals like `0xff32` or `0xf64` and non-literal
/// expressions like `1 + 0xff32` or `0xff as f32` are never misclassified.
#[inline]
pub(crate) fn parse_numeric_literal_suffix(raw: &str) -> Option<&'static str> {
    let s = raw.trim();
    let s = s.strip_prefix('-').map_or(s, str::trim_start);
    if !s.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        return None;
    }
    if let Some((radix, body)) = strip_radix_prefix(s) {
        for &suf in &[
            "usize", "isize", "u128", "i128", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8",
        ] {
            if let Some(mantissa) = body.strip_suffix(suf)
                && is_valid_radix_mantissa(mantissa, radix)
            {
                return Some(suf);
            }
        }
        return None;
    }
    for &suf in &[
        "usize", "isize", "u128", "i128", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8",
    ] {
        if let Some(mantissa) = s.strip_suffix(suf)
            && is_valid_decimal_mantissa(mantissa) == Some(false)
        {
            return Some(suf);
        }
    }
    for &suf in &["f128", "f64", "f32", "f16"] {
        if let Some(mantissa) = s.strip_suffix(suf)
            && is_valid_decimal_mantissa(mantissa).is_some()
        {
            return Some(suf);
        }
    }
    None
}

/// Classify a single Rust numeric literal token (including unary `-`, radix prefixes, and
/// decimal scientific notation like `1e3`) into its explicit suffix type or default `i32`/`f64`.
/// Returns `None` for non-literal expressions such as `0xff as f32` or `1 + 0xff32`.
#[inline]
pub(crate) fn infer_numeric_literal_type(raw: &str) -> Option<&'static str> {
    if let Some(suf) = parse_numeric_literal_suffix(raw) {
        return Some(suf);
    }
    let s = raw.trim();
    let s = s.strip_prefix('-').map_or(s, str::trim_start);
    if !s.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        return None;
    }
    if let Some((radix, body)) = strip_radix_prefix(s) {
        return is_valid_radix_mantissa(body, radix).then_some("i32");
    }
    is_valid_decimal_mantissa(s).map(|is_float| if is_float { "f64" } else { "i32" })
}

/// Canonical `'static` name for the 19 named Rust primitive types (`bool`, `char`, `str`,
/// integer primitives, and `f16`/`f32`/`f64`/`f128`).
#[inline]
pub(crate) fn canonical_named_prim(name: &str) -> Option<&'static str> {
    match name {
        "bool" => Some("bool"),
        "char" => Some("char"),
        "str" => Some("str"),
        "u8" => Some("u8"),
        "u16" => Some("u16"),
        "u32" => Some("u32"),
        "u64" => Some("u64"),
        "u128" => Some("u128"),
        "usize" => Some("usize"),
        "i8" => Some("i8"),
        "i16" => Some("i16"),
        "i32" => Some("i32"),
        "i64" => Some("i64"),
        "i128" => Some("i128"),
        "isize" => Some("isize"),
        "f16" => Some("f16"),
        "f32" => Some("f32"),
        "f64" => Some("f64"),
        "f128" => Some("f128"),
        _ => None,
    }
}

/// Return `true` for any of the 19 named Rust primitive types (including `f16` and `f128`).
#[inline]
pub(crate) fn is_named_prim(name: &str) -> bool {
    canonical_named_prim(name).is_some()
}

/// Canonical `'static` name for the 17 stable Rust primitive types (excluding `f16` and `f128`).
#[inline]
pub(crate) fn canonical_stable_prim(name: &str) -> Option<&'static str> {
    canonical_named_prim(name).filter(|&p| !matches!(p, "f16" | "f128"))
}

/// Return `true` for any of the 17 stable Rust primitive types (excluding `f16` and `f128`).
#[inline]
pub(crate) fn is_stable_prim(name: &str) -> bool {
    canonical_stable_prim(name).is_some()
}

/// Return `true` for the 13 built-in non-evaluating metadata/literal macros (`stringify!`,
/// `concat!`, `env!`, `cfg!`, `compile_error!`, etc.).
#[inline]
pub(crate) fn is_non_eval_builtin_macro(name: &str) -> bool {
    matches!(
        name,
        "stringify"
            | "concat"
            | "env"
            | "option_env"
            | "include_str"
            | "include_bytes"
            | "include"
            | "file"
            | "line"
            | "column"
            | "module_path"
            | "cfg"
            | "compile_error"
    )
}

/// Return `true` for standard Rust prelude type/trait/variant names (optionally including
/// Rust 2024 `Future` / `IntoFuture`).
#[inline]
pub(crate) fn is_std_prelude_name(name: &str, include_future: bool) -> bool {
    matches!(
        name,
        "Option"
            | "Some"
            | "None"
            | "Result"
            | "Ok"
            | "Err"
            | "Vec"
            | "String"
            | "Box"
            | "Copy"
            | "Clone"
            | "Default"
            | "Send"
            | "Sync"
            | "Sized"
            | "Unpin"
            | "Drop"
            | "Fn"
            | "FnMut"
            | "FnOnce"
            | "From"
            | "Into"
            | "TryFrom"
            | "TryInto"
            | "Iterator"
            | "IntoIterator"
            | "Extend"
            | "AsRef"
            | "AsMut"
            | "ToOwned"
            | "ToString"
            | "PartialEq"
            | "Eq"
            | "PartialOrd"
            | "Ord"
            | "DoubleEndedIterator"
            | "ExactSizeIterator"
    ) || (include_future && matches!(name, "Future" | "IntoFuture"))
}

/// Return `true` for the 12 concrete `core::num::NonZero{U,I}*` integer wrapper aliases.
#[inline]
pub(crate) fn is_nonzero_prim_alias(name: &str) -> bool {
    matches!(
        name,
        "NonZeroU8"
            | "NonZeroU16"
            | "NonZeroU32"
            | "NonZeroU64"
            | "NonZeroU128"
            | "NonZeroUsize"
            | "NonZeroI8"
            | "NonZeroI16"
            | "NonZeroI32"
            | "NonZeroI64"
            | "NonZeroI128"
            | "NonZeroIsize"
    )
}

/// Return `true` for the 12 `core::sync::atomic::Atomic*` primitive types (including `AtomicPtr`).
#[inline]
pub(crate) fn is_atomic_type_name(name: &str) -> bool {
    matches!(
        name,
        "AtomicBool"
            | "AtomicI8"
            | "AtomicI16"
            | "AtomicI32"
            | "AtomicI64"
            | "AtomicIsize"
            | "AtomicU8"
            | "AtomicU16"
            | "AtomicU32"
            | "AtomicU64"
            | "AtomicUsize"
            | "AtomicPtr"
    )
}

/// Core transparent smart-pointer / guard wrappers that `Deref` to their inner type parameter.
#[inline]
pub(crate) fn is_lock_guard_wrapper(name: &str) -> bool {
    matches!(name, "MutexGuard" | "RwLockReadGuard" | "RwLockWriteGuard")
}

/// Smart-pointer / wrapper types transparent for `Deref` (optionally including `SyncWrapper`).
#[inline]
pub(crate) fn is_transparent_smart_ptr(name: &str, include_sync_wrapper: bool) -> bool {
    matches!(
        name,
        "Box" | "Arc" | "Rc" | "Pin" | "Ref" | "RefMut" | "Cow" | "ManuallyDrop" | "NonNull"
    ) || is_lock_guard_wrapper(name)
        || (include_sync_wrapper && name == "SyncWrapper")
}

/// Argument index of the format string literal for standard Rust format/assert/panic macros.
/// Returns `None` for non-format macros.
#[inline]
pub(crate) fn std_format_macro_fmt_arg_index(name: &str) -> Option<usize> {
    match name {
        "println" | "print" | "eprintln" | "eprint" | "format" | "format_args" | "panic"
        | "todo" | "unimplemented" | "unreachable" => Some(0),
        "write" | "writeln" | "assert" | "debug_assert" => Some(1),
        "assert_eq" | "assert_ne" | "debug_assert_eq" | "debug_assert_ne" => Some(2),
        _ => None,
    }
}

/// Return `true` for standard Rust format/assert/panic macros (including `format_args_nl`).
#[inline]
pub(crate) fn is_std_format_macro(name: &str) -> bool {
    std_format_macro_fmt_arg_index(name).is_some() || name == "format_args_nl"
}

/// Inherent methods available on `*const T` (and `*mut T`) raw pointers.
pub(crate) const CONST_PTR_METHODS: &[(&str, &str, &str)] = &[
    ("cast", "fn(self) -> *const U", "cast()$0"),
    ("cast_mut", "fn(self) -> *mut T", "cast_mut()$0"),
    ("is_null", "fn(self) -> bool", "is_null()$0"),
    (
        "add",
        "unsafe fn(self, count: usize) -> Self",
        "add(${1:count})$0",
    ),
    (
        "sub",
        "unsafe fn(self, count: usize) -> Self",
        "sub(${1:count})$0",
    ),
    (
        "offset",
        "unsafe fn(self, count: isize) -> Self",
        "offset(${1:count})$0",
    ),
    (
        "wrapping_add",
        "fn(self, count: usize) -> Self",
        "wrapping_add(${1:count})$0",
    ),
    (
        "wrapping_sub",
        "fn(self, count: usize) -> Self",
        "wrapping_sub(${1:count})$0",
    ),
    (
        "byte_add",
        "unsafe fn(self, count: usize) -> Self",
        "byte_add(${1:count})$0",
    ),
    (
        "byte_sub",
        "unsafe fn(self, count: usize) -> Self",
        "byte_sub(${1:count})$0",
    ),
    ("read", "unsafe fn(self) -> T", "read()$0"),
    (
        "read_unaligned",
        "unsafe fn(self) -> T",
        "read_unaligned()$0",
    ),
    ("read_volatile", "unsafe fn(self) -> T", "read_volatile()$0"),
    ("as_ref", "unsafe fn(self) -> Option<&T>", "as_ref()$0"),
    ("addr", "fn(self) -> usize", "addr()$0"),
    ("is_aligned", "fn(self) -> bool", "is_aligned()$0"),
    (
        "offset_from",
        "unsafe fn(self, origin: *const T) -> isize",
        "offset_from(${1:origin})$0",
    ),
];

/// Inherent methods available specifically on `*mut T` raw pointers (preceding [`CONST_PTR_METHODS`]).
pub(crate) const MUT_PTR_METHODS: &[(&str, &str, &str)] = &[
    ("cast", "fn(self) -> *mut U", "cast()$0"),
    ("cast_const", "fn(self) -> *const T", "cast_const()$0"),
    ("write", "unsafe fn(self, val: T)", "write(${1:val})$0"),
    (
        "write_unaligned",
        "unsafe fn(self, val: T)",
        "write_unaligned(${1:val})$0",
    ),
    (
        "write_volatile",
        "unsafe fn(self, val: T)",
        "write_volatile(${1:val})$0",
    ),
    (
        "write_bytes",
        "unsafe fn(self, val: u8, count: usize)",
        "write_bytes(${1:val}, ${2:count})$0",
    ),
    ("as_mut", "unsafe fn(self) -> Option<&mut T>", "as_mut()$0"),
    ("drop_in_place", "unsafe fn(self)", "drop_in_place()$0"),
    (
        "replace",
        "unsafe fn(self, src: T) -> T",
        "replace(${1:src})$0",
    ),
];
