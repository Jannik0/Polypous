//! Printed values as Python's `str()` (`docs/specs/pipelines.md` §2.4, "Printed values"): a float
//! prints as its `repr` (the shortest round-trip digits; exponent form for a decimal exponent
//! below −4 or from 16 on, `1e-05`, `1e+16`; otherwise positional with at least one digit after
//! the point, `1.0`; `inf`, `-inf`, `nan`), also inside a printed list or dict. Integers, strings,
//! `True`/`False`/`None` and undefined values print as minijinja prints them already.
//!
//! Used by the environment's formatter (`{{ x }}`) and its `string` filter. minijinja's `~`
//! operator formats its operands itself (with `f64`'s `Display`), so a float there prints
//! positionally (`0.00001`): see the unit tests.

use std::fmt::Write as _;

use minijinja::value::{Value, ValueKind};

use super::tojson::python_float;

/// Python's `str()` of a float.
pub(crate) fn float_str(x: f64) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0.0 { "inf" } else { "-inf" }.into()
    } else {
        python_float(x)
    }
}

/// Whether a value is a float (not an integer).
fn is_float(v: &Value) -> bool {
    v.kind() == ValueKind::Number && !v.is_integer()
}

/// Python's `str()` of a value whose printing differs from minijinja's own: a float, or a list
/// or dict (they may hold floats); `None` for every other value.
pub(crate) fn python_str(v: &Value) -> Option<String> {
    match v.kind() {
        ValueKind::Number if is_float(v) => f64::try_from(v.clone()).ok().map(float_str),
        ValueKind::Seq | ValueKind::Map => {
            let mut out = String::new();
            write_repr(&mut out, v, 0);
            Some(out)
        }
        _ => None,
    }
}

/// The nesting at which `repr` falls back to minijinja's own printing (the template's recursion
/// limit keeps real values far below it).
const MAX_DEPTH: usize = 128;

/// Python's `repr()` of an item in a printed list or dict: floats as `repr`, lists and dicts
/// recursively, everything else as minijinja's own debug form (strings quoted as Python does,
/// `True`, `None`).
fn write_repr(out: &mut String, v: &Value, depth: usize) {
    if depth > MAX_DEPTH {
        let _ = write!(out, "{v:?}");
        return;
    }
    match v.kind() {
        ValueKind::Number if is_float(v) => match f64::try_from(v.clone()) {
            Ok(x) => out.push_str(&float_str(x)),
            Err(_) => {
                let _ = write!(out, "{v:?}");
            }
        },
        ValueKind::Seq => match v.try_iter() {
            Ok(items) => {
                out.push('[');
                for (i, item) in items.enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_repr(out, &item, depth + 1);
                }
                out.push(']');
            }
            Err(_) => {
                let _ = write!(out, "{v:?}");
            }
        },
        ValueKind::Map => match v.try_iter() {
            Ok(keys) => {
                out.push('{');
                for (i, key) in keys.enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_repr(out, &key, depth + 1);
                    out.push_str(": ");
                    let item = v.get_item(&key).unwrap_or_default();
                    write_repr(out, &item, depth + 1);
                }
                out.push('}');
            }
            Err(_) => {
                let _ = write!(out, "{v:?}");
            }
        },
        _ => {
            let _ = write!(out, "{v:?}");
        }
    }
}

/// The `string` filter: a string unchanged, anything else as Python's `str()`.
pub(crate) fn string_filter(v: Value) -> Value {
    if v.kind() == ValueKind::String {
        return v;
    }
    match python_str(&v) {
        Some(s) => Value::from(s),
        None => Value::from(v.to_string()),
    }
}
