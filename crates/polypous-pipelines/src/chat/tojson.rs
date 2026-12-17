//! The chat template's `tojson` filter as transformers defines it (`docs/specs/pipelines.md` §2.4):
//! Python's `json.dumps(x, ensure_ascii=False, indent=indent)`. No HTML escaping (minijinja's own
//! `tojson` escapes `<`, `>`, `&` and `'`), keys in insertion order, Python's separators
//! (`", "` and `": "`, or `","` with an indent), Python's float `repr`, and `NaN`/`Infinity` as
//! `json.dumps` writes them.

use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::{Error, ErrorKind};

/// The deepest nesting written (a guard; request values are at most 127 deep).
const MAX_DEPTH: usize = 512;

/// The filter: `x | tojson`, `x | tojson(2)`, `x | tojson(indent=2)`, `x | tojson(indent="\t")`.
pub(crate) fn tojson(value: &Value, indent: Option<Value>, kwargs: Kwargs) -> Result<Value, Error> {
    let indent = match (indent, kwargs.get::<Option<Value>>("indent")?) {
        (Some(_), Some(_)) => {
            return Err(Error::new(
                ErrorKind::TooManyArguments,
                "tojson: indent given twice",
            ));
        }
        (Some(v), None) | (None, Some(v)) => indent_text(&v)?,
        (None, None) => None,
    };
    kwargs.assert_all_used()?;
    let mut out = String::new();
    write_value(&mut out, value, indent.as_deref(), 0)?;
    Ok(Value::from_safe_string(out))
}

/// Python's rule: `None` no indent; a string as it is; an integer `n` that many spaces (none for
/// `n ≤ 0`).
fn indent_text(v: &Value) -> Result<Option<String>, Error> {
    if v.is_none() || v.is_undefined() {
        return Ok(None);
    }
    if let Some(s) = v.as_str() {
        return Ok(Some(s.to_string()));
    }
    if v.kind() == ValueKind::Bool {
        return Ok(Some(if v.is_true() { " " } else { "" }.to_string()));
    }
    if v.is_integer()
        && let Some(n) = v.as_i64()
    {
        let n = usize::try_from(n.clamp(0, 1024)).unwrap_or(0);
        return Ok(Some(" ".repeat(n)));
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        format!(
            "tojson: indent must be an integer or a string, not {}",
            v.kind()
        ),
    ))
}

fn unsupported(v: &Value) -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!(
            "tojson: a value of kind {} is not JSON serializable",
            v.kind()
        ),
    )
}

/// Python's `json` string encoding with `ensure_ascii=False`.
pub(crate) fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr(float)` (and `json`'s `NaN`, `Infinity`, `-Infinity`).
pub(crate) fn python_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    // Rust's `{:e}` gives the shortest digits that round-trip, as Python's `repr` does.
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if x < 0.0 { "-" } else { "" };
    // Python switches to exponent notation for a decimal point position (exp + 1) ≤ -4 or > 16.
    if !(-4..16).contains(&exp) {
        let (first, rest) = digits.split_at(1);
        let frac = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let esign = if exp < 0 { '-' } else { '+' };
        return format!("{sign}{first}{frac}e{esign}{:02}", exp.unsigned_abs());
    }
    if exp >= 0 {
        let int_len = exp as usize + 1;
        if digits.len() <= int_len {
            format!("{sign}{digits}{}.0", "0".repeat(int_len - digits.len()))
        } else {
            let (i, f) = digits.split_at(int_len);
            format!("{sign}{i}.{f}")
        }
    } else {
        format!(
            "{sign}0.{}{digits}",
            "0".repeat(exp.unsigned_abs() as usize - 1)
        )
    }
}

fn write_number(out: &mut String, v: &Value) -> Result<(), Error> {
    if v.is_integer() {
        out.push_str(&v.to_string());
        return Ok(());
    }
    let f = f64::try_from(v.clone()).map_err(|_| unsupported(v))?;
    out.push_str(&python_float(f));
    Ok(())
}

/// A key as `json.dumps` converts it: strings as they are, numbers, booleans and `None` as text.
fn key_text(k: &Value) -> Result<String, Error> {
    match k.kind() {
        ValueKind::String => Ok(k.as_str().unwrap_or_default().to_string()),
        ValueKind::Bool => Ok(if k.is_true() { "true" } else { "false" }.into()),
        ValueKind::None => Ok("null".into()),
        ValueKind::Number => {
            let mut s = String::new();
            write_number(&mut s, k)?;
            Ok(s)
        }
        _ => Err(Error::new(
            ErrorKind::InvalidOperation,
            format!(
                "tojson: keys must be str, int, float, bool or None, not {}",
                k.kind()
            ),
        )),
    }
}

fn newline(out: &mut String, indent: &str, level: usize) {
    out.push('\n');
    for _ in 0..level {
        out.push_str(indent);
    }
}

fn write_value(
    out: &mut String,
    v: &Value,
    indent: Option<&str>,
    depth: usize,
) -> Result<(), Error> {
    if depth > MAX_DEPTH {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson: the value nests too deeply",
        ));
    }
    let item_sep = if indent.is_some() { "," } else { ", " };
    match v.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => write_number(out, v)?,
        ValueKind::String => write_string(out, v.as_str().unwrap_or_default()),
        ValueKind::Seq => {
            let items: Vec<Value> = v.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if let Some(ind) = indent {
                    newline(out, ind, depth + 1);
                }
                write_value(out, item, indent, depth + 1)?;
            }
            if let Some(ind) = indent {
                newline(out, ind, depth);
            }
            out.push(']');
        }
        ValueKind::Map => {
            let keys: Vec<Value> = v.try_iter()?.collect();
            if keys.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                if let Some(ind) = indent {
                    newline(out, ind, depth + 1);
                }
                write_string(out, &key_text(k)?);
                out.push_str(": ");
                write_value(out, &v.get_item(k)?, indent, depth + 1)?;
            }
            if let Some(ind) = indent {
                newline(out, ind, depth);
            }
            out.push('}');
        }
        _ => return Err(unsupported(v)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_like_python_repr() {
        for (x, want) in [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (-2.25, "-2.25"),
            (0.1, "0.1"),
            (1e-4, "0.0001"),
            (1.5e-4, "0.00015"),
            (1e-5, "1e-05"),
            (1.25e-7, "1.25e-07"),
            (1e15, "1000000000000000.0"),
            (1.5e15, "1500000000000000.0"),
            (1e16, "1e+16"),
            (1.2345e20, "1.2345e+20"),
            (123.456, "123.456"),
            (1e300, "1e+300"),
            (5e-324, "5e-324"),
            (f64::MAX, "1.7976931348623157e+308"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
        ] {
            assert_eq!(python_float(x), want, "{x:e}");
        }
    }

    #[test]
    fn strings_without_ascii_or_html_escaping() {
        let mut s = String::new();
        write_string(
            &mut s,
            "a\"b\\c\n\r\t\u{8}\u{c}\u{1}\u{1f}<>&' é€😀\u{7f}\u{2028}",
        );
        assert_eq!(
            s,
            "\"a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001\\u001f<>&' é€😀\u{7f}\u{2028}\""
        );
    }
}
