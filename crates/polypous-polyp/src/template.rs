//! Template strings, `docs/specs/polyp-format.md` §5.1 and §9.5.
//!
//! A template string is literal text with `${expr}` expressions (`$$` is a literal `$`). A string
//! that is exactly one `${expr}` is a **whole-string expression** and takes the expression's value
//! and type; otherwise every expression must be an `int` or a `string` and the result is a string.

use std::sync::Arc;

use polypous_ir::json::{Number, Value};

use crate::diag::Code;
use crate::expr::{self, Env, Expr, ExprError, ExprKind, Scope, Type, Val};
use crate::limits::MAX_STRING_VALUE_BYTES;

/// One part of a template string.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    /// Literal text (`$$` already unescaped).
    Lit(String),
    /// An expression and its source text.
    Expr(Expr, String),
}

/// A parsed template string.
#[derive(Debug, Clone, PartialEq)]
pub struct Template {
    /// The parts in order.
    pub parts: Vec<Part>,
}

/// The `{i}` shorthand (§9.5): `{i}` in literal text means `${i}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shorthand {
    /// `{i}` is literal text.
    Off,
    /// `{i}` is `${i}` (expanded param names, weight rule names).
    On,
}

impl Template {
    /// Parses a template string.
    ///
    /// # Errors
    ///
    /// `template_syntax` for a `$` that doesn't start `$$` or `${`, an unterminated `${` or an
    /// empty `${}`; the expression's own errors (§5.2) otherwise.
    pub fn parse(s: &str, shorthand: Shorthand) -> Result<Template, ExprError> {
        let bytes = s.as_bytes();
        let mut parts = Vec::new();
        let mut lit = String::new();
        let mut i = 0;
        let mut lit_start = 0;
        while i < bytes.len() {
            if bytes[i] != b'$' {
                i += 1;
                continue;
            }
            lit.push_str(&s[lit_start..i]);
            match bytes.get(i + 1) {
                Some(b'$') => {
                    lit.push('$');
                    i += 2;
                    lit_start = i;
                }
                Some(b'{') => {
                    let start = i + 2;
                    let end = find_close(bytes, start).ok_or_else(|| ExprError {
                        code: Code::TemplateSyntax,
                        message: format!("unterminated `${{` at byte {i}"),
                    })?;
                    let src = &s[start..end];
                    if src.trim().is_empty() {
                        return Err(ExprError {
                            code: Code::TemplateSyntax,
                            message: format!("empty `${{}}` at byte {i}"),
                        });
                    }
                    let e = expr::parse(src).map_err(|err| ExprError {
                        message: format!("in `${{{src}}}`: {}", err.message),
                        ..err
                    })?;
                    push_lit(&mut parts, &mut lit, shorthand);
                    parts.push(Part::Expr(e, src.to_string()));
                    i = end + 1;
                    lit_start = i;
                }
                _ => {
                    return Err(ExprError {
                        code: Code::TemplateSyntax,
                        message: format!(
                            "a `$` at byte {i} must start `${{…}}` or be written `$$`"
                        ),
                    });
                }
            }
        }
        lit.push_str(&s[lit_start..]);
        push_lit(&mut parts, &mut lit, shorthand);
        Ok(Template { parts })
    }

    /// Whether the string is exactly one `${expr}` (§5.1).
    pub fn is_whole(&self) -> bool {
        matches!(self.parts.as_slice(), [Part::Expr(..)])
    }

    /// Whether the template has no expression (a plain string).
    pub fn is_literal(&self) -> bool {
        self.parts.iter().all(|p| matches!(p, Part::Lit(_)))
    }

    /// The literal text of a template without expressions.
    pub fn literal(&self) -> Option<String> {
        let mut out = String::new();
        for p in &self.parts {
            match p {
                Part::Lit(s) => out.push_str(s),
                Part::Expr(..) => return None,
            }
        }
        Some(out)
    }

    /// Type-checks every expression: a whole-string expression has its own type, interpolations
    /// must be `int` or `string` (§5.1, §5.3). Returns the template's type.
    ///
    /// # Errors
    ///
    /// The expression errors of [`expr::check`], and `type_mismatch` for an interpolation of
    /// another type.
    pub fn check(&self, scope: &Scope<'_>) -> Result<Type, ExprError> {
        if let [Part::Expr(e, src)] = self.parts.as_slice() {
            return expr::check(e, src, scope).map_err(|err| in_template(src, err));
        }
        for p in &self.parts {
            if let Part::Expr(e, src) = p {
                let t = expr::check(e, src, scope).map_err(|err| in_template(src, err))?;
                if !matches!(t, Type::Int | Type::Str) {
                    return Err(ExprError {
                        code: Code::TypeMismatch,
                        message: format!(
                            "`${{{src}}}` is a {t}; only an int or a string can be inserted into text (a whole-string `${{…}}` keeps its type)"
                        ),
                    });
                }
            }
        }
        Ok(Type::Str)
    }

    /// Every name the template's expressions use.
    pub fn names(&self, out: &mut Vec<String>) {
        for p in &self.parts {
            if let Part::Expr(e, _) = p {
                expr::names(e, out);
            }
        }
    }

    /// Evaluates the template (§5.1).
    ///
    /// # Errors
    ///
    /// The expression's evaluation errors; `evaluation_error` if the result is longer than
    /// 65,536 bytes.
    pub fn eval(&self, env: &dyn Env) -> Result<Val, ExprError> {
        if let [Part::Expr(e, src)] = self.parts.as_slice() {
            return expr::eval(e, src, env).map_err(|err| in_template(src, err));
        }
        let mut out = String::new();
        for p in &self.parts {
            match p {
                Part::Lit(s) => out.push_str(s),
                Part::Expr(e, src) => {
                    match expr::eval(e, src, env).map_err(|err| in_template(src, err))? {
                        Val::Int(v) => out.push_str(&v.to_string()),
                        Val::Str(s) => out.push_str(&s),
                        other => {
                            return Err(ExprError {
                                code: Code::TypeMismatch,
                                message: format!(
                                    "`${{{src}}}` is a {}; only an int or a string can be inserted into text",
                                    other.ty()
                                ),
                            });
                        }
                    }
                }
            }
            if out.len() > MAX_STRING_VALUE_BYTES {
                return Err(ExprError {
                    code: Code::EvaluationError,
                    message: format!("the string is longer than {MAX_STRING_VALUE_BYTES} bytes"),
                });
            }
        }
        Ok(Val::Str(Arc::from(out)))
    }

    /// Evaluates to a string (an interpolated template, or a whole-string expression of type
    /// `string` or `int`).
    ///
    /// # Errors
    ///
    /// As [`Template::eval`]; `type_mismatch` for another type.
    pub fn eval_string(&self, env: &dyn Env) -> Result<String, ExprError> {
        match self.eval(env)? {
            Val::Str(s) => Ok(s.to_string()),
            Val::Int(v) => Ok(v.to_string()),
            other => Err(ExprError {
                code: Code::TypeMismatch,
                message: format!("expected a string, got {}", other.ty()),
            }),
        }
    }
}

fn in_template(src: &str, err: ExprError) -> ExprError {
    if err.message.starts_with("in `${") {
        err
    } else {
        ExprError {
            message: format!("in `${{{src}}}`: {}", err.message),
            ..err
        }
    }
}

/// Moves `lit` into `parts`, splitting out `{i}` as `${i}` with the shorthand on.
fn push_lit(parts: &mut Vec<Part>, lit: &mut String, shorthand: Shorthand) {
    if lit.is_empty() {
        return;
    }
    let text = std::mem::take(lit);
    if shorthand == Shorthand::Off {
        parts.push(Part::Lit(text));
        return;
    }
    let mut rest = text.as_str();
    while let Some(pos) = rest.find("{i}") {
        if pos > 0 {
            parts.push(Part::Lit(rest[..pos].to_string()));
        }
        parts.push(Part::Expr(
            Expr {
                kind: ExprKind::Name("i".into()),
                span: (0, 1),
            },
            "i".into(),
        ));
        rest = &rest[pos + 3..];
    }
    if !rest.is_empty() {
        parts.push(Part::Lit(rest.to_string()));
    }
}

/// The index of the `}` that ends an expression starting at `start`: the first `}` outside a
/// string literal (`'…'` with `\\` and `\'` escapes).
fn find_close(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_str = false;
            }
        } else if b == b'\'' {
            in_str = true;
        } else if b == b'}' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Converts an expression value to JSON (§5.1, whole-string expressions).
pub fn to_json(v: &Val) -> Value {
    let int = |x: i64| {
        Value::Number(if x < 0 {
            Number::NegInt(x)
        } else {
            Number::PosInt(x.unsigned_abs())
        })
    };
    match v {
        Val::Int(x) => int(*x),
        Val::Float(x) => Value::Number(Number::Float(*x)),
        Val::Bool(b) => Value::Bool(*b),
        Val::Str(s) => Value::String(s.to_string()),
        Val::IntArr(a) => Value::Array(a.iter().map(|&x| int(x)).collect()),
        Val::FloatArr(a) => {
            Value::Array(a.iter().map(|&x| Value::Number(Number::Float(x))).collect())
        }
        Val::StrArr(a) => Value::Array(a.iter().map(|s| Value::String(s.to_string())).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(n: &str) -> Option<Type> {
        match n {
            "n" => Some(Type::Int),
            "s" => Some(Type::Str),
            "f" => Some(Type::Float),
            _ => None,
        }
    }

    struct E;
    impl Env for E {
        fn name(&self, n: &str) -> Option<Val> {
            match n {
                "n" => Some(Val::Int(32)),
                "s" => Some(Val::Str("llama".into())),
                "f" => Some(Val::Float(1e-5)),
                "i" => Some(Val::Int(3)),
                _ => None,
            }
        }
        fn at(&self, _: expr::AtName) -> Result<Val, ExprError> {
            Ok(Val::Str("f32".into()))
        }
        fn model(&self) -> Option<&dyn expr::ModelQuery> {
            None
        }
    }

    fn scope(has_i: bool) -> Scope<'static> {
        Scope {
            names: &names,
            has_i,
        }
    }

    #[test]
    fn whole_string_and_interpolation() {
        let t = Template::parse("${n}", Shorthand::Off).unwrap();
        assert!(t.is_whole());
        assert_eq!(t.check(&scope(false)), Ok(Type::Int));
        assert_eq!(t.eval(&E), Ok(Val::Int(32)));
        let t = Template::parse("${s}.block_count", Shorthand::Off).unwrap();
        assert_eq!(t.eval(&E), Ok(Val::Str("llama.block_count".into())));
        let t = Template::parse(" ${n}", Shorthand::Off).unwrap();
        assert!(!t.is_whole());
        assert_eq!(t.eval(&E), Ok(Val::Str(" 32".into())));
        let t = Template::parse("x${f}", Shorthand::Off).unwrap();
        assert_eq!(t.check(&scope(false)).unwrap_err().code, Code::TypeMismatch);
        let t = Template::parse("${f}", Shorthand::Off).unwrap();
        assert_eq!(t.eval(&E), Ok(Val::Float(1e-5)));
    }

    #[test]
    fn escapes_and_errors() {
        let t = Template::parse("$$5 ${'}'} {i}", Shorthand::Off).unwrap();
        assert_eq!(t.eval(&E), Ok(Val::Str("$5 } {i}".into())));
        for bad in ["$", "a$b", "${", "${n", "${}", "${  }", "$x"] {
            assert_eq!(
                Template::parse(bad, Shorthand::Off).unwrap_err().code,
                Code::TemplateSyntax,
                "{bad}"
            );
        }
        assert_eq!(
            Template::parse("${1 +}", Shorthand::Off).unwrap_err().code,
            Code::ExpressionSyntax
        );
    }

    #[test]
    fn i_shorthand() {
        let t = Template::parse("blk.{i}.attn_q.weight", Shorthand::On).unwrap();
        assert_eq!(t.check(&scope(true)), Ok(Type::Str));
        assert_eq!(t.check(&scope(false)).unwrap_err().code, Code::UnknownName);
        assert_eq!(t.eval(&E), Ok(Val::Str("blk.3.attn_q.weight".into())));
        let t = Template::parse("{i}", Shorthand::On).unwrap();
        assert!(t.is_whole());
        let t = Template::parse("blk.${2 * i + 1}.x", Shorthand::On).unwrap();
        assert_eq!(t.eval(&E), Ok(Val::Str("blk.7.x".into())));
    }
}
