//! The expression language of `docs/specs/polyp-format.md` §5: parsing (§5.2), static type
//! checking (§5.3–§5.6) and total evaluation (§5.4, §5.5, §5.7).
//!
//! Every function here is total: no panic, no unbounded recursion (the syntax tree and the parser's
//! nesting are at most [`MAX_EXPRESSION_DEPTH`](crate::limits::MAX_EXPRESSION_DEPTH) deep), and the
//! work is bounded by the expression's size times the largest array (§5.7).

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use crate::diag::Code;
use crate::limits::{MAX_EXPRESSION_BYTES, MAX_EXPRESSION_DEPTH, MAX_STRING_VALUE_BYTES};

/// The static type of an expression (§5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    /// `int`: `i64`.
    Int,
    /// `float`: finite binary64.
    Float,
    /// `bool`.
    Bool,
    /// `string`.
    Str,
    /// `int[]`.
    IntArr,
    /// `float[]`.
    FloatArr,
    /// `string[]`.
    StrArr,
}

impl Type {
    /// The spelling of §5.3 and §8.1 (`"int[]"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Type::Int => "int",
            Type::Float => "float",
            Type::Bool => "bool",
            Type::Str => "string",
            Type::IntArr => "int[]",
            Type::FloatArr => "float[]",
            Type::StrArr => "string[]",
        }
    }

    /// Parses the spelling of §8.1.
    pub fn parse(s: &str) -> Option<Type> {
        Some(match s {
            "int" => Type::Int,
            "float" => Type::Float,
            "bool" => Type::Bool,
            "string" => Type::Str,
            "int[]" => Type::IntArr,
            "float[]" => Type::FloatArr,
            "string[]" => Type::StrArr,
            _ => return None,
        })
    }

    fn is_number(self) -> bool {
        matches!(self, Type::Int | Type::Float)
    }

    fn is_number_array(self) -> bool {
        matches!(self, Type::IntArr | Type::FloatArr)
    }

    /// The element type of an array type, `None` for a scalar type.
    fn element(self) -> Option<Type> {
        match self {
            Type::IntArr => Some(Type::Int),
            Type::FloatArr => Some(Type::Float),
            Type::StrArr => Some(Type::Str),
            _ => None,
        }
    }

    /// Whether a value of type `self` may be used where `target` is expected: equal types, or the
    /// implicit conversions `int` → `float` and `int[]` → `float[]` (§5.3).
    pub fn converts_to(self, target: Type) -> bool {
        self == target
            || (self == Type::Int && target == Type::Float)
            || (self == Type::IntArr && target == Type::FloatArr)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A value (§5.3). Floats are always finite, strings at most 65,536 bytes, arrays at most 65,536
/// elements (a `string[]` at most 1 MiB of string bytes).
#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    /// An `int`.
    Int(i64),
    /// A `float`.
    Float(f64),
    /// A `bool`.
    Bool(bool),
    /// A `string`.
    Str(Arc<str>),
    /// An `int[]`.
    IntArr(Arc<[i64]>),
    /// A `float[]`.
    FloatArr(Arc<[f64]>),
    /// A `string[]`.
    StrArr(Arc<[Arc<str>]>),
}

impl Val {
    /// The value's type.
    pub fn ty(&self) -> Type {
        match self {
            Val::Int(_) => Type::Int,
            Val::Float(_) => Type::Float,
            Val::Bool(_) => Type::Bool,
            Val::Str(_) => Type::Str,
            Val::IntArr(_) => Type::IntArr,
            Val::FloatArr(_) => Type::FloatArr,
            Val::StrArr(_) => Type::StrArr,
        }
    }

    /// Converts to `target` with the implicit conversions of §5.3 (`int` → `float` rounds to
    /// nearest, ties to even). `None` if the types don't convert.
    pub fn convert(self, target: Type) -> Option<Val> {
        match (self, target) {
            (Val::Int(v), Type::Float) => Some(Val::Float(int_to_float(v))),
            (Val::IntArr(a), Type::FloatArr) => {
                Some(Val::FloatArr(a.iter().map(|&v| int_to_float(v)).collect()))
            }
            (v, t) if v.ty() == t => Some(v),
            _ => None,
        }
    }

    /// A short rendering for messages (arrays abbreviated).
    pub fn describe(&self) -> String {
        fn list<T: fmt::Debug>(items: &[T]) -> String {
            if items.len() <= 8 {
                format!("{items:?}")
            } else {
                format!("[{:?}, … ({} elements)]", &items[..4], items.len())
            }
        }
        match self {
            Val::Int(v) => v.to_string(),
            Val::Float(v) => format!("{v:?}"),
            Val::Bool(v) => v.to_string(),
            Val::Str(s) if s.len() <= 64 => format!("'{s}'"),
            Val::Str(s) => format!("a string of {} bytes", s.len()),
            Val::IntArr(a) => list(a),
            Val::FloatArr(a) => list(a),
            Val::StrArr(a) => {
                let short = |s: &Arc<str>| {
                    if s.len() <= 64 {
                        format!("'{s}'")
                    } else {
                        format!("a string of {} bytes", s.len())
                    }
                };
                if a.len() <= 8 {
                    let items: Vec<String> = a.iter().map(short).collect();
                    format!("[{}]", items.join(", "))
                } else {
                    let items: Vec<String> = a.iter().take(4).map(short).collect();
                    format!("[{}, … ({} elements)]", items.join(", "), a.len())
                }
            }
        }
    }
}

/// `int` → `float`, round to nearest, ties to even (Rust's `as` conversion).
pub(crate) fn int_to_float(v: i64) -> f64 {
    v as f64
}

/// The `@`-names of §5.6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtName {
    /// `@tokenizer.vocab_size`.
    TokenizerVocabSize,
    /// `@load.compute_dtype`.
    LoadComputeDtype,
    /// `@load.kv_cache_dtype`.
    LoadKvCacheDtype,
    /// `@load.index_dtype`.
    LoadIndexDtype,
}

impl AtName {
    fn parse(s: &str) -> Option<AtName> {
        Some(match s {
            "@tokenizer.vocab_size" => AtName::TokenizerVocabSize,
            "@load.compute_dtype" => AtName::LoadComputeDtype,
            "@load.kv_cache_dtype" => AtName::LoadKvCacheDtype,
            "@load.index_dtype" => AtName::LoadIndexDtype,
            _ => return None,
        })
    }

    fn ty(self) -> Type {
        match self {
            AtName::TokenizerVocabSize => Type::Int,
            _ => Type::Str,
        }
    }
}

/// The function catalog of §5.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Func {
    /// `min`
    Min,
    /// `max`
    Max,
    /// `sum`
    Sum,
    /// `len`
    Len,
    /// `abs`
    Abs,
    /// `floor`
    Floor,
    /// `ceil`
    Ceil,
    /// `round`
    Round,
    /// `int`
    Int,
    /// `float`
    Float,
    /// `sqrt`
    Sqrt,
    /// `source`
    Source,
    /// `has_meta`
    HasMeta,
    /// `has_tensor`
    HasTensor,
    /// `tensor_dim`
    TensorDim,
    /// `cycle_mismatch`
    CycleMismatch,
}

impl Func {
    /// The function names of §5.5 (not usable as hyperparameter names, §5.6).
    pub const NAMES: &'static [&'static str] = &[
        "min",
        "max",
        "sum",
        "len",
        "abs",
        "floor",
        "ceil",
        "round",
        "int",
        "float",
        "sqrt",
        "source",
        "has_meta",
        "has_tensor",
        "tensor_dim",
        "cycle_mismatch",
    ];

    fn parse(s: &str) -> Option<Func> {
        Some(match s {
            "min" => Func::Min,
            "max" => Func::Max,
            "sum" => Func::Sum,
            "len" => Func::Len,
            "abs" => Func::Abs,
            "floor" => Func::Floor,
            "ceil" => Func::Ceil,
            "round" => Func::Round,
            "int" => Func::Int,
            "float" => Func::Float,
            "sqrt" => Func::Sqrt,
            "source" => Func::Source,
            "has_meta" => Func::HasMeta,
            "has_tensor" => Func::HasTensor,
            "tensor_dim" => Func::TensorDim,
            "cycle_mismatch" => Func::CycleMismatch,
            _ => return None,
        })
    }
}

/// Binary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `//`
    FloorDiv,
    /// `%`
    Rem,
    /// `**`
    Pow,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
}

impl BinOp {
    fn as_str(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::FloorDiv => "//",
            BinOp::Rem => "%",
            BinOp::Pow => "**",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "&&",
            BinOp::Or => "||",
        }
    }
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    /// `-`
    Neg,
    /// `!`
    Not,
}

/// A syntax tree node with its byte span in the source.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    /// What the node is.
    pub kind: ExprKind,
    /// Byte range `[start, end)` in the expression's source.
    pub span: (usize, usize),
}

/// The kinds of syntax tree nodes.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    /// An `int` literal.
    Int(i64),
    /// A `float` literal.
    Float(f64),
    /// A string literal.
    Str(Arc<str>),
    /// `true` or `false`.
    Bool(bool),
    /// A name: a hyperparameter or `i`.
    Name(String),
    /// An `@`-name as written (unknown ones are reported by the type checker).
    At(String),
    /// A function call as written (unknown functions are reported by the type checker).
    Call(String, Vec<Expr>),
    /// `a[k]`
    Index(Box<Expr>, Box<Expr>),
    /// A unary operator.
    Unary(UnOp, Box<Expr>),
    /// A binary operator.
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// `c ? a : b`
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
}

/// An error of parsing, checking or evaluating an expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExprError {
    /// `expression_syntax`, `expression_too_complex`, `unknown_name`, `unknown_function`,
    /// `type_mismatch`, `invalid_arguments`, `evaluation_error` or `metadata_missing`.
    pub code: Code,
    /// What went wrong.
    pub message: String,
}

impl ExprError {
    fn new(code: Code, message: impl Into<String>) -> Self {
        ExprError {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

// ---------------------------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Int(i64),
    Float(f64),
    Str(String),
    Name(String),
    At(String),
    Op(&'static str),
    End,
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

const OPERATORS: &[&str] = &[
    "**", "//", "==", "!=", "<=", ">=", "&&", "||", "+", "-", "*", "/", "%", "<", ">", "!", "?",
    ":", "(", ")", "[", "]", ",",
];

impl<'a> Lexer<'a> {
    fn syntax(&self, at: usize, message: impl fmt::Display) -> ExprError {
        ExprError::new(Code::ExpressionSyntax, format!("at byte {at}: {message}"))
    }

    /// The next token and its start offset.
    fn next(&mut self) -> Result<(Tok, usize), ExprError> {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let start = self.pos;
        let Some(&b) = self.bytes.get(start) else {
            return Ok((Tok::End, start));
        };
        match b {
            b'0'..=b'9' => self.number(start),
            b'\'' => self.string(start),
            b'a'..=b'z' | b'_' => {
                let name = self.name_at(start);
                Ok((Tok::Name(name), start))
            }
            b'@' => {
                self.pos += 1;
                let mut text = String::from("@");
                loop {
                    match self.bytes.get(self.pos) {
                        Some(b'a'..=b'z' | b'_') => {}
                        _ => return Err(self.syntax(self.pos, "expected a name after `@` or `.`")),
                    }
                    let part = self.name_at(self.pos);
                    text.push_str(&part);
                    if self.bytes.get(self.pos) == Some(&b'.') {
                        self.pos += 1;
                        text.push('.');
                    } else {
                        break;
                    }
                }
                Ok((Tok::At(text), start))
            }
            _ => {
                for op in OPERATORS {
                    if self.bytes[start..].starts_with(op.as_bytes()) {
                        self.pos += op.len();
                        return Ok((Tok::Op(op), start));
                    }
                }
                let c = self.src[start..].chars().next().unwrap_or('?');
                Err(self.syntax(start, format!("unexpected character `{c}`")))
            }
        }
    }

    /// `[a-z_][a-z0-9_]*` from `start`; the length limit is checked by the parser.
    fn name_at(&mut self, start: usize) -> String {
        let mut end = start;
        while let Some(&c) = self.bytes.get(end) {
            if c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' {
                end += 1;
            } else {
                break;
            }
        }
        self.pos = end;
        self.src[start..end].to_string()
    }

    fn digits(&mut self) -> usize {
        let start = self.pos;
        while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
            self.pos += 1;
        }
        self.pos - start
    }

    fn number(&mut self, start: usize) -> Result<(Tok, usize), ExprError> {
        self.digits();
        let int_text = &self.src[start..self.pos];
        if int_text.len() > 1 && int_text.starts_with('0') {
            return Err(self.syntax(start, "a number may not have leading zeros"));
        }
        let mut is_float = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if self.digits() == 0 {
                return Err(self.syntax(self.pos, "expected digits after `.`"));
            }
            is_float = true;
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if self.digits() == 0 {
                return Err(self.syntax(self.pos, "expected digits in the exponent"));
            }
            is_float = true;
        }
        if self
            .bytes
            .get(self.pos)
            .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
        {
            return Err(self.syntax(self.pos, "a number must not be followed by a letter"));
        }
        let text = &self.src[start..self.pos];
        if is_float {
            match text.parse::<f64>() {
                Ok(v) if v.is_finite() => Ok((Tok::Float(v), start)),
                _ => Err(self.syntax(start, format!("the float `{text}` is not finite"))),
            }
        } else {
            match text.parse::<i64>() {
                Ok(v) => Ok((Tok::Int(v), start)),
                Err(_) => Err(self.syntax(
                    start,
                    format!("the integer `{text}` is larger than 2^63 - 1"),
                )),
            }
        }
    }

    fn string(&mut self, start: usize) -> Result<(Tok, usize), ExprError> {
        let mut out = String::new();
        let mut chars = self.src[start + 1..].char_indices();
        loop {
            let Some((i, c)) = chars.next() else {
                return Err(self.syntax(start, "unterminated string literal"));
            };
            let at = start + 1 + i;
            match c {
                '\'' => {
                    self.pos = at + 1;
                    return Ok((Tok::Str(out), start));
                }
                '\\' => match chars.next() {
                    Some((_, '\\')) => out.push('\\'),
                    Some((_, '\'')) => out.push('\''),
                    _ => {
                        return Err(self.syntax(
                            at,
                            "a backslash in a string may only be followed by `\\` or `'`",
                        ));
                    }
                },
                c if (c as u32) < 0x20 => {
                    return Err(self.syntax(at, "control character in a string literal"));
                }
                c => out.push(c),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------------------------

struct Parser<'a> {
    lexer: Lexer<'a>,
    tok: Tok,
    tok_start: usize,
    /// End of the previous token (for spans).
    prev_end: usize,
    /// Current nesting of recursive grammar rules.
    depth: usize,
}

fn too_deep() -> ExprError {
    ExprError::new(
        Code::ExpressionTooComplex,
        format!("the expression nests deeper than {MAX_EXPRESSION_DEPTH} levels"),
    )
}

/// Depth of a node with the given children (1 + the deepest child).
fn node_depth(children: &[usize]) -> usize {
    1 + children.iter().copied().max().unwrap_or(0)
}

impl<'a> Parser<'a> {
    fn advance(&mut self) -> Result<(), ExprError> {
        self.prev_end = self.lexer.pos;
        let (tok, start) = self.lexer.next()?;
        self.tok = tok;
        self.tok_start = start;
        Ok(())
    }

    fn unexpected(&self) -> ExprError {
        let what = match &self.tok {
            Tok::End => "the end of the expression".to_string(),
            Tok::Op(op) => format!("`{op}`"),
            Tok::Int(v) => format!("`{v}`"),
            Tok::Float(v) => format!("`{v}`"),
            Tok::Str(_) => "a string".to_string(),
            Tok::Name(n) | Tok::At(n) => format!("`{n}`"),
        };
        self.lexer
            .syntax(self.tok_start, format!("unexpected {what}"))
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(self.tok, Tok::Op(o) if o == op)
    }

    fn expect(&mut self, op: &str) -> Result<(), ExprError> {
        if self.is_op(op) {
            self.advance()
        } else {
            Err(self
                .lexer
                .syntax(self.tok_start, format!("expected `{op}`")))
        }
    }

    fn enter(&mut self) -> Result<(), ExprError> {
        self.depth += 1;
        if self.depth > MAX_EXPRESSION_DEPTH {
            Err(too_deep())
        } else {
            Ok(())
        }
    }

    fn mk(&self, kind: ExprKind, start: usize, depth: usize) -> Result<(Expr, usize), ExprError> {
        if depth > MAX_EXPRESSION_DEPTH {
            return Err(too_deep());
        }
        Ok((
            Expr {
                kind,
                span: (start, self.prev_end),
            },
            depth,
        ))
    }

    /// `cond = or [ "?" cond ":" cond ]`. Returns the node and its tree depth.
    fn cond(&mut self) -> Result<(Expr, usize), ExprError> {
        self.enter()?;
        let start = self.tok_start;
        let (c, dc) = self.or()?;
        let result = if self.is_op("?") {
            self.advance()?;
            let (a, da) = self.cond()?;
            self.expect(":")?;
            let (b, db) = self.cond()?;
            self.mk(
                ExprKind::Cond(Box::new(c), Box::new(a), Box::new(b)),
                start,
                node_depth(&[dc, da, db]),
            )
        } else {
            Ok((c, dc))
        };
        self.depth -= 1;
        result
    }

    fn left_assoc(
        &mut self,
        ops: &[(&str, BinOp)],
        next: fn(&mut Self) -> Result<(Expr, usize), ExprError>,
    ) -> Result<(Expr, usize), ExprError> {
        let start = self.tok_start;
        let (mut lhs, mut d) = next(self)?;
        loop {
            let Some(&(_, op)) = ops.iter().find(|(s, _)| self.is_op(s)) else {
                return Ok((lhs, d));
            };
            self.advance()?;
            let (rhs, dr) = next(self)?;
            let (node, nd) = self.mk(
                ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                start,
                node_depth(&[d, dr]),
            )?;
            lhs = node;
            d = nd;
        }
    }

    fn non_assoc(
        &mut self,
        ops: &[(&str, BinOp)],
        next: fn(&mut Self) -> Result<(Expr, usize), ExprError>,
    ) -> Result<(Expr, usize), ExprError> {
        let start = self.tok_start;
        let (lhs, d) = next(self)?;
        let Some(&(_, op)) = ops.iter().find(|(s, _)| self.is_op(s)) else {
            return Ok((lhs, d));
        };
        self.advance()?;
        let (rhs, dr) = next(self)?;
        let node = self.mk(
            ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
            start,
            node_depth(&[d, dr]),
        )?;
        if ops.iter().any(|(s, _)| self.is_op(s)) {
            return Err(self.lexer.syntax(
                self.tok_start,
                "comparisons don't chain; use parentheses or `&&`",
            ));
        }
        Ok(node)
    }

    fn or(&mut self) -> Result<(Expr, usize), ExprError> {
        self.left_assoc(&[("||", BinOp::Or)], Self::and)
    }

    fn and(&mut self) -> Result<(Expr, usize), ExprError> {
        self.left_assoc(&[("&&", BinOp::And)], Self::eq)
    }

    fn eq(&mut self) -> Result<(Expr, usize), ExprError> {
        self.non_assoc(&[("==", BinOp::Eq), ("!=", BinOp::Ne)], Self::rel)
    }

    fn rel(&mut self) -> Result<(Expr, usize), ExprError> {
        self.non_assoc(
            &[
                ("<=", BinOp::Le),
                (">=", BinOp::Ge),
                ("<", BinOp::Lt),
                (">", BinOp::Gt),
            ],
            Self::add,
        )
    }

    fn add(&mut self) -> Result<(Expr, usize), ExprError> {
        self.left_assoc(&[("+", BinOp::Add), ("-", BinOp::Sub)], Self::mul)
    }

    fn mul(&mut self) -> Result<(Expr, usize), ExprError> {
        self.left_assoc(
            &[
                ("*", BinOp::Mul),
                ("//", BinOp::FloorDiv),
                ("/", BinOp::Div),
                ("%", BinOp::Rem),
            ],
            Self::unary,
        )
    }

    /// `unary = ("-" | "!") unary | power`
    fn unary(&mut self) -> Result<(Expr, usize), ExprError> {
        let start = self.tok_start;
        let op = if self.is_op("-") {
            Some(UnOp::Neg)
        } else if self.is_op("!") {
            Some(UnOp::Not)
        } else {
            None
        };
        let Some(op) = op else {
            return self.power();
        };
        self.enter()?;
        self.advance()?;
        let (operand, d) = self.unary()?;
        self.depth -= 1;
        self.mk(
            ExprKind::Unary(op, Box::new(operand)),
            start,
            node_depth(&[d]),
        )
    }

    /// `power = postfix [ "**" unary ]`
    fn power(&mut self) -> Result<(Expr, usize), ExprError> {
        let start = self.tok_start;
        let (base, d) = self.postfix()?;
        if !self.is_op("**") {
            return Ok((base, d));
        }
        self.advance()?;
        self.enter()?;
        let (exp, de) = self.unary()?;
        self.depth -= 1;
        self.mk(
            ExprKind::Binary(BinOp::Pow, Box::new(base), Box::new(exp)),
            start,
            node_depth(&[d, de]),
        )
    }

    /// `postfix = primary { "[" expr "]" }`
    fn postfix(&mut self) -> Result<(Expr, usize), ExprError> {
        let start = self.tok_start;
        let (mut e, mut d) = self.primary()?;
        while self.is_op("[") {
            self.advance()?;
            let (k, dk) = self.cond()?;
            self.expect("]")?;
            let (node, nd) = self.mk(
                ExprKind::Index(Box::new(e), Box::new(k)),
                start,
                node_depth(&[d, dk]),
            )?;
            e = node;
            d = nd;
        }
        Ok((e, d))
    }

    fn primary(&mut self) -> Result<(Expr, usize), ExprError> {
        let start = self.tok_start;
        let tok = std::mem::replace(&mut self.tok, Tok::End);
        match tok {
            Tok::Int(v) => {
                self.advance()?;
                self.mk(ExprKind::Int(v), start, 1)
            }
            Tok::Float(v) => {
                self.advance()?;
                self.mk(ExprKind::Float(v), start, 1)
            }
            Tok::Str(s) => {
                self.advance()?;
                self.mk(ExprKind::Str(Arc::from(s)), start, 1)
            }
            Tok::At(name) => {
                self.advance()?;
                self.mk(ExprKind::At(name), start, 1)
            }
            Tok::Name(name) => {
                if name.len() > 64 {
                    return Err(self.lexer.syntax(start, "a name is longer than 64 bytes"));
                }
                self.advance()?;
                match name.as_str() {
                    "true" => return self.mk(ExprKind::Bool(true), start, 1),
                    "false" => return self.mk(ExprKind::Bool(false), start, 1),
                    _ => {}
                }
                if !self.is_op("(") {
                    return self.mk(ExprKind::Name(name), start, 1);
                }
                self.advance()?;
                let mut args = Vec::new();
                let mut depths = Vec::new();
                if !self.is_op(")") {
                    loop {
                        let (a, da) = self.cond()?;
                        args.push(a);
                        depths.push(da);
                        if self.is_op(",") {
                            self.advance()?;
                        } else {
                            break;
                        }
                    }
                }
                self.expect(")")?;
                self.mk(ExprKind::Call(name, args), start, node_depth(&depths))
            }
            Tok::Op("(") => {
                self.advance()?;
                let (e, d) = self.cond()?;
                self.expect(")")?;
                // Parentheses nest: they count one level (§5.2).
                if d + 1 > MAX_EXPRESSION_DEPTH {
                    return Err(too_deep());
                }
                Ok((e, d + 1))
            }
            other => {
                self.tok = other;
                Err(self.unexpected())
            }
        }
    }
}

/// Parses a bare expression (§5.2).
///
/// # Errors
///
/// `expression_too_complex` for an expression longer than 4,096 bytes or nesting deeper than 64
/// levels, `expression_syntax` (with the byte offset) for anything else that doesn't parse.
pub fn parse(src: &str) -> Result<Expr, ExprError> {
    if src.len() > MAX_EXPRESSION_BYTES {
        return Err(ExprError::new(
            Code::ExpressionTooComplex,
            format!(
                "the expression is {} bytes, longer than {MAX_EXPRESSION_BYTES}",
                src.len()
            ),
        ));
    }
    let mut p = Parser {
        lexer: Lexer {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        },
        tok: Tok::End,
        tok_start: 0,
        prev_end: 0,
        depth: 0,
    };
    p.advance()?;
    if p.tok == Tok::End {
        return Err(p.lexer.syntax(0, "empty expression"));
    }
    let (e, _) = p.cond()?;
    if p.tok != Tok::End {
        return Err(p.unexpected());
    }
    Ok(e)
}

// ---------------------------------------------------------------------------------------------
// Static checking
// ---------------------------------------------------------------------------------------------

/// What names an expression may use (§5.6).
pub struct Scope<'a> {
    /// The type of a hyperparameter, by name.
    pub names: &'a dyn Fn(&str) -> Option<Type>,
    /// Whether `i` is defined (an expanded param, §9.2, or a weight rule, §10.2).
    pub has_i: bool,
}

impl Scope<'_> {
    fn name(&self, name: &str) -> Option<Type> {
        if name == "i" {
            return self.has_i.then_some(Type::Int);
        }
        (self.names)(name)
    }
}

/// Type-checks `expr` (§5.3–§5.6) and returns its type.
///
/// # Errors
///
/// `unknown_name`, `unknown_function`, `type_mismatch` or `invalid_arguments`, naming the
/// sub-expression of `src`.
pub fn check(expr: &Expr, src: &str, scope: &Scope<'_>) -> Result<Type, ExprError> {
    let text = |e: &Expr| snippet(src, e.span);
    let mismatch =
        |e: &Expr, msg: String| ExprError::new(Code::TypeMismatch, format!("`{}`: {msg}", text(e)));
    match &expr.kind {
        ExprKind::Int(_) => Ok(Type::Int),
        ExprKind::Float(_) => Ok(Type::Float),
        ExprKind::Str(_) => Ok(Type::Str),
        ExprKind::Bool(_) => Ok(Type::Bool),
        ExprKind::Name(name) => scope.name(name).ok_or_else(|| {
            let hint = if name == "i" {
                " (`i` is defined only in expanded params and weight rules)"
            } else if Func::parse(name).is_some() {
                " (a function needs parentheses)"
            } else {
                ""
            };
            ExprError::new(Code::UnknownName, format!("unknown name `{name}`{hint}"))
        }),
        ExprKind::At(name) => AtName::parse(name)
            .map(AtName::ty)
            .ok_or_else(|| ExprError::new(Code::UnknownName, format!("unknown name `{name}`"))),
        ExprKind::Index(a, k) => {
            let ta = check(a, src, scope)?;
            let tk = check(k, src, scope)?;
            let Some(elem) = ta.element() else {
                return Err(mismatch(a, format!("only arrays can be indexed, not {ta}")));
            };
            if tk != Type::Int {
                return Err(mismatch(k, format!("an index must be an int, not {tk}")));
            }
            Ok(elem)
        }
        ExprKind::Unary(op, a) => {
            let t = check(a, src, scope)?;
            match (op, t) {
                (UnOp::Neg, Type::Int | Type::Float) => Ok(t),
                (UnOp::Not, Type::Bool) => Ok(Type::Bool),
                (UnOp::Neg, t) => Err(mismatch(expr, format!("`-` needs a number, not {t}"))),
                (UnOp::Not, t) => Err(mismatch(expr, format!("`!` needs a bool, not {t}"))),
            }
        }
        ExprKind::Binary(op, a, b) => {
            let ta = check(a, src, scope)?;
            let tb = check(b, src, scope)?;
            binary_type(*op, ta, tb).ok_or_else(|| {
                mismatch(
                    expr,
                    format!(
                        "`{}` doesn't apply to {ta} and {tb}{}",
                        op.as_str(),
                        binary_hint(*op, ta, tb)
                    ),
                )
            })
        }
        ExprKind::Cond(c, a, b) => {
            let tc = check(c, src, scope)?;
            if tc != Type::Bool {
                return Err(mismatch(c, format!("a condition must be a bool, not {tc}")));
            }
            let ta = check(a, src, scope)?;
            let tb = check(b, src, scope)?;
            match (ta, tb) {
                _ if ta == tb => Ok(ta),
                (Type::Int, Type::Float) | (Type::Float, Type::Int) => Ok(Type::Float),
                _ => Err(mismatch(
                    expr,
                    format!("the branches have different types, {ta} and {tb}"),
                )),
            }
        }
        ExprKind::Call(name, args) => {
            let Some(func) = Func::parse(name) else {
                return Err(ExprError::new(
                    Code::UnknownFunction,
                    format!("unknown function `{name}`"),
                ));
            };
            let types = args
                .iter()
                .map(|a| check(a, src, scope))
                .collect::<Result<Vec<_>, _>>()?;
            call_type(func, &types).ok_or_else(|| {
                let got: Vec<&str> = types.iter().map(|t| t.as_str()).collect();
                ExprError::new(
                    Code::InvalidArguments,
                    format!(
                        "`{}`: `{name}` doesn't take ({}); it takes {}",
                        text(expr),
                        got.join(", "),
                        signature(func)
                    ),
                )
            })
        }
    }
}

fn binary_hint(op: BinOp, a: Type, b: Type) -> &'static str {
    if matches!(op, BinOp::FloorDiv | BinOp::Rem) && a.is_number() && b.is_number() {
        "; `//` and `%` need two ints (use `/` for a float)"
    } else {
        ""
    }
}

/// The result type of a binary operator (§5.4), `None` for a type error.
fn binary_type(op: BinOp, a: Type, b: Type) -> Option<Type> {
    use Type::*;
    let numeric = |a: Type, b: Type| match (a, b) {
        (Int, Int) => Some(Int),
        (Int | Float, Int | Float) => Some(Float),
        _ => None,
    };
    match op {
        BinOp::Add if a == Str && b == Str => Some(Str),
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Pow => numeric(a, b),
        BinOp::Div => (a.is_number() && b.is_number()).then_some(Float),
        BinOp::FloorDiv | BinOp::Rem => (a == Int && b == Int).then_some(Int),
        BinOp::Eq | BinOp::Ne => {
            let ok = (a.is_number() && b.is_number())
                || (a == Str && b == Str)
                || (a == Bool && b == Bool)
                || (a.is_number_array() && b.is_number_array())
                || (a == StrArr && b == StrArr);
            ok.then_some(Bool)
        }
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
            ((a.is_number() && b.is_number()) || (a == Str && b == Str)).then_some(Bool)
        }
        BinOp::And | BinOp::Or => (a == Bool && b == Bool).then_some(Bool),
    }
}

/// The result type of a call (§5.5), `None` for invalid arguments.
fn call_type(func: Func, args: &[Type]) -> Option<Type> {
    use Type::*;
    let one = |t: Type| args.len() == 1 && args[0] == t;
    match func {
        Func::Min | Func::Max => match args {
            [IntArr] => Some(Int),
            [FloatArr] => Some(Float),
            _ if (2..=16).contains(&args.len()) && args.iter().all(|t| t.is_number()) => {
                Some(if args.iter().all(|&t| t == Int) {
                    Int
                } else {
                    Float
                })
            }
            _ => None,
        },
        Func::Sum => match args {
            [IntArr] => Some(Int),
            [FloatArr] => Some(Float),
            _ => None,
        },
        Func::Len => match args {
            [IntArr | FloatArr | StrArr | Str] => Some(Int),
            _ => None,
        },
        Func::Abs => match args {
            [t @ (Int | Float)] => Some(*t),
            _ => None,
        },
        Func::Floor | Func::Ceil | Func::Round | Func::Int => match args {
            [Int | Float] => Some(Int),
            _ => None,
        },
        Func::Float | Func::Sqrt => match args {
            [Int | Float] => Some(Float),
            _ => None,
        },
        Func::Source => args.is_empty().then_some(Str),
        Func::HasMeta | Func::HasTensor => one(Str).then_some(Bool),
        Func::TensorDim => matches!(args, [Str, Int]).then_some(Int),
        Func::CycleMismatch => match args {
            [a, pattern @ ..] if (1..=MAX_CYCLE_PATTERN).contains(&pattern.len()) => {
                let elem = a.element()?;
                pattern.iter().all(|t| t.converts_to(elem)).then_some(Int)
            }
            _ => None,
        },
    }
}

/// Most pattern values of `cycle_mismatch` (§5.5).
const MAX_CYCLE_PATTERN: usize = 16;

fn signature(func: Func) -> &'static str {
    match func {
        Func::Min | Func::Max => "2-16 numbers, or one int[] or float[]",
        Func::Sum => "one int[] or float[]",
        Func::Len => "one int[], float[], string[] or string",
        Func::Abs
        | Func::Floor
        | Func::Ceil
        | Func::Round
        | Func::Int
        | Func::Float
        | Func::Sqrt => "one number",
        Func::Source => "no arguments",
        Func::HasMeta | Func::HasTensor => "one string",
        Func::TensorDim => "a string and an int",
        Func::CycleMismatch => {
            "an int[], float[] or string[] and 1-16 values of its element type (ints for a float[] too)"
        }
    }
}

/// Every name (hyperparameter or `i`) an expression refers to, in order of appearance.
pub fn names(expr: &Expr, out: &mut Vec<String>) {
    match &expr.kind {
        ExprKind::Name(n) => out.push(n.clone()),
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_)
        | ExprKind::Bool(_)
        | ExprKind::At(_) => {}
        ExprKind::Call(_, args) => args.iter().for_each(|a| names(a, out)),
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
            names(a, out);
            names(b, out);
        }
        ExprKind::Unary(_, a) => names(a, out),
        ExprKind::Cond(c, a, b) => {
            names(c, out);
            names(a, out);
            names(b, out);
        }
    }
}

/// Whether an expression uses an `@`-name or a model function (needs a model or load options).
pub fn uses_model(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::At(_) => true,
        ExprKind::Call(name, args) => {
            matches!(
                name.as_str(),
                "source" | "has_meta" | "has_tensor" | "tensor_dim"
            ) || args.iter().any(uses_model)
        }
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => uses_model(a) || uses_model(b),
        ExprKind::Unary(_, a) => uses_model(a),
        ExprKind::Cond(c, a, b) => uses_model(c) || uses_model(a) || uses_model(b),
        _ => false,
    }
}

fn snippet(src: &str, span: (usize, usize)) -> &str {
    src.get(span.0..span.1).map(str::trim).unwrap_or(src)
}

// ---------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------

/// What `source`, `has_meta`, `has_tensor` and `tensor_dim` read (§5.5).
pub trait ModelQuery {
    /// `"gguf"` or `"hf"`.
    fn source(&self) -> &'static str;
    /// GGUF: the key exists. HF: the key path exists with a non-null value.
    fn has_meta(&self, key: &str) -> bool;
    /// The source has a tensor with exactly this name.
    fn has_tensor(&self, name: &str) -> bool;
    /// The tensor's shape in graph order.
    fn tensor_shape(&self, name: &str) -> Option<Vec<u64>>;
}

/// The values an evaluation reads.
pub trait Env {
    /// A hyperparameter (or `i`) by name; `None` if it has no value.
    fn name(&self, name: &str) -> Option<Val>;
    /// An `@`-name. `Err` with `metadata_missing` if the model lacks it (§8.3).
    fn at(&self, name: AtName) -> Result<Val, ExprError>;
    /// The model source, if there is one.
    fn model(&self) -> Option<&dyn ModelQuery>;
}

/// Evaluates a type-checked expression (§5.4, §5.5, §5.7).
///
/// Total: never panics, recursion is bounded by the tree depth, and every failure is an error
/// naming the sub-expression and the values.
///
/// # Errors
///
/// `evaluation_error` (overflow, division by zero, a non-finite float, an index or domain error,
/// a name without a value), `metadata_missing` (an `@`-name the model lacks), or `type_mismatch`
/// for an expression that wasn't checked.
pub fn eval(expr: &Expr, src: &str, env: &dyn Env) -> Result<Val, ExprError> {
    Evaluator { src, env }.eval(expr)
}

struct Evaluator<'a> {
    src: &'a str,
    env: &'a dyn Env,
}

impl Evaluator<'_> {
    fn text(&self, e: &Expr) -> &str {
        snippet(self.src, e.span)
    }

    fn fail(&self, e: &Expr, reason: impl fmt::Display) -> ExprError {
        ExprError::new(Code::EvaluationError, format!("{}: {reason}", self.text(e)))
    }

    /// `" (name = value)"` for an operand that isn't a literal, for messages.
    fn operand(&self, e: &Expr, v: &Val) -> String {
        match e.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_) => {
                String::new()
            }
            _ => format!("{} = {}", self.text(e), v.describe()),
        }
    }

    fn values(&self, parts: &[(&Expr, &Val)]) -> String {
        let shown: Vec<String> = parts
            .iter()
            .map(|(e, v)| self.operand(e, v))
            .filter(|s| !s.is_empty())
            .collect();
        if shown.is_empty() {
            String::new()
        } else {
            format!(" ({})", shown.join(", "))
        }
    }

    fn unchecked(&self, e: &Expr) -> ExprError {
        ExprError::new(
            Code::TypeMismatch,
            format!(
                "`{}`: operand types don't fit (the expression was not type-checked)",
                self.text(e)
            ),
        )
    }

    fn finite(&self, e: &Expr, v: f64, parts: &[(&Expr, &Val)]) -> Result<Val, ExprError> {
        if v.is_finite() {
            Ok(Val::Float(v))
        } else {
            Err(self.fail(
                e,
                format!("the result is not a finite float{}", self.values(parts)),
            ))
        }
    }

    fn eval(&self, e: &Expr) -> Result<Val, ExprError> {
        match &e.kind {
            ExprKind::Int(v) => Ok(Val::Int(*v)),
            ExprKind::Float(v) => Ok(Val::Float(*v)),
            ExprKind::Str(s) => Ok(Val::Str(s.clone())),
            ExprKind::Bool(b) => Ok(Val::Bool(*b)),
            ExprKind::Name(n) => self
                .env
                .name(n)
                .ok_or_else(|| self.fail(e, format!("`{n}` has no value"))),
            ExprKind::At(n) => match AtName::parse(n) {
                Some(at) => self.env.at(at),
                None => Err(ExprError::new(
                    Code::UnknownName,
                    format!("unknown name `{n}`"),
                )),
            },
            ExprKind::Index(a, k) => {
                let va = self.eval(a)?;
                let vk = self.eval(k)?;
                let Val::Int(idx) = vk else {
                    return Err(self.unchecked(e));
                };
                let len = match &va {
                    Val::IntArr(x) => x.len(),
                    Val::FloatArr(x) => x.len(),
                    Val::StrArr(x) => x.len(),
                    _ => return Err(self.unchecked(e)),
                };
                let i = usize::try_from(idx)
                    .ok()
                    .filter(|&i| i < len)
                    .ok_or_else(|| {
                        self.fail(
                            e,
                            format!(
                                "index {idx} is out of range for {len} elements{}",
                                self.values(&[(a, &va)])
                            ),
                        )
                    })?;
                Ok(match va {
                    Val::IntArr(x) => Val::Int(x[i]),
                    Val::FloatArr(x) => Val::Float(x[i]),
                    Val::StrArr(x) => Val::Str(x[i].clone()),
                    _ => return Err(self.unchecked(e)),
                })
            }
            ExprKind::Unary(op, a) => {
                let v = self.eval(a)?;
                match (op, &v) {
                    (UnOp::Not, Val::Bool(b)) => Ok(Val::Bool(!b)),
                    (UnOp::Neg, Val::Int(x)) => x.checked_neg().map(Val::Int).ok_or_else(|| {
                        self.fail(e, format!("integer overflow{}", self.values(&[(a, &v)])))
                    }),
                    (UnOp::Neg, Val::Float(x)) => Ok(Val::Float(-x)),
                    _ => Err(self.unchecked(e)),
                }
            }
            ExprKind::Cond(c, a, b) => {
                let vc = self.eval(c)?;
                let Val::Bool(cond) = vc else {
                    return Err(self.unchecked(e));
                };
                let chosen = if cond { self.eval(a)? } else { self.eval(b)? };
                // `int` and `float` branches give a `float` (§5.4): convert an `int` result when
                // the other branch is a float. The other branch isn't evaluated, so its type comes
                // from its syntax: re-derive it cheaply from the chosen value's type only when the
                // branches differ, which the checker allows only for int/float.
                if let Val::Int(x) = chosen
                    && self.branch_is_float(if cond { b } else { a })
                {
                    return Ok(Val::Float(int_to_float(x)));
                }
                Ok(chosen)
            }
            ExprKind::Binary(BinOp::And, a, b) => {
                let Val::Bool(x) = self.eval(a)? else {
                    return Err(self.unchecked(e));
                };
                if !x {
                    return Ok(Val::Bool(false));
                }
                match self.eval(b)? {
                    Val::Bool(y) => Ok(Val::Bool(y)),
                    _ => Err(self.unchecked(e)),
                }
            }
            ExprKind::Binary(BinOp::Or, a, b) => {
                let Val::Bool(x) = self.eval(a)? else {
                    return Err(self.unchecked(e));
                };
                if x {
                    return Ok(Val::Bool(true));
                }
                match self.eval(b)? {
                    Val::Bool(y) => Ok(Val::Bool(y)),
                    _ => Err(self.unchecked(e)),
                }
            }
            ExprKind::Binary(op, a, b) => {
                let va = self.eval(a)?;
                let vb = self.eval(b)?;
                self.binary(e, *op, a, &va, b, &vb)
            }
            ExprKind::Call(name, args) => {
                let Some(func) = Func::parse(name) else {
                    return Err(ExprError::new(
                        Code::UnknownFunction,
                        format!("unknown function `{name}`"),
                    ));
                };
                self.call(e, func, args)
            }
        }
    }

    /// Whether the unevaluated branch of a conditional has type `float`, judged without evaluating
    /// it: by the types of the values its names have and of its literals. Only used when the
    /// chosen branch gave an `int`.
    fn branch_is_float(&self, e: &Expr) -> bool {
        let names = |n: &str| self.env.name(n).map(|v| v.ty());
        let scope = Scope {
            names: &names,
            has_i: self.env.name("i").is_some(),
        };
        matches!(check(e, self.src, &scope), Ok(Type::Float))
    }

    fn binary(
        &self,
        e: &Expr,
        op: BinOp,
        a: &Expr,
        va: &Val,
        b: &Expr,
        vb: &Val,
    ) -> Result<Val, ExprError> {
        let parts = [(a, va), (b, vb)];
        let overflow = || self.fail(e, format!("integer overflow{}", self.values(&parts)));
        match op {
            BinOp::Eq | BinOp::Ne => {
                let eq = values_equal(va, vb).ok_or_else(|| self.unchecked(e))?;
                Ok(Val::Bool(if op == BinOp::Eq { eq } else { !eq }))
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let ord = match (va, vb) {
                    (Val::Str(x), Val::Str(y)) => x.as_bytes().cmp(y.as_bytes()),
                    _ => compare_numbers(va, vb).ok_or_else(|| self.unchecked(e))?,
                };
                Ok(Val::Bool(match op {
                    BinOp::Lt => ord == Ordering::Less,
                    BinOp::Le => ord != Ordering::Greater,
                    BinOp::Gt => ord == Ordering::Greater,
                    _ => ord != Ordering::Less,
                }))
            }
            BinOp::Add => match (va, vb) {
                (Val::Str(x), Val::Str(y)) => {
                    let len = x.len() + y.len();
                    if len > MAX_STRING_VALUE_BYTES {
                        return Err(self.fail(
                            e,
                            format!("the string would be {len} bytes, longer than {MAX_STRING_VALUE_BYTES}"),
                        ));
                    }
                    let mut s = String::with_capacity(len);
                    s.push_str(x);
                    s.push_str(y);
                    Ok(Val::Str(Arc::from(s)))
                }
                (Val::Int(x), Val::Int(y)) => x.checked_add(*y).map(Val::Int).ok_or_else(overflow),
                _ => {
                    let (x, y) = self.floats(e, va, vb)?;
                    self.finite(e, x + y, &parts)
                }
            },
            BinOp::Sub => match (va, vb) {
                (Val::Int(x), Val::Int(y)) => x.checked_sub(*y).map(Val::Int).ok_or_else(overflow),
                _ => {
                    let (x, y) = self.floats(e, va, vb)?;
                    self.finite(e, x - y, &parts)
                }
            },
            BinOp::Mul => match (va, vb) {
                (Val::Int(x), Val::Int(y)) => x.checked_mul(*y).map(Val::Int).ok_or_else(overflow),
                _ => {
                    let (x, y) = self.floats(e, va, vb)?;
                    self.finite(e, x * y, &parts)
                }
            },
            BinOp::Div => {
                let (x, y) = self.floats(e, va, vb)?;
                if y == 0.0 {
                    return Err(
                        self.fail(e, format!("division by zero{}", self.values(&[(b, vb)])))
                    );
                }
                self.finite(e, x / y, &parts)
            }
            BinOp::FloorDiv | BinOp::Rem => {
                let (Val::Int(x), Val::Int(y)) = (va, vb) else {
                    return Err(self.unchecked(e));
                };
                if *y == 0 {
                    return Err(
                        self.fail(e, format!("division by zero{}", self.values(&[(b, vb)])))
                    );
                }
                if op == BinOp::FloorDiv {
                    floor_div(*x, *y).map(Val::Int).ok_or_else(overflow)
                } else {
                    Ok(Val::Int(floor_rem(*x, *y)))
                }
            }
            BinOp::Pow => match (va, vb) {
                (Val::Int(x), Val::Int(y)) => {
                    if *y < 0 {
                        return Err(self.fail(
                            e,
                            format!("an int power needs an exponent ≥ 0{}", self.values(&parts)),
                        ));
                    }
                    int_pow(*x, *y).map(Val::Int).ok_or_else(overflow)
                }
                _ => {
                    let (x, y) = self.floats(e, va, vb)?;
                    self.finite(e, x.powf(y), &parts)
                }
            },
            BinOp::And | BinOp::Or => Err(self.unchecked(e)),
        }
    }

    fn floats(&self, e: &Expr, a: &Val, b: &Val) -> Result<(f64, f64), ExprError> {
        match (as_float(a), as_float(b)) {
            (Some(x), Some(y)) => Ok((x, y)),
            _ => Err(self.unchecked(e)),
        }
    }

    fn model(&self, e: &Expr) -> Result<&dyn ModelQuery, ExprError> {
        self.env.model().ok_or_else(|| {
            self.fail(
                e,
                "needs a model source (validate with a model to evaluate it)",
            )
        })
    }

    fn call(&self, e: &Expr, func: Func, args: &[Expr]) -> Result<Val, ExprError> {
        let vals = args
            .iter()
            .map(|a| self.eval(a))
            .collect::<Result<Vec<_>, _>>()?;
        let parts: Vec<(&Expr, &Val)> = args.iter().zip(vals.iter()).collect();
        let fits_i64 =
            |v: f64| (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&v);
        let to_int = |v: f64, what: &str| -> Result<Val, ExprError> {
            if fits_i64(v) {
                // In range and integral: the conversion is exact.
                Ok(Val::Int(v as i64))
            } else {
                Err(self.fail(
                    e,
                    format!("{what} doesn't fit in an int{}", self.values(&parts)),
                ))
            }
        };
        match (func, vals.as_slice()) {
            (Func::Min | Func::Max, [Val::IntArr(a)]) => {
                let r = if func == Func::Min {
                    a.iter().min()
                } else {
                    a.iter().max()
                };
                r.map(|&v| Val::Int(v))
                    .ok_or_else(|| self.fail(e, "the array is empty"))
            }
            (Func::Min | Func::Max, [Val::FloatArr(a)]) => {
                let mut it = a.iter().copied();
                let first = it
                    .next()
                    .ok_or_else(|| self.fail(e, "the array is empty"))?;
                Ok(Val::Float(it.fold(first, |m, v| {
                    let take = if func == Func::Min { v < m } else { v > m };
                    if take { v } else { m }
                })))
            }
            (Func::Min | Func::Max, list) if list.len() >= 2 => {
                if list.iter().all(|v| matches!(v, Val::Int(_))) {
                    let ints = list.iter().filter_map(|v| match v {
                        Val::Int(x) => Some(*x),
                        _ => None,
                    });
                    let r = if func == Func::Min {
                        ints.min()
                    } else {
                        ints.max()
                    };
                    r.map(Val::Int).ok_or_else(|| self.unchecked(e))
                } else {
                    let mut best: Option<f64> = None;
                    for v in list {
                        let x = as_float(v).ok_or_else(|| self.unchecked(e))?;
                        best = Some(match best {
                            None => x,
                            Some(m)
                                if (func == Func::Min && x < m) || (func == Func::Max && x > m) =>
                            {
                                x
                            }
                            Some(m) => m,
                        });
                    }
                    best.map(Val::Float).ok_or_else(|| self.unchecked(e))
                }
            }
            (Func::Sum, [Val::IntArr(a)]) => {
                let mut total: i64 = 0;
                for &v in a.iter() {
                    total = total
                        .checked_add(v)
                        .ok_or_else(|| self.fail(e, "integer overflow in the sum"))?;
                }
                Ok(Val::Int(total))
            }
            (Func::Sum, [Val::FloatArr(a)]) => {
                let total = a.iter().fold(0.0, |s, v| s + v);
                self.finite(e, total, &parts)
            }
            (Func::Len, [Val::IntArr(a)]) => Ok(Val::Int(a.len() as i64)),
            (Func::Len, [Val::FloatArr(a)]) => Ok(Val::Int(a.len() as i64)),
            (Func::Len, [Val::StrArr(a)]) => Ok(Val::Int(a.len() as i64)),
            (Func::CycleMismatch, [a, pattern @ ..])
                if (1..=MAX_CYCLE_PATTERN).contains(&pattern.len()) =>
            {
                self.cycle_mismatch(e, a, pattern)
            }
            (Func::Len, [Val::Str(s)]) => Ok(Val::Int(s.len() as i64)),
            (Func::Abs, [Val::Int(x)]) => x
                .checked_abs()
                .map(Val::Int)
                .ok_or_else(|| self.fail(e, format!("integer overflow{}", self.values(&parts)))),
            (Func::Abs, [Val::Float(x)]) => Ok(Val::Float(x.abs())),
            (Func::Floor | Func::Ceil | Func::Round | Func::Int, [Val::Int(x)]) => Ok(Val::Int(*x)),
            (Func::Floor, [Val::Float(x)]) => to_int(x.floor(), "the result"),
            (Func::Ceil, [Val::Float(x)]) => to_int(x.ceil(), "the result"),
            (Func::Round, [Val::Float(x)]) => to_int(x.round_ties_even(), "the result"),
            (Func::Int, [Val::Float(x)]) => to_int(x.trunc(), "the result"),
            (Func::Float, [v]) => as_float(v).map(Val::Float).ok_or_else(|| self.unchecked(e)),
            (Func::Sqrt, [v]) => {
                let x = as_float(v).ok_or_else(|| self.unchecked(e))?;
                if x < 0.0 {
                    return Err(self.fail(
                        e,
                        format!(
                            "the square root of a negative number{}",
                            self.values(&parts)
                        ),
                    ));
                }
                Ok(Val::Float(x.sqrt()))
            }
            (Func::Source, []) => Ok(Val::Str(Arc::from(self.model(e)?.source()))),
            (Func::HasMeta, [Val::Str(k)]) => Ok(Val::Bool(self.model(e)?.has_meta(k))),
            (Func::HasTensor, [Val::Str(n)]) => Ok(Val::Bool(self.model(e)?.has_tensor(n))),
            (Func::TensorDim, [Val::Str(n), Val::Int(d)]) => {
                let shape = self
                    .model(e)?
                    .tensor_shape(n)
                    .ok_or_else(|| self.fail(e, format!("the model has no tensor `{n}`")))?;
                let dim = usize::try_from(*d)
                    .ok()
                    .and_then(|d| shape.get(d))
                    .ok_or_else(|| {
                        self.fail(
                            e,
                            format!("dim {d} is out of range for `{n}` of rank {}", shape.len()),
                        )
                    })?;
                i64::try_from(*dim)
                    .map(Val::Int)
                    .map_err(|_| self.fail(e, "the dim doesn't fit in an int"))
            }
            _ => Err(ExprError::new(
                Code::InvalidArguments,
                format!(
                    "`{}`: invalid arguments (the expression was not type-checked)",
                    self.text(e)
                ),
            )),
        }
    }
}

impl Evaluator<'_> {
    /// `cycle_mismatch(a, x1, …, xn)` (§5.5): the smallest `k` with `a[k] != x[k % n]`, or `-1`.
    /// The pattern values have the array's element type (an `int` converts for a `float[]`).
    fn cycle_mismatch(&self, e: &Expr, a: &Val, pattern: &[Val]) -> Result<Val, ExprError> {
        let found = match a {
            Val::IntArr(xs) => {
                let p = pattern
                    .iter()
                    .map(|v| match v {
                        Val::Int(x) => Some(*x),
                        _ => None,
                    })
                    .collect::<Option<Vec<i64>>>()
                    .ok_or_else(|| self.unchecked(e))?;
                xs.iter().zip(p.iter().cycle()).position(|(x, y)| x != y)
            }
            Val::FloatArr(xs) => {
                let p = pattern
                    .iter()
                    .map(as_float)
                    .collect::<Option<Vec<f64>>>()
                    .ok_or_else(|| self.unchecked(e))?;
                // Finite floats: `!=` is the mathematical comparison of §5.4 (`-0.0 == 0.0`).
                xs.iter().zip(p.iter().cycle()).position(|(x, y)| x != y)
            }
            Val::StrArr(xs) => {
                let p = pattern
                    .iter()
                    .map(|v| match v {
                        Val::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect::<Option<Vec<Arc<str>>>>()
                    .ok_or_else(|| self.unchecked(e))?;
                xs.iter().zip(p.iter().cycle()).position(|(x, y)| x != y)
            }
            _ => return Err(self.unchecked(e)),
        };
        Ok(Val::Int(match found {
            // An index below 65,536 elements always fits.
            Some(k) => i64::try_from(k).unwrap_or(i64::MAX),
            None => -1,
        }))
    }
}

fn as_float(v: &Val) -> Option<f64> {
    match v {
        Val::Int(x) => Some(int_to_float(*x)),
        Val::Float(x) => Some(*x),
        _ => None,
    }
}

/// Python's floor division; `None` on overflow (`i64::MIN // -1`). `b ≠ 0`.
fn floor_div(a: i64, b: i64) -> Option<i64> {
    let q = a.checked_div(b)?;
    let r = a.checked_rem(b)?;
    if r != 0 && ((r < 0) != (b < 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

/// Python's `%` (the sign of `b`), `a - b * (a // b)`. `b ≠ 0`. `i64::MIN % -1` is `0`, its
/// mathematical value (the quotient overflows, the remainder doesn't).
fn floor_rem(a: i64, b: i64) -> i64 {
    let r = a.checked_rem(b).unwrap_or(0);
    if r != 0 && ((r < 0) != (b < 0)) {
        // |r| < |b|, so r + b doesn't overflow.
        r.wrapping_add(b)
    } else {
        r
    }
}

/// `x ** y` for `y ≥ 0` with checked arithmetic, by squaring (at most 63 steps).
fn int_pow(x: i64, y: i64) -> Option<i64> {
    let mut result: i64 = 1;
    let mut base = x;
    let mut exp = y;
    while exp > 0 {
        if exp & 1 == 1 {
            result = result.checked_mul(base)?;
        }
        exp >>= 1;
        if exp > 0 {
            // The squared base is used again only if a higher bit is set, so its overflow is the
            // result's overflow (|base| ≥ 2); 0, 1 and -1 never overflow.
            base = base.checked_mul(base)?;
        }
    }
    Some(result)
}

/// Exact comparison of two numbers (an `int` and a `float` without rounding, §5.4).
pub(crate) fn compare_numbers(a: &Val, b: &Val) -> Option<Ordering> {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => Some(x.cmp(y)),
        (Val::Float(x), Val::Float(y)) => x.partial_cmp(y),
        (Val::Int(x), Val::Float(y)) => Some(cmp_int_float(*x, *y)),
        (Val::Float(x), Val::Int(y)) => Some(cmp_int_float(*y, *x).reverse()),
        _ => None,
    }
}

/// Compares an `i64` with a finite `f64` exactly.
fn cmp_int_float(i: i64, f: f64) -> Ordering {
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    if f >= TWO_63 {
        return Ordering::Less;
    }
    if f < -TWO_63 {
        return Ordering::Greater;
    }
    let t = f.trunc();
    // -2^63 ≤ t < 2^63 and integral: exact.
    let ti = t as i64;
    match i.cmp(&ti) {
        Ordering::Equal => {
            let frac = f - t;
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        other => other,
    }
}

/// `==` of §5.4; `None` for a pair of types that can't be compared.
fn values_equal(a: &Val, b: &Val) -> Option<bool> {
    match (a, b) {
        (Val::Str(x), Val::Str(y)) => Some(x == y),
        (Val::Bool(x), Val::Bool(y)) => Some(x == y),
        (Val::Int(_) | Val::Float(_), Val::Int(_) | Val::Float(_)) => {
            Some(compare_numbers(a, b)? == Ordering::Equal)
        }
        (Val::StrArr(x), Val::StrArr(y)) => Some(x == y),
        (Val::IntArr(_) | Val::FloatArr(_), Val::IntArr(_) | Val::FloatArr(_)) => {
            let xs = array_vals(a)?;
            let ys = array_vals(b)?;
            if xs.len() != ys.len() {
                return Some(false);
            }
            Some(
                xs.iter()
                    .zip(ys.iter())
                    .all(|(x, y)| compare_numbers(x, y) == Some(Ordering::Equal)),
            )
        }
        _ => None,
    }
}

fn array_vals(v: &Val) -> Option<Vec<Val>> {
    match v {
        Val::IntArr(a) => Some(a.iter().map(|&x| Val::Int(x)).collect()),
        Val::FloatArr(a) => Some(a.iter().map(|&x| Val::Float(x)).collect()),
        _ => None,
    }
}

#[cfg(test)]
#[path = "expr_tests.rs"]
mod tests;
