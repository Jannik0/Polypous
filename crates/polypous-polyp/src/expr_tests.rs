//! Unit tests of the expression language (§5).

use super::*;

struct TestModel;

impl ModelQuery for TestModel {
    fn source(&self) -> &'static str {
        "gguf"
    }
    fn has_meta(&self, key: &str) -> bool {
        key == "llama.block_count"
    }
    fn has_tensor(&self, name: &str) -> bool {
        name == "token_embd.weight"
    }
    fn tensor_shape(&self, name: &str) -> Option<Vec<u64>> {
        (name == "token_embd.weight").then(|| vec![512, 256])
    }
}

struct TestEnv {
    model: bool,
}

impl Env for TestEnv {
    fn name(&self, name: &str) -> Option<Val> {
        Some(match name {
            "n_heads" => Val::Int(32),
            "n_kv_heads" => Val::Int(8),
            "zero" => Val::Int(0),
            "eps" => Val::Float(1e-5),
            "arch" => Val::Str("llama".into()),
            "tied" => Val::Bool(true),
            "dims" => Val::IntArr(Arc::from(vec![1, 5, 3])),
            "empty" => Val::IntArr(Arc::from(Vec::<i64>::new())),
            "fl" => Val::FloatArr(Arc::from(vec![0.5, 2.5])),
            "lt" => Val::StrArr(Arc::from(
                ["sliding_attention", "full_attention", "sliding_attention"]
                    .map(Arc::<str>::from)
                    .to_vec(),
            )),
            "no_strs" => Val::StrArr(Arc::from(Vec::<Arc<str>>::new())),
            "no_floats" => Val::FloatArr(Arc::from(Vec::<f64>::new())),
            "seq16" => Val::IntArr((0..40).map(|k| k % 16).collect()),
            "fcyc" => Val::FloatArr(Arc::from(vec![1.0, -0.0, 1.0, 0.0, 1.5])),
            "big" => Val::Int(i64::MAX),
            "min_int" => Val::Int(i64::MIN),
            _ => return None,
        })
    }
    fn at(&self, name: AtName) -> Result<Val, ExprError> {
        match name {
            AtName::TokenizerVocabSize => {
                Err(ExprError::new(Code::MetadataMissing, "no tokenizer"))
            }
            AtName::LoadComputeDtype => Ok(Val::Str("f32".into())),
            AtName::LoadKvCacheDtype => Ok(Val::Str("f16".into())),
            AtName::LoadIndexDtype => Ok(Val::Str("i64".into())),
        }
    }
    fn model(&self) -> Option<&dyn ModelQuery> {
        if self.model { Some(&TestModel) } else { None }
    }
}

fn types(name: &str) -> Option<Type> {
    TestEnv { model: true }.name(name).map(|v| v.ty())
}

fn ty(src: &str) -> Result<Type, ExprError> {
    let e = parse(src)?;
    check(
        &e,
        src,
        &Scope {
            names: &types,
            has_i: false,
        },
    )
}

fn ev(src: &str) -> Result<Val, ExprError> {
    let e = parse(src)?;
    check(
        &e,
        src,
        &Scope {
            names: &types,
            has_i: false,
        },
    )?;
    eval(&e, src, &TestEnv { model: true })
}

fn code(src: &str) -> Code {
    ev(src).unwrap_err().code
}

#[test]
fn literals_and_arithmetic() {
    assert_eq!(ev("1 + 2 * 3"), Ok(Val::Int(7)));
    assert_eq!(ev("(1 + 2) * 3"), Ok(Val::Int(9)));
    assert_eq!(ev("7 // 2"), Ok(Val::Int(3)));
    assert_eq!(ev("-7 // 2"), Ok(Val::Int(-4)));
    assert_eq!(ev("7 // -2"), Ok(Val::Int(-4)));
    assert_eq!(ev("-7 % 2"), Ok(Val::Int(1)));
    assert_eq!(ev("7 % -2"), Ok(Val::Int(-1)));
    assert_eq!(ev("min_int % -1"), Ok(Val::Int(0)));
    assert_eq!(ev("7 / 2"), Ok(Val::Float(3.5)));
    assert_eq!(ev("1 + 0.5"), Ok(Val::Float(1.5)));
    assert_eq!(ev("2 ** 10"), Ok(Val::Int(1024)));
    assert_eq!(code("2 ** -1"), Code::EvaluationError);
    assert_eq!(ev("2.0 ** -1"), Ok(Val::Float(0.5)));
    assert_eq!(ev("-2 ** 2"), Ok(Val::Int(-4)));
    assert_eq!(ev("2 ** 3 ** 2"), Ok(Val::Int(512)));
    assert_eq!(ev("0 ** 0"), Ok(Val::Int(1)));
    assert_eq!(ev("(-1) ** 9223372036854775807"), Ok(Val::Int(-1)));
    assert_eq!(ev("1e3"), Ok(Val::Float(1000.0)));
    assert_eq!(ev("1.5E-2"), Ok(Val::Float(0.015)));
    assert_eq!(ev("'a' + 'b'"), Ok(Val::Str("ab".into())));
    assert_eq!(ev("'a\\'b\\\\'"), Ok(Val::Str("a'b\\".into())));
    assert_eq!(
        ev("hidden_is_unknown_here").unwrap_err().code,
        Code::UnknownName
    );
}

#[test]
fn evaluation_errors_name_the_subexpression_and_values() {
    let err = ev("n_heads // zero").unwrap_err();
    assert_eq!(err.code, Code::EvaluationError);
    assert_eq!(err.message, "n_heads // zero: division by zero (zero = 0)");
    assert_eq!(code("1 / 0"), Code::EvaluationError);
    assert_eq!(code("1.0 / 0.0"), Code::EvaluationError);
    assert_eq!(code("1 % 0"), Code::EvaluationError);
    assert_eq!(code("min_int // -1"), Code::EvaluationError);
    assert_eq!(code("big + 1"), Code::EvaluationError);
    assert_eq!(code("-min_int"), Code::EvaluationError);
    assert_eq!(code("abs(min_int)"), Code::EvaluationError);
    assert_eq!(code("2 ** 63"), Code::EvaluationError);
    assert_eq!(code("10.0 ** 400"), Code::EvaluationError);
    assert_eq!(code("(-8.0) ** 0.5"), Code::EvaluationError);
    assert_eq!(code("1e308 * 10"), Code::EvaluationError);
    assert_eq!(code("sqrt(-1)"), Code::EvaluationError);
    assert_eq!(code("dims[3]"), Code::EvaluationError);
    assert_eq!(code("dims[-1]"), Code::EvaluationError);
    assert_eq!(code("min(empty)"), Code::EvaluationError);
    assert_eq!(code("int(1e300)"), Code::EvaluationError);
    assert_eq!(code("floor(9223372036854775808.0)"), Code::EvaluationError);
    assert_eq!(
        code("tensor_dim('token_embd.weight', 2)"),
        Code::EvaluationError
    );
    assert_eq!(code("tensor_dim('nope', 0)"), Code::EvaluationError);
    assert_eq!(code("@tokenizer.vocab_size"), Code::MetadataMissing);
}

#[test]
fn comparisons_are_exact() {
    assert_eq!(ev("1 == 1.0"), Ok(Val::Bool(true)));
    assert_eq!(ev("-0.0 == 0.0"), Ok(Val::Bool(true)));
    // 2^53 + 1 isn't a float; compared exactly, not after rounding.
    assert_eq!(
        ev("9007199254740993 == 9007199254740992.0"),
        Ok(Val::Bool(false))
    );
    assert_eq!(
        ev("9007199254740993 > 9007199254740992.0"),
        Ok(Val::Bool(true))
    );
    assert_eq!(ev("big < 9223372036854775808.0"), Ok(Val::Bool(true)));
    assert_eq!(ev("min_int == -9223372036854775808.0"), Ok(Val::Bool(true)));
    assert_eq!(ev("2 < 2.5"), Ok(Val::Bool(true)));
    assert_eq!(ev("-2 > -2.5"), Ok(Val::Bool(true)));
    assert_eq!(ev("'a' < 'b'"), Ok(Val::Bool(true)));
    assert_eq!(ev("arch == 'llama'"), Ok(Val::Bool(true)));
    assert_eq!(ev("dims == dims"), Ok(Val::Bool(true)));
    assert_eq!(ev("dims == fl"), Ok(Val::Bool(false)));
    assert_eq!(ty("1 == 'a'").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("true < false").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("1 == 1 == 1").unwrap_err().code, Code::ExpressionSyntax);
    assert_eq!(ty("1 < 2 < 3").unwrap_err().code, Code::ExpressionSyntax);
}

#[test]
fn logic_short_circuits() {
    assert_eq!(ev("false && 1 // zero == 0"), Ok(Val::Bool(false)));
    assert_eq!(ev("true || 1 // zero == 0"), Ok(Val::Bool(true)));
    assert_eq!(ev("tied ? 1 : 1 // zero"), Ok(Val::Int(1)));
    assert_eq!(ev("!tied"), Ok(Val::Bool(false)));
    assert_eq!(ev("tied ? 1 : 2.5"), Ok(Val::Float(1.0)));
    assert_eq!(ev("false ? 2.5 : n_heads"), Ok(Val::Float(32.0)));
    assert_eq!(ev("true ? 1 : false ? 2 : 3"), Ok(Val::Int(1)));
    assert_eq!(ev("false ? 1 : false ? 2 : 3"), Ok(Val::Int(3)));
    assert_eq!(ty("tied ? 1 : 'a'").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("1 ? 1 : 2").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("1 && true").unwrap_err().code, Code::TypeMismatch);
}

#[test]
fn functions() {
    assert_eq!(ev("min(3, 1, 2)"), Ok(Val::Int(1)));
    assert_eq!(ev("max(3, 1.5)"), Ok(Val::Float(3.0)));
    assert_eq!(ev("min(dims)"), Ok(Val::Int(1)));
    assert_eq!(ev("max(fl)"), Ok(Val::Float(2.5)));
    assert_eq!(ev("sum(dims)"), Ok(Val::Int(9)));
    assert_eq!(ev("sum(fl)"), Ok(Val::Float(3.0)));
    assert_eq!(ev("len(dims)"), Ok(Val::Int(3)));
    assert_eq!(ev("len('héllo')"), Ok(Val::Int(6)));
    assert_eq!(ev("abs(-3)"), Ok(Val::Int(3)));
    assert_eq!(ev("abs(-3.5)"), Ok(Val::Float(3.5)));
    assert_eq!(ev("floor(-2.5)"), Ok(Val::Int(-3)));
    assert_eq!(ev("ceil(-2.5)"), Ok(Val::Int(-2)));
    assert_eq!(ev("round(2.5)"), Ok(Val::Int(2)));
    assert_eq!(ev("round(3.5)"), Ok(Val::Int(4)));
    assert_eq!(ev("round(-2.5)"), Ok(Val::Int(-2)));
    assert_eq!(ev("int(-2.7)"), Ok(Val::Int(-2)));
    assert_eq!(ev("int(7)"), Ok(Val::Int(7)));
    assert_eq!(
        ev("float(9007199254740993)"),
        Ok(Val::Float(9007199254740992.0))
    );
    assert_eq!(ev("sqrt(4)"), Ok(Val::Float(2.0)));
    assert_eq!(ev("1 / sqrt(64)"), Ok(Val::Float(0.125)));
    assert_eq!(ev("dims[1]"), Ok(Val::Int(5)));
    assert_eq!(ev("fl[0]"), Ok(Val::Float(0.5)));
    assert_eq!(ev("source()"), Ok(Val::Str("gguf".into())));
    assert_eq!(ev("has_meta('llama.block_count')"), Ok(Val::Bool(true)));
    assert_eq!(ev("has_tensor('output.weight')"), Ok(Val::Bool(false)));
    assert_eq!(ev("tensor_dim('token_embd.weight', 0)"), Ok(Val::Int(512)));
    assert_eq!(ev("@load.kv_cache_dtype"), Ok(Val::Str("f16".into())));
    // Without a model the model functions only type-check.
    let src = "source()";
    let e = parse(src).unwrap();
    assert_eq!(
        eval(&e, src, &TestEnv { model: false }).unwrap_err().code,
        Code::EvaluationError
    );
    assert_eq!(ty("nope(1)").unwrap_err().code, Code::UnknownFunction);
    assert_eq!(ty("min(1)").unwrap_err().code, Code::InvalidArguments);
    assert_eq!(ty("min(1, 'a')").unwrap_err().code, Code::InvalidArguments);
    assert_eq!(
        ty("min(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17)")
            .unwrap_err()
            .code,
        Code::InvalidArguments
    );
    assert_eq!(
        ty("min(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16)"),
        Ok(Type::Int)
    );
    assert_eq!(ty("sum(1)").unwrap_err().code, Code::InvalidArguments);
    assert_eq!(
        ty("tensor_dim('a')").unwrap_err().code,
        Code::InvalidArguments
    );
    assert_eq!(ty("source(1)").unwrap_err().code, Code::InvalidArguments);
    assert_eq!(ty("min").unwrap_err().code, Code::UnknownName);
    assert_eq!(ty("@load.nothing").unwrap_err().code, Code::UnknownName);
    assert_eq!(ty("i").unwrap_err().code, Code::UnknownName);
}

#[test]
fn types_follow_the_spec() {
    assert_eq!(ty("n_heads / n_kv_heads"), Ok(Type::Float));
    assert_eq!(ty("n_heads // n_kv_heads"), Ok(Type::Int));
    assert_eq!(ty("eps // 2").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("'a' + 1").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("-'a'").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("!1").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("n_heads[0]").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("dims[0.5]").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("dims + dims").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("tied + 1").unwrap_err().code, Code::TypeMismatch);
}

#[test]
fn syntax_errors_have_offsets() {
    for (src, offset) in [
        ("1 +", "at byte 3"),
        ("01", "at byte 0"),
        ("1.", "at byte 2"),
        (".5", "at byte 0"),
        ("1e", "at byte 2"),
        ("'abc", "at byte 0"),
        ("'a\\n'", "at byte 2"),
        ("a $ b", "at byte 2"),
        ("Foo", "at byte 0"),
        ("1 2", "at byte 2"),
        ("(1", "at byte 2"),
        ("@", "at byte 1"),
        ("@load.", "at byte 6"),
        ("9223372036854775808", "at byte 0"),
        ("1e400", "at byte 0"),
        ("", "at byte 0"),
        ("12abc", "at byte 2"),
    ] {
        let err = parse(src).unwrap_err();
        assert_eq!(err.code, Code::ExpressionSyntax, "{src}");
        assert!(err.message.contains(offset), "{src}: {}", err.message);
    }
    assert_eq!(
        parse("9223372036854775807").unwrap().kind,
        ExprKind::Int(i64::MAX)
    );
    assert!(parse(&"a".repeat(64)).is_ok());
    assert_eq!(
        parse(&"a".repeat(65)).unwrap_err().code,
        Code::ExpressionSyntax
    );
    assert_eq!(parse("'\u{1}'").unwrap_err().code, Code::ExpressionSyntax);
    // Whitespace: space, tab, CR, LF.
    assert!(parse(" 1\t+\r\n2 ").is_ok());
}

#[test]
fn depth_and_length_limits() {
    // 63 parentheses around a literal: 64 levels.
    let at_limit = format!("{}1{}", "(".repeat(63), ")".repeat(63));
    assert!(parse(&at_limit).is_ok());
    let past = format!("{}1{}", "(".repeat(64), ")".repeat(64));
    assert_eq!(parse(&past).unwrap_err().code, Code::ExpressionTooComplex);
    // A long left-associative chain is a deep tree too.
    // 64 operands: 63 nested `+` nodes over a leaf, 64 levels.
    let chain = vec!["1"; 65].join(" + ");
    assert_eq!(parse(&chain).unwrap_err().code, Code::ExpressionTooComplex);
    let chain = vec!["1"; 64].join(" + ");
    assert!(parse(&chain).is_ok());
    let unary = format!("{}1", "-".repeat(63));
    assert!(parse(&unary).is_ok());
    let unary = format!("{}1", "-".repeat(64));
    assert_eq!(parse(&unary).unwrap_err().code, Code::ExpressionTooComplex);
    // 4,096 bytes is the limit.
    let long = format!("1{}", " ".repeat(4095));
    assert!(parse(&long).is_ok());
    let long = format!("1{}", " ".repeat(4096));
    assert_eq!(parse(&long).unwrap_err().code, Code::ExpressionTooComplex);
    // Very deep input never overflows the stack.
    let deep = "(".repeat(100_000);
    assert_eq!(parse(&deep).unwrap_err().code, Code::ExpressionTooComplex);
}

#[test]
fn string_values_are_bounded() {
    let mut src = String::from("'");
    src.push_str(&"x".repeat(2000));
    src.push('\'');
    let doubled = format!("{src} + {src}");
    assert!(ev(&doubled).is_ok());
}

#[test]
fn int_float_comparison_helper() {
    assert_eq!(cmp_int_float(0, -0.0), Ordering::Equal);
    assert_eq!(
        cmp_int_float(i64::MAX, 9.223372036854775e18),
        Ordering::Greater
    );
    assert_eq!(cmp_int_float(i64::MIN, -9.3e18), Ordering::Greater);
    assert_eq!(cmp_int_float(-3, -2.5), Ordering::Less);
}

#[test]
fn string_arrays() {
    let sa = |v: &[&str]| Val::StrArr(v.iter().map(|&s| Arc::<str>::from(s)).collect());
    assert_eq!(Type::parse("string[]"), Some(Type::StrArr));
    assert_eq!(Type::StrArr.as_str(), "string[]");
    assert_eq!(ty("lt"), Ok(Type::StrArr));
    assert_eq!(ty("lt[0]"), Ok(Type::Str));
    assert_eq!(ev("lt[1]"), Ok(Val::Str("full_attention".into())));
    assert_eq!(ev("lt[2] == 'sliding_attention'"), Ok(Val::Bool(true)));
    assert_eq!(ev("len(lt)"), Ok(Val::Int(3)));
    assert_eq!(ev("len(no_strs)"), Ok(Val::Int(0)));
    assert_eq!(ev("len(lt[0])"), Ok(Val::Int(17)));
    assert_eq!(ev("lt == lt"), Ok(Val::Bool(true)));
    assert_eq!(ev("lt != no_strs"), Ok(Val::Bool(true)));
    assert_eq!(ev("no_strs == no_strs"), Ok(Val::Bool(true)));
    assert_eq!(
        ev("lt"),
        Ok(sa(&[
            "sliding_attention",
            "full_attention",
            "sliding_attention"
        ]))
    );
    // Out of range and negative indices.
    assert_eq!(code("lt[3]"), Code::EvaluationError);
    assert_eq!(code("lt[-1]"), Code::EvaluationError);
    assert_eq!(code("no_strs[0]"), Code::EvaluationError);
    let e = ev("lt[3]").unwrap_err();
    assert!(
        e.message.contains("index 3 is out of range for 3 elements"),
        "{}",
        e.message
    );
    assert!(e.message.contains("'sliding_attention'"), "{}", e.message);
    // Misuse: static errors.
    assert_eq!(ty("min(lt)").unwrap_err().code, Code::InvalidArguments);
    assert_eq!(ty("max(lt)").unwrap_err().code, Code::InvalidArguments);
    assert_eq!(ty("sum(lt)").unwrap_err().code, Code::InvalidArguments);
    assert_eq!(ty("lt == dims").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("lt == 'a'").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("lt < lt").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("lt + lt").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("lt['a']").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("lt[0.0]").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("tied ? lt : dims").unwrap_err().code, Code::TypeMismatch);
    assert_eq!(ty("tied ? lt : no_strs"), Ok(Type::StrArr));
    assert!(!Type::StrArr.converts_to(Type::IntArr));
    assert!(!Type::IntArr.converts_to(Type::StrArr));
    assert_eq!(sa(&["a"]).convert(Type::FloatArr), None);
    assert_eq!(sa(&["a"]).describe(), "['a']");
    let many: Vec<String> = (0..10).map(|k| format!("s{k}")).collect();
    let many: Vec<&str> = many.iter().map(String::as_str).collect();
    assert_eq!(
        sa(&many).describe(),
        "['s0', 's1', 's2', 's3', … (10 elements)]"
    );
}

#[test]
fn cycle_mismatch() {
    // string[]
    let s2 = "cycle_mismatch(lt, 'sliding_attention', 'full_attention')";
    assert_eq!(ty(s2), Ok(Type::Int));
    assert_eq!(ev(s2), Ok(Val::Int(-1)));
    assert_eq!(
        ev("cycle_mismatch(lt, 'sliding_attention')"),
        Ok(Val::Int(1))
    );
    assert_eq!(
        ev("cycle_mismatch(lt, 'full_attention', 'sliding_attention')"),
        Ok(Val::Int(0))
    );
    assert_eq!(
        ev("cycle_mismatch(lt, 'sliding_attention', 'full_attention', 'full_attention')"),
        Ok(Val::Int(2))
    );
    assert_eq!(ev("cycle_mismatch(no_strs, 'x')"), Ok(Val::Int(-1)));
    // A pattern longer than the array compares the array's elements only.
    assert_eq!(
        ev("cycle_mismatch(lt, 'sliding_attention', 'full_attention', 'sliding_attention', 'x')"),
        Ok(Val::Int(-1))
    );
    // int[]
    assert_eq!(ev("cycle_mismatch(dims, 1, 5, 3)"), Ok(Val::Int(-1)));
    assert_eq!(ev("cycle_mismatch(dims, 1, 5)"), Ok(Val::Int(2)));
    assert_eq!(ev("cycle_mismatch(dims, 2)"), Ok(Val::Int(0)));
    assert_eq!(ev("cycle_mismatch(empty, 0)"), Ok(Val::Int(-1)));
    // 16 pattern values, the most; 17 are refused.
    let pat: Vec<String> = (0..16).map(|k| k.to_string()).collect();
    let src16 = format!("cycle_mismatch(seq16, {})", pat.join(", "));
    assert_eq!(ev(&src16), Ok(Val::Int(-1)));
    let mut off = pat.clone();
    off[15] = "14".into();
    assert_eq!(
        ev(&format!("cycle_mismatch(seq16, {})", off.join(", "))),
        Ok(Val::Int(15))
    );
    let src17 = format!("cycle_mismatch(seq16, {}, 16)", pat.join(", "));
    let e = ty(&src17).unwrap_err();
    assert_eq!(e.code, Code::InvalidArguments);
    assert!(e.message.contains("1-16 values"), "{}", e.message);
    // float[]: ints convert, -0.0 == 0.0.
    assert_eq!(ev("cycle_mismatch(fcyc, 1, 0)"), Ok(Val::Int(4)));
    assert_eq!(ev("cycle_mismatch(fcyc, 1.0, 0.0)"), Ok(Val::Int(4)));
    assert_eq!(ev("cycle_mismatch(fl, 0.5, 2.5)"), Ok(Val::Int(-1)));
    assert_eq!(ev("cycle_mismatch(fl, 0.5, 2)"), Ok(Val::Int(1)));
    assert_eq!(ev("cycle_mismatch(no_floats, 1)"), Ok(Val::Int(-1)));
    // Misuse.
    for bad in [
        "cycle_mismatch(lt)",
        "cycle_mismatch()",
        "cycle_mismatch(lt, 1)",
        "cycle_mismatch(lt, 'a', 1)",
        "cycle_mismatch(dims, 1.0)",
        "cycle_mismatch(dims, 'a')",
        "cycle_mismatch(fl, 'a')",
        "cycle_mismatch(fl, tied)",
        "cycle_mismatch('a', 'a')",
        "cycle_mismatch(n_heads, 1)",
        "cycle_mismatch(lt, lt)",
    ] {
        assert_eq!(ty(bad).unwrap_err().code, Code::InvalidArguments, "{bad}");
    }
    assert!(Func::NAMES.contains(&"cycle_mismatch"));
}
