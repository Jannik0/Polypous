//! Semantic versions and version requirements, `docs/specs/polyp-format.md` §4.2.

use std::cmp::Ordering;
use std::fmt;

/// A pre-release identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Ident {
    Numeric(u64),
    Alpha(String),
}

/// A semantic version `MAJOR.MINOR.PATCH[-PRE]` without build metadata (§4.2).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Version {
    /// MAJOR.
    pub major: u64,
    /// MINOR.
    pub minor: u64,
    /// PATCH.
    pub patch: u64,
    pre: Vec<Ident>,
}

fn number(s: &str) -> Result<u64, String> {
    if s.is_empty() {
        return Err("an empty number".into());
    }
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("`{s}` is not a number"));
    }
    if s.len() > 1 && s.starts_with('0') {
        return Err(format!("`{s}` has a leading zero"));
    }
    s.parse::<u64>()
        .map_err(|_| format!("`{s}` doesn't fit in 64 bits"))
}

fn core(s: &str) -> Result<(u64, u64, u64), String> {
    let mut parts = s.split('.');
    let (Some(a), Some(b), Some(c), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(format!("`{s}` is not MAJOR.MINOR.PATCH"));
    };
    Ok((number(a)?, number(b)?, number(c)?))
}

impl Version {
    /// Parses a version (§4.2).
    ///
    /// # Errors
    ///
    /// What is wrong, for an `invalid_version` message.
    pub fn parse(s: &str) -> Result<Version, String> {
        if s.contains('+') {
            return Err("build metadata (`+…`) is not allowed".into());
        }
        let (core_part, pre_part) = match s.split_once('-') {
            Some((c, p)) => (c, Some(p)),
            None => (s, None),
        };
        let (major, minor, patch) = core(core_part)?;
        let mut pre = Vec::new();
        if let Some(p) = pre_part {
            for ident in p.split('.') {
                if ident.is_empty()
                    || !ident
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                {
                    return Err(format!("`{ident}` is not a pre-release identifier"));
                }
                if ident.bytes().all(|b| b.is_ascii_digit()) {
                    pre.push(Ident::Numeric(number(ident)?));
                } else {
                    pre.push(Ident::Alpha(ident.to_string()));
                }
            }
        }
        Ok(Version {
            major,
            minor,
            patch,
            pre,
        })
    }

    /// This version without its pre-release (§4.3: pre-release builds count as their release).
    pub fn release(&self) -> Version {
        Version {
            pre: Vec::new(),
            ..self.clone()
        }
    }
}

impl Ord for Version {
    /// Semantic Versioning 2.0.0 precedence.
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => {
                    for (a, b) in self.pre.iter().zip(other.pre.iter()) {
                        let o = match (a, b) {
                            (Ident::Numeric(x), Ident::Numeric(y)) => x.cmp(y),
                            (Ident::Numeric(_), Ident::Alpha(_)) => Ordering::Less,
                            (Ident::Alpha(_), Ident::Numeric(_)) => Ordering::Greater,
                            (Ident::Alpha(x), Ident::Alpha(y)) => x.as_bytes().cmp(y.as_bytes()),
                        };
                        if o != Ordering::Equal {
                            return o;
                        }
                    }
                    self.pre.len().cmp(&other.pre.len())
                }
            })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        for (i, p) in self.pre.iter().enumerate() {
            f.write_str(if i == 0 { "-" } else { "." })?;
            match p {
                Ident::Numeric(n) => write!(f, "{n}")?,
                Ident::Alpha(s) => f.write_str(s)?,
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Exact,
    Gt,
    Ge,
    Lt,
    Le,
    Caret,
    Tilde,
}

/// A version requirement: 1–8 comparators separated by `,` (§4.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionReq {
    comparators: Vec<(Op, Version)>,
}

impl VersionReq {
    /// Parses a requirement (§4.2).
    ///
    /// # Errors
    ///
    /// What is wrong, for an `invalid_version_req` message.
    pub fn parse(s: &str) -> Result<VersionReq, String> {
        let parts: Vec<&str> = s.split(',').map(str::trim).collect();
        if parts.len() > 8 {
            return Err(format!("{} comparators, more than 8", parts.len()));
        }
        let mut comparators = Vec::new();
        for part in parts {
            let (op, rest) = if let Some(r) = part.strip_prefix(">=") {
                (Op::Ge, r)
            } else if let Some(r) = part.strip_prefix("<=") {
                (Op::Le, r)
            } else if let Some(r) = part.strip_prefix('>') {
                (Op::Gt, r)
            } else if let Some(r) = part.strip_prefix('<') {
                (Op::Lt, r)
            } else if let Some(r) = part.strip_prefix('=') {
                (Op::Exact, r)
            } else if let Some(r) = part.strip_prefix('^') {
                (Op::Caret, r)
            } else if let Some(r) = part.strip_prefix('~') {
                (Op::Tilde, r)
            } else {
                return Err(format!(
                    "`{part}` doesn't start with an operator (=, >, >=, <, <=, ^, ~)"
                ));
            };
            let (major, minor, patch) = core(rest).map_err(|e| format!("in `{part}`: {e}"))?;
            comparators.push((
                op,
                Version {
                    major,
                    minor,
                    patch,
                    pre: Vec::new(),
                },
            ));
        }
        Ok(VersionReq { comparators })
    }

    /// Whether `v` matches every comparator.
    pub fn matches(&self, v: &Version) -> bool {
        self.comparators.iter().all(|(op, c)| {
            let upper = |major: u64, minor: u64, patch: u64| Version {
                major,
                minor,
                patch,
                pre: Vec::new(),
            };
            match op {
                Op::Exact => v == c,
                Op::Gt => v > c,
                Op::Ge => v >= c,
                Op::Lt => v < c,
                Op::Le => v <= c,
                Op::Caret => {
                    let below = if c.major > 0 {
                        upper(c.major.saturating_add(1), 0, 0)
                    } else if c.minor > 0 {
                        upper(0, c.minor.saturating_add(1), 0)
                    } else {
                        upper(0, 0, c.patch.saturating_add(1))
                    };
                    v >= c && *v < below
                }
                Op::Tilde => v >= c && *v < upper(c.major, c.minor.saturating_add(1), 0),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    #[test]
    fn parses_and_orders_versions() {
        assert!(v("1.0.0-alpha") < v("1.0.0-alpha.1"));
        assert!(v("1.0.0-alpha.1") < v("1.0.0-alpha.beta"));
        assert!(v("1.0.0-beta.2") < v("1.0.0-beta.11"));
        assert!(v("1.0.0-rc.1") < v("1.0.0"));
        assert!(v("1.0.0") < v("1.0.1"));
        assert_eq!(v("1.2.3-x-y.0").to_string(), "1.2.3-x-y.0");
        for bad in [
            "1.0",
            "1.0.0.0",
            "01.0.0",
            "1.0.0+b",
            "1.0.0-",
            "1.0.0-01",
            "1.0.0-a..b",
            "a.b.c",
            "18446744073709551616.0.0",
            "1.0.0-ä",
        ] {
            assert!(Version::parse(bad).is_err(), "{bad}");
        }
        assert_eq!(v("18446744073709551615.0.0").major, u64::MAX);
    }

    #[test]
    fn requirements_follow_cargo() {
        let r = |s: &str| VersionReq::parse(s).unwrap();
        assert!(r("^1.2.3").matches(&v("1.9.0")));
        assert!(!r("^1.2.3").matches(&v("2.0.0")));
        assert!(!r("^0.2.3").matches(&v("0.3.0")));
        assert!(r("^0.2.3").matches(&v("0.2.9")));
        assert!(!r("^0.0.3").matches(&v("0.0.4")));
        assert!(r("~1.2.3").matches(&v("1.2.9")));
        assert!(!r("~1.2.3").matches(&v("1.3.0")));
        assert!(r(">=0.1.0, <0.2.0").matches(&v("0.1.5")));
        assert!(r(" =1.0.0 ").matches(&v("1.0.0")));
        assert!(r("<1.0.0").matches(&v("1.0.0-rc.1")));
        for bad in [
            "",
            "1.0.0",
            "^1.0",
            ">=1.0.0-rc.1",
            "^1.0.0,",
            "^1.0.0, ^1.0.0, ^1.0.0, ^1.0.0, ^1.0.0, ^1.0.0, ^1.0.0, ^1.0.0, ^1.0.0",
            "!=1.0.0",
        ] {
            assert!(VersionReq::parse(bad).is_err(), "{bad}");
        }
    }
}
