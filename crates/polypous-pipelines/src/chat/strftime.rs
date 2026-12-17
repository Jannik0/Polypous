//! `strftime_now(format)` of the chat template (`docs/specs/pipelines.md` §2.4): the current UTC
//! time with the directives `%d %m %Y %y %b %B %a %A %H %M %S %j %%` in the C locale; any other
//! directive is an error. Written by hand (owner decision: no date-time dependency); the
//! formatting is a pure function of the seconds since the Unix epoch, [`format_utc`].

use std::time::{SystemTime, UNIX_EPOCH};

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const WEEKDAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// A UTC date and time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Civil {
    year: i64,
    /// 1–12.
    month: u32,
    /// 1–31.
    day: u32,
    /// 0–23, 0–59, 0–59.
    hour: u32,
    minute: u32,
    second: u32,
    /// 0 = Monday … 6 = Sunday.
    weekday: u32,
    /// 1–366.
    yday: u32,
}

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

/// The proleptic Gregorian date of `days` since 1970-01-01 (Howard Hinnant's `civil_from_days`).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

fn civil(secs: i64) -> Civil {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let (year, month, day) = civil_from_days(days);
    const CUMULATIVE: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let yday = CUMULATIVE[(month - 1) as usize] + day + u32::from(month > 2 && is_leap(year));
    Civil {
        year,
        month,
        day,
        hour: rem / 3600,
        minute: rem / 60 % 60,
        second: rem % 60,
        // 1970-01-01 was a Thursday (3).
        weekday: (days + 3).rem_euclid(7) as u32,
        yday,
    }
}

/// Formats `secs` seconds after the Unix epoch (UTC) with the directives of §2.4.
///
/// # Errors
///
/// A message naming a directive other than those, or a `%` at the end of `format`.
pub fn format_utc(format: &str, secs: i64) -> Result<String, String> {
    let t = civil(secs);
    let mut out = String::with_capacity(format.len() + 16);
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let Some(d) = chars.next() else {
            return Err("strftime_now: the format ends with a lone `%`".into());
        };
        match d {
            'd' => out.push_str(&format!("{:02}", t.day)),
            'm' => out.push_str(&format!("{:02}", t.month)),
            'Y' => out.push_str(&t.year.to_string()),
            'y' => out.push_str(&format!("{:02}", t.year.rem_euclid(100))),
            'b' => out.push_str(&MONTHS[(t.month - 1) as usize][..3]),
            'B' => out.push_str(MONTHS[(t.month - 1) as usize]),
            'a' => out.push_str(&WEEKDAYS[t.weekday as usize][..3]),
            'A' => out.push_str(WEEKDAYS[t.weekday as usize]),
            'H' => out.push_str(&format!("{:02}", t.hour)),
            'M' => out.push_str(&format!("{:02}", t.minute)),
            'S' => out.push_str(&format!("{:02}", t.second)),
            'j' => out.push_str(&format!("{:03}", t.yday)),
            '%' => out.push('%'),
            other => {
                return Err(format!(
                    "strftime_now: the directive `%{other}` is not supported (only %d %m %Y %y %b %B %a %A %H %M %S %j %%)"
                ));
            }
        }
    }
    Ok(out)
}

/// The seconds since the Unix epoch now (before it: negative).
pub(crate) fn now_secs() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
        Err(e) => -i64::try_from(e.duration().as_secs()).unwrap_or(i64::MAX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2024-02-29 13:05:09 UTC, a Thursday, day 60 of a leap year.
    const LEAP: i64 = 1_709_211_909;

    #[test]
    fn every_directive() {
        for (f, want) in [
            ("%d", "29"),
            ("%m", "02"),
            ("%Y", "2024"),
            ("%y", "24"),
            ("%b", "Feb"),
            ("%B", "February"),
            ("%a", "Thu"),
            ("%A", "Thursday"),
            ("%H", "13"),
            ("%M", "05"),
            ("%S", "09"),
            ("%j", "060"),
            ("%%", "%"),
        ] {
            assert_eq!(format_utc(f, LEAP).as_deref(), Ok(want), "{f}");
        }
        assert_eq!(
            format_utc("Today: %d %B %Y.", LEAP).as_deref(),
            Ok("Today: 29 February 2024.")
        );
    }

    #[test]
    fn known_dates() {
        // The epoch: Thursday 1970-01-01.
        assert_eq!(
            format_utc("%a %Y-%m-%d %H:%M:%S %j", 0).as_deref(),
            Ok("Thu 1970-01-01 00:00:00 001")
        );
        // The last second of 1999 (a non-leap year ending on a Friday, day 365).
        assert_eq!(
            format_utc("%A %d %b %y %j %H:%M:%S", 946_684_799).as_deref(),
            Ok("Friday 31 Dec 99 365 23:59:59")
        );
        // 2000 is a leap year: 31 December is day 366, a Sunday.
        assert_eq!(
            format_utc("%A %j", 978_307_199).as_deref(),
            Ok("Sunday 366")
        );
        // 2100 is not: 1 March is day 60, a Monday.
        assert_eq!(
            format_utc("%a %j %m", 4_107_542_400).as_deref(),
            Ok("Mon 060 03")
        );
        // Before the epoch: 1969-12-31 23:59:59, a Wednesday.
        assert_eq!(
            format_utc("%A %Y %j %H", -1).as_deref(),
            Ok("Wednesday 1969 365 23")
        );
    }

    #[test]
    fn other_directives_fail() {
        for f in ["%Z", "%e", "%c", "%x", "%-d", "%"] {
            assert!(format_utc(f, LEAP).is_err(), "{f}");
        }
        assert_eq!(
            format_utc("no directive", LEAP).as_deref(),
            Ok("no directive")
        );
    }

    #[test]
    fn now_is_after_2025() {
        assert!(now_secs() > 1_735_689_600);
    }
}
