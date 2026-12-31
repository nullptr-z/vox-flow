//! Chinese number parsing shared by the conservative ITN rules.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NumberKind {
    Integer,
    Digits,
    Decimal,
}

#[derive(Debug, Clone)]
pub(super) struct NumberExpr {
    pub(super) end: usize,
    pub(super) raw: String,
    pub(super) value: String,
    pub(super) kind: NumberKind,
    pub(super) has_digit: bool,
    pub(super) has_unit: bool,
    pub(super) has_big_unit: bool,
    pub(super) digit_count: usize,
}

pub(super) fn digit_value(ch: char) -> Option<u32> {
    match ch {
        '零' | '〇' => Some(0),
        '一' | '幺' | '壹' => Some(1),
        '二' | '两' | '俩' | '贰' => Some(2),
        '三' | '叁' => Some(3),
        '四' | '肆' => Some(4),
        '五' | '伍' => Some(5),
        '六' | '陆' => Some(6),
        '七' | '柒' => Some(7),
        '八' | '捌' => Some(8),
        '九' | '玖' => Some(9),
        _ => None,
    }
}

pub(super) fn small_unit(ch: char) -> Option<u128> {
    match ch {
        '十' | '拾' => Some(10),
        '百' | '佰' => Some(100),
        '千' | '仟' => Some(1_000),
        _ => None,
    }
}

pub(super) fn big_unit(ch: char) -> Option<u128> {
    match ch {
        '万' => Some(10_000),
        '亿' => Some(100_000_000),
        _ => None,
    }
}

pub(super) fn is_numeric_char(ch: char) -> bool {
    digit_value(ch).is_some() || small_unit(ch).is_some() || big_unit(ch).is_some()
}

pub(super) fn chars_start_with(chars: &[char], start: usize, text: &str) -> bool {
    let mut index = start;
    for expected in text.chars() {
        if chars.get(index).copied() != Some(expected) {
            return false;
        }
        index += 1;
    }
    true
}

pub(super) fn collect_digits(chars: &[char], start: usize, end: usize) -> String {
    chars[start..end]
        .iter()
        .filter_map(|&ch| digit_value(ch))
        .map(|digit| char::from(b'0' + digit as u8))
        .collect()
}

pub(super) fn parse_integer(
    chars: &[char],
    start: usize,
    end: usize,
) -> Option<(u128, bool, bool)> {
    if start >= end {
        return None;
    }
    let mut total = 0u128;
    let mut section = 0u128;
    let mut current: Option<u128> = None;
    let mut last_unit = 1u128;
    let mut last_was_digit = false;
    let mut direct_after_zero = false;
    let mut saw_digit = false;
    let mut saw_unit = false;
    for &ch in &chars[start..end] {
        if let Some(digit) = digit_value(ch) {
            saw_digit = true;
            current = Some(digit as u128);
            if digit == 0 {
                direct_after_zero = true;
            }
            last_was_digit = true;
        } else if let Some(unit) = small_unit(ch) {
            let coefficient = current.take().unwrap_or(1);
            section = section.saturating_add(coefficient.saturating_mul(unit));
            last_unit = unit;
            direct_after_zero = false;
            last_was_digit = false;
            saw_unit = true;
        } else if let Some(unit) = big_unit(ch) {
            section = section.saturating_add(current.take().unwrap_or(0));
            if unit == 100_000_000 {
                total = total.saturating_add(section).saturating_mul(unit);
            } else {
                total = total.saturating_add(section.saturating_mul(unit));
            }
            section = 0;
            last_unit = unit;
            direct_after_zero = false;
            last_was_digit = false;
            saw_unit = true;
        } else {
            return None;
        }
    }
    let mut tail = current.unwrap_or(0);
    if last_was_digit && !direct_after_zero {
        tail = match last_unit {
            100 => tail.saturating_mul(10),
            1_000 => tail.saturating_mul(100),
            10_000 => tail.saturating_mul(1_000),
            100_000_000 => tail.saturating_mul(10_000_000),
            _ => tail,
        };
    }
    total = total.saturating_add(section).saturating_add(tail);
    Some((total, saw_digit, saw_unit))
}

/// Validate the shape of a unit-bearing expression. A unit may follow one
/// digit, or a zero plus one digit (一千零二), but not an arbitrary digit run
/// such as 一五一十.
fn valid_unit_syntax(chars: &[char], start: usize, end: usize) -> bool {
    if end - start == 3 {
        let raw = &chars[start..end];
        if let (Some(first), Some(second)) = (digit_value(raw[0]), digit_value(raw[1])) {
            if small_unit(raw[2]) == Some(10) && second == first + 1 {
                return true;
            }
        }
    }
    let mut digits_since_unit = 0usize;
    let mut zero_prefix = false;
    for &ch in &chars[start..end] {
        if let Some(digit) = digit_value(ch) {
            if digits_since_unit == 0 {
                digits_since_unit = 1;
                zero_prefix = digit == 0;
            } else if zero_prefix && digits_since_unit == 1 && digit == 0 {
                // repeated zero, still part of the zero prefix
            } else if zero_prefix && digits_since_unit == 1 && digit != 0 {
                digits_since_unit = 2;
            } else {
                return false;
            }
        } else if small_unit(ch).is_some() || big_unit(ch).is_some() {
            digits_since_unit = 0;
            zero_prefix = false;
        } else {
            return false;
        }
    }
    true
}

/// Parse a Chinese number starting at `start`. Returns the expression and the
/// end of the candidate. An invalid candidate (for example an idiom made of
/// number characters) returns `None` and the end of the whole run.
pub(super) fn parse_number_expr(chars: &[char], start: usize) -> (Option<NumberExpr>, usize) {
    let len = chars.len();
    if start >= len || !is_numeric_char(chars[start]) || big_unit(chars[start]).is_some() {
        return (None, start);
    }
    let mut end = start;
    while end < len && is_numeric_char(chars[end]) {
        end += 1;
    }
    let mut dot = None;
    if end < len && chars[end] == '点' && end + 1 < len && digit_value(chars[end + 1]).is_some() {
        dot = Some(end);
        end += 1;
        while end < len && digit_value(chars[end]).is_some() {
            end += 1;
        }
    }
    let raw: String = chars[start..end].iter().collect();
    if let Some(dot_index) = dot {
        let int_end = dot_index;
        let fraction_start = dot_index + 1;
        let mut saw_digit = false;
        for &ch in &chars[start..int_end] {
            if digit_value(ch).is_some() {
                saw_digit = true;
            } else if small_unit(ch).is_none() && big_unit(ch).is_none() {
                return (None, end);
            }
        }
        if !saw_digit {
            return (None, end);
        }
        let int_part = if start == int_end {
            0
        } else {
            match parse_integer(chars, start, int_end) {
                Some((value, _, _)) => value,
                None => return (None, end),
            }
        };
        let fraction = collect_digits(chars, fraction_start, end);
        if fraction.is_empty() {
            return (None, end);
        }
        return (
            Some(NumberExpr {
                end,
                raw,
                value: format!("{int_part}.{fraction}"),
                kind: NumberKind::Decimal,
                has_digit: true,
                has_unit: false,
                has_big_unit: false,
                digit_count: (int_end - start) + (end - fraction_start),
            }),
            end,
        );
    }

    let has_digit = chars[start..end]
        .iter()
        .any(|&ch| digit_value(ch).is_some());
    if !has_digit
        && !chars[start..end]
            .iter()
            .all(|&ch| small_unit(ch).is_some() || big_unit(ch).is_some())
    {
        return (None, end);
    }
    let has_unit = chars[start..end]
        .iter()
        .any(|&ch| small_unit(ch).is_some() || big_unit(ch).is_some());
    let has_big_unit = chars[start..end].iter().any(|&ch| big_unit(ch).is_some());
    let digit_count = chars[start..end]
        .iter()
        .filter(|&&ch| digit_value(ch).is_some())
        .count();
    if has_unit {
        if !valid_unit_syntax(chars, start, end) {
            return (None, end);
        }
        let Some((value, _, _)) = parse_integer(chars, start, end) else {
            return (None, end);
        };
        return (
            Some(NumberExpr {
                end,
                raw,
                value: value.to_string(),
                kind: NumberKind::Integer,
                has_digit,
                has_unit,
                has_big_unit,
                digit_count,
            }),
            end,
        );
    }
    if !chars[start..end]
        .iter()
        .all(|&ch| digit_value(ch).is_some())
    {
        return (None, end);
    }
    (
        Some(NumberExpr {
            end,
            raw: raw.clone(),
            value: collect_digits(chars, start, end),
            kind: NumberKind::Digits,
            has_digit: true,
            has_unit: false,
            has_big_unit: false,
            digit_count,
        }),
        end,
    )
}
