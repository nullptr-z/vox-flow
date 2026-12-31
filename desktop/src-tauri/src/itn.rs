//! Conservative Chinese inverse text normalization.
//!
//! Paraformer emits spoken numbers as Chinese words (十二, 三十, 二零二四).
//! This pass turns clear numeric expressions into digits while leaving common
//! lexical uses such as 一些, 一起, 十分满意 and 一头雾水 untouched.

mod number;
mod rules;

use number::{big_unit, chars_start_with, is_numeric_char, parse_number_expr, NumberKind};
use rules::{
    parse_valid, protected_phrase_len, should_convert, try_fraction, try_range, try_ratio, try_time,
};

/// Convert clear Chinese numeric expressions to Arabic digits.
pub fn normalize(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0usize;
    while index < chars.len() {
        if let Some(phrase_len) = protected_phrase_len(&chars, index) {
            out.extend(chars[index..index + phrase_len].iter());
            index += phrase_len;
            continue;
        }
        if let Some((end, replacement)) = try_ratio(&chars, index) {
            out.push_str(&replacement);
            index = end;
            continue;
        }
        if chars_start_with(&chars, index, "第") {
            if let Some(expr) = parse_valid(&chars, index + 1) {
                if expr.kind != NumberKind::Decimal {
                    out.push('第');
                    out.push_str(&expr.value);
                    index = expr.end;
                    continue;
                }
            }
        }
        if chars_start_with(&chars, index, "零下") {
            if let Some(expr) = parse_valid(&chars, index + 2) {
                out.push_str("零下");
                out.push_str(&expr.value);
                index = expr.end;
                continue;
            }
        }
        if chars[index] == '负' {
            if let Some(expr) = parse_valid(&chars, index + 1) {
                out.push('-');
                out.push_str(&expr.value);
                index = expr.end;
                continue;
            }
        }
        if let Some((end, replacement)) = try_time(&chars, index) {
            out.push_str(&replacement);
            index = end;
            continue;
        }
        if is_numeric_char(chars[index]) && big_unit(chars[index]).is_none() {
            let (expr, candidate_end) = parse_number_expr(&chars, index);
            if let Some(expr) = expr {
                if let Some((end, replacement)) = try_fraction(&chars, &expr) {
                    out.push_str(&replacement);
                    index = end;
                    continue;
                }
                if let Some((end, replacement)) = try_range(&chars, &expr) {
                    out.push_str(&replacement);
                    index = end;
                    continue;
                }
                if let Some(replacement) = should_convert(&chars, index, &expr) {
                    out.push_str(&replacement);
                } else {
                    out.push_str(&expr.raw);
                }
                index = expr.end;
                continue;
            }
            if candidate_end > index {
                out.extend(chars[index..candidate_end].iter());
                index = candidate_end;
                continue;
            }
        }
        out.push(chars[index]);
        index += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::normalize;

    fn check(input: &str, expected: &str) {
        assert_eq!(normalize(input), expected, "input: {input}");
    }

    #[test]
    fn converts_levels_ranges_and_ordinals() {
        check("第四装备搭配", "第4装备搭配");
        check("十二到二十五级", "12到25级");
        check("三十到五十级", "30到50级");
        check("一到五星级", "1到5星级");
        check("三到五年", "3到5年");
        check("第一百零一", "第101");
        check("第十二章", "第12章");
    }

    #[test]
    fn converts_common_numbers() {
        check("二零二四年十二月三十一日", "2024年12月31日");
        check("三万五千人", "35000人");
        check("一亿零二", "100000002");
        check("百分之三十五", "35%");
        check("千分之三", "3‰");
        check("三分之一", "1/3");
        check("十分之一", "1/10");
        check("一百二十三", "123");
        check("两千零五", "2005");
        check("三千四百五十六", "3456");
        check("五毛钱", "5毛钱");
        check("三点一四", "3.14");
        check("零下五度", "零下5度");
        check("负五", "-5");
        check("一个人", "1个人");
        check("三级", "3级");
        check("十二点", "12点");
        check("三点十五分", "3点15分");
        check("一点五十分", "1点50分");
        check("三点半", "3点半");
        check("一点", "一点");
    }

    #[test]
    fn keeps_lexical_uses() {
        check("一些", "一些");
        check("一起", "一起");
        check("一直", "一直");
        check("一定", "一定");
        check("一点也不", "一点也不");
        check("十分满意", "十分满意");
        check("万万没想到", "万万没想到");
        check("千万别", "千万别");
        check("万一", "万一");
        check("一头雾水", "一头雾水");
        check("一部分", "一部分");
        check("个人认为", "个人认为");
        check("我个人认为", "我个人认为");
        check("一块去玩", "一块去玩");
        check("略知一二", "略知一二");
        check("三七二十一", "三七二十一");
        check("一五一十", "一五一十");
        check("七七八八", "七七八八");
        check("三三两两", "三三两两");
        check("四分五裂", "四分五裂");
        check("九牛一毛", "九牛一毛");
        check("千家万户", "千家万户");
        check("百家争鸣", "百家争鸣");
        check("五湖四海", "五湖四海");
        check("十分之一", "1/10");
        check("千万富翁", "10000000富翁");
        check("好几十个", "好几十个");
        check("好几万", "好几万");
        check("三五个", "3-5个");
        check("四五十人", "40-50人");
        check("现在是下午一点", "现在是下午1点");
        check("他一度认为", "他一度认为");
    }
}
