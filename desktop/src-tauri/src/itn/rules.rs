//! Context rules that decide when a parsed number is safe to convert.

use super::number::{
    big_unit, chars_start_with, digit_value, is_numeric_char, parse_integer, parse_number_expr,
    small_unit, NumberExpr, NumberKind,
};

pub(super) fn protected_phrase_len(chars: &[char], start: usize) -> Option<usize> {
    const PHRASES: &[&str] = &[
        "一五一十",
        "三七二十一",
        "三三两两",
        "三三五五",
        "七七八八",
        "八八六六",
        "略知一二",
        "十万火急",
        "十有八九",
        "十之八九",
        "十面埋伏",
        "九牛一毛",
        "一毛不拔",
        "一头雾水",
        "一部分",
        "一成不变",
        "一角色",
        "一分为二",
        "两回事",
        "两码事",
        "两面三刀",
        "两面派",
        "两面性",
        "四分五裂",
        "五分五裂",
        "一针一线",
        "一言一行",
        "一张一弛",
        "一张一合",
        "一家一户",
        "一家一当",
        "一家之主",
        "千万别",
        "千万不要",
        "千万不能",
        "千万不可",
        "千万没有",
        "千万没",
        "千万记得",
        "千万注意",
        "千万小心",
        "千万莫",
        "千万勿",
        "千万休",
    ];
    for phrase in PHRASES {
        if chars_start_with(chars, start, phrase) {
            return Some(phrase.chars().count());
        }
    }
    None
}

fn suffix_starts(chars: &[char], start: usize, suffixes: &[&str]) -> bool {
    suffixes
        .iter()
        .any(|suffix| chars_start_with(chars, start, suffix))
}

fn is_boundary(ch: char) -> bool {
    ch.is_whitespace() || "，。！？；：、,.!?;:()[]{}（）【】《》<>“”‘’\"'·…—-".contains(ch)
}

fn is_end_or_boundary(chars: &[char], index: usize) -> bool {
    index >= chars.len() || is_boundary(chars[index])
}

const SAFE_SINGLE_SUFFIXES: &[&str] = &[
    "年",
    "月",
    "日",
    "号",
    "周",
    "星期",
    "季度",
    "世纪",
    "年代",
    "点",
    "分",
    "秒",
    "毫秒",
    "小时",
    "钟头",
    "刻",
    "个",
    "次",
    "回",
    "遍",
    "番",
    "场",
    "阵",
    "趟",
    "步",
    "圈",
    "轮",
    "局",
    "盘",
    "节",
    "课",
    "章",
    "页",
    "行",
    "列",
    "段",
    "篇",
    "首",
    "句",
    "字",
    "项",
    "条",
    "款",
    "则",
    "部",
    "台",
    "辆",
    "架",
    "艘",
    "班",
    "组",
    "队",
    "批",
    "套",
    "对",
    "双",
    "只",
    "头",
    "匹",
    "尾",
    "棵",
    "株",
    "朵",
    "根",
    "支",
    "件",
    "张",
    "片",
    "块",
    "颗",
    "粒",
    "滴",
    "瓶",
    "杯",
    "碗",
    "盒",
    "包",
    "箱",
    "袋",
    "桶",
    "罐",
    "家",
    "间",
    "栋",
    "幢",
    "座",
    "所",
    "处",
    "扇",
    "面",
    "幅",
    "本",
    "册",
    "卷",
    "份",
    "封",
    "笔",
    "名",
    "位",
    "人",
    "元",
    "角",
    "毛",
    "厘",
    "美元",
    "欧元",
    "日元",
    "英镑",
    "港币",
    "人民币",
    "米",
    "厘米",
    "毫米",
    "公里",
    "千米",
    "海里",
    "尺",
    "寸",
    "丈",
    "斤",
    "公斤",
    "千克",
    "克",
    "吨",
    "升",
    "毫升",
    "亩",
    "公顷",
    "平方米",
    "平方公里",
    "度",
    "级",
    "等",
    "星",
    "品",
    "阶",
    "层",
    "倍",
    "成",
    "折",
    "码",
    "路",
    "线",
    "代",
    "版",
    "世",
    "届",
    "期",
    "集",
    "周年",
    "里",
];

fn personal_phrase(chars: &[char], start: usize) -> bool {
    const SUFFIXES: &[&str] = &[
        "个人认为",
        "个人觉得",
        "个人建议",
        "个人观点",
        "个人意见",
        "个人主页",
        "个人中心",
        "个人信息",
        "个人资料",
        "个人能力",
        "个人问题",
        "个人习惯",
        "个人优势",
        "个人形象",
        "个人隐私",
        "个人财产",
        "个人账户",
        "个人所得税",
        "个人主义",
        "个人英雄主义",
        "个人简历",
        "个人感情",
        "个人恩怨",
        "个人生活",
        "个人空间",
        "个人品牌",
        "个人网站",
        "个人博客",
        "个人电脑",
        "个人数字助理",
    ];
    suffix_starts(chars, start, SUFFIXES)
}

fn time_context_before(chars: &[char], start: usize) -> bool {
    const WORDS: &[&str] = &[
        "现在", "上午", "下午", "晚上", "凌晨", "中午", "早上", "早晨", "傍晚", "夜里", "半夜",
        "大概", "约", "到", "差", "过", "敲", "已经",
    ];
    for word in WORDS {
        let count = word.chars().count();
        if start >= count && chars_start_with(chars, start - count, word) {
            return true;
        }
    }
    false
}

fn approximate_replacement(chars: &[char], start: usize, expr: &NumberExpr) -> Option<String> {
    let previous = start
        .checked_sub(1)
        .and_then(|index| chars.get(index))
        .copied();
    let next = chars.get(expr.end).copied();
    let suffix_ok = next.is_some_and(|ch| {
        !is_boundary(ch)
            && !matches!(ch, '到' | '至' | '分' | '之')
            && (suffix_starts(chars, expr.end, SAFE_SINGLE_SUFFIXES) || next == Some('几'))
    });
    if expr.kind == NumberKind::Digits && expr.digit_count == 2 {
        let digits: Vec<u32> = chars[start..expr.end]
            .iter()
            .filter_map(|&ch| digit_value(ch))
            .collect();
        if digits.len() == 2 && digits[1] > digits[0] {
            let approximate_pair = matches!(
                (digits[0], digits[1]),
                (1, 2) | (2, 3) | (3, 4) | (4, 5) | (5, 6) | (6, 7) | (7, 8) | (8, 9) | (3, 5)
            );
            if !approximate_pair {
                return None;
            }
            if previous == Some('知') && expr.raw == "一二" {
                return None;
            }
            if suffix_ok || is_end_or_boundary(chars, expr.end) {
                return Some(format!("{}-{}", digits[0], digits[1]));
            }
        }
    }
    if expr.kind == NumberKind::Integer && expr.raw.chars().count() == 3 {
        let raw: Vec<char> = expr.raw.chars().collect();
        if let (Some(first), Some(second)) = (digit_value(raw[0]), digit_value(raw[1])) {
            if small_unit(raw[2]) == Some(10) && second == first + 1 {
                if suffix_ok || is_end_or_boundary(chars, expr.end) {
                    return Some(format!("{first}0-{second}0"));
                }
            }
        }
    }
    if expr.raw == "千八百" && (suffix_ok || is_end_or_boundary(chars, expr.end)) {
        return Some("800-1000".to_string());
    }
    None
}

pub(super) fn should_convert(chars: &[char], start: usize, expr: &NumberExpr) -> Option<String> {
    if let Some(replacement) = approximate_replacement(chars, start, expr) {
        return Some(replacement);
    }
    let previous = start
        .checked_sub(1)
        .and_then(|index| chars.get(index))
        .copied();
    let next = chars.get(expr.end).copied();
    let raw = expr.raw.as_str();
    let suffix = |suffixes: &[&str]| suffix_starts(chars, expr.end, suffixes);
    let single_suffix = || suffix_starts(chars, expr.end, SAFE_SINGLE_SUFFIXES);

    if previous == Some('几') {
        return None;
    }
    if raw == "俩" {
        return (next == Some('人') || next == Some('个')).then(|| "2".to_string());
    }
    if raw == "十分" || (raw == "十" && next == Some('分')) {
        if suffix(&["分钟", "分半", "分多", "分整", "分左右"]) {
            return Some("10".to_string());
        }
        if suffix(&["分之"]) {
            return None;
        }
        if let Some(after_fen) = chars.get(expr.end + 1).copied() {
            if is_numeric_char(after_fen) {
                return Some("10".to_string());
            }
            if matches!(after_fen, '钟' | '秒') {
                return Some("10".to_string());
            }
        }
        if previous.is_some_and(|ch| matches!(ch, '了' | '得' | '考' | '评' | '算')) {
            return Some("10".to_string());
        }
        return None;
    }
    if raw == "十" {
        if next.is_some_and(|ch| matches!(ch, '足' | '全' | '面' | '拿' | '有' | '之' | '色'))
        {
            return None;
        }
        if next.is_some_and(|ch| matches!(ch, '几' | '来' | '多')) {
            return Some("10".to_string());
        }
        if single_suffix() || is_end_or_boundary(chars, expr.end) {
            return Some("10".to_string());
        }
        return None;
    }
    if raw == "百" || raw == "千" {
        if !suffix(&[
            "年", "米", "克", "斤", "公里", "瓦", "字节", "人", "个", "元", "块", "岁", "户",
        ]) {
            return None;
        }
        return Some(if raw == "百" { "100" } else { "1000" }.to_string());
    }
    if raw == "一" && next == Some('点') {
        if suffix(&["点半", "点整", "点一刻", "点钟", "点多", "点左右"]) {
            return Some("1".to_string());
        }
        if is_end_or_boundary(chars, expr.end + 1) && time_context_before(chars, start) {
            return Some("1".to_string());
        }
        return None;
    }
    if raw == "一" && next == Some('个') && personal_phrase(chars, start) {
        return None;
    }
    if raw == "一" && next == Some('块') {
        if suffix(&[
            "块去", "块走", "块来", "块玩", "块吃", "块做", "块干", "块儿", "块起",
        ]) {
            return None;
        }
    }
    if raw == "一" && next == Some('度') {
        if suffix(&[
            "度电",
            "度高温",
            "度低温",
            "度体温",
            "度气温",
            "度水温",
            "度室温",
            "度左右",
            "度以上",
            "度以下",
            "度多",
            "度余",
            "度半",
        ]) {
            return Some("1".to_string());
        }
        return None;
    }
    if raw == "一" && next == Some('部') && suffix(&["部分"]) {
        return None;
    }
    if raw == "一" && next == Some('头') && suffix(&["头雾水"]) {
        return None;
    }
    if raw == "一" && next == Some('面') && suffix(&["面之缘", "面之词", "面之交"]) {
        return None;
    }
    if raw == "一" && next == Some('成') && suffix(&["成不变"]) {
        return None;
    }
    if raw == "一" && next == Some('毛') && suffix(&["毛不拔"]) {
        return None;
    }
    if raw == "一" && next == Some('角') && suffix(&["角色"]) {
        return None;
    }
    if raw == "一" && next == Some('分') && suffix(&["分为二"]) {
        return None;
    }
    if raw == "一"
        && next == Some('周')
        && suffix(&["周围", "周到", "周全", "周密", "周详", "周刊"])
    {
        return None;
    }
    if raw == "四" && next == Some('周') && suffix(&["周"]) && !suffix(&["周年"]) {
        return None;
    }
    if raw == "两" && next == Some('回') && suffix(&["回事"]) {
        return None;
    }
    if raw == "两" && next == Some('码') && suffix(&["码事"]) {
        return None;
    }
    if raw == "千万" {
        if suffix(&[
            "千万别",
            "千万不要",
            "千万不能",
            "千万不可",
            "千万没有",
            "千万没",
            "千万记得",
            "千万注意",
            "千万小心",
            "千万莫",
            "千万勿",
            "千万休",
        ]) {
            return None;
        }
        return Some(expr.value.clone());
    }
    if !expr.has_digit {
        if matches!(raw, "千万" | "百万" | "亿万" | "十万" | "万亿")
            && suffix(&[
                "富翁", "富婆", "资产", "身家", "家产", "财富", "大军", "雄师", "民众", "人民",
                "同胞", "观众", "听众", "网民", "用户", "粉丝", "订单", "销量", "播放", "点击",
                "票房", "投资", "资金", "兵力", "军队", "人口", "难民",
            ])
        {
            return Some(expr.value.clone());
        }
        return None;
    }
    if expr.has_big_unit {
        return Some(expr.value.clone());
    }
    if expr.has_unit {
        if expr.digit_count == 0 {
            return None;
        }
        return Some(expr.value.clone());
    }
    if expr.kind == NumberKind::Digits {
        if expr.digit_count >= 3 {
            return Some(expr.value.clone());
        }
        if expr.digit_count == 2 && single_suffix() {
            return Some(expr.value.clone());
        }
        if expr.digit_count == 1 && single_suffix() {
            return Some(expr.value.clone());
        }
        return None;
    }
    Some(expr.value.clone())
}

pub(super) fn parse_valid(chars: &[char], start: usize) -> Option<NumberExpr> {
    let (expr, _) = parse_number_expr(chars, start);
    expr
}

fn parse_time_hour(chars: &[char], start: usize) -> Option<(usize, String)> {
    if start >= chars.len() || !is_numeric_char(chars[start]) || big_unit(chars[start]).is_some() {
        return None;
    }
    let mut end = start;
    while end < chars.len() && is_numeric_char(chars[end]) {
        end += 1;
    }
    if end == start || end >= chars.len() || chars[end] != '点' {
        return None;
    }
    if !chars[start..end]
        .iter()
        .any(|&ch| digit_value(ch).is_some())
    {
        return None;
    }
    let (value, _, _) = parse_integer(chars, start, end)?;
    Some((end, value.to_string()))
}

pub(super) fn try_time(chars: &[char], start: usize) -> Option<(usize, String)> {
    let (hour_end, hour_value) = parse_time_hour(chars, start)?;
    let after_dot = hour_end + 1;
    if let Some(second) = parse_valid(chars, after_dot) {
        if second.kind != NumberKind::Decimal {
            if suffix_starts(chars, second.end, &["分钟"]) {
                return Some((
                    second.end + 2,
                    format!("{hour_value}点{}分钟", second.value),
                ));
            }
            if suffix_starts(chars, second.end, &["分"]) {
                return Some((second.end + 1, format!("{hour_value}点{}分", second.value)));
            }
            if suffix_starts(chars, second.end, &["钟"]) {
                return Some((second.end + 1, format!("{hour_value}点{}钟", second.value)));
            }
            if second.has_unit && is_end_or_boundary(chars, second.end) {
                return Some((second.end, format!("{hour_value}点{}", second.value)));
            }
        }
    }
    if suffix_starts(chars, after_dot, &["一刻"]) {
        return Some((after_dot + 2, format!("{hour_value}点一刻")));
    }
    if suffix_starts(chars, after_dot, &["半"]) {
        return Some((after_dot + 1, format!("{hour_value}点半")));
    }
    if suffix_starts(chars, after_dot, &["整"]) {
        return Some((after_dot + 1, format!("{hour_value}点整")));
    }
    None
}

pub(super) fn try_ratio(chars: &[char], start: usize) -> Option<(usize, String)> {
    for (prefix, suffix) in [("百分之", "%"), ("千分之", "‰"), ("万分之", "‱")] {
        if !chars_start_with(chars, start, prefix) {
            continue;
        }
        let prefix_len = prefix.chars().count();
        let Some(expr) = parse_valid(chars, start + prefix_len) else {
            return Some((start + prefix_len, prefix.to_string()));
        };
        return Some((expr.end, format!("{}{suffix}", expr.value)));
    }
    None
}

pub(super) fn try_fraction(chars: &[char], expr: &NumberExpr) -> Option<(usize, String)> {
    if !chars_start_with(chars, expr.end, "分之") {
        return None;
    }
    let numerator = parse_valid(chars, expr.end + 2)?;
    Some((numerator.end, format!("{}/{}", numerator.value, expr.value)))
}

pub(super) fn try_range(chars: &[char], expr: &NumberExpr) -> Option<(usize, String)> {
    if expr.kind == NumberKind::Decimal {
        return None;
    }
    let separator = *chars.get(expr.end)?;
    if !matches!(separator, '到' | '至' | '~' | '～' | '-' | '－') {
        return None;
    }
    let second = parse_valid(chars, expr.end + 1)?;
    if second.kind == NumberKind::Decimal {
        return None;
    }
    Some((
        second.end,
        format!("{}{separator}{}", expr.value, second.value),
    ))
}
