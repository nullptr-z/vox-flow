//! Lightweight Chinese post-processing for Whisper output.
//!
//! Two conservative, deterministic fixes — never whole-sentence rewrites:
//!
//! 1. A small hand-curated table of high-frequency homophone typos
//!    (`因该` → `应该`, `在次` → `再次`, …), matched against jieba token
//!    boundaries so legitimate substrings (`现在次要`, `可以经过`) stay intact.
//! 2. Pinyin-constrained matching against a glossary built from an optional
//!    downloaded hotword lexicon: a same-length CJK span with the term's
//!    pinyin and at most two differing characters is replaced with the term
//!    (`双之哀伤` → `霜之哀伤`, `灰尽使着` → `灰烬使者`).
//!
//! No model, no network, no latency to speak of.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use jieba_rs::{Jieba, TokenizeMode};
use pinyin::ToPinyin;

/// Exact (wrong, right) replacements. Keep only typos that are not valid
/// Chinese words on their own; token boundaries guard against accidental
/// substring hits inside normal words.
const EXACT_RULES: &[(&str, &str)] = &[
    ("在次", "再次"),
    ("因该", "应该"),
    ("以经", "已经"),
    ("己经", "已经"),
    ("自已", "自己"),
    ("已后", "以后"),
    ("按装", "安装"),
    ("安照", "按照"),
    ("即然", "既然"),
    ("既使", "即使"),
    ("做为", "作为"),
    ("作事", "做事"),
    ("到低", "到底"),
    ("那怕", "哪怕"),
    ("好象", "好像"),
    ("好向", "好像"),
    ("象是", "像是"),
    ("时侯", "时候"),
    ("时后", "时候"),
    ("什吗", "什么"),
    ("什幺", "什么"),
    ("为什吗", "为什么"),
    ("几呼", "几乎"),
    ("再于", "在于"),
    ("在呼", "在乎"),
    ("在见", "再见"),
    ("那末", "那么"),
];

/// Longest character span we ever consider for replacement.
const MAX_SPAN_CHARS: usize = 10;

/// Minimum glossary term length for fuzzy matching. Three-character terms are
/// too collision-prone against a ~50k-entry lexicon (e.g. 达纳斯 vs. 打纳斯).
const MIN_GLOSSARY_CHARS: usize = 4;

/// Maximum number of differing characters allowed when pinyin is identical.
/// 4+ character pinyin sequences collide vanishingly rarely, so two slips like
/// 灰尽使着 → 灰烬使者 are safe to accept while 3-character terms stay excluded.
const MAX_GLOSSARY_DIFFS: usize = 2;

fn jieba() -> &'static Jieba {
    static JIEBA: OnceLock<Jieba> = OnceLock::new();
    JIEBA.get_or_init(Jieba::new)
}

fn is_han(ch: char) -> bool {
    matches!(ch as u32, 0x4E00..=0x9FFF)
}

fn is_han_token(word: &str) -> bool {
    !word.is_empty() && word.chars().all(is_han)
}

fn pinyin_key(chars: &[char]) -> Option<String> {
    let mut key = String::with_capacity(chars.len() * 5 + 4);
    key.push_str(&chars.len().to_string());
    key.push('|');
    for c in chars {
        let p = c.to_pinyin()?.plain();
        key.push_str(p);
        key.push(' ');
    }
    Some(key)
}

/// An indexed term list for pinyin-constrained fuzzy matching.
///
/// Terms are indexed by their full tone-less primary pinyin sequence. A text
/// window with the same pinyin sequence is a candidate; it is accepted when
/// at most `MAX_GLOSSARY_DIFFS` characters differ (which, given equal pinyin,
/// means they are homophones). This is O(1) lookups even for the ~50k-term
/// downloaded lexicon.
#[derive(Default)]
pub struct Glossary {
    terms: Vec<String>,
    index: HashMap<String, Vec<usize>>,
}

impl Glossary {
    pub fn new<I, S>(terms: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut glossary = Glossary::default();
        let mut seen: HashSet<String> = HashSet::new();
        for raw in terms {
            let term = raw.as_ref().trim();
            let len = term.chars().count();
            if len < MIN_GLOSSARY_CHARS || len > MAX_SPAN_CHARS || !term.chars().all(is_han) {
                continue;
            }
            if !seen.insert(term.to_string()) {
                continue;
            }
            let chars: Vec<char> = term.chars().collect();
            let Some(key) = pinyin_key(&chars) else {
                continue;
            };
            let idx = glossary.terms.len();
            glossary.terms.push(term.to_string());
            glossary.index.entry(key).or_default().push(idx);
        }
        glossary
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// If `window` is a same-length, all-CJK near-homophone of a glossary term
    /// (same pinyin, at most a couple of characters differ), return the term.
    pub fn match_window(&self, window: &str) -> Option<&str> {
        if self.terms.is_empty() {
            return None;
        }
        let wchars: Vec<char> = window.chars().collect();
        let len = wchars.len();
        if len < MIN_GLOSSARY_CHARS || len > MAX_SPAN_CHARS {
            return None;
        }
        if !wchars.iter().all(|c| is_han(*c)) {
            return None;
        }
        let key = pinyin_key(&wchars)?;
        let candidates = self.index.get(&key)?;
        for &idx in candidates {
            let term = &self.terms[idx];
            let tchars: Vec<char> = term.chars().collect();
            if tchars.len() != len {
                continue;
            }
            let mut diffs = 0usize;
            for (w, t) in wchars.iter().zip(tchars.iter()) {
                if w != t {
                    diffs += 1;
                    if diffs > MAX_GLOSSARY_DIFFS {
                        break;
                    }
                }
            }
            if diffs >= 1 && diffs <= MAX_GLOSSARY_DIFFS {
                return Some(term);
            }
        }
        None
    }
}

fn exact_lookup<'a>(span: &str, rules: &[(&'a str, &'a str)]) -> Option<&'a str> {
    rules
        .iter()
        .find(|(wrong, _)| *wrong == span)
        .map(|(_, right)| *right)
}

/// Apply conservative Chinese corrections to Whisper output.
///
/// * `typo_fixes` — apply the built-in high-frequency homophone typo table.
/// * `glossary` — indexed terms for pinyin-constrained fuzzy matching.
pub fn correct_zh(
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
) -> String {
    if text.is_empty() || !text.chars().any(is_han) {
        return text.to_string();
    }
    let rules: &[(&str, &str)] = if typo_fixes { EXACT_RULES } else { &[] };
    let glossary = glossary.filter(|g| !g.is_empty());
    if rules.is_empty() && glossary.is_none() {
        return text.to_string();
    }

    let tokens = jieba().tokenize(text, TokenizeMode::Default, false);
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if !is_han_token(tokens[i].word) {
            i += 1;
            continue;
        }
        let mut best: Option<(usize, String)> = None;
        let mut acc = String::new();
        let mut j = i;
        while j < tokens.len() && is_han_token(tokens[j].word) {
            acc.push_str(tokens[j].word);
            if acc.chars().count() > MAX_SPAN_CHARS {
                break;
            }
            let replacement = exact_lookup(&acc, rules)
                .map(str::to_string)
                .or_else(|| {
                    glossary
                        .and_then(|g| g.match_window(&acc))
                        .map(str::to_string)
                });
            if let Some(rep) = replacement {
                // Prefer the longest span starting here.
                if best.as_ref().map_or(true, |(end, _)| j + 1 > *end) {
                    best = Some((j + 1, rep));
                }
            }
            j += 1;
        }
        if let Some((end, rep)) = best {
            edits.push((
                tokens[i].byte_start,
                tokens[end - 1].byte_end,
                rep,
            ));
            i = end;
        } else {
            i += 1;
        }
    }

    if edits.is_empty() {
        return text.to_string();
    }

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, end, rep) in edits {
        out.push_str(&text[cursor..start]);
        out.push_str(&rep);
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const WOW_TERMS: &[&str] = &["霜之哀伤", "灰烬使者", "纳斯利亚堡", "埃辛诺斯战刃"];

    fn wow_glossary() -> Glossary {
        Glossary::new(WOW_TERMS)
    }

    fn fix(s: &str) -> String {
        correct_zh(s, true, None)
    }

    #[test]
    fn fixes_exact_homophone_typos() {
        assert_eq!(fix("我们因该在次确认一下"), "我们应该再次确认一下");
        assert_eq!(fix("以经按装好了"), "已经安装好了");
        assert_eq!(fix("时侯不早了"), "时候不早了");
        assert_eq!(fix("这是一个好象的测试"), "这是一个好像的测试");
        assert_eq!(fix("这是什幺玩意儿"), "这是什么玩意儿");
    }

    #[test]
    fn respects_normal_words_containing_rule_substrings() {
        // "现在次要" contains the characters 在次 but is not the typo 在次.
        assert_eq!(fix("现在次要问题先放一放"), "现在次要问题先放一放");
        // "可以经过" contains 以经.
        assert_eq!(fix("你可以经过这里"), "你可以经过这里");
        // "原因该" is a legitimate sequence.
        assert_eq!(fix("这个原因该怎么说"), "这个原因该怎么说");
    }

    #[test]
    fn fixes_glossary_by_pinyin() {
        let g = wow_glossary();
        assert_eq!(
            correct_zh("我拿到双之哀伤了", false, Some(&g)),
            "我拿到霜之哀伤了"
        );
        assert_eq!(
            correct_zh("灰尽使者很强", false, Some(&g)),
            "灰烬使者很强"
        );
        assert_eq!(
            correct_zh("这个灰尽使着不错", false, Some(&g)),
            "这个灰烬使者不错"
        );
        assert_eq!(
            correct_zh("去纳斯利亚宝打本", false, Some(&g)),
            "去纳斯利亚堡打本"
        );
    }

    #[test]
    fn leaves_already_correct_and_plain_text_untouched() {
        let g = wow_glossary();
        for s in [
            "今天天气不错，我们去公园散步吧。",
            "Hello, this is a mixed 中英 sentence.",
            "",
        ] {
            assert_eq!(correct_zh(s, true, Some(&g)), s);
        }
        assert_eq!(
            correct_zh("霜之哀伤和灰烬使者", true, Some(&g)),
            "霜之哀伤和灰烬使者"
        );
    }

    #[test]
    fn handles_multiple_edits_and_latin_mix() {
        assert_eq!(fix("因该用微信以经很久了"), "应该用微信已经很久了");
        assert_eq!(fix("OK 我己经到了"), "OK 我已经到了");
    }

    #[test]
    fn glossary_only_when_typo_fixes_off() {
        let g = wow_glossary();
        assert_eq!(
            correct_zh("我拿到双之哀伤了", false, Some(&g)),
            "我拿到霜之哀伤了"
        );
        // Typo rules stay disabled.
        assert_eq!(correct_zh("我们因该出发了", false, Some(&g)), "我们因该出发了");
        // No glossary and no typo fixes: untouched.
        assert_eq!(correct_zh("因该在次确认", false, None), "因该在次确认");
    }

    #[test]
    fn does_not_fuzzy_match_multi_char_differences_or_short_terms() {
        let g = Glossary::new(["艾泽拉斯", "霜之哀伤", "巫妖王"]);
        // Two characters differ -> untouched.
        assert_eq!(correct_zh("爱则拉丝大陆", false, Some(&g)), "爱则拉丝大陆");
        // Three-character terms are too collision-prone and are not indexed.
        assert_eq!(correct_zh("乌妖王来了", false, Some(&g)), "乌妖王来了");
        // A longer term still matches when only one character differs.
        assert_eq!(
            correct_zh("我拿到双之哀伤了", false, Some(&g)),
            "我拿到霜之哀伤了"
        );
    }
}
