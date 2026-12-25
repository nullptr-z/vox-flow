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
//!    (`双之哀伤` → `霜之哀伤`, `灰尽使着` → `灰烬使者`). Custom words and
//!    common 3-character pack terms also accept one near-pinyin syllable
//!    (`排面行` → `拍卖行`), under extra guards to avoid false positives.
//!
//! No model, no network, no latency to speak of.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use jieba_rs::{Jieba, TokenizeMode};
use pinyin::{Pinyin, ToPinyin};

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

/// Minimum glossary term length for strict pinyin matching. Three-character
/// terms are too collision-prone against a ~50k-entry lexicon when matched by
/// full pinyin alone (e.g. 实验时 → 实验室).
const MIN_GLOSSARY_CHARS: usize = 4;

/// Minimum length for relaxed (custom / common 3-char) terms. Two-character
/// terms stay excluded even for custom words: too many everyday collisions.
const RELAXED_MIN_CHARS: usize = 3;

/// Minimum jieba frequency for a 3-character pack term to opt into near-pinyin
/// correction. Common words like 拍卖行 qualify; rare proper nouns stay out.
const MIN_COMMON_TERM_FREQ: usize = 10;

/// Maximum number of differing characters allowed when pinyin is identical.
/// 4+ character pinyin sequences collide vanishingly rarely, so two slips like
/// 灰尽使着 → 灰烬使者 are safe to accept while 3-character terms stay excluded
/// from strict matching.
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

fn tone_of(p: Pinyin) -> char {
    p.with_tone_num_end()
        .chars()
        .last()
        .filter(|c| c.is_ascii_digit())
        .unwrap_or('5')
}

fn initial_of(plain: &str) -> &str {
    let end = plain
        .find(|c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'v'))
        .unwrap_or(plain.len());
    &plain[..end]
}

fn pinyin_edit_distance(a: &str, b: &str) -> usize {
    let bchars: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bchars.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; bchars.len() + 1];
        for (j, cb) in bchars.iter().enumerate() {
            let cost = usize::from(ca != *cb);
            cur[j + 1] = (prev[j + 1] + 1)
                .min(cur[j] + 1)
                .min(prev[j] + cost);
        }
        prev = cur;
    }
    prev[bchars.len()]
}

/// Whether two syllables are close enough to be an ASR slip of each other,
/// e.g. `mai` → `mian` (拍卖行 → 排面行). Requires the same initial consonant,
/// same tone, and at most two letter edits.
fn near_syllable(a: Pinyin, b: Pinyin) -> bool {
    let (pa, pb) = (a.plain(), b.plain());
    if pa == pb {
        return false;
    }
    if tone_of(a) != tone_of(b) || initial_of(pa) != initial_of(pb) {
        return false;
    }
    if pa.len().abs_diff(pb.len()) > 1 {
        return false;
    }
    pinyin_edit_distance(pa, pb) <= 2
}

fn is_common_three_char_term(term: &str) -> bool {
    let jieba = jieba();
    jieba.has_word(term) && jieba.suggest_freq(term) >= MIN_COMMON_TERM_FREQ
}

/// An indexed term list for pinyin-constrained fuzzy matching.
///
/// Terms are indexed by their full tone-less primary pinyin sequence. A text
/// window with the same pinyin sequence is a candidate; it is accepted when
/// at most `MAX_GLOSSARY_DIFFS` characters differ (which, given equal pinyin,
/// means they are homophones). This is O(1) lookups even for the ~50k-term
/// downloaded lexicon.
///
/// Two smaller relaxed lists sit alongside the strict index:
/// - custom words (3+ chars) may match with one near-pinyin syllable, e.g.
///   `排面行` → `拍卖行`, or with one homophone slip for 3-character terms;
/// - common 3-character pack terms (present in jieba with a reasonable
///   frequency) may match with **one** near-pinyin syllable only, never pure
///   homophones, so everyday phrases like 实验时 are left alone.
///
/// Relaxed matching also refuses to rewrite spans that are already known
/// dictionary words.
#[derive(Default)]
pub struct Glossary {
    terms: Vec<String>,
    index: HashMap<String, Vec<usize>>,
    custom_relaxed: Vec<String>,
    common_relaxed: Vec<String>,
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
            glossary.add_strict(raw.as_ref(), &mut seen);
        }
        glossary
    }

    /// Build a glossary from downloaded pack terms plus user-defined custom
    /// words. Pack terms use the strict 4+ char index, plus near-pinyin support
    /// for common 3-char words; custom words also opt into relaxed matching.
    pub fn new_mixed<P, C, PS, CS>(pack_terms: P, custom_terms: C) -> Self
    where
        P: IntoIterator<Item = PS>,
        C: IntoIterator<Item = CS>,
        PS: AsRef<str>,
        CS: AsRef<str>,
    {
        let mut glossary = Glossary::default();
        let mut seen: HashSet<String> = HashSet::new();
        let mut seen_common: HashSet<String> = HashSet::new();
        let mut seen_custom: HashSet<String> = HashSet::new();
        for raw in pack_terms {
            let term = raw.as_ref().trim();
            glossary.add_strict(term, &mut seen);
            let len = term.chars().count();
            if len == RELAXED_MIN_CHARS
                && term.chars().all(is_han)
                && is_common_three_char_term(term)
                && seen_common.insert(term.to_string())
            {
                glossary.common_relaxed.push(term.to_string());
            }
        }
        for raw in custom_terms {
            let term = raw.as_ref().trim();
            let len = term.chars().count();
            if len < RELAXED_MIN_CHARS || len > MAX_SPAN_CHARS || !term.chars().all(is_han) {
                continue;
            }
            glossary.add_strict(term, &mut seen);
            if seen_custom.insert(term.to_string()) {
                glossary.custom_relaxed.push(term.to_string());
            }
        }
        glossary
    }

    fn add_strict(&mut self, raw: &str, seen: &mut HashSet<String>) {
        let term = raw.trim();
        let len = term.chars().count();
        if len < MIN_GLOSSARY_CHARS || len > MAX_SPAN_CHARS || !term.chars().all(is_han) {
            return;
        }
        if !seen.insert(term.to_string()) {
            return;
        }
        let chars: Vec<char> = term.chars().collect();
        let Some(key) = pinyin_key(&chars) else {
            return;
        };
        let idx = self.terms.len();
        self.terms.push(term.to_string());
        self.index.entry(key).or_default().push(idx);
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
            && self.custom_relaxed.is_empty()
            && self.common_relaxed.is_empty()
    }

    /// If `window` is a same-length, all-CJK near-homophone of a glossary term
    /// (same pinyin, at most a couple of characters differ), return the term.
    pub fn match_window(&self, window: &str) -> Option<&str> {
        if self.is_empty() {
            return None;
        }
        let wchars: Vec<char> = window.chars().collect();
        let len = wchars.len();
        if len > MAX_SPAN_CHARS || !wchars.iter().all(|c| is_han(*c)) {
            return None;
        }
        if len >= MIN_GLOSSARY_CHARS {
            if let Some(key) = pinyin_key(&wchars) {
                if let Some(candidates) = self.index.get(&key) {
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
                }
            }
        }
        if len < RELAXED_MIN_CHARS || jieba().has_word(window) {
            return None;
        }
        for term in &self.custom_relaxed {
            if relaxed_match(&wchars, term, true) {
                return Some(term);
            }
        }
        for term in &self.common_relaxed {
            if relaxed_match(&wchars, term, false) {
                return Some(term);
            }
        }
        None
    }
}

fn relaxed_match(window: &[char], term: &str, allow_homophone: bool) -> bool {
    let tchars: Vec<char> = term.chars().collect();
    if tchars.len() != window.len() {
        return false;
    }
    let mut exact = 0usize;
    let mut homophone_diffs = 0usize;
    let mut fuzzy = 0usize;
    for (w, t) in window.iter().zip(tchars.iter()) {
        if w == t {
            exact += 1;
        }
        let (Some(pw), Some(pt)) = (w.to_pinyin(), t.to_pinyin()) else {
            return false;
        };
        if pw.plain() == pt.plain() {
            if w != t {
                homophone_diffs += 1;
            }
        } else {
            fuzzy += 1;
            if fuzzy > 1 || !near_syllable(pw, pt) {
                return false;
            }
        }
    }
    if exact == 0 {
        return false;
    }
    if fuzzy == 1 {
        return true;
    }
    let max_diffs = if window.len() == RELAXED_MIN_CHARS {
        1
    } else {
        MAX_GLOSSARY_DIFFS
    };
    allow_homophone && homophone_diffs >= 1 && homophone_diffs <= max_diffs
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

    #[test]
    fn near_pinyin_three_char_for_custom_and_common_pack_terms() {
        let g = Glossary::new_mixed(["拍卖行", "实验室"], Vec::<String>::new());
        // 卖 (mai4) → 面 (mian4): same initial and tone, two letter edits.
        assert_eq!(
            correct_zh("去排面行看看", false, Some(&g)),
            "去拍卖行看看"
        );
        // Pure homophone collisions must not trigger for pack 3-char terms:
        // 实验时 / 使用时 share pinyin with 实验室 but are normal phrases.
        assert_eq!(
            correct_zh("实验时很小心", false, Some(&g)),
            "实验时很小心"
        );
        assert_eq!(
            correct_zh("使用时注意安全", false, Some(&g)),
            "使用时注意安全"
        );
        // Custom 3-char words additionally accept a single homophone slip.
        let custom = Glossary::new_mixed(Vec::<String>::new(), ["巫妖王"]);
        assert_eq!(
            correct_zh("乌妖王来了", false, Some(&custom)),
            "巫妖王来了"
        );
    }

    #[test]
    fn relaxed_matching_skips_known_dictionary_words() {
        let g = Glossary::new_mixed(Vec::<String>::new(), ["拍卖行"]);
        // 三件套 is a known word and must never be rewritten under any rule.
        assert_eq!(
            correct_zh("买了两套三件套", false, Some(&g)),
            "买了两套三件套"
        );
    }
}
