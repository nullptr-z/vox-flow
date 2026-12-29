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
use serde::Serialize;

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

/// Score bonus for a term that was explicitly seen in recent context. It
/// breaks ties between lexicon candidates; it never creates a match by itself.
/// Bonus for the first candidate recorded for a pinyin sequence in the
/// source lexicon. IME lexicons use candidate slot 1 for the preferred form;
/// this is a generic prior, not a per-word rule.
const CANONICAL_TERM_BONUS: i32 = 12;

/// Score bonus for a term that was explicitly seen in recent context. It
/// breaks ties between lexicon candidates; it never creates a match by itself.
const RECENT_TERM_BONUS: i32 = 30;

/// Recency-weighted bonus: the most recent term gets the full bonus, each
/// older entry decays by two points, with a floor for retained context.
fn recent_rank_bonus(rank: usize) -> i32 {
    (RECENT_TERM_BONUS - rank as i32 * 2).max(10)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchKind {
    Strict,
    CommonRelaxed,
    RareRelaxed,
    Custom,
}

impl MatchKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::CommonRelaxed => "common_relaxed",
            Self::RareRelaxed => "rare_relaxed",
            Self::Custom => "custom",
        }
    }
}

impl MatchKind {
    fn bonus(self) -> i32 {
        match self {
            Self::Strict => 16,
            Self::CommonRelaxed => 8,
            Self::RareRelaxed => 0,
            Self::Custom => 32,
        }
    }
}

/// A scored glossary candidate. The score is only meaningful relative to
/// other candidates for the same input span.
#[derive(Clone, Debug)]
pub struct GlossaryMatch<'a> {
    pub term: &'a str,
    pub score: i32,
    pub kind: MatchKind,
    /// Whether the term came from an ordinary-vocabulary pack rather than a
    /// proper-name lexicon. Used to require non-negative model evidence.
    pub general: bool,
}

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

/// Normalize spoken digit characters embedded in ASCII identifiers, e.g.
/// `k八s` → `k8s` or `b六s` → `b6s`. The character must have an ASCII
/// alphanumeric immediately on both sides, so ordinary Chinese such as
/// `一个八岁的孩子` is untouched.
fn normalize_alnum_numerals(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &ch) in chars.iter().enumerate() {
        let digit = match ch {
            '零' => Some('0'),
            '一' => Some('1'),
            '二' | '两' => Some('2'),
            '三' => Some('3'),
            '四' => Some('4'),
            '五' => Some('5'),
            '六' => Some('6'),
            '七' => Some('7'),
            '八' => Some('8'),
            '九' => Some('9'),
            _ => None,
        };
        let between_alnum = i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_alphanumeric()
            && chars[i + 1].is_ascii_alphanumeric();
        match digit {
            Some(d) if between_alnum => out.push(d),
            _ => out.push(ch),
        }
    }
    out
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
    rare_relaxed: Vec<String>,
    /// Exact surface forms from the source lexicons. Used only to protect
    /// correct terms from later model edits; unlike `terms`, this also keeps
    /// 2–3 character names and rare proper nouns that are unsafe for fuzzy
    /// correction.
    protected_terms: HashSet<String>,
    /// Preferred surface form for each tone-less pinyin key. The first entry
    /// in a source lexicon is the IME candidate slot 1.
    canonical_by_key: HashMap<String, String>,
    /// User-defined terms are always protected and never canonicalized.
    custom_terms: HashSet<String>,
    /// Terms that occur inside longer lexicon entries. These are treated as
    /// valid names in their own right rather than spelling variants.
    supported_variants: HashSet<String>,
    /// Terms from ordinary-vocabulary packs (for example internet slang).
    /// They remain candidates, but may not override a negative contextual
    /// model score; rare proper-name packs need that allowance more often.
    general_terms: HashSet<String>,
}

impl Glossary {
    #[cfg(test)]
    pub fn new<I, S>(terms: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut glossary = Self::new_mixed(terms, Vec::<String>::new());
        // `Glossary::new` keeps the original strict-only semantics used by
        // tests and callers that want exact-term protection without the
        // pack-specific 3-character relaxed indexes.
        glossary.custom_relaxed.clear();
        glossary.common_relaxed.clear();
        glossary.rare_relaxed.clear();
        glossary
    }

    /// Build a glossary from downloaded pack terms plus user-defined custom
    /// words. Pack terms use the strict 4+ char index, plus near-pinyin support
    /// for common 3-char words; custom words also opt into relaxed matching.
    #[cfg(test)]
    pub fn new_mixed<P, C, PS, CS>(pack_terms: P, custom_terms: C) -> Self
    where
        P: IntoIterator<Item = PS>,
        C: IntoIterator<Item = CS>,
        PS: AsRef<str>,
        CS: AsRef<str>,
    {
        Self::new_mixed_with_general(pack_terms, Vec::<String>::new(), custom_terms)
    }

    /// Like [`Glossary::new_mixed`], but `general_terms` come from an
    /// ordinary-vocabulary pack. They participate in the same candidate
    /// indexes, with a flag that lets the contextual stage reject candidates
    /// the model scores below the unchanged source.
    pub fn new_mixed_with_general<P, G, C, PS, GS, CS>(
        pack_terms: P,
        general_terms: G,
        custom_terms: C,
    ) -> Self
    where
        P: IntoIterator<Item = PS>,
        G: IntoIterator<Item = GS>,
        C: IntoIterator<Item = CS>,
        PS: AsRef<str>,
        GS: AsRef<str>,
        CS: AsRef<str>,
    {
        let pack_terms: Vec<String> = pack_terms
            .into_iter()
            .map(|t| t.as_ref().trim().to_string())
            .collect();
        let general_terms: Vec<String> = general_terms
            .into_iter()
            .map(|t| t.as_ref().trim().to_string())
            .collect();
        let mut glossary = Glossary::default();
        glossary.general_terms = general_terms.iter().cloned().collect();
        let all_terms: Vec<String> = pack_terms
            .iter()
            .cloned()
            .chain(general_terms.iter().cloned())
            .collect();
        let mut seen: HashSet<String> = HashSet::new();
        let mut seen_common: HashSet<String> = HashSet::new();
        let mut seen_custom: HashSet<String> = HashSet::new();

        // Preserve the source lexicon's candidate order. For the same
        // tone-less pinyin and length, slot 1 is the preferred form.
        for term in &all_terms {
            let len = term.chars().count();
            if !(2..=MAX_SPAN_CHARS).contains(&len) || !term.chars().all(is_han) {
                continue;
            }
            if let Some(key) = pinyin_key(&term.chars().collect::<Vec<_>>()) {
                glossary
                    .canonical_by_key
                    .entry(key)
                    .or_insert_with(|| term.clone());
            }
        }

        for term in &all_terms {
            glossary.protect_exact_term(term);
            glossary.add_strict(term, &mut seen);
            let len = term.chars().count();
            if len == RELAXED_MIN_CHARS
                && term.chars().all(is_han)
                && seen_common.insert(term.to_string())
            {
                if is_common_three_char_term(term) {
                    glossary.common_relaxed.push(term.to_string());
                } else {
                    glossary.rare_relaxed.push(term.to_string());
                }
            }
        }
        for raw in custom_terms {
            let term = raw.as_ref().trim();
            let len = term.chars().count();
            if len > MAX_SPAN_CHARS || !term.chars().all(is_han) {
                continue;
            }
            glossary.custom_terms.insert(term.to_string());
            if let Some(key) = pinyin_key(&term.chars().collect::<Vec<_>>()) {
                glossary
                    .canonical_by_key
                    .entry(key)
                    .or_insert_with(|| term.to_string());
            }
            glossary.protect_exact_term(term);
            if len < RELAXED_MIN_CHARS {
                continue;
            }
            glossary.add_strict(term, &mut seen);
            if seen_custom.insert(term.to_string()) {
                glossary.custom_relaxed.push(term.to_string());
            }
        }
        glossary.supported_variants = glossary.find_supported_variants();
        glossary
    }

    /// Exact terms that also occur inside another lexicon entry. A term such as
    /// `大漩涡` (in `大漩涡之怒`) is a valid name, not merely a spelling variant
    /// of the lexicon's first candidate. Such terms stay protected; isolated
    /// one-off alternates can still be canonicalized.
    fn find_supported_variants(&self) -> HashSet<String> {
        let mut out = HashSet::new();
        for term in &self.protected_terms {
            let chars: Vec<char> = term.chars().collect();
            if chars.len() > MAX_SPAN_CHARS {
                continue;
            }
            for start in 0..chars.len() {
                for end in start + 2..=chars.len() {
                    if start == 0 && end == chars.len() {
                        continue;
                    }
                    let sub: String = chars[start..end].iter().collect();
                    if self.protected_terms.contains(&sub) {
                        out.insert(sub);
                    }
                }
            }
        }
        out
    }

    fn protect_exact_term(&mut self, term: &str) {
        let len = term.chars().count();
        if (2..=MAX_SPAN_CHARS).contains(&len) && term.chars().all(is_han) {
            self.protected_terms.insert(term.to_string());
        }
    }

        /// End offsets (exclusive, in characters) of exact glossary terms that start
    /// at each position in `text`. A match may start at a term boundary only
    /// when it reaches the end of that term; otherwise a correct long term
    /// could be replaced by a shorter term sharing its prefix.
    pub fn protected_exact_ends(&self, text: &str) -> Vec<Option<usize>> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = vec![None; chars.len()];
        if self.is_empty() {
            return out;
        }
        for start in 0..chars.len() {
            if !is_han(chars[start]) {
                continue;
            }
            let mut window = String::new();
            for end in start..(start + MAX_SPAN_CHARS).min(chars.len()) {
                if !is_han(chars[end]) {
                    break;
                }
                window.push(chars[end]);
                if self.protected_terms.contains(&window) {
                    out[start] = Some(end + 1);
                }
            }
        }
        out
    }

    /// Whether `term` is a non-preferred alternate of an earlier lexicon entry
    /// with the same tone-less pinyin and length. Such alternates may be
    /// canonicalized; custom terms and the preferred form stay protected.
    fn has_preferred_same_pinyin(&self, term: &str) -> bool {
        if self.custom_terms.contains(term) || self.supported_variants.contains(term) {
            return false;
        }
        let chars: Vec<char> = term.chars().collect();
        let Some(key) = pinyin_key(&chars) else {
            return false;
        };
        self.canonical_by_key
            .get(&key)
            .map_or(false, |canonical| canonical != term)
    }

    /// Whether `term` is the preferred surface form for its pinyin key.
    pub(crate) fn is_canonical_term(&self, term: &str) -> bool {
        let chars: Vec<char> = term.chars().collect();
        self.canonical_by_key
            .get(&pinyin_key(&chars).unwrap_or_default())
            .map_or(false, |canonical| canonical == term)
    }

    /// Longest exact lexicon terms starting at each character of `text`.
    /// This is used as trusted evidence for the recent-proper-name LRU: only
    /// known lexicon surface forms are collected, never arbitrary ASR nouns.
    pub fn exact_matches_in(&self, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        if self.is_empty() {
            return out;
        }
        for start in 0..chars.len() {
            if !is_han(chars[start]) {
                continue;
            }
            let mut window = String::new();
            let mut best: Option<String> = None;
            for end in start..(start + MAX_SPAN_CHARS).min(chars.len()) {
                if !is_han(chars[end]) {
                    break;
                }
                window.push(chars[end]);
                if self.protected_terms.contains(&window) {
                    best = Some(window.clone());
                }
            }
            if let Some(term) = best {
                if !out.contains(&term) {
                    out.push(term);
                }
            }
        }
        out
    }

    /// Proper substrings of `window` that are exact glossary terms.
    fn proper_protected_ranges(&self, chars: &[char]) -> Vec<(usize, usize)> {
        let mut ranges = Vec::new();
        for start in 0..chars.len() {
            for end in start + 2..=chars.len() {
                if start == 0 && end == chars.len() {
                    continue;
                }
                let sub: String = chars[start..end].iter().collect();
                if self.protected_terms.contains(&sub) {
                    ranges.push((start, end));
                }
            }
        }
        ranges
    }

    /// A candidate may contain a correct protected term plus a particle. The
    /// dangerous ambiguity is specifically `term + 的`, where a longer term
    /// ending in 德/得 can absorb the particle. Use the word after the span:
    /// `祖阿曼的进度` keeps 的, while `和泰兰的有关` can become 泰兰德.
    fn candidate_has_particle_boundary(
        &self,
        chars: &[char],
        candidate: &[char],
        ranges: &[(usize, usize)],
        right: &str,
    ) -> bool {
        for &(start, end) in ranges {
            if end >= chars.len() || chars[end] != '的' {
                continue;
            }
            if candidate.get(end).copied() == Some('的') {
                continue;
            }
            let next = right.trim_start();
            if next.is_empty() {
                return true;
            }
            let first = jieba().tag(next, false).into_iter().next();
            if std::env::var_os("VOX_FLOW_CORRECT_DEBUG").is_some() {
                eprintln!(
                    "[particle] chars={chars:?} candidate={candidate:?} range=({start},{end}) right={next:?} first={first:?}"
                );
            }
            // The tagger is noisy on isolated fragments. Treat clearly
            // verb-like continuations (e.g. 有关) as evidence that 的 is a
            // typo; otherwise keep the safer `term + 的 + noun` reading.
            if !first.map_or(false, |t| t.tag.starts_with('v')) {
                return true;
            }
        }
        false
    }

    /// A fuzzy replacement may contain an exact protected term, but it must leave
    /// that term's characters untouched.
    fn preserves_protected_ranges(
        chars: &[char],
        candidate: &[char],
        ranges: &[(usize, usize)],
    ) -> bool {
        chars.len() == candidate.len()
            && ranges
                .iter()
                .all(|&(start, end)| chars[start..end] == candidate[start..end])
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
            && self.rare_relaxed.is_empty()
            && self.protected_terms.is_empty()
    }

    /// Mark character positions covered by exact glossary terms in `text`.
    /// The sentence-level language model uses this to leave known domain terms
    /// alone. Fuzzy matches are deliberately not frozen: when deterministic
    /// glossary correction is disabled, the model must still be able to repair
    /// a near-homophone typo instead of treating it as a protected name.
    /// Exact known terms remain off-limits to the model.
    pub fn protected_chars(&self, text: &str) -> Vec<bool> {
        self.protected_spans(text)
    }

    /// Alias used by deterministic correction to make its exact-only
    /// protection contract explicit.
    pub fn protected_exact_chars(&self, text: &str) -> Vec<bool> {
        self.protected_spans(text)
    }

    fn protected_spans(&self, text: &str) -> Vec<bool> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = vec![false; chars.len()];
        if self.is_empty() {
            return out;
        }
        for start in 0..chars.len() {
            if !is_han(chars[start]) {
                continue;
            }
            let mut window = String::new();
            for end in start..(start + MAX_SPAN_CHARS).min(chars.len()) {
                if !is_han(chars[end]) {
                    break;
                }
                window.push(chars[end]);
                if self.protected_terms.contains(&window) {
                    for flag in out.iter_mut().take(end + 1).skip(start) {
                        *flag = true;
                    }
                }
            }
        }
        out
    }

    /// If `window` is a same-length, all-CJK near-homophone of a glossary term
    /// (same pinyin, at most a couple of characters differ), return the term.
    #[cfg(test)]
    pub fn match_window(&self, window: &str) -> Option<&str> {
        self.match_window_scored(window, &[], "")
            .map(|m| m.term)
    }

    /// Return the best candidate for `window`, or `None` when no candidate
    /// qualifies or two different candidates tie. Ties are intentionally
    /// conservative: the caller should keep the ASR text rather than guess.
    #[cfg(test)]
    pub(crate) fn match_window_scored<'a>(
        &'a self,
        window: &str,
        recent: &[String],
        right: &str,
    ) -> Option<GlossaryMatch<'a>> {
        let candidates = self.match_window_candidates(window, recent, right);
        let best = candidates.first()?.clone();
        if candidates
            .get(1)
            .map_or(false, |c| c.score == best.score && c.term != best.term)
        {
            None
        } else {
            Some(best)
        }
    }

    /// All lexicon candidates for a window, including alternatives that the
    /// conservative deterministic path would treat as a tie. The contextual
    /// model can use these as its candidate library instead of committing to
    /// one spelling before seeing the sentence.
    #[cfg(test)]
    pub(crate) fn match_window_candidates<'a>(
        &'a self,
        window: &str,
        recent: &[String],
        right: &str,
    ) -> Vec<GlossaryMatch<'a>> {
        self.match_window_candidates_impl(window, recent, right, false)
    }

    /// Candidate library for the contextual model. In addition to the
    /// conservative set, this includes common three-character homophones
    /// (`先驱浙` → `先驱者`). They are marked `CommonRelaxed` so the no-model
    /// fallback never applies them directly.
    pub(crate) fn match_window_model_candidates<'a>(
        &'a self,
        window: &str,
        recent: &[String],
        right: &str,
    ) -> Vec<GlossaryMatch<'a>> {
        self.match_window_candidates_impl(window, recent, right, true)
    }

    fn match_window_candidates_impl<'a>(
        &'a self,
        window: &str,
        recent: &[String],
        right: &str,
        include_common_homophones: bool,
    ) -> Vec<GlossaryMatch<'a>> {
        if self.is_empty() {
            return Vec::new();
        }
        let wchars: Vec<char> = window.chars().collect();
        let len = wchars.len();
        if len == 0 || len > MAX_SPAN_CHARS || !wchars.iter().all(|c| is_han(*c)) {
            return Vec::new();
        }
        // A span that is already an exact known term is never a typo of
        // another term in the lexicon, unless it is a non-preferred alternate
        // of an earlier candidate for the same pinyin.
        let exact_alternate = self.protected_terms.contains(window)
            && self.has_preferred_same_pinyin(window);
        if self.protected_terms.contains(window) && !exact_alternate {
            return Vec::new();
        }
        let protected_ranges = self.proper_protected_ranges(&wchars);
        // Subterms are evidence, not hard vetoes: a full-span pinyin match can
        // legitimately replace a shorter exact term (e.g. `瓦斯期` → `瓦丝琪`).
        // Exact spans are protected above; the particle-boundary check below
        // still uses `protected_ranges` to reject `祖阿曼的` → `祖阿曼德`.
        let prefix_protected_ranges: Vec<(usize, usize)> = Vec::new();
        let mut candidates: Vec<(&'a str, MatchKind)> = Vec::new();

        if len >= MIN_GLOSSARY_CHARS {
            if let Some(key) = pinyin_key(&wchars) {
                if let Some(indices) = self.index.get(&key) {
                    for &idx in indices {
                        let term = &self.terms[idx];
                        let tchars: Vec<char> = term.chars().collect();
                        if tchars.len() != len {
                            continue;
                        }
                        let diffs = wchars
                            .iter()
                            .zip(tchars.iter())
                            .filter(|(w, t)| w != t)
                            .count();
                        if (1..=MAX_GLOSSARY_DIFFS).contains(&diffs)
                            && Self::preserves_protected_ranges(
                                &wchars,
                                &tchars,
                                &prefix_protected_ranges,
                            )
                        {
                            candidates.push((term, MatchKind::Strict));
                        }
                    }
                }
            }
        }

        if len >= RELAXED_MIN_CHARS {
            // Proper-name packs keep the conservative rule: never rewrite a
            // span that is already a dictionary word. Ordinary-vocabulary
            // packs may propose such spans and let the contextual model decide
            // (for example 鲜艳包 → 显眼包 in an internet-slang sentence).
            let window_is_word = jieba().has_word(window);
            for (terms, kind, allow_homophone) in [
                (&self.custom_relaxed, MatchKind::Custom, true),
                (
                    &self.common_relaxed,
                    MatchKind::CommonRelaxed,
                    include_common_homophones,
                ),
                (&self.rare_relaxed, MatchKind::RareRelaxed, true),
            ] {
                for term in terms {
                    if window_is_word && !self.general_terms.contains(term) {
                        continue;
                    }
                    let general = self.general_terms.contains(term);
                    let tchars: Vec<char> = term.chars().collect();
                    if !Self::relaxed_candidate_allowed(
                        &wchars,
                        term,
                        kind,
                        allow_homophone,
                        general,
                    ) || !Self::preserves_protected_ranges(
                        &wchars,
                        &tchars,
                        &prefix_protected_ranges,
                    ) {
                        continue;
                    }
                    candidates.push((term, kind));
                }
            }
        }

        // A term can appear in several indexes. Keep its strongest source.
        let mut unique: Vec<(&'a str, MatchKind)> = Vec::new();
        for (term, kind) in candidates {
            if let Some((_, existing)) = unique.iter_mut().find(|(t, _)| *t == term) {
                if kind.bonus() > existing.bonus() {
                    *existing = kind;
                }
            } else {
                unique.push((term, kind));
            }
        }

        let mut scored: Vec<GlossaryMatch<'a>> = Vec::new();
        for (term, kind) in unique {
            let tchars: Vec<char> = term.chars().collect();
            if self.candidate_has_particle_boundary(&wchars, &tchars, &protected_ranges, right) {
                continue;
            }
            let mut score = match_score(&wchars, &tchars) + kind.bonus();
            if self
                .canonical_by_key
                .get(&pinyin_key(&tchars).unwrap_or_default())
                .map_or(false, |canonical| canonical == term)
            {
                score += CANONICAL_TERM_BONUS;
            }
            if let Some(rank) = recent.iter().position(|t| t == term) {
                score += recent_rank_bonus(rank);
            }
            scored.push(GlossaryMatch {
                term,
                score,
                kind,
                general: self.general_terms.contains(term),
            });
        }
        scored.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.term.cmp(b.term)));
        scored
    }

    fn relaxed_candidate_allowed(
        window: &[char],
        term: &str,
        kind: MatchKind,
        allow_homophone: bool,
        general: bool,
    ) -> bool {
        if !relaxed_match(window, term, allow_homophone, general) {
            return false;
        }
        // Rare proper-name pack terms are not dictionary-verified names.
        // Require at least two unchanged characters so a whole common phrase
        // cannot be reinterpreted as one rare three-character term. General
        // vocabulary packs are different: the contextual model sees the full
        // span and rejects the candidate when the source is more plausible.
        if kind == MatchKind::RareRelaxed && !general {
            let tchars: Vec<char> = term.chars().collect();
            let exact = window
                .iter()
                .zip(tchars.iter())
                .filter(|(w, t)| w == t)
                .count();
            if exact < 2 {
                return false;
            }
        }
        true
    }
}

/// Relative quality of one candidate for a fixed input span. More matched
/// syllables and more identical characters mean stronger evidence; a
/// near-pinyin syllable contributes only a little.
fn match_score(window: &[char], term: &[char]) -> i32 {
    let mut score = 0;
    for (w, t) in window.iter().zip(term.iter()) {
        if w == t {
            score += 20;
        }
        let (Some(pw), Some(pt)) = (w.to_pinyin(), t.to_pinyin()) else {
            continue;
        };
        if pw.plain() == pt.plain() {
            score += 12;
            if tone_of(pw) == tone_of(pt) {
                score += 4;
            }
        } else if near_syllable(pw, pt) {
            score += 2;
        }
    }
    score
}

fn relaxed_match(
    window: &[char],
    term: &str,
    allow_homophone: bool,
    general: bool,
) -> bool {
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
        if general { 2 } else { 1 }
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

/// Where a correction candidate came from. `ExactTypo` and `Glossary` are
/// produced without touching the source text; `Model` candidates are proposed
/// by the contextual masked-LM pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateSource {
    ExactTypo,
    Glossary,
    Model,
}

impl CandidateSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExactTypo => "exact_typo",
            Self::Glossary => "hotword",
            Self::Model => "model",
        }
    }
}

/// A proposed replacement over a character range of an immutable source text.
/// Candidates never mutate the source; a later selection stage decides whether
/// to apply them, and overlapping candidates are resolved globally.
#[derive(Clone, Debug)]
pub struct CorrectionCandidate {
    pub start: usize,
    pub end: usize,
    pub replacement: String,
    pub source: CandidateSource,
    /// Deterministic rule/lexicon score. It is a prior, not a decision.
    pub prior_score: i32,
    pub kind: Option<MatchKind>,
    /// All corresponding syllables are identical (not merely near-pinyin).
    pub exact_pinyin: bool,
    /// Preferred surface form for this pinyin key in the source lexicon.
    pub canonical: bool,
    /// Contextual evidence filled in by the masked-LM stage.
    pub model_gain: f32,
    /// Independent context support (e.g. a preposition before a verb, or a
    /// recently confirmed proper name). Only used by model candidates.
    pub context_supported: bool,
    /// The replacement came from an ordinary-vocabulary pack, so the model
    /// must not score it below the unchanged source.
    pub general_vocabulary: bool,
}

impl CorrectionCandidate {
    fn new(
        start: usize,
        end: usize,
        replacement: String,
        source: CandidateSource,
        prior_score: i32,
        kind: Option<MatchKind>,
        exact_pinyin: bool,
    ) -> Self {
        Self {
            start,
            end,
            replacement,
            source,
            prior_score,
            kind,
            exact_pinyin,
            canonical: false,
            model_gain: 0.0,
            context_supported: false,
            general_vocabulary: false,
        }
    }
}

/// One candidate shown in the correction-trace UI.
#[derive(Clone, Debug, Serialize)]
pub struct TraceCandidate {
    pub text: String,
    /// `exact_typo`, `hotword` or `model`.
    pub source: String,
    /// Hotword match kind, when the candidate came from the glossary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub exact_pinyin: bool,
    pub canonical: bool,
    pub general_vocabulary: bool,
    pub prior_score: i32,
    pub model_gain: f32,
    pub context_supported: bool,
    pub selected: bool,
}

/// All candidates proposed for one source span, and the one selected (if any).
#[derive(Clone, Debug, Serialize)]
pub struct CorrectionGroup {
    pub start: usize,
    pub end: usize,
    pub original: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    pub candidates: Vec<TraceCandidate>,
}

/// A read-only explanation of the post-ASR correction pass.
#[derive(Clone, Debug, Serialize)]
pub struct CorrectionTrace {
    /// Raw ASR output before any conversion.
    pub asr_text: String,
    /// Text that the correction pass actually operated on (simplified and
    /// normalized). Candidate offsets refer to this string.
    pub source_text: String,
    pub corrected_text: String,
    pub groups: Vec<CorrectionGroup>,
}

/// Internal hand-off from the selection stage to trace construction.
#[derive(Clone, Debug)]
pub(crate) struct CandidateSelection {
    pub corrected_text: String,
    pub candidates: Vec<CorrectionCandidate>,
    pub selected: Vec<CorrectionCandidate>,
}

impl CorrectionTrace {
    pub(crate) fn from_selection(
        asr_text: &str,
        source_text: &str,
        selection: CandidateSelection,
    ) -> Self {
        let chars: Vec<char> = source_text.chars().collect();
        let mut groups: Vec<CorrectionGroup> = Vec::new();
        for cand in selection.candidates {
            if cand.start >= cand.end || cand.end > chars.len() {
                continue;
            }
            let original: String = chars[cand.start..cand.end].iter().collect();
            // A candidate identical to the source is not a correction and
            // only adds noise to the explanation.
            if cand.replacement == original {
                continue;
            }
            let is_selected = selection.selected.iter().any(|s| {
                s.start == cand.start
                    && s.end == cand.end
                    && s.replacement == cand.replacement
            });
            let source = cand.source.as_str().to_string();
            let group = match groups
                .iter_mut()
                .find(|g| g.start == cand.start && g.end == cand.end)
            {
                Some(group) => group,
                None => {
                    groups.push(CorrectionGroup {
                        start: cand.start,
                        end: cand.end,
                        original,
                        selected: None,
                        candidates: Vec::new(),
                    });
                    groups.last_mut().expect("group was just pushed")
                }
            };
            if let Some(existing) = group
                .candidates
                .iter_mut()
                .find(|c| c.text == cand.replacement && c.source == source)
            {
                if is_selected {
                    existing.selected = true;
                    group.selected = Some(cand.replacement.clone());
                }
                continue;
            }
            if is_selected {
                group.selected = Some(cand.replacement.clone());
            }
            group.candidates.push(TraceCandidate {
                text: cand.replacement,
                source,
                kind: cand.kind.map(|k| k.as_str().to_string()),
                exact_pinyin: cand.exact_pinyin,
                canonical: cand.canonical,
                general_vocabulary: cand.general_vocabulary,
                prior_score: cand.prior_score,
                model_gain: cand.model_gain,
                context_supported: cand.context_supported,
                selected: is_selected,
            });
        }
        groups.retain(|g| !g.candidates.is_empty());
        groups.sort_by_key(|g| (g.start, g.end));
        for group in &mut groups {
            group.candidates.sort_by_key(|c| !c.selected);
        }
        Self {
            asr_text: asr_text.to_string(),
            source_text: source_text.to_string(),
            corrected_text: selection.corrected_text,
            groups,
        }
    }
}

fn same_pinyin_text(a: &str, b: &str) -> bool {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    ac.len() == bc.len()
        && ac.iter().zip(bc.iter()).all(|(a, b)| {
            match (a.to_pinyin(), b.to_pinyin()) {
                (Some(pa), Some(pb)) => pa.plain() == pb.plain(),
                _ => false,
            }
        })
}

/// Generate correction candidates without modifying `text`.
///
/// This is the shared candidate library for the contextual model: fixed typo
/// rules and hotword/lexicon matches only propose spans and replacements. The
/// model (or the conservative no-model fallback) makes the final decision.
pub fn propose_corrections(
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
) -> Vec<CorrectionCandidate> {
    let normalized = normalize_alnum_numerals(text);
    let text = normalized.as_str();
    if text.is_empty() || !text.chars().any(is_han) {
        return Vec::new();
    }
    let rules: &[(&str, &str)] = if typo_fixes { EXACT_RULES } else { &[] };
    let glossary = glossary.filter(|g| !g.is_empty());
    if rules.is_empty() && glossary.is_none() {
        return Vec::new();
    }

    let tokens = jieba().tokenize(text, TokenizeMode::Default, false);
    let protected = glossary
        .map(|g| g.protected_exact_chars(text))
        .unwrap_or_default();
    let protected_ends = glossary
        .map(|g| g.protected_exact_ends(text))
        .unwrap_or_default();
    let mut byte_to_char = vec![0usize; text.len() + 1];
    for (ci, (bi, ch)) in text.char_indices().enumerate() {
        byte_to_char[bi] = ci;
        byte_to_char[bi + ch.len_utf8()] = ci + 1;
    }

    let mut out: Vec<CorrectionCandidate> = Vec::new();
    for i in 0..tokens.len() {
        if !is_han_token(tokens[i].word) {
            continue;
        }
        let start_char = byte_to_char[tokens[i].byte_start];
        let protected_end = protected_ends.get(start_char).copied().flatten();
        let inside_protected = protected.get(start_char).copied().unwrap_or(false)
            && protected_end.is_none();
        if inside_protected {
            continue;
        }

        let mut acc = String::new();
        let mut j = i;
        while j < tokens.len() && is_han_token(tokens[j].word) {
            acc.push_str(tokens[j].word);
            if acc.chars().count() > MAX_SPAN_CHARS {
                break;
            }
            let end_char = byte_to_char[tokens[j].byte_end];
            if protected_end.map_or(false, |end| end_char < end) {
                j += 1;
                continue;
            }
            let right = &text[tokens[j].byte_end..];
            if let Some(rep) = exact_lookup(&acc, rules) {
                let candidate = CorrectionCandidate::new(
                    start_char,
                    end_char,
                    rep.to_string(),
                    CandidateSource::ExactTypo,
                    10_000,
                    None,
                    true,
                );
                push_candidate(&mut out, candidate);
            }
            if let Some(g) = glossary {
                for m in g.match_window_model_candidates(&acc, recent, right) {
                    let mut candidate = CorrectionCandidate::new(
                        start_char,
                        end_char,
                        m.term.to_string(),
                        CandidateSource::Glossary,
                        m.score,
                        Some(m.kind),
                        same_pinyin_text(&acc, m.term),
                    );
                    candidate.canonical = g.is_canonical_term(m.term);
                    candidate.general_vocabulary = m.general;
                    push_candidate(&mut out, candidate);
                }
            }
            j += 1;
        }
    }
    out
}

fn push_candidate(out: &mut Vec<CorrectionCandidate>, candidate: CorrectionCandidate) {
    if let Some(existing) = out.iter_mut().find(|c| {
        c.start == candidate.start
            && c.end == candidate.end
            && c.replacement == candidate.replacement
    }) {
        if candidate.prior_score > existing.prior_score {
            *existing = candidate;
        }
    } else {
        out.push(candidate);
    }
}

/// Weighted interval scheduling over candidate character spans. The closure
/// returns the utility of applying a candidate, or `None` to reject it. Ties
/// keep the original text.
pub fn resolve_candidate_overlaps(
    text_len: usize,
    candidates: Vec<CorrectionCandidate>,
    utility: impl Fn(&CorrectionCandidate) -> Option<f64>,
) -> Vec<CorrectionCandidate> {
    let n = text_len;
    let utilities: Vec<Option<f64>> = candidates.iter().map(&utility).collect();
    let mut dp = vec![0f64; n + 1];
    let mut choice: Vec<Option<Option<usize>>> = vec![None; n + 1];
    for i in 0..n {
        if dp[i] >= dp[i + 1] {
            dp[i + 1] = dp[i];
            choice[i + 1] = Some(None);
        }
        for (idx, cand) in candidates.iter().enumerate() {
            if cand.start != i || cand.end > n {
                continue;
            }
            let Some(value) = utilities[idx] else {
                continue;
            };
            if value <= 0.0 {
                continue;
            }
            let total = dp[i] + value;
            if total > dp[cand.end] {
                dp[cand.end] = total;
                choice[cand.end] = Some(Some(idx));
            }
        }
    }

    let mut selected = Vec::new();
    let mut pos = n;
    while pos > 0 {
        match choice[pos] {
            Some(Some(idx)) => {
                let cand = candidates[idx].clone();
                pos = cand.start;
                selected.push(cand);
            }
            _ => pos -= 1,
        }
    }
    selected.reverse();
    selected
}

/// Apply already-selected, non-overlapping candidates to `text`.
pub fn apply_candidate_edits(text: &str, edits: &[CorrectionCandidate]) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for edit in edits {
        if edit.start < cursor || edit.end > chars.len() || edit.start >= edit.end {
            continue;
        }
        out.extend(chars[cursor..edit.start].iter());
        out.push_str(&edit.replacement);
        cursor = edit.end;
    }
    out.extend(chars[cursor..].iter());
    out
}

/// No-model fallback: fixed typo rules plus strict same-pinyin glossary
/// candidates only. Near-pinyin fuzzy matches require the contextual model.
pub fn conservative_corrections(
    text: &str,
    candidates: Vec<CorrectionCandidate>,
) -> Vec<CorrectionCandidate> {
    resolve_candidate_overlaps(text.chars().count(), candidates, |cand| {
        match cand.source {
            CandidateSource::ExactTypo => Some(10_000.0 + cand.prior_score as f64),
            CandidateSource::Glossary
                if !cand.general_vocabulary
                    && cand.exact_pinyin
                    && cand.kind != Some(MatchKind::CommonRelaxed) =>
            {
                Some(cand.prior_score as f64)
            }
            _ => None,
        }
    })
}

pub fn correct_with_model(
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    model: Option<&mut crate::zh_lm::Engine>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<String, String> {
    correct_with_model_traced(text, text, typo_fixes, glossary, recent, model, cancel)
        .map(|trace| trace.corrected_text)
}

/// Like [`correct_with_model`], but also returns the candidate library and the
/// final selection so the UI can explain what happened.
pub fn correct_with_model_traced(
    asr_text: &str,
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    model: Option<&mut crate::zh_lm::Engine>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<CorrectionTrace, String> {
    let normalized = normalize_alnum_numerals(text);
    let source_text = normalized.as_str();
    let candidates = propose_corrections(source_text, typo_fixes, glossary, recent);
    let selection = match model {
        Some(engine) => engine.correct_with_candidates_traced(
            source_text,
            candidates,
            glossary,
            recent,
            cancel,
        )?,
        None => {
            let selected = conservative_corrections(source_text, candidates.clone());
            let corrected_text = apply_candidate_edits(source_text, &selected);
            CandidateSelection {
                corrected_text,
                candidates,
                selected,
            }
        }
    };
    Ok(CorrectionTrace::from_selection(
        asr_text,
        source_text,
        selection,
    ))
}

/// Apply conservative Chinese corrections to Whisper output.
///
/// * `typo_fixes` — apply the built-in high-frequency homophone typo table.
/// * `glossary` — indexed terms for pinyin-constrained fuzzy matching.
#[cfg(test)]
pub fn correct_zh(
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
) -> String {
    correct_zh_with_recent(text, typo_fixes, glossary, &[])
}

/// Context-aware variant of [`correct_zh`]. `recent` contains exact proper
/// names seen in recent transcriptions and only acts as a candidate-ranking
/// signal; it never introduces arbitrary words from ASR output.
#[cfg(test)]
pub fn correct_zh_with_recent(
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
) -> String {
    const EXACT_RULE_SCORE: i32 = 10_000;

    #[derive(Clone)]
    struct Edit {
        start: usize,
        end: usize,
        replacement: String,
        score: i32,
    }

    enum Choice {
        Skip,
        Edit(usize),
    }

    let normalized = normalize_alnum_numerals(text);
    let text = normalized.as_str();
    if text.is_empty() || !text.chars().any(is_han) {
        return text.to_string();
    }
    let rules: &[(&str, &str)] = if typo_fixes { EXACT_RULES } else { &[] };
    let glossary = glossary.filter(|g| !g.is_empty());
    if rules.is_empty() && glossary.is_none() {
        return text.to_string();
    }

    let tokens = jieba().tokenize(text, TokenizeMode::Default, false);
    let protected = glossary
        .map(|g| g.protected_exact_chars(text))
        .unwrap_or_default();
    let protected_ends = glossary
        .map(|g| g.protected_exact_ends(text))
        .unwrap_or_default();
    let chars: Vec<char> = text.chars().collect();
    let mut byte_to_char = vec![0usize; text.len() + 1];
    for (ci, (bi, ch)) in text.char_indices().enumerate() {
        byte_to_char[bi] = ci;
        byte_to_char[bi + ch.len_utf8()] = ci + 1;
    }

    let mut edits: Vec<Edit> = Vec::new();
    for i in 0..tokens.len() {
        if !is_han_token(tokens[i].word) {
            continue;
        }
        let start_char = byte_to_char[tokens[i].byte_start];
        let protected_end = protected_ends.get(start_char).copied().flatten();
        // A span starting strictly inside an exact glossary term is already
        // correct text. At a term boundary only spans that cover the whole
        // term may be considered; a shorter prefix must not replace it.
        let inside_protected = protected.get(start_char).copied().unwrap_or(false)
            && protected_end.is_none();
        if inside_protected {
            continue;
        }

        let mut best: Option<Edit> = None;
        let mut acc = String::new();
        let mut j = i;
        while j < tokens.len() && is_han_token(tokens[j].word) {
            acc.push_str(tokens[j].word);
            if acc.chars().count() > MAX_SPAN_CHARS {
                break;
            }
            let end_char = byte_to_char[tokens[j].byte_end];
            if protected_end.map_or(false, |end| end_char < end) {
                j += 1;
                continue;
            }
            let right = &text[tokens[j].byte_end..];
            let exact = exact_lookup(&acc, rules);
            let replacement = if let Some(rep) = exact {
                Some((rep.to_string(), EXACT_RULE_SCORE))
            } else {
                glossary
                    .and_then(|g| g.match_window_scored(&acc, recent, right))
                    .map(|m| (m.term.to_string(), m.score))
            };
            if let Some((rep, score)) = replacement {
                // Keep the old preference for the longest span starting at
                // this token. Cross-token ambiguity is resolved by the DP below.
                if best.as_ref().map_or(true, |b| end_char > b.end) {
                    if std::env::var_os("VOX_FLOW_CORRECT_DEBUG").is_some() {
                        eprintln!("[correct] {acc} -> {rep} (score={score})");
                    }
                    best = Some(Edit {
                        start: start_char,
                        end: end_char,
                        replacement: rep,
                        score,
                    });
                }
            }
            j += 1;
        }
        if let Some(edit) = best {
            edits.push(edit);
        }
    }

    if edits.is_empty() {
        return text.to_string();
    }

    // Weighted interval scheduling over character offsets. This lets a
    // higher-scoring match starting later beat a weaker match that starts
    // earlier, without allowing overlapping edits.
    let n = chars.len();
    let mut dp = vec![0i64; n + 1];
    let mut choice: Vec<Option<Choice>> = (0..=n).map(|_| None).collect();
    for i in 0..n {
        if dp[i] >= dp[i + 1] {
            dp[i + 1] = dp[i];
            choice[i + 1] = Some(Choice::Skip);
        }
        for (idx, edit) in edits.iter().enumerate() {
            if edit.start != i {
                continue;
            }
            let value = dp[i] + i64::from(edit.score);
            if value > dp[edit.end] {
                dp[edit.end] = value;
                choice[edit.end] = Some(Choice::Edit(idx));
            }
        }
    }

    let mut selected: Vec<&Edit> = Vec::new();
    let mut pos = n;
    while pos > 0 {
        match choice[pos] {
            Some(Choice::Skip) | None => pos -= 1,
            Some(Choice::Edit(idx)) => {
                let edit = &edits[idx];
                selected.push(edit);
                pos = edit.start;
            }
        }
    }
    selected.reverse();

    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for edit in selected {
        out.extend(chars[cursor..edit.start].iter());
        out.push_str(&edit.replacement);
        cursor = edit.end;
    }
    out.extend(chars[cursor..].iter());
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
    fn exact_short_glossary_terms_are_protected_from_model_edits() {
        let g = Glossary::new(["巫妖王", "萨尔", "火焰冲击"]);
        let text = "巫妖王让萨尔施放火焰冲击";
        let flags = g.protected_chars(text);
        // 巫妖王 (0..3), 萨尔 (4..6), 火焰冲击 (8..12) are protected;
        // the surrounding verbs are ordinary text and remain model-eligible.
        assert!(flags[0..3].iter().all(|&f| f), "巫妖王 unprotected");
        assert!(flags[4..6].iter().all(|&f| f), "萨尔 unprotected");
        assert!(flags[8..12].iter().all(|&f| f), "火焰冲击 unprotected");
        // Exact terms are protection-only; they must not trigger fuzzy rewrites.
        assert_eq!(correct_zh(text, false, Some(&g)), text);
    }

    #[test]
    fn exact_lexicon_terms_win_over_fuzzy_collisions() {
        let g = Glossary::new(["纳克萨玛斯", "纳克萨马斯"]);
        assert_eq!(
            correct_zh("我们打纳克萨玛斯", false, Some(&g)),
            "我们打纳克萨玛斯"
        );
        assert_eq!(
            correct_zh("我们打纳克萨马斯", false, Some(&g)),
            "我们打纳克萨玛斯"
        );
    }

    #[test]
    fn model_protection_covers_exact_terms_but_not_near_typos() {
        let g = Glossary::new_mixed(["阿尔萨斯"], Vec::<String>::new());
        assert!(g.protected_chars("阿尔萨斯").into_iter().all(|v| v));
        assert!(g.protected_chars("阿尔萨丝").into_iter().all(|v| !v));
    }

    #[test]
    fn recent_terms_rank_but_do_not_create_matches() {
        let g = Glossary::new_mixed(Vec::<String>::new(), ["阿尔萨斯"]);
        assert_eq!(correct_zh("阿尔萨丝", false, Some(&g)), "阿尔萨斯");
        let g_both =
            Glossary::new_mixed(Vec::<String>::new(), ["阿尔洒丝", "阿尔萨斯"]);
        assert_eq!(correct_zh("阿尔萨丝", false, Some(&g_both)), "阿尔洒丝");
        let recent = vec!["阿尔萨斯".to_string()];
        assert_eq!(
            correct_zh_with_recent("阿尔萨丝", false, Some(&g_both), &recent),
            "阿尔萨斯"
        );
        // A recent word unknown to the glossary cannot introduce a correction.
        let unknown = vec!["阿尔萨斯".to_string()];
        let g_empty = Glossary::new(Vec::<String>::new());
        assert_eq!(
            correct_zh_with_recent("阿尔萨丝", false, Some(&g_empty), &unknown),
            "阿尔萨丝"
        );
    }

    #[test]
    fn protected_term_followed_by_particle_is_not_fuzzy_matched() {
        let g = Glossary::new_mixed(["祖阿曼", "祖阿曼德", "霜之哀伤"], Vec::<String>::new());
        assert_eq!(
            correct_zh("请确认一下祖阿曼的进度", false, Some(&g)),
            "请确认一下祖阿曼的进度"
        );
        assert_eq!(
            correct_zh("我拿到双之哀伤", false, Some(&g)),
            "我拿到霜之哀伤"
        );
    }

    #[test]
    fn longer_typos_may_start_at_a_protected_term_boundary() {
        let g = Glossary::new_mixed(
            [
                "奥术",
                "火焰",
                "纳克",
                "祖阿曼",
                "祖阿曼德",
                "奥术冲击",
                "火焰冲击",
                "纳克萨玛斯",
            ],
            Vec::<String>::new(),
        );
        assert_eq!(
            correct_zh("他读条奥术冲机", false, Some(&g)),
            "他读条奥术冲击"
        );
        assert_eq!(
            correct_zh("小德用火焰宠击", false, Some(&g)),
            "小德用火焰冲击"
        );
        assert_eq!(
            correct_zh("我们打纳克萨麻斯", false, Some(&g)),
            "我们打纳克萨玛斯"
        );
        // Correct long terms and normal term + particle stay untouched.
        assert_eq!(
            correct_zh("他释放奥术冲击", false, Some(&g)),
            "他释放奥术冲击"
        );
        assert_eq!(
            correct_zh("请确认祖阿曼的进度", false, Some(&g)),
            "请确认祖阿曼的进度"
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
    fn normalizes_spoken_digits_inside_ascii_identifiers() {
        assert_eq!(fix("我们用 k八s 部署服务"), "我们用 k8s 部署服务");
        assert_eq!(fix("他说八岁了"), "他说八岁了");
        assert_eq!(fix("一个八岁的孩子"), "一个八岁的孩子");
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
    fn rare_three_char_pack_terms_get_homophone_correction() {
        let g = Glossary::new_mixed(["寒冰箭", "阿尔萨斯", "瓦尔莎拉", "古尔丹"], Vec::<String>::new());
        assert_eq!(
            correct_zh("法师先读寒兵箭", false, Some(&g)),
            "法师先读寒冰箭"
        );
        assert_eq!(
            correct_zh("古儿丹来了", false, Some(&g)),
            "古尔丹来了"
        );
        assert_eq!(
            correct_zh("阿尔萨斯来了", false, Some(&g)),
            "阿尔萨斯来了"
        );
    }

    #[test]
    fn candidate_pipeline_preserves_source_text() {
        let text = "我们因该在次确认一下";
        let candidates = propose_corrections(text, true, None, &[]);
        assert_eq!(text, "我们因该在次确认一下");
        assert!(candidates
            .iter()
            .any(|c| c.source == CandidateSource::ExactTypo && c.replacement == "应该"));
        let selected = conservative_corrections(text, candidates);
        assert_eq!(
            apply_candidate_edits(text, &selected),
            "我们应该再次确认一下"
        );
        assert_eq!(text, "我们因该在次确认一下");
    }

    #[test]
    fn correction_trace_records_candidates_and_selected_edits() {
        let text = "我拿到双之哀伤了";
        let glossary = Glossary::new_mixed(["霜之哀伤"], Vec::<String>::new());
        let trace =
            correct_with_model_traced(text, text, false, Some(&glossary), &[], None, None).unwrap();
        assert_eq!(trace.corrected_text, "我拿到霜之哀伤了");
        assert_eq!(trace.asr_text, text);
        assert_eq!(trace.source_text, text);
        assert_eq!(trace.groups.len(), 1);
        let group = &trace.groups[0];
        assert_eq!(group.original, "双之哀伤");
        assert_eq!(group.selected.as_deref(), Some("霜之哀伤"));
        assert!(group
            .candidates
            .iter()
            .any(|c| c.text == "霜之哀伤" && c.source == "hotword" && c.selected));

        let typo_trace =
            correct_with_model_traced("我们因该", "我们因该", true, None, &[], None, None).unwrap();
        assert_eq!(typo_trace.corrected_text, "我们应该");
        assert!(typo_trace.groups[0]
            .candidates
            .iter()
            .any(|c| c.text == "应该" && c.source == "exact_typo" && c.selected));

        let untouched =
            correct_with_model_traced("今天天气不错", "今天天气不错", false, None, &[], None, None)
                .unwrap();
        assert!(untouched.groups.is_empty());
        assert_eq!(untouched.corrected_text, untouched.source_text);

        // A proposed but rejected candidate stays visible without being marked
        // as the selected edit.
        let rejected_glossary = Glossary::new_mixed(["先驱者"], Vec::<String>::new());
        let rejected = correct_with_model_traced(
            "我们需要先击败先驱浙",
            "我们需要先击败先驱浙",
            false,
            Some(&rejected_glossary),
            &[],
            None,
            None,
        )
        .unwrap();
        assert_eq!(rejected.corrected_text, "我们需要先击败先驱浙");
        let group = rejected
            .groups
            .iter()
            .find(|g| g.candidates.iter().any(|c| c.text == "先驱者"))
            .expect("glossary candidate should be visible");
        assert!(group.selected.is_none());
        assert!(group.candidates.iter().all(|c| !c.selected));
    }

    #[test]
    fn no_model_fallback_uses_only_conservative_glossary_candidates() {
        let g = Glossary::new_mixed(["先驱者", "霜之哀伤"], Vec::<String>::new());
        let strict = propose_corrections("我拿到双之哀伤了", false, Some(&g), &[]);
        assert!(strict
            .iter()
            .any(|c| c.replacement == "霜之哀伤" && c.exact_pinyin));
        let selected = conservative_corrections("我拿到双之哀伤了", strict);
        assert_eq!(
            apply_candidate_edits("我拿到双之哀伤了", &selected),
            "我拿到霜之哀伤了"
        );

        let relaxed = propose_corrections("我们需要先击败先驱浙", false, Some(&g), &[]);
        assert!(relaxed.iter().any(|c| {
            c.replacement == "先驱者" && c.kind == Some(MatchKind::CommonRelaxed)
        }));
        assert!(conservative_corrections("我们需要先击败先驱浙", relaxed).is_empty());
    }

    #[test]
    fn overlap_resolution_picks_best_global_set() {
        let low = CorrectionCandidate::new(
            0,
            2,
            "甲".to_string(),
            CandidateSource::Glossary,
            10,
            Some(MatchKind::Strict),
            true,
        );
        let high = CorrectionCandidate::new(
            1,
            3,
            "乙".to_string(),
            CandidateSource::Glossary,
            20,
            Some(MatchKind::Strict),
            true,
        );
        let selected = resolve_candidate_overlaps(3, vec![low, high], |c| {
            Some(c.prior_score as f64)
        });
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].replacement, "乙");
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
