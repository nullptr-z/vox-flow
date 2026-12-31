//! Glossary construction, indexing, and exact-term protection.
//!
//! Candidate recall lives in the `matching` submodule; this module owns the
//! indexed lexicon and the hard protection rules shared by recall.

use std::collections::{HashMap, HashSet};

use pinyin::ToPinyin;

use super::pinyin_util::{
    front_back_nasal_plain, near_group_key, pinyin_key, restricted_near_syllable, tone_of,
};
use super::*;

mod matching;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchKind {
    Strict,
    CommonRelaxed,
    RareRelaxed,
    Custom,
    /// Full multi-character lexicon entry with exactly one constrained
    /// near-pinyin syllable (for example 弱水山千 → 弱水三千).
    NearPhrase,
}

impl MatchKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::CommonRelaxed => "common_relaxed",
            Self::RareRelaxed => "rare_relaxed",
            Self::Custom => "custom",
            Self::NearPhrase => "near_phrase",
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
            Self::NearPhrase => 14,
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
    /// 1-based rank after per-window recall truncation.
    pub recall_rank: usize,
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
///   homophones, so everyday phrases like 实验时 are left alone;
/// - rare 3-character pack terms may match with one homophone slip only when
///   at least two characters are unchanged. A preferred (canonical) term may
///   additionally match a pure exact-tone homophone with one unchanged
///   character (`无线符` → `无限服`).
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
    /// Full multi-character terms used by the constrained near-pinyin index.
    /// Unlike `terms`, this includes 3-character pack/custom entries, but only
    /// when the whole entry exists in a lexicon.
    near_terms: Vec<String>,
    /// Tone-less pinyin key with one syllable replaced by its near-group key.
    near_index: HashMap<String, Vec<usize>>,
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
        glossary.rebuild_near_index();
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
        glossary.rebuild_near_index();
        glossary
    }

    /// Build a one-near-syllable index over complete lexicon entries. A lookup
    /// key replaces exactly one syllable by its near-group key, so a query can
    /// never combine arbitrary fuzzy expansions across the whole sentence.
    fn rebuild_near_index(&mut self) {
        self.near_terms.clear();
        self.near_index.clear();
        let mut seen: HashSet<String> = HashSet::new();
        let sources = [
            &self.terms,
            &self.common_relaxed,
            &self.rare_relaxed,
            &self.custom_relaxed,
        ];
        for term in sources.into_iter().flatten() {
            let len = term.chars().count();
            if !(3..=MAX_SPAN_CHARS).contains(&len)
                || !term.chars().all(is_han)
                || !seen.insert(term.clone())
            {
                continue;
            }
            let idx = self.near_terms.len();
            self.near_terms.push(term.clone());
            let chars: Vec<char> = term.chars().collect();
            for pos in 0..chars.len() {
                if let Some(key) = Self::near_variant_key(&chars, pos) {
                    self.near_index.entry(key).or_default().push(idx);
                }
            }
        }
    }

    fn near_variant_key(chars: &[char], near_pos: usize) -> Option<String> {
        let mut key = String::with_capacity(chars.len() * 6 + 8);
        key.push_str(&chars.len().to_string());
        key.push('|');
        key.push_str(&near_pos.to_string());
        key.push('|');
        for (i, ch) in chars.iter().enumerate() {
            let p = ch.to_pinyin()?.plain();
            if i == near_pos {
                key.push_str(&near_group_key(p));
            } else {
                key.push_str(p);
            }
            key.push(' ');
        }
        Some(key)
    }

    fn constrained_near_match(window: &[char], term: &[char]) -> Option<usize> {
        if window.len() != term.len() {
            return None;
        }
        let mut near = 0usize;
        let mut tone_diffs = 0usize;
        for (w, t) in window.iter().zip(term.iter()) {
            if w == t {
                continue;
            }
            let (Some(pw), Some(pt)) = (w.to_pinyin(), t.to_pinyin()) else {
                return None;
            };
            if pw.plain() == pt.plain() {
                if tone_of(pw) != tone_of(pt) {
                    tone_diffs += 1;
                }
            } else if front_back_nasal_plain(pw.plain(), pt.plain()) {
                near += 1;
                if tone_of(pw) != tone_of(pt) {
                    tone_diffs += 1;
                }
                if near > 1 {
                    return None;
                }
            } else if restricted_near_syllable(pw, pt) {
                near += 1;
                if near > 1 {
                    return None;
                }
            } else {
                return None;
            }
        }
        (near == 1).then_some(tone_diffs)
    }

    pub(crate) fn has_exact_term(&self, term: &str) -> bool {
        self.protected_terms.contains(term)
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
        self.match_window_scored(window, &[], "").map(|m| m.term)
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
        self.match_window_candidates_impl(
            window,
            recent,
            right,
            false,
            None,
            None,
            0,
            0,
            MAX_WINDOW_CANDIDATES,
        )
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
        self.match_window_candidates_impl(
            window,
            recent,
            right,
            true,
            None,
            None,
            0,
            0,
            MAX_WINDOW_CANDIDATES,
        )
    }

    /// Like [`Self::match_window_model_candidates`], but records lexicon
    /// candidates that were cut by the per-window Top-K limit.
    pub(crate) fn match_window_model_candidates_traced<'a>(
        &'a self,
        window: &str,
        recent: &[String],
        right: &str,
        drops: &mut Vec<RecallDrop>,
        lifecycle: Option<&mut LifecycleLog>,
        span_start: usize,
        span_end: usize,
        top_k_limit: usize,
    ) -> Vec<GlossaryMatch<'a>> {
        self.match_window_candidates_impl(
            window,
            recent,
            right,
            true,
            Some(drops),
            lifecycle,
            span_start,
            span_end,
            top_k_limit,
        )
    }
}
