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

use std::sync::OnceLock;

use jieba_rs::Jieba;
#[cfg(test)]
use jieba_rs::TokenizeMode;

use pinyin_util::{pinyin_profile, same_pinyin_text};

mod candidate;
mod eval_diagnostics;
mod glossary;
mod pinyin_util;
mod selection;
mod trace;

#[cfg(test)]
mod tests;

pub(crate) use candidate::{
    original_evidence, propose_corrections_diagnostics, propose_corrections_with_drops,
};
#[allow(unused_imports)]
pub use candidate::{propose_corrections, CandidateSource, CorrectionCandidate};
use eval_diagnostics::correct_with_model_impl;
pub use eval_diagnostics::{
    correct_with_frozen_candidates_diagnostics, correct_with_model_diagnostics,
    correct_with_oracle_diagnostics,
};
pub(crate) use eval_diagnostics::{OracleEdit, OracleMode};
pub use glossary::{Glossary, GlossaryMatch, MatchKind};
pub(crate) use pinyin_util::front_back_nasal_plain;
pub(crate) use selection::resolve_candidate_overlaps_with_reasons;
#[allow(unused_imports)]
pub use selection::{apply_candidate_edits, conservative_corrections, resolve_candidate_overlaps};
pub use trace::{CandidateEvent, CorrectionTrace, DecisionKind, RecallDrop, ScoreEvidence};
pub(crate) use trace::{CandidateSelection, LifecycleLog};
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

/// Candidate windows are deliberately small. Recall is measured before this
/// cut; scoring quality is measured on the survivors. Keeping the two stages
/// separate makes a missing lexicon entry distinguishable from a bad ranker.
const MAX_WINDOW_CANDIDATES: usize = 8;

/// Fixed linear scales used to put MLM logits and lexicon priors into a common
/// utility range. These are calibration scales, not probabilities. The raw
/// values stay in the trace so a later held-out calibration can replace them.
const CONTEXT_SCALE: f64 = 10.0;
const PRIOR_SCALE: f64 = 100.0;
const TONE_PENALTY: f64 = 0.05;
const NEAR_PENALTY: f64 = 0.4;
const CUSTOM_NEAR_PENALTY: f64 = 0.1;
/// Extra price for a multi-character edit that was assembled rather than
/// matched as one complete lexicon/rule entry. Complete entries are not
/// penalized again for their length: tone and near-pinyin differences already
/// carry the phonetic cost.
const ASSEMBLED_EDIT_PENALTY: f64 = 0.05;

/// A selected edit is demoted to `needs_review` when the unchanged source is
/// itself a strong word/phrase and the replacement is a multi-character
/// near-pinyin interpretation. This is intentionally narrow: ordinary
/// real-word corrections such as 视屏 → 视频 must remain automatic.
pub(crate) const REVIEW_RUNNER_UP_MARGIN: f64 = 0.15;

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
fn exact_lookup<'a>(span: &str, rules: &[(&'a str, &'a str)]) -> Option<&'a str> {
    rules
        .iter()
        .find(|(wrong, _)| *wrong == span)
        .map(|(_, right)| *right)
}

pub(crate) fn fixed_rule_replacement(span: &str, typo_fixes: bool) -> Option<&'static str> {
    if !typo_fixes {
        return None;
    }
    exact_lookup(span, EXACT_RULES)
}

pub(crate) fn text_exact_homophone(a: &str, b: &str) -> bool {
    same_pinyin_text(a, b)
}

/// Diagnostics should not flood the trace with every unrelated lexicon term
/// that a window happened to scan.  A rejection is relevant to gold-edit
/// attribution only when the term is at least a same/near-pinyin alternative.
fn loggable_admission_rejection(window: &str, term: &str) -> bool {
    let profile = pinyin_profile(window, term);
    profile.changed > 0 && profile.other == 0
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
    correct_with_model_impl(
        asr_text,
        text,
        typo_fixes,
        glossary,
        recent,
        model,
        cancel,
        None,
        &[],
        LifecycleLog::default(),
    )
}

/// Apply conservative Chinese corrections to Whisper output.
///
/// * `typo_fixes` — apply the built-in high-frequency homophone typo table.
/// * `glossary` — indexed terms for pinyin-constrained fuzzy matching.
#[cfg(test)]
pub fn correct_zh(text: &str, typo_fixes: bool, glossary: Option<&Glossary>) -> String {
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
        let inside_protected =
            protected.get(start_char).copied().unwrap_or(false) && protected_end.is_none();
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
