//! Candidate construction and recall from fixed rules and glossary matches.

use jieba_rs::TokenizeMode;

use super::pinyin_util::{pinyin_profile, same_pinyin_text};
use super::*;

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
    /// `same_pinyin_same_tone`, `same_pinyin_diff_tone`, `near`, etc.
    pub pinyin_relation: String,
    pub tone_diff_count: usize,
    pub near_count: usize,
    pub changed_count: usize,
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
    /// 1-based rank in the per-window recall list.
    pub recall_rank: usize,
    /// Model-candidate acceptance threshold in raw logit units. Kept so the
    /// normalized evidence can be reconstructed exactly.
    pub decision_threshold: f32,
    /// Filled by the scoring stage.
    pub evidence: ScoreEvidence,
}

impl CorrectionCandidate {
    pub(crate) fn new(
        start: usize,
        end: usize,
        original: &str,
        replacement: String,
        source: CandidateSource,
        prior_score: i32,
        kind: Option<MatchKind>,
        exact_pinyin: bool,
    ) -> Self {
        let profile = pinyin_profile(original, &replacement);
        Self {
            start,
            end,
            replacement,
            source,
            prior_score,
            kind,
            exact_pinyin,
            pinyin_relation: profile.relation().to_string(),
            tone_diff_count: profile.tone_diffs,
            near_count: profile.near,
            changed_count: profile.changed,
            canonical: false,
            model_gain: 0.0,
            context_supported: false,
            general_vocabulary: false,
            recall_rank: 0,
            decision_threshold: 0.0,
            evidence: ScoreEvidence::default(),
        }
    }

    /// Whether this candidate is one complete rule/lexicon entry rather than
    /// an edit assembled from smaller pieces.
    fn is_complete_entry(&self) -> bool {
        match self.source {
            CandidateSource::ExactTypo | CandidateSource::Glossary => true,
            CandidateSource::Model => false,
        }
    }

    /// Recompute the normalized utility components from raw candidate data.
    /// The scales are fixed and documented; `model_gain` remains a raw logit
    /// difference and is never presented as a probability.
    pub(crate) fn refresh_evidence(&mut self, proper_penalty: f64) {
        let context = self.model_gain as f64 / CONTEXT_SCALE;
        let tone_penalty = self.tone_diff_count as f64 * TONE_PENALTY;
        // `changed_count` describes edit length, not an independent phonetic
        // signal. Complete lexicon/rule entries pay no length surcharge: a
        // two-character typo of a full term is the same lexical event as a
        // one-character typo, with tone/near penalties carrying the difference.
        let edit_penalty = if self.is_complete_entry() {
            0.0
        } else {
            self.changed_count.saturating_sub(1) as f64 * ASSEMBLED_EDIT_PENALTY
        };
        let (collocation, near_penalty, threshold_penalty) = match self.source {
            CandidateSource::ExactTypo => (
                (10_000.0 + self.prior_score as f64) / CONTEXT_SCALE,
                0.0,
                0.0,
            ),
            CandidateSource::Glossary => {
                let near = if self.exact_pinyin {
                    0.0
                } else if self.kind == Some(MatchKind::Custom) {
                    CUSTOM_NEAR_PENALTY
                } else {
                    NEAR_PENALTY
                };
                (self.prior_score as f64 / PRIOR_SCALE, near, 0.0)
            }
            CandidateSource::Model => (0.01, 0.0, self.decision_threshold as f64 / CONTEXT_SCALE),
        };
        let total = context + collocation
            - tone_penalty
            - near_penalty
            - edit_penalty
            - proper_penalty
            - threshold_penalty;
        self.evidence = ScoreEvidence {
            context,
            collocation,
            tone_penalty,
            near_penalty,
            edit_penalty,
            proper_penalty,
            total,
        };
    }
}

/// Evidence that the unchanged source is a meaningful word/name rather than a
/// broken ASR fragment. Used only for the narrow needs_review decision.
pub(crate) fn original_evidence(
    text: &str,
    start: usize,
    end: usize,
    changed_start: usize,
    changed_end: usize,
    glossary: Option<&Glossary>,
) -> f64 {
    let chars: Vec<char> = text.chars().collect();
    if start >= end || end > chars.len() {
        return 0.0;
    }
    let original: String = chars[start..end].iter().collect();
    if glossary.map_or(false, |g| g.has_exact_term(&original)) {
        return 4.0;
    }

    let mut evidence: f64 = 0.0;
    let mut char_start = 0usize;
    for token in jieba().tokenize(text, TokenizeMode::Default, false) {
        let len = token.word.chars().count();
        let char_end = char_start + len;
        let overlaps = char_start < changed_end && char_end > changed_start;
        if overlaps && len >= 2 && is_han_token(token.word) {
            let tag = jieba()
                .tag(token.word, false)
                .into_iter()
                .next()
                .map(|t| t.tag)
                .unwrap_or("");
            let proper = tag.starts_with("nr")
                || tag.starts_with("ns")
                || tag.starts_with("nt")
                || tag.starts_with("nz");
            if proper {
                evidence = evidence.max(2.5);
            } else if jieba().has_word(token.word) {
                let freq = jieba().suggest_freq(token.word);
                evidence = evidence.max(if freq >= 10 { 1.5 } else { 1.0 });
            }
        }
        char_start = char_end;
    }
    evidence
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
    propose_corrections_with_drops(text, typo_fixes, glossary, recent, &mut Vec::new())
}

/// Candidate generation with an optional record of lexicon candidates that
/// were lost to the per-window Top-K cut.
pub(crate) fn propose_corrections_with_drops(
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    drops: &mut Vec<RecallDrop>,
) -> Vec<CorrectionCandidate> {
    propose_corrections_impl(text, typo_fixes, glossary, recent, drops, None)
}

/// Diagnostic variant that records hard admission rejections in addition to
/// the ordinary candidate list.  It returns exactly the same candidates.
pub(crate) fn propose_corrections_diagnostics(
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    drops: &mut Vec<RecallDrop>,
    lifecycle: &mut LifecycleLog,
) -> Vec<CorrectionCandidate> {
    propose_corrections_impl(text, typo_fixes, glossary, recent, drops, Some(lifecycle))
}

fn propose_corrections_impl(
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    drops: &mut Vec<RecallDrop>,
    mut lifecycle: Option<&mut LifecycleLog>,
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
        let inside_protected =
            protected.get(start_char).copied().unwrap_or(false) && protected_end.is_none();
        if inside_protected {
            if let Some(log) = lifecycle.as_deref_mut() {
                log.record(
                    start_char,
                    byte_to_char[tokens[i].byte_end],
                    "",
                    CandidateSource::Glossary.as_str(),
                    "admission_rejected",
                    false,
                    "inside_exact_glossary_term",
                );
            }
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
                    &acc,
                    rep.to_string(),
                    CandidateSource::ExactTypo,
                    10_000,
                    None,
                    true,
                );
                push_candidate(&mut out, candidate);
            }
            if let Some(g) = glossary {
                for m in g.match_window_model_candidates_traced(
                    &acc,
                    recent,
                    right,
                    &mut *drops,
                    lifecycle.as_deref_mut(),
                    start_char,
                    end_char,
                    MAX_WINDOW_CANDIDATES,
                ) {
                    let mut candidate = CorrectionCandidate::new(
                        start_char,
                        end_char,
                        &acc,
                        m.term.to_string(),
                        CandidateSource::Glossary,
                        m.score,
                        Some(m.kind),
                        same_pinyin_text(&acc, m.term),
                    );
                    candidate.canonical = g.is_canonical_term(m.term);
                    candidate.general_vocabulary = m.general;
                    candidate.recall_rank = m.recall_rank;
                    push_candidate(&mut out, candidate);
                }
            }
            j += 1;
        }
    }
    out
}

pub(super) fn push_candidate(out: &mut Vec<CorrectionCandidate>, candidate: CorrectionCandidate) {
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
