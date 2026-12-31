//! Pinyin-constrained glossary candidate recall and ranking.

use pinyin::ToPinyin;

use super::pinyin_util::{near_syllable, pinyin_key, restricted_near_syllable, tone_of};
use super::*;
use crate::correct::loggable_admission_rejection;

impl Glossary {
    pub(in crate::correct) fn match_window_candidates_impl<'a>(
        &'a self,
        window: &str,
        recent: &[String],
        right: &str,
        include_common_homophones: bool,
        mut drops: Option<&mut Vec<RecallDrop>>,
        mut lifecycle: Option<&mut LifecycleLog>,
        span_start: usize,
        span_end: usize,
        top_k_limit: usize,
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
        let exact_alternate =
            self.protected_terms.contains(window) && self.has_preferred_same_pinyin(window);
        if self.protected_terms.contains(window) && !exact_alternate {
            if let Some(log) = lifecycle.as_deref_mut() {
                log.record(
                    span_start,
                    span_end,
                    "",
                    CandidateSource::Glossary.as_str(),
                    "admission_rejected",
                    false,
                    "exact_glossary_term_protected",
                );
            }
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
                        if (1..=MAX_GLOSSARY_DIFFS).contains(&diffs) {
                            if Self::preserves_protected_ranges(
                                &wchars,
                                &tchars,
                                &prefix_protected_ranges,
                            ) {
                                candidates.push((term, MatchKind::Strict));
                            } else if let Some(log) = lifecycle.as_deref_mut() {
                                log.record(
                                    span_start,
                                    span_end,
                                    term,
                                    CandidateSource::Glossary.as_str(),
                                    "admission_rejected",
                                    false,
                                    "protected_range",
                                );
                            }
                        } else if diffs > 0 {
                            if let Some(log) = lifecycle.as_deref_mut() {
                                log.record(
                                    span_start,
                                    span_end,
                                    term,
                                    CandidateSource::Glossary.as_str(),
                                    "admission_rejected",
                                    false,
                                    "too_many_character_differences",
                                );
                            }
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
                        if let Some(log) = lifecycle.as_deref_mut() {
                            if loggable_admission_rejection(window, term) {
                                log.record(
                                    span_start,
                                    span_end,
                                    term,
                                    CandidateSource::Glossary.as_str(),
                                    "admission_rejected",
                                    false,
                                    "known_word_not_general_vocabulary",
                                );
                            }
                        }
                        continue;
                    }
                    let general = self.general_terms.contains(term);
                    let tchars: Vec<char> = term.chars().collect();
                    let canonical = self
                        .canonical_by_key
                        .get(&pinyin_key(&tchars).unwrap_or_default())
                        .map_or(false, |preferred| preferred == term);
                    if !Self::relaxed_candidate_allowed(
                        &wchars,
                        term,
                        kind,
                        allow_homophone,
                        general,
                        canonical,
                    ) {
                        if let Some(log) = lifecycle.as_deref_mut() {
                            if loggable_admission_rejection(window, term) {
                                log.record(
                                    span_start,
                                    span_end,
                                    term,
                                    CandidateSource::Glossary.as_str(),
                                    "admission_rejected",
                                    false,
                                    "relaxed_rule_rejected",
                                );
                            }
                        }
                        continue;
                    }
                    if !Self::preserves_protected_ranges(&wchars, &tchars, &prefix_protected_ranges)
                    {
                        if let Some(log) = lifecycle.as_deref_mut() {
                            if loggable_admission_rejection(window, term) {
                                log.record(
                                    span_start,
                                    span_end,
                                    term,
                                    CandidateSource::Glossary.as_str(),
                                    "admission_rejected",
                                    false,
                                    "protected_range",
                                );
                            }
                        }
                        continue;
                    }
                    candidates.push((term, kind));
                }
            }
        }

        // Full multi-character lexicon entries may contribute one constrained
        // near-pinyin syllable (sh/s, zh/z, ch/c, n/l and a few finals). This
        // is the only path by which 弱水山千 can recall 弱水三千; arbitrary
        // per-character fuzzy expansion across the sentence is not allowed.
        if len >= RELAXED_MIN_CHARS {
            for pos in 0..len {
                let Some(key) = Self::near_variant_key(&wchars, pos) else {
                    continue;
                };
                let Some(indices) = self.near_index.get(&key) else {
                    continue;
                };
                for &idx in indices {
                    let Some(term) = self.near_terms.get(idx) else {
                        continue;
                    };
                    let tchars: Vec<char> = term.chars().collect();
                    if Self::constrained_near_match(&wchars, &tchars).is_some() {
                        if Self::preserves_protected_ranges(
                            &wchars,
                            &tchars,
                            &prefix_protected_ranges,
                        ) {
                            candidates.push((term.as_str(), MatchKind::NearPhrase));
                        } else if let Some(log) = lifecycle.as_deref_mut() {
                            if loggable_admission_rejection(window, term) {
                                log.record(
                                    span_start,
                                    span_end,
                                    term,
                                    CandidateSource::Glossary.as_str(),
                                    "admission_rejected",
                                    false,
                                    "protected_range",
                                );
                            }
                        }
                    } else if let Some(log) = lifecycle.as_deref_mut() {
                        if loggable_admission_rejection(window, term) {
                            log.record(
                                span_start,
                                span_end,
                                term,
                                CandidateSource::Glossary.as_str(),
                                "admission_rejected",
                                false,
                                "near_pinyin_rule_rejected",
                            );
                        }
                    }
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
                if let Some(log) = lifecycle.as_deref_mut() {
                    log.record(
                        span_start,
                        span_end,
                        term,
                        CandidateSource::Glossary.as_str(),
                        "admission_rejected",
                        false,
                        "particle_boundary",
                    );
                }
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
                recall_rank: 0,
            });
        }
        scored.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.term.cmp(b.term)));
        if scored.len() > top_k_limit {
            if let Some(sink) = drops.as_deref_mut() {
                for (idx, candidate) in scored.iter().enumerate().skip(top_k_limit) {
                    sink.push(RecallDrop {
                        window: window.to_string(),
                        text: candidate.term.to_string(),
                        source: CandidateSource::Glossary.as_str().to_string(),
                        kind: Some(candidate.kind.as_str().to_string()),
                        prior_score: candidate.score,
                        start: span_start,
                        end: span_end,
                        recall_rank: idx + 1,
                        reason: "top_k".to_string(),
                    });
                }
            }
            if std::env::var_os("VOX_FLOW_CANDIDATE_LOG").is_some() {
                let kept: Vec<&str> = scored.iter().take(top_k_limit).map(|m| m.term).collect();
                let dropped: Vec<&str> = scored.iter().skip(top_k_limit).map(|m| m.term).collect();
                eprintln!("[recall-truncated] window={window} kept={kept:?} dropped={dropped:?}");
            }
            scored.truncate(top_k_limit);
        }
        for (idx, candidate) in scored.iter_mut().enumerate() {
            candidate.recall_rank = idx + 1;
        }
        scored
    }

    fn relaxed_candidate_allowed(
        window: &[char],
        term: &str,
        kind: MatchKind,
        allow_homophone: bool,
        general: bool,
        canonical: bool,
    ) -> bool {
        let exact_tone_homophone = kind == MatchKind::RareRelaxed
            && !general
            && allow_homophone
            && canonical
            && Self::exact_tone_homophone_relaxed(window, term);
        if !relaxed_match(window, term, allow_homophone, general) && !exact_tone_homophone {
            return false;
        }
        // Rare proper-name pack terms are not dictionary-verified names.
        // Require at least two unchanged characters so a whole common phrase
        // cannot be reinterpreted as one rare three-character term. General
        // vocabulary packs are different: the contextual model sees the full
        // span and rejects the candidate when the source is more plausible.
        if kind == MatchKind::RareRelaxed && !general && !exact_tone_homophone {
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

    /// A narrow three-character rescue for pure exact homophones such as
    /// `无线符 → 无限服`: every changed syllable must keep both pinyin and
    /// tone, and at least one character must already match. This deliberately
    /// excludes tone-changing reinterpretations such as `实验时 → 实验室`.
    fn exact_tone_homophone_relaxed(window: &[char], term: &str) -> bool {
        if window.len() != RELAXED_MIN_CHARS {
            return false;
        }
        let tchars: Vec<char> = term.chars().collect();
        if tchars.len() != window.len() {
            return false;
        }
        let mut exact = 0usize;
        for (w, t) in window.iter().zip(tchars.iter()) {
            if w == t {
                exact += 1;
                continue;
            }
            let (Some(pw), Some(pt)) = (w.to_pinyin(), t.to_pinyin()) else {
                return false;
            };
            if pw.plain() != pt.plain() || tone_of(pw) != tone_of(pt) {
                return false;
            }
        }
        exact >= 1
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
        } else if restricted_near_syllable(pw, pt) {
            score += 4;
        } else if near_syllable(pw, pt) {
            score += 2;
        }
    }
    score
}

fn relaxed_match(window: &[char], term: &str, allow_homophone: bool, general: bool) -> bool {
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
        if general {
            2
        } else {
            1
        }
    } else {
        MAX_GLOSSARY_DIFFS
    };
    allow_homophone && homophone_diffs >= 1 && homophone_diffs <= max_diffs
}
