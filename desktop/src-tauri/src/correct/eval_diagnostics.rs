//! Eval-only diagnostics, oracle construction, and frozen-candidate replay.
//!
//! Production correction stays in the parent module.  Nothing here runs unless
//! the eval CLI explicitly requests diagnostics.

use super::candidate::push_candidate;
use super::selection::conservative_utility;
use super::*;

impl Glossary {
    /// Oracle-only admission for a known gold term.  It bypasses only the
    /// per-window Top-K truncation; every hard glossary/particle/protected-range
    /// rule is still applied exactly as in production.
    pub(crate) fn admit_oracle_term(
        &self,
        window: &str,
        term: &str,
        recent: &[String],
        right: &str,
        span_start: usize,
        span_end: usize,
    ) -> Option<GlossaryMatch<'_>> {
        self.match_window_candidates_impl(
            window,
            recent,
            right,
            true,
            None,
            None,
            span_start,
            span_end,
            usize::MAX,
        )
        .into_iter()
        .find(|candidate| candidate.term == term)
    }

    /// Generation-oracle admission: same hard rules and the production Top-K.
    pub(crate) fn generate_oracle_term(
        &self,
        window: &str,
        term: &str,
        recent: &[String],
        right: &str,
        span_start: usize,
        span_end: usize,
    ) -> Option<GlossaryMatch<'_>> {
        self.match_window_candidates_impl(
            window,
            recent,
            right,
            true,
            None,
            None,
            span_start,
            span_end,
            MAX_WINDOW_CANDIDATES,
        )
        .into_iter()
        .find(|candidate| candidate.term == term)
    }
}

/// Explicit evaluation diagnostics.  The correction result is identical to
/// [`correct_with_model_traced`]; only the read-only lifecycle events differ.
pub fn correct_with_model_diagnostics(
    asr_text: &str,
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    model: Option<&mut crate::zh_lm::Engine>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    round: usize,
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
        LifecycleLog::enabled(round),
    )
}

/// Eval-only oracle run.  Candidate-library mode bypasses generation and Top-K
/// but keeps hard admission and all production scoring/selection.  Generator
/// mode additionally applies the production generation gates.
pub fn correct_with_oracle_diagnostics(
    asr_text: &str,
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    model: Option<&mut crate::zh_lm::Engine>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    round: usize,
    mode: OracleMode,
    oracle_edits: &[OracleEdit],
) -> Result<CorrectionTrace, String> {
    correct_with_model_impl(
        asr_text,
        text,
        typo_fixes,
        glossary,
        recent,
        model,
        cancel,
        Some(mode),
        oracle_edits,
        LifecycleLog::enabled(round),
    )
}

pub(super) fn correct_with_model_impl(
    asr_text: &str,
    text: &str,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    mut model: Option<&mut crate::zh_lm::Engine>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    oracle_mode: Option<OracleMode>,
    oracle_edits: &[OracleEdit],
    mut lifecycle: LifecycleLog,
) -> Result<CorrectionTrace, String> {
    let normalized = normalize_alnum_numerals(text);
    let source_text = normalized.as_str();
    let mut recall_drops = Vec::new();
    let mut candidates = if lifecycle.enabled {
        propose_corrections_diagnostics(
            source_text,
            typo_fixes,
            glossary,
            recent,
            &mut recall_drops,
            &mut lifecycle,
        )
    } else {
        propose_corrections_with_drops(source_text, typo_fixes, glossary, recent, &mut recall_drops)
    };
    if let Some(mode) = oracle_mode {
        for edit in oracle_edits {
            if let Some(candidate) = build_oracle_candidate(
                source_text,
                edit,
                typo_fixes,
                glossary,
                recent,
                mode,
                model.as_deref_mut(),
                &mut lifecycle,
            )? {
                push_candidate(&mut candidates, candidate);
            }
        }
    }
    record_top_k_drops(&mut lifecycle, &recall_drops);

    let mut selection = match model {
        Some(engine) => {
            let log = if lifecycle.enabled {
                Some(&mut lifecycle)
            } else {
                None
            };
            engine.correct_with_candidates_impl(
                source_text,
                candidates,
                recall_drops,
                glossary,
                recent,
                cancel,
                log,
                false,
                &[],
            )?
        }
        None => {
            let (selected, outcomes) = resolve_candidate_overlaps_with_reasons(
                source_text.chars().count(),
                candidates.clone(),
                conservative_utility,
            );
            if lifecycle.enabled {
                let selected_keys: Vec<(usize, usize, &str)> = selected
                    .iter()
                    .map(|c| (c.start, c.end, c.replacement.as_str()))
                    .collect();
                for (cand, (utility, reason)) in candidates.iter().zip(outcomes.iter()) {
                    let is_selected = selected_keys.iter().any(|&(s, e, text)| {
                        s == cand.start && e == cand.end && text == cand.replacement
                    });
                    if is_selected {
                        lifecycle.record_candidate(
                            cand,
                            "auto_correct",
                            true,
                            "selected_without_model",
                        );
                    } else if utility.map_or(false, |value| value > 0.0) {
                        lifecycle.record_candidate(
                            cand,
                            "overlap_lost",
                            false,
                            "lost_to_overlapping_candidate",
                        );
                    } else {
                        lifecycle.record_candidate(cand, "score_rejected", false, reason);
                    }
                }
            }
            let corrected_text = apply_candidate_edits(source_text, &selected);
            CandidateSelection {
                corrected_text,
                candidates,
                selected,
                review_spans: Vec::new(),
                recall_drops,
                lifecycle: Vec::new(),
            }
        }
    };
    if lifecycle.enabled {
        selection.lifecycle = std::mem::take(&mut lifecycle.events);
    }
    Ok(CorrectionTrace::from_selection(
        asr_text,
        source_text,
        selection,
    ))
}

fn build_oracle_candidate(
    text: &str,
    edit: &OracleEdit,
    typo_fixes: bool,
    glossary: Option<&Glossary>,
    recent: &[String],
    mode: OracleMode,
    model: Option<&mut crate::zh_lm::Engine>,
    lifecycle: &mut LifecycleLog,
) -> Result<Option<CorrectionCandidate>, String> {
    let chars: Vec<char> = text.chars().collect();
    if edit.start >= edit.end || edit.end > chars.len() {
        return Ok(None);
    }
    let window: String = chars[edit.start..edit.end].iter().collect();
    if window.chars().count() != edit.replacement.chars().count() {
        // Current candidate shapes are equal-length only.  The eval harness
        // reports this as edit_capability_unsupported, not a generation miss.
        return Ok(None);
    }
    if fixed_rule_replacement(&window, typo_fixes).as_deref() == Some(edit.replacement.as_str()) {
        return Ok(Some(CorrectionCandidate::new(
            edit.start,
            edit.end,
            &window,
            edit.replacement.clone(),
            CandidateSource::ExactTypo,
            10_000,
            None,
            true,
        )));
    }
    if let Some(glossary) = glossary {
        let right: String = chars[edit.end..].iter().collect();
        let unbounded = glossary.admit_oracle_term(
            &window,
            &edit.replacement,
            recent,
            &right,
            edit.start,
            edit.end,
        );
        if let Some(admitted) = unbounded {
            let generated;
            let matched = if mode == OracleMode::Generator {
                generated = glossary.generate_oracle_term(
                    &window,
                    &edit.replacement,
                    recent,
                    &right,
                    edit.start,
                    edit.end,
                );
                if generated.is_none() {
                    lifecycle.record(
                        edit.start,
                        edit.end,
                        edit.replacement.clone(),
                        CandidateSource::Glossary.as_str(),
                        "top_k_truncated",
                        false,
                        "top_k",
                    );
                    return Ok(None);
                }
                generated.expect("checked above")
            } else {
                admitted
            };
            let mut candidate = CorrectionCandidate::new(
                edit.start,
                edit.end,
                &window,
                edit.replacement.clone(),
                CandidateSource::Glossary,
                matched.score,
                Some(matched.kind),
                text_exact_homophone(&window, &edit.replacement),
            );
            candidate.canonical = glossary.is_canonical_term(&edit.replacement);
            candidate.general_vocabulary = matched.general;
            candidate.recall_rank = matched.recall_rank;
            return Ok(Some(candidate));
        }
    }
    let Some(engine) = model else {
        return Ok(None);
    };
    engine.oracle_model_candidate(
        text,
        edit.start,
        edit.end,
        &edit.replacement,
        glossary,
        recent,
        mode == OracleMode::Generator,
        lifecycle,
    )
}

fn record_top_k_drops(lifecycle: &mut LifecycleLog, drops: &[RecallDrop]) {
    if !lifecycle.enabled {
        return;
    }
    for drop in drops {
        lifecycle.record(
            drop.start,
            drop.end,
            drop.text.clone(),
            drop.source.clone(),
            "top_k_truncated",
            false,
            drop.reason.clone(),
        );
    }
}

/// Eval-only: score a frozen candidate library under a different, equal-length
/// context.  Candidate generation is deliberately skipped, so a context change
/// cannot add or remove candidates.  `blocked_spans` prevents automatic edits
/// from overwriting anchor context; those candidates remain visible in trace.
pub fn correct_with_frozen_candidates_diagnostics(
    asr_text: &str,
    source_text: &str,
    context_text: &str,
    candidates: Vec<CorrectionCandidate>,
    glossary: Option<&Glossary>,
    recent: &[String],
    model: &mut crate::zh_lm::Engine,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    round: usize,
    blocked_spans: &[(usize, usize)],
) -> Result<CorrectionTrace, String> {
    if source_text.chars().count() != context_text.chars().count() {
        return Err("context_text must have the same character length as source_text".into());
    }
    let mut lifecycle = LifecycleLog::enabled(round);
    let mut selection = model.correct_with_candidates_impl(
        context_text,
        candidates,
        Vec::new(),
        glossary,
        recent,
        cancel,
        Some(&mut lifecycle),
        true,
        blocked_spans,
    )?;
    selection.lifecycle = std::mem::take(&mut lifecycle.events);
    Ok(CorrectionTrace::from_selection_context(
        asr_text,
        source_text,
        selection,
        Some(context_text.to_string()),
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OracleMode {
    CandidateLibrary,
    Generator,
}

#[derive(Clone, Debug)]
pub(crate) struct OracleEdit {
    pub start: usize,
    pub end: usize,
    pub replacement: String,
}
