//! Candidate evidence, product decisions, and correction-trace construction.
//!
//! Recall, selection, and ambiguity handling stay separate: candidates are
//! proposed first, scored second, and only then either applied automatically or
//! exposed as `needs_review` while the displayed text keeps the original.

use serde::Serialize;

use super::CorrectionCandidate;

/// One candidate that was recallable but did not survive the per-window
/// Top-K cut. Kept in the trace so a lexicon hit can be distinguished from a
/// ranking/truncation miss.
#[derive(Clone, Debug, Serialize)]
pub struct RecallDrop {
    pub window: String,
    pub text: String,
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub prior_score: i32,
    /// Character span in `source_text`, when produced by a traced generator.
    #[serde(default)]
    pub start: usize,
    #[serde(default)]
    pub end: usize,
    /// Rank before truncation (1-based).
    pub recall_rank: usize,
    pub reason: String,
}

/// Calibrated-by-scale evidence components. `total` is the net utility of
/// applying this candidate relative to the unchanged original, whose utility
/// is fixed at 0. It is not a comparison between two independent absolute
/// quality scores. The parts are retained for debugging and threshold
/// calibration. `model_gain` itself is a raw logit difference, not a
/// probability or confidence.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ScoreEvidence {
    pub context: f64,
    pub collocation: f64,
    pub tone_penalty: f64,
    pub near_penalty: f64,
    /// Penalty only for multi-character candidates assembled from smaller
    /// pieces. A complete lexicon/rule entry pays no length surcharge.
    pub edit_penalty: f64,
    pub proper_penalty: f64,
    pub total: f64,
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
    pub pinyin_relation: String,
    pub tone_diff_count: usize,
    pub near_count: usize,
    pub changed_count: usize,
    pub canonical: bool,
    pub general_vocabulary: bool,
    pub prior_score: i32,
    pub model_gain: f32,
    pub context_supported: bool,
    pub recall_rank: usize,
    /// Minimum utility required for automatic application.  Keeping it in the
    /// eval trace lets a frozen-candidate rerun preserve the original decision
    /// boundary instead of silently resetting it to zero.
    pub decision_threshold: f32,
    pub evidence: ScoreEvidence,
    pub selected: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionKind {
    AutoCorrect,
    KeepOriginal,
    NeedsReview,
}

/// The product-facing decision for one candidate span. `needs_review` always
/// keeps the original text; candidates are suggestions for a human, not an
/// automatic edit.
#[derive(Clone, Debug, Serialize)]
pub struct CorrectionDecision {
    pub decision: DecisionKind,
    pub start: usize,
    pub end: usize,
    /// Range in `corrected_text` (which may differ in length from
    /// `source_text` after earlier automatic edits). The original text is
    /// unchanged inside a needs_review range.
    pub display_start: usize,
    pub display_end: usize,
    pub original: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    pub reason: String,
    pub candidates: Vec<TraceCandidate>,
}

/// All candidates proposed for one source span, and the one selected (if any).
#[derive(Clone, Debug, Serialize)]
pub struct CorrectionGroup {
    pub start: usize,
    pub end: usize,
    pub original: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected: Option<String>,
    pub decision: DecisionKind,
    pub reason: String,
    pub candidates: Vec<TraceCandidate>,
}

/// One read-only candidate-lifecycle event for evaluation diagnostics.
///
/// It is only collected in explicit diagnostics mode.  Normal UI traces keep
/// their existing compact shape and must not grow by logging every rejected
/// model candidate.
#[derive(Clone, Debug, Serialize)]
pub struct CandidateEvent {
    pub round: usize,
    pub start: usize,
    pub end: usize,
    pub replacement: String,
    pub candidate_source: String,
    /// One of `not_generated`, `admission_rejected`, `top_k_truncated`,
    /// `score_rejected`, `overlap_lost`, `selected_demoted_review`,
    /// `auto_correct`.
    pub stage: String,
    pub accepted: bool,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_gain: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<ScoreEvidence>,
}

impl CandidateEvent {
    pub fn new(
        round: usize,
        start: usize,
        end: usize,
        replacement: impl Into<String>,
        candidate_source: impl Into<String>,
        stage: impl Into<String>,
        accepted: bool,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            round,
            start,
            end,
            replacement: replacement.into(),
            candidate_source: candidate_source.into(),
            stage: stage.into(),
            accepted,
            reason: reason.into(),
            model_gain: None,
            evidence: None,
        }
    }

    pub fn with_evidence(mut self, model_gain: f32, evidence: ScoreEvidence) -> Self {
        self.model_gain = Some(model_gain);
        self.evidence = Some(evidence);
        self
    }
}

/// Diagnostic-only sink.  Cloning is intentionally avoided: normal correction
/// paths hold a disabled sink and never serialize candidate rejection noise.
#[derive(Default)]
pub(crate) struct LifecycleLog {
    pub enabled: bool,
    pub round: usize,
    pub events: Vec<CandidateEvent>,
}

impl LifecycleLog {
    pub fn enabled(round: usize) -> Self {
        Self {
            enabled: true,
            round,
            events: Vec::new(),
        }
    }

    pub fn push(&mut self, event: CandidateEvent) {
        if self.enabled {
            self.events.push(event);
        }
    }

    pub fn record(
        &mut self,
        start: usize,
        end: usize,
        replacement: impl Into<String>,
        candidate_source: impl Into<String>,
        stage: impl Into<String>,
        accepted: bool,
        reason: impl Into<String>,
    ) {
        let event = CandidateEvent::new(
            self.round,
            start,
            end,
            replacement,
            candidate_source,
            stage,
            accepted,
            reason,
        );
        self.push(event);
    }

    pub fn record_candidate(
        &mut self,
        candidate: &CorrectionCandidate,
        stage: &str,
        accepted: bool,
        reason: &str,
    ) {
        if !self.enabled {
            return;
        }
        let event = CandidateEvent::new(
            self.round,
            candidate.start,
            candidate.end,
            candidate.replacement.clone(),
            candidate.source.as_str(),
            stage,
            accepted,
            reason,
        )
        .with_evidence(candidate.model_gain, candidate.evidence.clone());
        self.events.push(event);
    }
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
    pub decisions: Vec<CorrectionDecision>,
    /// Lexicon candidates that were recallable but lost the per-window Top-K
    /// cut. This keeps recall and ranking failures distinguishable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recall_drops: Vec<RecallDrop>,
    /// Full lifecycle events, present only for an explicit diagnostics run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lifecycle: Vec<CandidateEvent>,
    /// Context used for scoring when an eval-only frozen-candidate experiment
    /// deliberately differs from `source_text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_text: Option<String>,
}

impl CorrectionTrace {
    pub fn needs_review(&self) -> bool {
        self.decisions
            .iter()
            .any(|d| d.decision == DecisionKind::NeedsReview)
    }
}

/// Internal hand-off from the selection stage to trace construction.
#[derive(Clone, Debug)]
pub(crate) struct CandidateSelection {
    pub corrected_text: String,
    pub candidates: Vec<CorrectionCandidate>,
    pub selected: Vec<CorrectionCandidate>,
    /// Spans whose selected candidate was demoted to needs_review.
    pub review_spans: Vec<(usize, usize)>,
    pub recall_drops: Vec<RecallDrop>,
    pub lifecycle: Vec<CandidateEvent>,
}

impl CorrectionTrace {
    pub(crate) fn from_selection(
        asr_text: &str,
        source_text: &str,
        selection: CandidateSelection,
    ) -> Self {
        Self::from_selection_context(asr_text, source_text, selection, None)
    }

    pub(crate) fn from_selection_context(
        asr_text: &str,
        source_text: &str,
        selection: CandidateSelection,
        context_text: Option<String>,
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
                s.start == cand.start && s.end == cand.end && s.replacement == cand.replacement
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
                        decision: DecisionKind::KeepOriginal,
                        reason: String::new(),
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
                pinyin_relation: cand.pinyin_relation,
                tone_diff_count: cand.tone_diff_count,
                near_count: cand.near_count,
                changed_count: cand.changed_count,
                canonical: cand.canonical,
                general_vocabulary: cand.general_vocabulary,
                prior_score: cand.prior_score,
                model_gain: cand.model_gain,
                context_supported: cand.context_supported,
                recall_rank: cand.recall_rank,
                decision_threshold: cand.decision_threshold,
                evidence: cand.evidence,
                selected: is_selected,
            });
        }
        groups.retain(|g| !g.candidates.is_empty());
        groups.sort_by_key(|g| (g.start, g.end));
        for group in &mut groups {
            group.candidates.sort_by_key(|c| !c.selected);
            let in_review = selection
                .review_spans
                .iter()
                .any(|&(start, end)| start == group.start && end == group.end);
            group.decision = if group.selected.is_some() {
                DecisionKind::AutoCorrect
            } else if in_review {
                DecisionKind::NeedsReview
            } else {
                DecisionKind::KeepOriginal
            };
            group.reason = match group.decision {
                DecisionKind::AutoCorrect => "best_candidate_clearly_beats_original",
                DecisionKind::NeedsReview => "original_and_candidate_both_have_evidence",
                DecisionKind::KeepOriginal => "no_candidate_cleared_decision_threshold",
            }
            .to_string();
        }
        let decisions = groups
            .iter()
            .map(|group| {
                let map_offset = |offset: usize| -> usize {
                    let mut mapped = offset as isize;
                    for edit in groups
                        .iter()
                        .filter(|g| g.decision == DecisionKind::AutoCorrect && g.end <= offset)
                    {
                        let old_len = edit.end.saturating_sub(edit.start) as isize;
                        let new_len = edit
                            .selected
                            .as_ref()
                            .map(|s| s.chars().count() as isize)
                            .unwrap_or(old_len);
                        mapped += new_len - old_len;
                    }
                    mapped.max(0) as usize
                };
                CorrectionDecision {
                    decision: group.decision,
                    start: group.start,
                    end: group.end,
                    display_start: map_offset(group.start),
                    display_end: map_offset(group.end),
                    original: group.original.clone(),
                    selected: group.selected.clone(),
                    reason: group.reason.clone(),
                    candidates: group.candidates.clone(),
                }
            })
            .collect();
        Self {
            asr_text: asr_text.to_string(),
            source_text: source_text.to_string(),
            corrected_text: selection.corrected_text,
            groups,
            decisions,
            recall_drops: selection.recall_drops,
            lifecycle: selection.lifecycle,
            context_text,
        }
    }
}
