//! Weighted interval selection and application of candidate edits.

use super::*;

/// Weighted interval scheduling over candidate character spans. The closure
/// returns the utility of applying a candidate, or `None` to reject it. Ties
/// keep the original text.
pub fn resolve_candidate_overlaps(
    text_len: usize,
    candidates: Vec<CorrectionCandidate>,
    utility: impl Fn(&CorrectionCandidate) -> Option<f64>,
) -> Vec<CorrectionCandidate> {
    resolve_candidate_overlaps_with_reasons(text_len, candidates, |cand| {
        (utility(cand), "utility_rejected")
    })
    .0
}

/// Variant used by explicit lifecycle diagnostics.  The closure returns the
/// production utility plus a stable rejection reason; it is still invoked once
/// per candidate, so adding diagnostics cannot change the DP result.
pub(crate) fn resolve_candidate_overlaps_with_reasons(
    text_len: usize,
    candidates: Vec<CorrectionCandidate>,
    utility: impl Fn(&CorrectionCandidate) -> (Option<f64>, &'static str),
) -> (Vec<CorrectionCandidate>, Vec<(Option<f64>, &'static str)>) {
    let n = text_len;
    let outcomes: Vec<(Option<f64>, &'static str)> = candidates.iter().map(&utility).collect();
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
            let Some(value) = outcomes[idx].0 else {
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
    (selected, outcomes)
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
        conservative_utility(cand).0
    })
}

pub(super) fn conservative_utility(cand: &CorrectionCandidate) -> (Option<f64>, &'static str) {
    match cand.source {
        CandidateSource::ExactTypo => (Some(10_000.0 + cand.prior_score as f64), "score_passed"),
        CandidateSource::Glossary
            if !cand.general_vocabulary
                && cand.exact_pinyin
                && cand.kind != Some(MatchKind::CommonRelaxed) =>
        {
            (Some(cand.prior_score as f64), "score_passed")
        }
        CandidateSource::Glossary => (None, "conservative_glossary_gate"),
        CandidateSource::Model => (None, "model_disabled"),
    }
}
