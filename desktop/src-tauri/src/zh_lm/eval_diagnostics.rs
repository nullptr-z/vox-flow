//! Eval-only model-candidate scoring and oracle construction.
//!
//! The production generator and selector stay in the parent module.  These
//! helpers reproduce the generator mask schedule for frozen candidates and
//! build oracle candidates under written admission rules.

use super::*;

impl Engine {
    /// Recompute one-character model-candidate gains with the same PASSES
    /// schedule as `propose_chunk`.  The candidate set stays frozen; only its
    /// contextual score is recomputed.
    pub(super) fn rescore_model_candidates(
        &mut self,
        text: &str,
        candidates: &mut [CorrectionCandidate],
        glossary: Option<&Glossary>,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), String> {
        // Production generates model candidates one chunk at a time.  PASSES is
        // assigned within each chunk's own maskable-character sequence, so
        // rescoring the whole sentence would change both the mask schedule and
        // the context for long/multi-sentence inputs.
        for (chunk_start, chunk_end) in chunk_ranges(text) {
            let chunk = &text[chunk_start..chunk_end];
            let base = text[..chunk_start].chars().count();
            let chunk_chars = chunk.chars().count();
            let mut local: Vec<CorrectionCandidate> = candidates
                .iter()
                .filter(|cand| {
                    cand.source == CandidateSource::Model
                        && cand.start + 1 == cand.end
                        && cand.start >= base
                        && cand.end <= base + chunk_chars
                })
                .cloned()
                .map(|mut cand| {
                    cand.start -= base;
                    cand.end -= base;
                    cand
                })
                .collect();
            if local.is_empty() {
                continue;
            }
            self.rescore_model_candidates_in_chunk(chunk, &mut local, glossary, cancel)?;
            for cand in candidates.iter_mut() {
                if cand.source != CandidateSource::Model || cand.start + 1 != cand.end {
                    continue;
                }
                if let Some(rescored) = local.iter().find(|item| {
                    item.start + base == cand.start
                        && item.end + base == cand.end
                        && item.replacement == cand.replacement
                }) {
                    cand.model_gain = rescored.model_gain;
                }
            }
        }
        Ok(())
    }

    fn rescore_model_candidates_in_chunk(
        &mut self,
        text: &str,
        candidates: &mut [CorrectionCandidate],
        glossary: Option<&Glossary>,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), String> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        for cand in candidates.iter_mut() {
            if cand.source == CandidateSource::Model && cand.start + 1 == cand.end {
                cand.model_gain = 0.0;
            }
        }
        let protected = glossary
            .map(|g| g.protected_chars(text))
            .unwrap_or_else(|| vec![false; n]);
        let mut ids: Vec<i64> = vec![self.cls_id];
        let mut seq_of_char: Vec<Option<usize>> = vec![None; n];
        for (ci, &ch) in chars.iter().enumerate() {
            if ch.is_whitespace() {
                continue;
            }
            let id = self.token_id_for(ch);
            seq_of_char[ci] = Some(ids.len());
            ids.push(id);
        }
        ids.push(self.sep_id);
        let mut maskable: Vec<usize> = Vec::new();
        for ci in (0..n).rev() {
            let ch = chars[ci];
            if !is_han(ch) || protected[ci] {
                continue;
            }
            let Some(sp) = seq_of_char[ci] else {
                continue;
            };
            let id = self.token_id_for(ch);
            if id == self.unk_id || ids[sp] != id || !self.has_alternative(ch) {
                continue;
            }
            maskable.push(ci);
        }
        let pass_at: std::collections::HashMap<usize, usize> = maskable
            .iter()
            .enumerate()
            .map(|(ordinal, &ci)| (ci, ordinal % PASSES))
            .collect();
        let candidate_passes: Vec<Option<usize>> = candidates
            .iter()
            .map(|cand| {
                if cand.source == CandidateSource::Model
                    && cand.start + 1 == cand.end
                    && cand.end <= n
                {
                    pass_at.get(&cand.start).copied()
                } else {
                    None
                }
            })
            .collect();
        let needed_passes: std::collections::BTreeSet<usize> = candidate_passes
            .iter()
            .filter_map(|pass| *pass)
            .collect();
        for pass in needed_passes {
            let selected: Vec<usize> = maskable
                .iter()
                .enumerate()
                .filter(|(ordinal, _)| ordinal % PASSES == pass)
                .map(|(_, &ci)| ci)
                .collect();
            if selected.is_empty() {
                continue;
            }
            let mut masked_ids = ids.clone();
            let mut seq_positions = Vec::with_capacity(selected.len());
            for &ci in &selected {
                let sp = seq_of_char[ci].ok_or("对齐失败")?;
                masked_ids[sp] = self.mask_id;
                seq_positions.push(sp);
            }
            if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let (_, vocab, logits) = self.forward(&masked_ids)?;
            for (cand, candidate_pass) in candidates.iter_mut().zip(candidate_passes.iter()) {
                if *candidate_pass != Some(pass) {
                    continue;
                }
                let ci = cand.start;
                let orig = chars[ci];
                let replacement: Vec<char> = cand.replacement.chars().collect();
                if replacement.len() != 1 {
                    continue;
                }
                let (Some(&orig_id), Some(&cand_id)) = (
                    self.char_ids.get(&orig),
                    self.char_ids.get(&replacement[0]),
                ) else {
                    continue;
                };
                let Some(position) = selected.iter().position(|&item| item == ci) else {
                    continue;
                };
                let sp = seq_positions[position];
                let row = &logits[sp * vocab..(sp + 1) * vocab];
                cand.model_gain = row[cand_id as usize] - row[orig_id as usize];
            }
        }
        Ok(())
    }

    /// Same support/margin rules used by the generic model generator.  Kept as a
    /// helper so oracle construction uses a written rule rather than per-case
    /// tuning.
    fn model_candidate_plan(
        chars: &[char],
        ci: usize,
        cand: char,
        gain: f32,
        recent: &[String],
    ) -> (bool, i32, f32, bool, &'static str) {
        let orig = chars[ci];
        let orig_support = word_support(chars, ci, orig);
        let cand_support = word_support(chars, ci, cand);
        let (_, name_like) = Self::name_context(chars, ci);
    let (accept, prior, reason) = match (&orig_support, &cand_support) {
        (None, Some((cf, word))) => {
            let min_gain = if name_like {
                MARGIN_NAME_COMMON_WORD
            } else {
                MARGIN_NEW_WORD
            };
            let nominal = !name_like || is_nominal_word(word);
            (
                *cf >= MIN_NEW_WORD_FREQ && nominal && gain >= min_gain,
                1,
                "model_support_or_margin_rejected",
            )
        }
        (Some((of, _)), Some((cf, _))) => (
            gain >= MARGIN_REAL_WORD
                && *cf as f64 >= *of as f64 * REAL_WORD_FREQ_RATIO
                && *of <= MAX_REAL_WORD_ORIGINAL_FREQ,
            2,
            "real_word_margin_rejected",
        ),
        (Some(_), None) => (false, 0, "candidate_word_unsupported"),
        (None, None) => {
            let pos_conflict = prepositional_before_verb(chars, ci);
            let recent_completion = completes_recent_term(chars, ci, cand, recent);
            let threshold = if !name_like && (pos_conflict || recent_completion) {
                MARGIN_UNSUPPORTED_CONTEXT
            } else {
                MARGIN_UNSUPPORTED
            };
            (
                gain >= threshold,
                3,
                "unsupported_context_margin_rejected",
            )
        }
    };
    let context_supported = !name_like
        && (prepositional_before_verb(chars, ci)
            || completes_recent_term(chars, ci, cand, recent));
    let threshold = if context_supported {
        MARGIN_UNSUPPORTED_CONTEXT
    } else {
        match prior {
            1 => 4.0,
            2 => 4.0,
            _ => 12.0,
        }
    };
        (accept, prior, threshold, context_supported, reason)
    }

/// Eval-only: score candidate models even when production would have skipped
/// them because they came from the generic generator.
pub(crate) fn score_oracle_candidates(
    &mut self,
    text: &str,
    candidates: &mut [CorrectionCandidate],
    glossary: Option<&Glossary>,
) -> Result<(), String> {
    self.score_candidates(text, candidates, glossary, None, true)
}

/// Eval-only: construct a generic-model oracle candidate.  In generation-oracle
/// mode it must pass the same support/margin and proper-name gates as a model
/// proposal.  In candidate-library mode those generation gates are bypassed,
/// but the candidate still has to be a one-character exact homophone and must
/// still pass the production selection threshold later.
pub(crate) fn oracle_model_candidate(
    &mut self,
    text: &str,
    start: usize,
    end: usize,
    replacement: &str,
    glossary: Option<&Glossary>,
    recent: &[String],
    generation_oracle: bool,
    lifecycle: &mut LifecycleLog,
) -> Result<Option<CorrectionCandidate>, String> {
    let chars: Vec<char> = text.chars().collect();
    let replacement_chars: Vec<char> = replacement.chars().collect();
    if start + 1 != end
        || end > chars.len()
        || replacement_chars.len() != 1
        || !crate::correct::text_exact_homophone(
            &chars[start..end].iter().collect::<String>(),
            replacement,
        )
    {
        return Ok(None);
    }
    let orig = chars[start];
    let cand_char = replacement_chars[0];
    let protected = glossary
        .map(|g| g.protected_chars(text))
        .unwrap_or_else(|| vec![false; chars.len()]);
    if protected.get(start).copied().unwrap_or(false) {
        lifecycle.record(
            start,
            end,
            replacement,
            CandidateSource::Model.as_str(),
            "admission_rejected",
            false,
            "exact_glossary_term_protected",
        );
        return Ok(None);
    }
    let (hard_proper, _) = Self::name_context(&chars, start);
    if hard_proper {
        lifecycle.record(
            start,
            end,
            replacement,
            CandidateSource::Model.as_str(),
            "admission_rejected",
            false,
            "proper_name_protection",
        );
        return Ok(None);
    }
    let mut candidate = CorrectionCandidate::new(
        start,
        end,
        &orig.to_string(),
        replacement.to_string(),
        CandidateSource::Model,
        1,
        None,
        true,
    );
    self.score_oracle_candidates(text, std::slice::from_mut(&mut candidate), glossary)?;
    let (accept, prior, threshold, context_supported, reason) =
        Self::model_candidate_plan(&chars, start, cand_char, candidate.model_gain, recent);
    candidate.prior_score = prior;
    candidate.decision_threshold = threshold;
    candidate.context_supported = context_supported;
    if generation_oracle && !accept {
        lifecycle.record(
            start,
            end,
            replacement,
            CandidateSource::Model.as_str(),
            "not_generated",
            false,
            reason,
        );
        return Ok(None);
    }
    Ok(Some(candidate))
}

}
