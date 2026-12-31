//! Front/back nasal candidates for the general contextual model.
//!
//! This relation is intentionally separate from exact homophones and from the
//! test-only broad near-pinyin expansion. Only standard final pairs are
//! admitted, with the initial kept intact (`guan/guang` yes, `zhuan/zhang` no).
//! Tones may differ because ASR often changes both final and tone.

use std::collections::HashMap;

use pinyin::ToPinyin;

use crate::correct::front_back_nasal_plain;

/// Front/back nasal groups are smaller and noisier than exact homophones;
/// keep a wider shortlist so the correct syllable is not cut before the
/// context-aware acceptance rules see it.
pub(super) const NASAL_CANDIDATES_PER_POS: usize = 256;
/// Word-supported swaps use the ordinary new-word margin plus this floor;
/// isolated swaps use the normal unsupported-word margin.
pub(super) const MARGIN_NEAR_NASAL: f32 = 4.0;
pub(super) const MARGIN_NEAR_NASAL_UNSUPPORTED: f32 = 7.5;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CandidateScope {
    Exact,
    Nasal,
    #[cfg(test)]
    BroadNear,
}

/// Build tone-less pinyin -> front/back-nasal characters once at model load.
pub(super) fn build_near_keys(
    exact_groups: &HashMap<String, Vec<(char, i64)>>,
) -> HashMap<String, Vec<(char, i64)>> {
    let mut out: HashMap<String, Vec<(char, i64)>> = HashMap::new();
    for a in exact_groups.keys() {
        for b in exact_groups.keys() {
            if front_back_nasal_plain(a, b) {
                if let Some(group) = exact_groups.get(b) {
                    out.entry(a.clone())
                        .or_default()
                        .extend(group.iter().copied());
                }
            }
        }
    }
    out
}

/// Whether two different characters form a standard front/back nasal pair.
pub(super) fn is_pair(orig: char, candidate: char) -> bool {
    match (orig.to_pinyin(), candidate.to_pinyin()) {
        (Some(a), Some(b)) => front_back_nasal_plain(a.plain(), b.plain()),
        _ => false,
    }
}
