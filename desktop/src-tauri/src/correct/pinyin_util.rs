//! Pinyin relations used by glossary recall and candidate evidence.
//!
//! The near-syllable table is intentionally small. It is used only inside a
//! complete lexicon entry or when scoring an already-proposed candidate; it is
//! never a global fuzzy-pinyin expansion.

use pinyin::{Pinyin, ToPinyin};

pub(super) fn pinyin_key(chars: &[char]) -> Option<String> {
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

pub(super) fn tone_of(p: Pinyin) -> char {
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
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        prev = cur;
    }
    prev[bchars.len()]
}

/// Whether two syllables are close enough to be an ASR slip of each other,
/// e.g. `mai` → `mian` (拍卖行 → 排面行). Requires the same initial consonant,
/// same tone, and at most two letter edits.
pub(super) fn near_syllable(a: Pinyin, b: Pinyin) -> bool {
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

/// Normalize only the standard front/back nasal final pairs. The initial is
/// kept intact: this is shared by lexicon recall and the general model's
/// candidate generator, so `zhuan/zhang` must not collapse into one syllable.
fn nasal_final_key(plain: &str) -> Option<String> {
    let initial = initial_of(plain);
    let final_part = match &plain[initial.len()..] {
        "an" | "ang" => "an",
        "en" | "eng" => "en",
        "in" | "ing" => "in",
        "ian" | "iang" => "ian",
        "uan" | "uang" => "uan",
        "uen" | "ueng" => "uen",
        _ => return None,
    };
    Some(format!("{initial}{final_part}"))
}

/// Whether two tone-less syllables differ only by a front/back nasal final.
pub(crate) fn front_back_nasal_plain(a: &str, b: &str) -> bool {
    a != b && nasal_final_key(a).is_some() && nasal_final_key(a) == nasal_final_key(b)
}

/// Canonical key for the small set of near-syllable groups allowed inside a
/// complete multi-character lexicon entry. This is deliberately narrower than
/// a global fuzzy-pinyin expansion: only one syllable per term may use it, and
/// the full term must exist in the lexicon.
pub(super) fn near_group_key(plain: &str) -> String {
    let initial = initial_of(plain);
    let final_part = &plain[initial.len()..];
    let initial = match initial {
        "zh" => "z",
        "ch" => "c",
        "sh" => "s",
        "n" => "l",
        other => other,
    };
    let final_part = match final_part {
        "ang" => "an",
        "eng" => "en",
        "ing" => "in",
        "iang" => "ian",
        "uang" => "uan",
        "ueng" => "uen",
        other => other,
    };
    format!("{initial}{final_part}")
}

/// Full-term near-pinyin match, e.g. `shan` / `san`. The tone must agree; tone
/// differences are handled separately by the scorer.
pub(super) fn restricted_near_syllable(a: Pinyin, b: Pinyin) -> bool {
    let (pa, pb) = (a.plain(), b.plain());
    pa != pb && tone_of(a) == tone_of(b) && near_group_key(pa) == near_group_key(pb)
}

/// Pinyin-level relation between an unchanged span and its replacement.
#[derive(Clone, Debug, Default)]
pub(super) struct PinyinProfile {
    pub(super) changed: usize,
    pub(super) tone_diffs: usize,
    pub(super) near: usize,
    pub(super) other: usize,
}

impl PinyinProfile {
    pub(super) fn relation(&self) -> &'static str {
        if self.changed == 0 {
            "same"
        } else if self.other > 0 {
            "other"
        } else if self.near > 0 {
            "near"
        } else if self.tone_diffs > 0 {
            "same_pinyin_diff_tone"
        } else {
            "same_pinyin_same_tone"
        }
    }
}

pub(super) fn pinyin_profile(source: &str, replacement: &str) -> PinyinProfile {
    let source: Vec<char> = source.chars().collect();
    let replacement: Vec<char> = replacement.chars().collect();
    if source.len() != replacement.len() {
        return PinyinProfile {
            other: 1,
            ..PinyinProfile::default()
        };
    }
    let mut profile = PinyinProfile::default();
    for (a, b) in source.iter().zip(replacement.iter()) {
        if a == b {
            continue;
        }
        profile.changed += 1;
        match (a.to_pinyin(), b.to_pinyin()) {
            (Some(pa), Some(pb)) if pa.plain() == pb.plain() => {
                if tone_of(pa) != tone_of(pb) {
                    profile.tone_diffs += 1;
                }
            }
            (Some(pa), Some(pb)) if front_back_nasal_plain(pa.plain(), pb.plain()) => {
                if tone_of(pa) != tone_of(pb) {
                    profile.tone_diffs += 1;
                }
                profile.near += 1;
            }
            (Some(pa), Some(pb)) if restricted_near_syllable(pa, pb) => {
                profile.near += 1;
            }
            (Some(pa), Some(pb)) if near_syllable(pa, pb) => {
                profile.near += 1;
            }
            _ => profile.other += 1,
        }
    }
    profile
}

pub(super) fn same_pinyin_text(a: &str, b: &str) -> bool {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    ac.len() == bc.len()
        && ac
            .iter()
            .zip(bc.iter())
            .all(|(a, b)| match (a.to_pinyin(), b.to_pinyin()) {
                (Some(pa), Some(pb)) => pa.plain() == pb.plain(),
                _ => false,
            })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_back_nasal_pairs_cover_standard_finals() {
        for (a, b) in [
            ("zhan", "zhang"),
            ("shen", "sheng"),
            ("xin", "xing"),
            ("xian", "xiang"),
            ("guan", "guang"),
            ("wen", "weng"),
            ("zhen", "zheng"),
        ] {
            assert!(front_back_nasal_plain(a, b), "{a} / {b}");
            assert!(front_back_nasal_plain(b, a), "{b} / {a}");
        }
        assert!(!front_back_nasal_plain("zhuan", "zhang"));
        assert!(!front_back_nasal_plain("nan", "lang"));
        assert!(!front_back_nasal_plain("zhen", "zhen"));
    }

    #[test]
    fn front_back_nasal_model_relation_allows_tone_changes() {
        let zhen = '真'.to_pinyin().expect("pinyin");
        let zheng = '正'.to_pinyin().expect("pinyin");
        assert_ne!(tone_of(zhen), tone_of(zheng));
        assert!(front_back_nasal_plain(zhen.plain(), zheng.plain()));
    }

    #[test]
    fn near_group_covers_uang_and_ueng() {
        assert_eq!(near_group_key("guang"), near_group_key("guan"));
        assert_eq!(near_group_key("weng"), near_group_key("wen"));
    }
}
