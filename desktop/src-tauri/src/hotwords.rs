//! Optional hotword scenario packs.
//!
//! Term data is **not bundled or hardcoded**: each pack points at a lexicon
//! file managed like a model — listed in settings → 模型文件, downloaded on
//! demand into `<app_data_dir>/models/hotwords/`, and discovered from there
//! (or the dev checkout's `models/hotwords/`). Supported formats are
//! WoW-MS-Lexicon TSV (`pinyin<TAB>position<TAB>word`) and chinese-meme-dict
//! JSON (`entries[].t`).
//!
//! Pack terms feed only **post-decode** correction: the full downloaded term
//! list becomes an indexed [`Glossary`] for pinyin-constrained fuzzy matching
//! (same pinyin, at most two characters differ), e.g. `双之哀伤` → `霜之哀伤`.
//! They are deliberately **not** injected into Whisper's `initial_prompt`: the
//! prompt is a style/continuation hint, not a hotword list, and feeding it a
//! long run of unrelated lexicon head terms (expansion names, etc.) makes the
//! decoder mimic list style and collapse punctuation/segmentation.
//!
//! User-defined custom words are short and specifically relevant, so they do
//! additionally go into the prompt as a single natural sentence. Long audio
//! keeps whisper.cpp's normal previous-text conditioning instead of carrying
//! the prompt into every window, which would degrade sentence boundaries.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use tauri::AppHandle;

use crate::correct::Glossary;

/// Maximum total characters of custom terms appended to the initial prompt.
/// Kept short on purpose: a prompt with many listed terms biases the decoder
/// toward enumeration and hurts punctuation, so only a handful of custom words
/// should be hinted.
pub const PROMPT_TERM_CHAR_BUDGET: usize = 32;

/// Longest term considered for the initial prompt.
const MAX_PROMPT_TERM_CHARS: usize = 8;

/// Minimum number of parsed terms for a downloaded lexicon to be accepted.
pub const MIN_LEXICON_TERMS: usize = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LexiconFormat {
    WowTsv,
    MemeJson,
}

pub struct HotwordPack {
    pub id: &'static str,
    pub label: &'static str,
    pub note: &'static str,
    /// File name inside the hotwords model directory.
    pub file_name: &'static str,
    /// Remote URLs of the lexicon file (mirror fallback order).
    pub urls: &'static [&'static str],
    /// Advisory size for download progress (current upstream file size).
    pub size_hint: u64,
    /// Source format used both by download validation and runtime parsing.
    pub format: LexiconFormat,
}

const WOW_URLS: &[&str] = &[
    "https://raw.githubusercontent.com/pipabo001/WoW-MS-Lexicon/main/wow.txt",
    "https://cdn.jsdelivr.net/gh/pipabo001/WoW-MS-Lexicon@main/wow.txt",
];

const MEME_URLS: &[&str] = &[
    "https://raw.githubusercontent.com/re-skylar/chinese-meme-dict/main/data/memes.json",
    "https://cdn.jsdelivr.net/gh/re-skylar/chinese-meme-dict@main/data/memes.json",
];

pub const PACKS: &[HotwordPack] = &[
    HotwordPack {
        id: "wow",
        label: "魔兽世界热词包",
        note: "WoW-MS-Lexicon（MIT）· 转写后拼音纠错 · 约 1.6MB",
        file_name: "wow.txt",
        urls: WOW_URLS,
        size_hint: 1_673_574,
        format: LexiconFormat::WowTsv,
    },
    HotwordPack {
        id: "meme",
        label: "中文网络梗词包",
        note: "chinese-meme-dict — 作者：sky（出力）、楠（出token）— CC BY 4.0 · 转写后拼音候选纠错 · 约 2.3MB",
        file_name: "memes.json",
        urls: MEME_URLS,
        size_hint: 2_394_221,
        format: LexiconFormat::MemeJson,
    },
];

pub fn pack(id: &str) -> Option<&'static HotwordPack> {
    PACKS.iter().find(|p| p.id == id)
}

pub fn pack_for_file(file_name: &str) -> Option<&'static HotwordPack> {
    PACKS.iter().find(|p| p.file_name == file_name)
}

/// Parsed hotword data ready to feed the transcribe pipeline.
pub struct HotwordSet {
    pub prompt_terms: Vec<String>,
    pub glossary: Glossary,
}

impl HotwordSet {
    pub fn empty() -> Self {
        Self {
            prompt_terms: Vec::new(),
            glossary: Glossary::default(),
        }
    }
}

fn is_han(ch: char) -> bool {
    matches!(ch as u32, 0x4E00..=0x9FFF)
}

fn collect_terms<I, S>(terms: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for term in terms {
        let term = term.as_ref().trim();
        let len = term.chars().count();
        if len < 2 || len > 10 || !term.chars().all(is_han) {
            continue;
        }
        if seen.insert(term.to_string()) {
            out.push(term.to_string());
        }
    }
    out
}

/// Parse WoW-MS-Lexicon TSV (`pinyin<TAB>position<TAB>word`) into unique
/// Chinese terms. Non-Han and overly long entries are skipped.
pub fn parse_lexicon(text: &str) -> Vec<String> {
    collect_terms(text.lines().filter_map(|line| {
        let mut parts = line.split('\t');
        match (parts.next(), parts.next(), parts.next()) {
            (Some(_pinyin), Some(_position), Some(word)) => Some(word),
            _ => None,
        }
    }))
}

#[derive(serde::Deserialize)]
struct MemeLexicon {
    #[serde(default)]
    entries: Vec<MemeEntry>,
}

#[derive(serde::Deserialize)]
struct MemeEntry {
    #[serde(default)]
    t: String,
}

/// Parse chinese-meme-dict JSON (`entries[].t`). The file's attribution and
/// license metadata stay with the download source; only terms enter the
/// correction index.
fn parse_meme_lexicon(text: &str) -> Vec<String> {
    let Ok(doc) = serde_json::from_str::<MemeLexicon>(text) else {
        return Vec::new();
    };
    collect_terms(doc.entries.into_iter().map(|entry| entry.t))
}

/// Parse a downloaded pack using the format declared in its registry entry.
pub fn parse_pack_lexicon(pack: &HotwordPack, text: &str) -> Vec<String> {
    match pack.format {
        LexiconFormat::WowTsv => parse_lexicon(text),
        LexiconFormat::MemeJson => parse_meme_lexicon(text),
    }
}

/// Parse an explicitly supplied eval lexicon. JSON is tried when the content
/// looks like a JSON object; otherwise the existing WoW TSV parser is used.
pub fn parse_lexicon_auto(text: &str) -> Vec<String> {
    if text.trim_start().starts_with('{') {
        let terms = parse_meme_lexicon(text);
        if !terms.is_empty() {
            return terms;
        }
    }
    parse_lexicon(text)
}

/// Add `term` to the prompt list if it fits within the character budget.
fn push_prompt_term(out: &mut Vec<String>, used: &mut usize, term: &str) -> bool {
    if out.iter().any(|t| t == term) {
        return false;
    }
    let len = term.chars().count();
    if len == 0 || len > MAX_PROMPT_TERM_CHARS {
        return false;
    }
    let sep = usize::from(!out.is_empty());
    if *used + sep + len > PROMPT_TERM_CHAR_BUDGET {
        return false;
    }
    out.push(term.to_string());
    *used += sep + len;
    true
}

/// Build Whisper's initial prompt: the base sentence extended with a natural
/// clause mentioning the custom terms (no instructions), capped at
/// `PROMPT_TERM_CHAR_BUDGET` characters.
pub fn build_initial_prompt(base: &str, terms: &[String]) -> String {
    let base = base.trim();
    let mut listed = String::new();
    let mut used = 0usize;
    for term in terms {
        let len = term.chars().count();
        let sep = usize::from(!listed.is_empty());
        if used + sep + len > PROMPT_TERM_CHAR_BUDGET {
            continue;
        }
        if sep == 1 {
            listed.push('、');
        }
        listed.push_str(term);
        used += sep + len;
    }
    if listed.is_empty() {
        return base.to_string();
    }
    let base = base.trim_end_matches(['。', '.', '，', ',', ' ']);
    if base.is_empty() {
        format!("可能会提到{listed}等词语。")
    } else {
        format!("{base}，可能会提到{listed}等词语。")
    }
}

#[derive(PartialEq, Eq)]
struct CacheKey {
    ids: Vec<String>,
    custom: Vec<String>,
    files: Vec<(PathBuf, u64, u64)>,
}

static CACHE: Mutex<Option<(CacheKey, Arc<HotwordSet>)>> = Mutex::new(None);

fn file_stamp(path: &PathBuf) -> Option<(u64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    Some((meta.len(), mtime))
}

/// Resolve enabled pack ids plus user-defined custom words into prompt terms
/// and a fuzzy glossary. Pack terms only contribute when their lexicon has been
/// downloaded; custom words always apply. The parsed pack glossary is cached
/// keyed by file path/size/mtime and the custom word list.
pub fn resolve(app: &AppHandle, ids: &[String], custom: &[String]) -> Arc<HotwordSet> {
    let mut active: Vec<(&'static HotwordPack, PathBuf)> = Vec::new();
    let mut files: Vec<(PathBuf, u64, u64)> = Vec::new();
    for id in ids {
        let Some(pack) = pack(id) else { continue };
        let Some(path) = crate::models::find_hotword(app, pack.file_name) else {
            continue;
        };
        let Some((len, mtime)) = file_stamp(&path) else {
            continue;
        };
        files.push((path.clone(), len, mtime));
        active.push((pack, path));
    }
    let key = CacheKey {
        ids: ids.to_vec(),
        custom: custom.to_vec(),
        files,
    };
    if let Ok(guard) = CACHE.lock() {
        if let Some((cached_key, set)) = guard.as_ref() {
            if *cached_key == key {
                return set.clone();
            }
        }
    }

    if active.is_empty() && custom.is_empty() {
        let set = Arc::new(HotwordSet::empty());
        if let Ok(mut guard) = CACHE.lock() {
            *guard = Some((key, set.clone()));
        }
        return set;
    }

    let mut pack_terms: Vec<String> = Vec::new();
    let mut general_terms: Vec<String> = Vec::new();
    for (pack, path) in &active {
        if let Ok(text) = std::fs::read_to_string(path) {
            let terms = parse_pack_lexicon(pack, &text);
            match pack.format {
                LexiconFormat::WowTsv => pack_terms.extend(terms),
                LexiconFormat::MemeJson => general_terms.extend(terms),
            }
        }
    }
    let set = Arc::new(build_set(custom, pack_terms, general_terms));
    if let Ok(mut guard) = CACHE.lock() {
        *guard = Some((key, set.clone()));
    }
    set
}

/// Assemble prompt terms (custom words only) and the post-decode glossary
/// (full pack lexicons plus custom words).
fn build_set(
    custom: &[String],
    pack_terms: Vec<String>,
    general_terms: Vec<String>,
) -> HotwordSet {
    let mut prompt_terms = Vec::new();
    let mut prompt_used = 0usize;
    for term in custom {
        push_prompt_term(&mut prompt_terms, &mut prompt_used, term);
    }
    HotwordSet {
        prompt_terms,
        glossary: Glossary::new_mixed_with_general(pack_terms, general_terms, custom),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_only_lists_terms_within_budget() {
        let terms: Vec<String> = ["霜之哀伤", "灰烬使者", "埃辛诺斯战刃", "纳斯利亚堡"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let prompt = build_initial_prompt("以下是一段中文普通话语音。", &terms);
        assert_eq!(
            prompt,
            "以下是一段中文普通话语音，可能会提到霜之哀伤、灰烬使者、埃辛诺斯战刃、纳斯利亚堡等词语。"
        );
        assert!(!prompt.contains("请") && !prompt.contains("正确"));
        let listed: String = ["霜之哀伤", "灰烬使者", "埃辛诺斯战刃", "纳斯利亚堡"]
            .join("、");
        assert!(listed.chars().count() <= PROMPT_TERM_CHAR_BUDGET);
    }

    #[test]
    fn pack_lexicon_feeds_glossary_but_not_prompt() {
        let lex = "moshoushijie\t1\t魔兽世界\n\
                   shuangzhiaishang\t1\t霜之哀伤\n";
        let custom = vec!["纳斯利亚堡".to_string()];
        let set = build_set(&custom, parse_lexicon(lex), Vec::new());
        // Pack terms must never enter Whisper's prompt.
        assert_eq!(set.prompt_terms, vec!["纳斯利亚堡".to_string()]);
        // They still participate in post-decode fuzzy correction.
        assert_eq!(
            set.glossary.match_window("双之哀伤"),
            Some("霜之哀伤")
        );
    }

    #[test]
    fn common_three_char_pack_term_gets_near_pinyin_correction() {
        let lex = "paimaihang\t1\t拍卖行\n\
                   deluyi\t1\t德鲁伊\n";
        let set = build_set(&[], parse_lexicon(lex), Vec::new());
        // Common 3-char word: 排面行 → 拍卖行 via mian/mai near-pinyin.
        assert_eq!(
            crate::correct::correct_zh("去排面行看看", false, Some(&set.glossary)),
            "去拍卖行看看"
        );
        // Rare 3-char proper noun stays out of the relaxed index.
        assert_eq!(
            crate::correct::correct_zh("德鲁依来了", false, Some(&set.glossary)),
            "德鲁依来了"
        );
    }

    #[test]
    fn empty_terms_leave_base_prompt_unchanged() {
        assert_eq!(
            build_initial_prompt("以下是一段中文普通话语音。", &[]),
            "以下是一段中文普通话语音。"
        );
        assert!(HotwordSet::empty().prompt_terms.is_empty());
    }

    #[test]
    fn unknown_pack_ids_are_ignored() {
        assert!(pack("wow").is_some());
        assert!(pack("meme").is_some());
        assert!(pack("nope").is_none());
    }

    #[test]
    fn parses_lexicon_tsv() {
        let sample = "shuangzhiaishang\t1\t霜之哀伤\n\
                      huijinshizhe\t1\t灰烬使者\n\
                      huijinshizhe\t1\t灰烬使者\n\
                      abc\t1\tHello\n\
                      x\t1\t单\n\
                      no_tabs_here\n\
                      pinyin\t2\t太长的术语超过十个字真的不应该被收录进来\n";
        assert_eq!(
            parse_lexicon(sample),
            vec!["霜之哀伤".to_string(), "灰烬使者".to_string()]
        );
    }

    #[test]
    fn parses_meme_json_lexicon() {
        let sample = r#"{
            "schema": 1,
            "license": "CC-BY-4.0",
            "entries": [
                {"t": "一人我饮酒醉", "m": "ignored"},
                {"t": "一整"},
                {"t": "(=_=)"},
                {"t": "单"},
                {"t": "一人我饮酒醉"}
            ]
        }"#;
        let expected = vec!["一人我饮酒醉".to_string(), "一整".to_string()];
        assert_eq!(parse_meme_lexicon(sample), expected);
        assert_eq!(parse_lexicon_auto(sample), expected);
        let meme = pack("meme").expect("meme pack registered");
        assert_eq!(parse_pack_lexicon(meme, sample), expected);
    }

    #[test]
    fn general_pack_terms_are_marked_for_contextual_scoring() {
        let set = build_set(&[], Vec::new(), vec!["显眼包".to_string()]);
        let candidate = set
            .glossary
            .match_window_model_candidates("鲜艳包", &[], "")
            .into_iter()
            .find(|m| m.term == "显眼包")
            .expect("general pack candidate");
        assert!(candidate.general);

        let proper = Glossary::new_mixed(vec!["显眼包".to_string()], Vec::<String>::new());
        assert!(proper
            .match_window_model_candidates("鲜艳包", &[], "")
            .is_empty());
        let candidate = proper
            .match_window_model_candidates("显眼饱", &[], "")
            .into_iter()
            .find(|m| m.term == "显眼包")
            .expect("proper pack candidate");
        assert!(!candidate.general);
    }

    #[test]
    fn prompt_terms_are_deduplicated_and_budgeted() {
        let mut out = Vec::new();
        let mut used = 0usize;
        assert!(push_prompt_term(&mut out, &mut used, "霜之哀伤"));
        assert!(push_prompt_term(&mut out, &mut used, "灰烬使者"));
        assert!(!push_prompt_term(&mut out, &mut used, "霜之哀伤"));
        assert_eq!(out, vec!["霜之哀伤".to_string(), "灰烬使者".to_string()]);
        let mut many = Vec::new();
        let mut used = 0usize;
        for i in 0..30 {
            let term = format!("测试术语{:04}", i);
            push_prompt_term(&mut many, &mut used, &term);
        }
        assert!(used <= PROMPT_TERM_CHAR_BUDGET);
    }
}
