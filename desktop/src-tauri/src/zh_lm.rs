//! Context-aware Chinese homophone correction using a small local masked
//! language model (chinese-roberta-wwm-ext, int8 ONNX, ~103MB).
//!
//! The deterministic rules in [`crate::correct`] only fix a handful of fixed
//! typos and glossary terms. This stage handles the rest: each Chinese
//! character is masked in turn and the model predicts the most probable
//! character given the whole sentence. A replacement is applied only when
//!   * the candidate has the same pinyin as the original (or a near syllable
//!     like 频/屏, which additionally requires dictionary-word support),
//!   * it forms a known jieba dictionary word with its neighbours when either
//!     side is a word, and
//!   * the contextual logit gain clears a conservative margin (real-word
//!     swaps also need the candidate word to be much more frequent than the
//!     original).
//!
//! The model can therefore never rewrite the sentence or invent content, only
//! swap homophones. It runs as a local post-processing stage; the model is
//! downloaded on demand into `<app_data_dir>/models/zh-lm/` (or the dev
//! checkout's `models/zh-lm/`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use jieba_rs::Jieba;
use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;
use pinyin::{Pinyin, ToPinyin};

mod eval_diagnostics;
mod nasal;

use crate::correct::{
    apply_candidate_edits, original_evidence, resolve_candidate_overlaps_with_reasons,
    CandidateSelection, CandidateSource, CorrectionCandidate, Glossary, LifecycleLog, MatchKind,
    RecallDrop, REVIEW_RUNNER_UP_MARGIN,
};

use nasal::{
    CandidateScope, MARGIN_NEAR_NASAL, MARGIN_NEAR_NASAL_UNSUPPORTED, NASAL_CANDIDATES_PER_POS,
};

pub const MODEL_FILE: &str = "model_int8.onnx";
pub const VOCAB_FILE: &str = "vocab.txt";
pub const MODEL_FILES: &[&str] = &[MODEL_FILE, VOCAB_FILE];

/// Maximum sentence-piece length fed to one forward pass.
const MAX_CHUNK_CHARS: usize = 120;
/// Number of mask groups. Characters are masked in right-to-left rounds (one
/// in every `PASSES` positions per round), so earlier fixes become context for
/// the remaining rounds. Keeps cost at `PASSES` forward passes per chunk
/// while each masked character still sees all its immediate neighbours.
const PASSES: usize = 5;
/// Top homophone candidates inspected per character.
const CANDIDATES_PER_POS: usize = 12;
/// Allow near-pinyin swaps (e.g. 频/屏) in the general model stage.
///
/// This is deliberately conservative: near-pinyin candidates can make the
/// MLM drift to a different word, so they need a much larger contextual gain
/// than exact homophones. The glossary stage applies the same idea with
/// stricter term constraints.
#[cfg(test)]
const ALLOW_NEAR_PINYIN: bool = true;

/// Accept a candidate that forms a known dictionary word when the original
/// does not (e.g. 公圆 → 公园, 经里 → 经理).
const MARGIN_NEW_WORD: f32 = 1.0;
/// Accept a swap when both original and candidate are dictionary words
/// (e.g. 视屏 → 视频); also requires a word-frequency gain.
const MARGIN_REAL_WORD: f32 = 1.5;
/// Isolated character with no dictionary-word support on either side.
/// Kept deliberately strict because there is no dictionary evidence.
const MARGIN_UNSUPPORTED: f32 = 7.5;
/// Lower threshold when independent context supports the replacement: a
/// preposition directly before a verb (`请在检查` → `请再检查`), or a candidate
/// that completes a recently seen exact proper name. The model still has to
/// prefer the replacement; context only relaxes an otherwise strict rule.
const MARGIN_UNSUPPORTED_CONTEXT: f32 = 2.4;
/// Near-pinyin swaps need a much larger contextual margin than exact
/// homophones because they can drift to a different word.
#[cfg(test)]
const MARGIN_NEAR_PINYIN: f32 = 11.0;
/// Real-word swaps need the candidate word to be at least this many times
/// more frequent than the original (视屏 4 → 视频 1854). Rejects 老师 → 老是.
const REAL_WORD_FREQ_RATIO: f64 = 4.0;
/// Never rewrite a reasonably common dictionary word into another word just
/// because the latter is more frequent (测试用例 → 测试用力).
const MAX_REAL_WORD_ORIGINAL_FREQ: usize = 10;
/// Minimum jieba frequency for a word-formed replacement.
const MIN_NEW_WORD_FREQ: usize = 10;
/// Inside a name-like context, turning an unknown sequence into a common
/// dictionary word is risky (地渊孢林 → 地缘...). Require a much stronger
/// contextual gain than ordinary non-word → word repairs.
const MARGIN_NAME_COMMON_WORD: f32 = 4.5;
/// How much better the contextual model must score a non-preferred spelling
/// before it may override the lexicon's first candidate for the same pinyin.
const CANONICAL_OVERRIDE_MARGIN: f32 = 12.0;

fn is_han(ch: char) -> bool {
    matches!(ch as u32, 0x3400..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FFFF)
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

fn initial_of(plain: &str) -> &str {
    let end = plain
        .find(|c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'v'))
        .unwrap_or(plain.len());
    &plain[..end]
}

/// Tone-less near-syllable check: same initial, length differs by at most one,
/// at most two letter edits (e.g. `pin`/`ping`, `mai`/`mian`).
fn near_plain(a: &str, b: &str) -> bool {
    if a == b {
        return false;
    }
    if initial_of(a) != initial_of(b) {
        return false;
    }
    if a.len().abs_diff(b.len()) > 1 {
        return false;
    }
    pinyin_edit_distance(a, b) <= 2
}

fn plain_of(ch: char) -> Option<&'static str> {
    ch.to_pinyin().map(|p: Pinyin| p.plain())
}

fn jieba() -> &'static Jieba {
    static JIEBA: std::sync::OnceLock<Jieba> = std::sync::OnceLock::new();
    JIEBA.get_or_init(Jieba::new)
}

pub struct Engine {
    _env: ort::environment::Environment,
    session: Session,
    /// Single-character token text -> vocab id (Han chars, letters, punct).
    char_ids: HashMap<char, i64>,
    /// Tone-less pinyin -> Han chars with that exact syllable in the vocab.
    exact_groups: HashMap<String, Vec<(char, i64)>>,
    /// Tone-less pinyin -> other pinyin keys within edit distance (near).
    near_keys: HashMap<String, Vec<String>>,
    /// Tone-less pinyin -> characters whose final is the matching
    /// front/back nasal pair (an/ang, en/eng, in/ing, ...).
    nasal_near_keys: HashMap<String, Vec<(char, i64)>>,
    cls_id: i64,
    sep_id: i64,
    mask_id: i64,
    unk_id: i64,
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self, String> {
        for name in MODEL_FILES {
            let path = dir.join(name);
            if !path.is_file() {
                return Err(format!("找不到中文纠错模型文件 {name}: {}", path.display()));
            }
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6))
            .unwrap_or(4);
        let env = crate::onnx::env()?;
        let loaded_at = Instant::now();
        let session = Session::builder(&env)
            .map_err(|e| format!("创建 ONNX 会话失败: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| format!("设置 CPU 执行设备失败: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("设置 ONNX 线程失败: {e}"))?
            .commit_from_file(dir.join(MODEL_FILE))
            .map_err(|e| format!("加载中文纠错模型失败: {e}"))?;

        let vocab_text = std::fs::read_to_string(dir.join(VOCAB_FILE))
            .map_err(|e| format!("读取中文纠错词表失败: {e}"))?;
        let mut char_ids: HashMap<char, i64> = HashMap::new();
        let mut exact_groups: HashMap<String, Vec<(char, i64)>> = HashMap::new();
        let mut special: HashMap<&str, i64> = HashMap::new();
        for (id, line) in vocab_text.lines().enumerate() {
            let tok = line.trim_end_matches('\r');
            let id = id as i64;
            match tok {
                "[PAD]" | "[UNK]" | "[CLS]" | "[SEP]" | "[MASK]" => {
                    special.insert(tok, id);
                }
                _ => {
                    let mut chars = tok.chars();
                    if let (Some(c), None) = (chars.next(), chars.next()) {
                        char_ids.insert(c, id);
                        if is_han(c) {
                            if let Some(p) = plain_of(c) {
                                exact_groups.entry(p.to_string()).or_default().push((c, id));
                            }
                        }
                    }
                }
            }
        }
        let get_special = |name: &str| -> Result<i64, String> {
            special
                .get(name)
                .copied()
                .ok_or_else(|| format!("中文纠错词表缺少 {name}"))
        };
        let unk_id = get_special("[UNK]")?;
        let cls_id = get_special("[CLS]")?;
        let sep_id = get_special("[SEP]")?;
        let mask_id = get_special("[MASK]")?;

        let keys: Vec<String> = exact_groups.keys().cloned().collect();
        let mut near_keys: HashMap<String, Vec<String>> = HashMap::new();
        for a in &keys {
            let mut list = Vec::new();
            for b in &keys {
                if near_plain(a, b) {
                    list.push(b.clone());
                }
            }
            near_keys.insert(a.clone(), list);
        }
        let nasal_near_keys = nasal::build_near_keys(&exact_groups);

        crate::diag::log(&format!(
            "zh-lm model loaded: {:.2}s {} chars={} syllables={}",
            loaded_at.elapsed().as_secs_f32(),
            dir.display(),
            char_ids.len(),
            exact_groups.len()
        ));
        Ok(Self {
            _env: env,
            session,
            char_ids,
            exact_groups,
            near_keys,
            nasal_near_keys,
            cls_id,
            sep_id,
            mask_id,
            unk_id,
        })
    }

    fn token_id_for(&self, ch: char) -> i64 {
        if let Some(&id) = self.char_ids.get(&ch) {
            return id;
        }
        for lc in ch.to_lowercase() {
            if let Some(&id) = self.char_ids.get(&lc) {
                return id;
            }
        }
        self.unk_id
    }

    /// Candidate characters for `ch` under the requested pinyin scope.
    /// `Nasal` is intentionally separate from ordinary exact homophones so
    /// the production proposal loop can preserve the exact-candidate order.
    fn candidates(&self, ch: char, scope: CandidateScope) -> Vec<(char, i64)> {
        let Some(p) = plain_of(ch) else {
            return Vec::new();
        };
        let mut out: Vec<(char, i64)> = Vec::new();
        if scope != CandidateScope::Nasal {
            if let Some(group) = self.exact_groups.get(p) {
                out.extend(group.iter().copied().filter(|(c, _)| *c != ch));
            }
        }
        match scope {
            CandidateScope::Exact => {}
            CandidateScope::Nasal => {
                if let Some(group) = self.nasal_near_keys.get(p) {
                    out.extend(group.iter().copied().filter(|(c, _)| *c != ch));
                }
            }
            #[cfg(test)]
            CandidateScope::BroadNear => {
                if let Some(near) = self.near_keys.get(p) {
                    for key in near {
                        if let Some(group) = self.exact_groups.get(key) {
                            out.extend(group.iter().copied().filter(|(c, _)| *c != ch));
                        }
                    }
                }
            }
        }
        out
    }

    fn has_alternative(&self, ch: char) -> bool {
        let Some(p) = plain_of(ch) else {
            return false;
        };
        self.near_keys.get(p).map_or(false, |k| !k.is_empty())
            || self
                .exact_groups
                .get(p)
                .map_or(false, |g| g.iter().any(|(c, _)| *c != ch))
    }

    /// Run the model with the given token ids, returning the `[1, seq, vocab]`
    /// logits as `(seq, vocab, data)`.
    fn forward(&mut self, ids: &[i64]) -> Result<(usize, usize, Vec<f32>), String> {
        let seq = ids.len();
        let shape = vec![1i64, seq as i64];
        let input_ids = Tensor::from_array((shape.clone(), ids.to_vec()))
            .map_err(|e| format!("构造 input_ids 失败: {e}"))?;
        let attention_mask = Tensor::from_array((shape.clone(), vec![1i64; seq]))
            .map_err(|e| format!("构造 attention_mask 失败: {e}"))?;
        let token_type_ids = Tensor::from_array((shape, vec![0i64; seq]))
            .map_err(|e| format!("构造 token_type_ids 失败: {e}"))?;
        let out = self
            .session
            .run(ort::inputs![
                "input_ids" => input_ids,
                "attention_mask" => attention_mask,
                "token_type_ids" => token_type_ids,
            ])
            .map_err(|e| format!("中文纠错模型推理失败: {e}"))?;
        let (out_shape, logits) = out["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取中文纠错模型输出失败: {e}"))?;
        let frames = out_shape.get(1).copied().unwrap_or(0) as usize;
        let vocab = out_shape.get(2).copied().unwrap_or(0) as usize;
        if frames != seq || vocab == 0 || logits.len() < frames * vocab {
            return Err("中文纠错模型输出尺寸异常".to_string());
        }
        Ok((frames, vocab, logits.to_vec()))
    }

    /// Correct pinyin-preserving homophone errors in a Chinese sentence chunk.
    #[cfg(test)]
    fn correct_chunk(
        &mut self,
        chunk: &str,
        glossary: Option<&Glossary>,
        recent: &[String],
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        let mut chars: Vec<char> = chunk.chars().collect();
        let n = chars.len();
        if n == 0 {
            return Ok(chunk.to_string());
        }
        let protected = glossary
            .map(|g| g.protected_chars(chunk))
            .unwrap_or_else(|| vec![false; n]);

        // Encode every non-whitespace character as one token sequentially.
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

        // Characters eligible for masking (right-to-left ordinal).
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
            maskable.push(ci); // already right-to-left
        }
        if maskable.is_empty() {
            return Ok(chunk.to_string());
        }

        for pass in 0..PASSES {
            if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let selected: Vec<usize> = maskable
                .iter()
                .enumerate()
                .filter(|(ord, _)| ord % PASSES == pass)
                .map(|(_, &ci)| ci)
                .collect();
            if selected.is_empty() {
                continue;
            }
            let mut masked_ids = ids.clone();
            let mut seq_positions: Vec<usize> = Vec::with_capacity(selected.len());
            for &ci in &selected {
                let sp = seq_of_char[ci].ok_or("对齐失败")?;
                masked_ids[sp] = self.mask_id;
                seq_positions.push(sp);
            }
            if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let (_, vocab, logits) = self.forward(&masked_ids)?;

            // Collect accepted replacements for this pass against the
            // current text (already includes fixes from earlier passes).
            let mut updates: Vec<(usize, char)> = Vec::new();
            for (ti, &ci) in selected.iter().enumerate() {
                let orig = chars[ci];
                let Some(&orig_id) = self.char_ids.get(&orig) else {
                    continue;
                };
                let sp = seq_positions[ti];
                let row = &logits[sp * vocab..(sp + 1) * vocab];
                let orig_logit = row[orig_id as usize];

                let orig_pinyin = plain_of(orig);
                let orig_support = word_support(&chars, ci, orig);
                let scope = if ALLOW_NEAR_PINYIN {
                    CandidateScope::BroadNear
                } else {
                    CandidateScope::Exact
                };
                let mut cands = self.candidates(orig, scope);
                cands.sort_by(|a, b| {
                    row[b.1 as usize]
                        .partial_cmp(&row[a.1 as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for (cand, cand_id) in cands.into_iter().take(CANDIDATES_PER_POS) {
                    let gain = row[cand_id as usize] - orig_logit;
                    if gain <= 0.0 {
                        continue;
                    }
                    let exact = orig_pinyin.is_some() && plain_of(cand) == orig_pinyin;
                    if !exact && (!ALLOW_NEAR_PINYIN || gain < MARGIN_NEAR_PINYIN) {
                        continue;
                    }
                    let cand_support = word_support(&chars, ci, cand);
                    let accept = match (&orig_support, &cand_support) {
                        (None, Some((cf, _))) => {
                            *cf >= MIN_NEW_WORD_FREQ && gain >= MARGIN_NEW_WORD
                        }
                        (Some((of, _)), Some((cf, _))) => {
                            gain >= MARGIN_REAL_WORD
                                && *cf as f64 >= *of as f64 * REAL_WORD_FREQ_RATIO
                                && *of <= MAX_REAL_WORD_ORIGINAL_FREQ
                        }
                        (Some(_), None) => false,
                        (None, None) => {
                            let next_to_protected =
                                protected.get(ci.wrapping_sub(1)).copied().unwrap_or(false)
                                || protected.get(ci + 1).copied().unwrap_or(false);
                            let pos_conflict = exact && prepositional_before_verb(&chars, ci);
                            let recent_completion =
                                exact && completes_recent_term(&chars, ci, cand, recent);
                            let threshold = if pos_conflict || recent_completion {
                                MARGIN_UNSUPPORTED_CONTEXT
                            } else {
                                MARGIN_UNSUPPORTED
                            };
                            exact && !next_to_protected && gain >= threshold
                        }
                    };
                    if accept {
                        if std::env::var_os("VOX_FLOW_ZH_LM_DEBUG").is_some() {
                            eprintln!(
                                "[zh-lm] {orig} -> {cand} ({} -> {}) gain={gain:.2} orig={orig_support:?} cand={cand_support:?} exact={exact}",
                                orig_pinyin.unwrap_or("?"),
                                plain_of(cand).unwrap_or("?"),
                            );
                        }
                        updates.push((ci, cand));
                        break;
                    }
                }
            }

            for (ci, cand) in updates {
                chars[ci] = cand;
                if let Some(sp) = seq_of_char[ci] {
                    ids[sp] = self.token_id_for(cand);
                }
            }
        }

        Ok(chars.into_iter().collect())
    }

    /// Return `(hard_proper, name_like)` for the character at `ci`.
    ///
    /// `hard_proper` means the character is inside a recognized person/place/
    /// organization token; generic model edits must never rewrite it. A
    /// `name_like` context additionally covers syllables next to a name and
    /// unlisted multi-character names. Those still allow high-confidence
    /// corrections, but a rewrite that turns them into a common dictionary word
    /// needs a much larger model gain.
    fn name_context(chars: &[char], ci: usize) -> (bool, bool) {
        let text: String = chars.iter().collect();
        let tokens = jieba().tokenize(&text, jieba_rs::TokenizeMode::Default, false);
        struct Tok {
            start: usize,
            end: usize,
            proper: bool,
            single_han: bool,
            name_piece: bool,
            verb: bool,
        }
        let mut infos = Vec::new();
        let mut char_start = 0usize;
        for token in tokens {
            let len = token.word.chars().count();
            let char_end = char_start + len;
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
            let single_han = len == 1 && token.word.chars().next().map_or(false, is_han);
            let first = tag.chars().next().unwrap_or('\0');
            let function_word = tag != "uv"
                && matches!(
                    first,
                    'r' | 'p' | 'c' | 'u' | 'd' | 'e' | 'y' | 'o' | 'w' | 'q'
                );
            infos.push(Tok {
                start: char_start,
                end: char_end,
                proper,
                single_han,
                name_piece: single_han && !function_word,
                verb: tag.starts_with('v'),
            });
            char_start = char_end;
        }

        let Some(idx) = infos.iter().position(|t| ci >= t.start && ci < t.end) else {
            return (false, false);
        };
        let hard_proper = infos[idx].proper;
        let mut name_like = hard_proper;

        // A single-character token next to a recognized name is usually part
        // of that name too (e.g. the final syllable of a transliteration).
        if infos[idx].single_han {
            if idx > 0 && infos[idx - 1].proper {
                name_like = true;
            }
            if idx + 1 < infos.len() && infos[idx + 1].proper {
                name_like = true;
            }
        }

        // A run of unknown one-character tokens is name-like, especially when
        // it has no verb and spans at least four syllables. This protects
        // unlisted place/character names without blocking ordinary two-
        // character typo repairs such as 公圆 → 公园.
        if infos[idx].name_piece {
            let mut lo = idx;
            while lo > 0 && infos[lo - 1].name_piece {
                lo -= 1;
            }
            let mut hi = idx;
            while hi + 1 < infos.len() && infos[hi + 1].name_piece {
                hi += 1;
            }
            if infos[lo..=hi].iter().any(|t| t.proper) {
                name_like = true;
            }
            if hi - lo + 1 >= 4 && !infos[lo..=hi].iter().any(|t| t.verb) {
                name_like = true;
            }
        }
        (hard_proper, name_like)
    }

    /// Fill `model_gain` for deterministic candidates by masking the whole
    /// candidate span and comparing the replacement against the original
    /// characters under identical sentence context. The source text is never
    /// modified.
    fn score_candidates(
        &mut self,
        text: &str,
        candidates: &mut [CorrectionCandidate],
        glossary: Option<&Glossary>,
        cancel: Option<&AtomicBool>,
        rescore_model_candidates: bool,
    ) -> Result<(), String> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        if n == 0 || candidates.is_empty() {
            return Ok(());
        }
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

        // Deterministic candidates are scored by masking their own span.  Model
        // candidates need the same multi-position mask schedule used by the
        // generic generator, otherwise a frozen rerun does not reproduce the
        // production gain even with identical context.
        let mut spans: Vec<(usize, usize)> = candidates
            .iter()
            .filter(|c| {
                c.source != CandidateSource::Model
                    || (rescore_model_candidates && c.start + 1 != c.end)
            })
            .map(|c| (c.start, c.end))
            .collect();
        spans.sort_unstable();
        spans.dedup();

        for (start, end) in spans {
            if start >= end || end > n || !chars[start..end].iter().all(|c| is_han(*c)) {
                continue;
            }
            let mut masked_ids = ids.clone();
            let mut valid = true;
            for ci in start..end {
                let Some(sp) = seq_of_char[ci] else {
                    valid = false;
                    break;
                };
                if ids[sp] == self.unk_id {
                    valid = false;
                    break;
                }
                masked_ids[sp] = self.mask_id;
            }
            if !valid {
                continue;
            }
            if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let (_, vocab, logits) = self.forward(&masked_ids)?;
            for cand in candidates
                .iter_mut()
                .filter(|c| c.start == start && c.end == end)
            {
                let replacement: Vec<char> = cand.replacement.chars().collect();
                if replacement.len() != end - start || !replacement.iter().all(|c| is_han(*c)) {
                    continue;
                }
                let mut gain = 0.0f32;
                let mut ok = true;
                for (offset, &cand_ch) in replacement.iter().enumerate() {
                    let orig_ch = chars[start + offset];
                    let (Some(&orig_id), Some(&cand_id)) =
                        (self.char_ids.get(&orig_ch), self.char_ids.get(&cand_ch))
                    else {
                        ok = false;
                        break;
                    };
                    let sp = seq_of_char[start + offset].unwrap_or(0);
                    let row = &logits[sp * vocab..(sp + 1) * vocab];
                    gain += row[cand_id as usize] - row[orig_id as usize];
                }
                if ok {
                    cand.model_gain = gain;
                }
            }
        }
        if rescore_model_candidates {
            self.rescore_model_candidates(text, candidates, glossary, cancel)?;
        }
        Ok(())
    }

/// Propose generic same-pinyin corrections from the masked LM without
    /// applying them. These candidates join the deterministic candidate
    /// library and are selected in a later global pass.
    fn propose_chunk(
        &mut self,
        chunk: &str,
        glossary: Option<&Glossary>,
        recent: &[String],
        cancel: Option<&AtomicBool>,
        mut lifecycle: Option<&mut LifecycleLog>,
    ) -> Result<Vec<CorrectionCandidate>, String> {
        let chars: Vec<char> = chunk.chars().collect();
        let n = chars.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let protected = glossary
            .map(|g| g.protected_chars(chunk))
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
        if maskable.is_empty() {
            return Ok(Vec::new());
        }

        let mut out: Vec<CorrectionCandidate> = Vec::new();
        let mut record_probe = |ci: usize,
                                cand: char,
                                gain: f32,
                                stage: &str,
                                reason: &str| {
            if let Some(log) = lifecycle.as_deref_mut() {
                if log.enabled {
                    let event = crate::correct::CandidateEvent::new(
                        log.round,
                        ci,
                        ci + 1,
                        cand.to_string(),
                        CandidateSource::Model.as_str(),
                        stage,
                        false,
                        reason,
                    );
                    log.events.push(event.with_evidence(
                        gain,
                        crate::correct::ScoreEvidence::default(),
                    ));
                }
            }
        };
        for pass in 0..PASSES {
            if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let selected: Vec<usize> = maskable
                .iter()
                .enumerate()
                .filter(|(ord, _)| ord % PASSES == pass)
                .map(|(_, &ci)| ci)
                .collect();
            if selected.is_empty() {
                continue;
            }
            let mut masked_ids = ids.clone();
            let mut seq_positions: Vec<usize> = Vec::with_capacity(selected.len());
            for &ci in &selected {
                let sp = seq_of_char[ci].ok_or("对齐失败")?;
                masked_ids[sp] = self.mask_id;
                seq_positions.push(sp);
            }
            let (_, vocab, logits) = self.forward(&masked_ids)?;

            for (ti, &ci) in selected.iter().enumerate() {
                let orig = chars[ci];
                let Some(&orig_id) = self.char_ids.get(&orig) else {
                    continue;
                };
                let sp = seq_positions[ti];
                let row = &logits[sp * vocab..(sp + 1) * vocab];
                let orig_logit = row[orig_id as usize];
                let orig_pinyin = plain_of(orig);
                let orig_support = word_support(&chars, ci, orig);
                let (hard_proper, name_like) = Self::name_context(&chars, ci);
                let by_logit = |cands: &mut Vec<(char, i64)>| {
                    cands.sort_by(|a, b| {
                        row[b.1 as usize]
                            .partial_cmp(&row[a.1 as usize])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                };
                // Build exact and nasal shortlists separately so nasal candidates
                // cannot crowd exact homophones out, then let the model's
                // contextual logits rank both relations.
                let mut cands = self.candidates(orig, CandidateScope::Exact);
                by_logit(&mut cands);
                cands.truncate(CANDIDATES_PER_POS);
                let mut nasal_cands = self.candidates(orig, CandidateScope::Nasal);
                by_logit(&mut nasal_cands);
                nasal_cands.truncate(NASAL_CANDIDATES_PER_POS);
                cands.extend(nasal_cands);
                by_logit(&mut cands);
                for (cand, cand_id) in cands {
                    let gain = row[cand_id as usize] - orig_logit;
                    if gain <= 0.0 {
                        record_probe(ci, cand, gain, "not_generated", "non_positive_gain");
                        continue;
                    }
                    let exact = orig_pinyin.is_some() && plain_of(cand) == orig_pinyin;
                    let nasal = nasal::is_pair(orig, cand);
                    if !exact && !nasal {
                        record_probe(
                            ci,
                            cand,
                            gain,
                            "not_generated",
                            "non_homophone_model_candidate",
                        );
                        continue;
                    }
                    let cand_support = word_support(&chars, ci, cand);
                    if std::env::var_os("VOX_FLOW_CAND_DEBUG").is_some() {
                        eprintln!(
                            "[model-cand] {orig} -> {cand} gain={gain:.6} orig_support={orig_support:?} cand_support={cand_support:?} pprep={} proper={} name_like={name_like}",
                            prepositional_before_verb(&chars, ci),
                            hard_proper
                        );
                    }
                    let (accept, prior, reject_reason) = match (&orig_support, &cand_support) {
                        (None, Some((cf, word))) => {
                            let base_min = if name_like {
                                MARGIN_NAME_COMMON_WORD
                            } else {
                                MARGIN_NEW_WORD
                            };
                            let min_gain = if nasal {
                                base_min.max(MARGIN_NEAR_NASAL)
                            } else {
                                base_min
                            };
                            let nominal = if name_like {
                                is_nominal_word(word)
                                    || gain >= MARGIN_NEAR_NASAL_UNSUPPORTED
                            } else {
                                true
                            };
                            (
                                *cf >= MIN_NEW_WORD_FREQ && nominal && gain >= min_gain,
                                1,
                                "model_support_or_margin_rejected",
                            )
                        }
                        (Some((of, _)), Some((cf, _))) => {
                            let min_gain = if nasal {
                                MARGIN_REAL_WORD.max(MARGIN_NEAR_NASAL)
                            } else {
                                MARGIN_REAL_WORD
                            };
                            let accept = if nasal {
                                // A front/back nasal slip can leave a valid
                                // word (上船 → 上床). Context, not the 4x
                                // frequency ratio used for real-word swaps,
                                // decides these candidates.
                                gain >= min_gain
                            } else {
                                gain >= min_gain
                                    && *cf as f64 >= *of as f64 * REAL_WORD_FREQ_RATIO
                                    && *of <= MAX_REAL_WORD_ORIGINAL_FREQ
                            };
                            (accept, 2, "real_word_margin_rejected")
                        }
                        (Some(_), None) => (false, 0, "candidate_word_unsupported"),
                        (None, None) => {
                            let pos_conflict = prepositional_before_verb(&chars, ci);
                            let recent_completion =
                                completes_recent_term(&chars, ci, cand, recent);
                            let base_threshold =
                                if !name_like && (pos_conflict || recent_completion) {
                                    MARGIN_UNSUPPORTED_CONTEXT
                                } else {
                                    MARGIN_UNSUPPORTED
                                };
                            let threshold = if nasal {
                                base_threshold.max(MARGIN_NEAR_NASAL_UNSUPPORTED)
                            } else {
                                base_threshold
                            };
                            (
                                gain >= threshold,
                                3,
                                "unsupported_context_margin_rejected",
                            )
                        }
                    };
                    if !accept {
                        record_probe(ci, cand, gain, "not_generated", reject_reason);
                        continue;
                    }
                    // A recognized proper-name token is otherwise left to the explicit
                    // glossary path. A high-margin candidate that forms a
                    // dictionary word may still be a common-word ASR error
                    // hiding inside a surname-like token (干静 → 干净).
                    if hard_proper
                        && !(cand_support.is_some()
                            && gain >= MARGIN_NEAR_NASAL_UNSUPPORTED)
                    {
                        record_probe(
                            ci,
                            cand,
                            gain,
                            "admission_rejected",
                            "proper_name_protection",
                        );
                        continue;
                    }
                    let context_supported = exact
                        && !name_like
                        && (prepositional_before_verb(&chars, ci)
                            || completes_recent_term(&chars, ci, cand, recent));
                    let mut candidate = CorrectionCandidate::new(
                        ci,
                        ci + 1,
                        &orig.to_string(),
                        cand.to_string(),
                        CandidateSource::Model,
                        prior,
                        None,
                        exact,
                    );
                    candidate.model_gain = gain;
                    candidate.context_supported = context_supported;
                    candidate.decision_threshold = if !exact {
                        match prior {
                            1 | 2 => MARGIN_NEAR_NASAL,
                            _ => MARGIN_NEAR_NASAL_UNSUPPORTED,
                        }
                    } else if context_supported {
                        MARGIN_UNSUPPORTED_CONTEXT
                    } else {
                        match prior {
                            1 => 4.0,
                            2 => 4.0,
                            _ => 12.0,
                        }
                    };
                    out.push(candidate);
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Candidate-library entry point: deterministic candidates are scored in
    /// the original sentence context, generic model candidates are proposed,
    /// and a single global pass selects non-overlapping edits.
    #[cfg(test)]
    pub fn correct_with_candidates(
        &mut self,
        text: &str,
        candidates: Vec<CorrectionCandidate>,
        glossary: Option<&Glossary>,
        recent: &[String],
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        self.correct_with_candidates_traced(text, candidates, Vec::new(), glossary, recent, cancel)
            .map(|selection| selection.corrected_text)
    }

    /// Traced variant of [`Self::correct_with_candidates`]. The returned
    /// candidate list is the full library presented to the global selector;
    /// `selected` is the subset that was actually applied.
    pub fn correct_with_candidates_traced(
        &mut self,
        text: &str,
        candidates: Vec<CorrectionCandidate>,
        recall_drops: Vec<RecallDrop>,
        glossary: Option<&Glossary>,
        recent: &[String],
        cancel: Option<&AtomicBool>,
    ) -> Result<CandidateSelection, String> {
        self.correct_with_candidates_impl(
            text,
            candidates,
            recall_drops,
            glossary,
            recent,
            cancel,
            None,
            false,
            &[],
        )
    }

    /// Shared production/eval implementation. `frozen_context` skips candidate
    /// generation and re-scores model candidates under the supplied context.
    pub(crate) fn correct_with_candidates_impl(
        &mut self,
        text: &str,
        mut candidates: Vec<CorrectionCandidate>,
        recall_drops: Vec<RecallDrop>,
        glossary: Option<&Glossary>,
        recent: &[String],
        cancel: Option<&AtomicBool>,
        mut lifecycle: Option<&mut LifecycleLog>,
        frozen_context: bool,
        blocked_spans: &[(usize, usize)],
    ) -> Result<CandidateSelection, String> {
        if text.is_empty() || !text.chars().any(is_han) {
            return Ok(CandidateSelection {
                corrected_text: text.to_string(),
                candidates: Vec::new(),
                selected: Vec::new(),
                review_spans: Vec::new(),
                recall_drops,
                lifecycle: Vec::new(),
            });
        }
        self.score_candidates(text, &mut candidates, glossary, cancel, frozen_context)?;
        if !frozen_context {
            for (start, end) in chunk_ranges(text) {
                if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                    return Err("已取消转写".to_string());
                }
                let chunk = &text[start..end];
                let base = text[..start].chars().count();
                let mut proposed =
                    self.propose_chunk(chunk, glossary, recent, cancel, lifecycle.as_deref_mut())?;
                for cand in &mut proposed {
                    cand.start += base;
                    cand.end += base;
                }
                candidates.extend(proposed);
            }
        }

        let mut canonical_gains: HashMap<(usize, usize), f32> = HashMap::new();
        for cand in &candidates {
            if cand.source == CandidateSource::Glossary && cand.canonical {
                canonical_gains
                    .entry((cand.start, cand.end))
                    .and_modify(|g| *g = g.max(cand.model_gain))
                    .or_insert(cand.model_gain);
            }
        }

        let text_chars: Vec<char> = text.chars().collect();
        let noun_ranges_cache = noun_ranges(text);
        for cand in &mut candidates {
            cand.refresh_evidence(0.0);
        }
        let trace_candidates = candidates.clone();
        let utility = |cand: &CorrectionCandidate| -> (Option<f64>, &'static str) {
            let debug = std::env::var_os("VOX_FLOW_CAND_DEBUG").is_some();
            if debug {
                let original: String = text
                    .chars()
                    .skip(cand.start)
                    .take(cand.end.saturating_sub(cand.start))
                    .collect();
                eprintln!(
                    "[cand] {original} -> {} {:?} kind={:?} exact_py={} general={} canonical={} prior={} gain={:.2}",
                    cand.replacement,
                    cand.source,
                    cand.kind,
                    cand.exact_pinyin,
                    cand.general_vocabulary,
                    cand.canonical,
                    cand.prior_score,
                    cand.model_gain
                );
            }
            let (value, reason) = match cand.source {
                CandidateSource::ExactTypo => {
                    if cand.model_gain < -2.0 {
                        (None, "exact_typo_negative_gain")
                    } else {
                        (Some(cand.evidence.total), "score_passed")
                    }
                }
                CandidateSource::Glossary => {
                    // The MLM has a frequency bias against rare proper
                    // names, so a strong lexicon prior may outweigh a
                    // moderate negative gain. Near-pinyin remains stricter.
                    let common_context = cand.kind == Some(MatchKind::CommonRelaxed);
                    let min_gain;
                    let min_gain_reason;
                    if cand.general_vocabulary {
                        // Ordinary-vocabulary packs contain slang and common
                        // phrases, not rare proper names. Keep their matches
                        // exact-homophone only, and let the model reject
                        // rewrites of recognized names or very short spans.
                        if !cand.exact_pinyin {
                            return (None, "general_vocabulary_non_exact_pinyin");
                        }
                        let replacement: Vec<char> = cand.replacement.chars().collect();
                        let proper_edit = noun_ranges_cache.iter().any(|&(s, e, proper)| {
                            proper
                                && s < cand.end
                                && e > cand.start
                                && (s.max(cand.start)..e.min(cand.end)).any(|ci| {
                                    replacement.get(ci - cand.start) != text_chars.get(ci)
                                })
                        });
                        let noun_edit = noun_ranges_cache.iter().any(|&(s, e, proper)| {
                            !proper
                                && s < cand.end
                                && e > cand.start
                                && (s.max(cand.start)..e.min(cand.end)).any(|ci| {
                                    replacement.get(ci - cand.start) != text_chars.get(ci)
                                })
                        });
                        let candidate_noun_edit =
                            noun_ranges(&cand.replacement)
                            .iter()
                            .any(|&(s, e, proper)| {
                                !proper
                                    && s < replacement.len()
                                    && e > 0
                                    && (s..e).any(|ci| {
                                        text_chars.get(cand.start + ci) != replacement.get(ci)
                                    })
                            });
                        if proper_edit {
                            min_gain = 0.0;
                            min_gain_reason = "proper_name_edit";
                        } else if noun_edit && !candidate_noun_edit {
                            min_gain = 4.0;
                            min_gain_reason = "noun_edit_without_replacement_noun";
                        } else if cand.end.saturating_sub(cand.start) < 4 {
                            min_gain = 0.0;
                            min_gain_reason = "short_span_without_support";
                        } else {
                            min_gain = -6.0;
                            min_gain_reason = "general_vocabulary_threshold";
                        }
                    } else if common_context {
                        min_gain = 2.0;
                        min_gain_reason = "common_context_threshold";
                    } else if cand.exact_pinyin {
                        min_gain = -8.0;
                        min_gain_reason = "exact_pinyin_negative_margin";
                    } else if cand.kind == Some(MatchKind::NearPhrase) {
                        min_gain = 0.5;
                        min_gain_reason = "near_phrase_threshold";
                    } else {
                        min_gain = 2.0;
                        min_gain_reason = "near_pinyin_threshold";
                    }
                    if cand.model_gain < min_gain {
                        return (None, min_gain_reason);
                    }
                    if !cand.exact_pinyin {
                        match cand.kind {
                            Some(MatchKind::Custom) => {}
                            Some(MatchKind::RareRelaxed) if cand.model_gain >= 4.0 => {}
                            Some(MatchKind::NearPhrase) if cand.model_gain >= 0.5 => {}
                            _ => return (None, "near_pinyin_kind_not_allowed"),
                        }
                    }
                    // A non-canonical spelling of the same pinyin must beat
                    // the lexicon's preferred form by a wide contextual margin.
                    if !cand.canonical {
                        if let Some(canonical_gain) = canonical_gains.get(&(cand.start, cand.end)) {
                            if cand.model_gain < canonical_gain + CANONICAL_OVERRIDE_MARGIN {
                                return (None, "canonical_override_margin");
                            }
                        }
                    }
                    (Some(cand.evidence.total), "score_passed")
                }
                CandidateSource::Model => {
                    let threshold = if cand.decision_threshold > 0.0 {
                        cand.decision_threshold
                    } else if cand.context_supported {
                        MARGIN_UNSUPPORTED_CONTEXT
                    } else {
                        match cand.prior_score {
                            1 => 4.0,
                            2 => 4.0,
                            _ => 12.0,
                        }
                    };
                    if cand.model_gain < threshold {
                        (None, "model_decision_threshold")
                    } else {
                        (Some(cand.evidence.total), "score_passed")
                    }
                }
            };
            if blocked_spans
                .iter()
                .any(|&(start, end)| start < cand.end && end > cand.start)
            {
                return (None, "frozen_context_span");
            }
            (value, reason)
        };
        let (selected_before_review, outcomes) =
            resolve_candidate_overlaps_with_reasons(text.chars().count(), candidates, utility);
        let mut review_spans = Vec::new();
        let mut kept = Vec::new();
        for cand in selected_before_review.iter().cloned() {
            let (changed_start, changed_end) = changed_range(&cand, &text_chars);
            let source_evidence = original_evidence(
                text,
                cand.start,
                cand.end,
                changed_start,
                changed_end,
                glossary,
            );
            let runner_up = trace_candidates
                .iter()
                .filter(|other| {
                    other.start == cand.start
                        && other.end == cand.end
                        && other.replacement != cand.replacement
                        && other.evidence.total > 0.0
                })
                .map(|other| other.evidence.total)
                .fold(None, |best: Option<f64>, value| {
                    Some(best.map_or(value, |current| current.max(value)))
                });
            let close_runner_up = runner_up.map_or(false, |utility| {
                cand.evidence.total - utility <= REVIEW_RUNNER_UP_MARGIN
            });
            let ambiguous_phrase =
                cand.kind == Some(MatchKind::NearPhrase) && source_evidence >= 1.0;
            let ambiguous_competition = cand.changed_count >= 2 && close_runner_up;
            if source_evidence >= 1.0 && (ambiguous_phrase || ambiguous_competition) {
                review_spans.push((cand.start, cand.end));
            } else {
                kept.push(cand);
            }
        }
        let selected = kept;
        let corrected_text = apply_candidate_edits(text, &selected);

        if let Some(log) = lifecycle {
            if log.enabled {
                let selected_keys: Vec<(usize, usize, &str)> = selected
                    .iter()
                    .map(|c| (c.start, c.end, c.replacement.as_str()))
                    .collect();
                for (cand, (utility_value, reason)) in
                    trace_candidates.iter().zip(outcomes.iter())
                {
                    let key = (cand.start, cand.end, cand.replacement.as_str());
                    let is_selected = selected_keys.iter().any(|&(s, e, text)| {
                        s == key.0 && e == key.1 && text == key.2
                    });
                    let was_selected_before_review =
                        selected_before_review.iter().any(|other| {
                            other.start == cand.start
                                && other.end == cand.end
                                && other.replacement == cand.replacement
                        });
                    if is_selected {
                        log.record_candidate(cand, "auto_correct", true, "selected");
                    } else if was_selected_before_review {
                        log.record_candidate(
                            cand,
                            "selected_demoted_review",
                            false,
                            "ambiguous_original_evidence",
                        );
                    } else if *reason == "frozen_context_span"
                        || utility_value.map_or(false, |value| value > 0.0)
                    {
                        log.record_candidate(cand, "overlap_lost", false, *reason);
                    } else {
                        log.record_candidate(cand, "score_rejected", false, *reason);
                    }
                }
            }
        }

        Ok(CandidateSelection {
            corrected_text,
            candidates: trace_candidates,
            selected,
            review_spans,
            recall_drops,
            lifecycle: Vec::new(),
        })
    }

    /// Correct a whole transcribed text: split into sentence chunks and fix
    /// pinyin-preserving homophones with sentence context. Never rewrites
    /// unrelated text; returns the input unchanged when nothing qualifies.
    /// Context-aware variant that also accepts recent proper names as ranking
    /// evidence. It never adds a candidate that the model/glossary would not
    /// already consider.
    #[cfg(test)]
    pub fn correct_with_recent(
        &mut self,
        text: &str,
        glossary: Option<&Glossary>,
        recent: &[String],
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        if text.is_empty() || !text.chars().any(is_han) {
            return Ok(text.to_string());
        }
        let ranges = chunk_ranges(text);
        let mut out = String::with_capacity(text.len());
        for (start, end) in ranges {
            if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let chunk = &text[start..end];
            let fixed = self.correct_chunk(chunk, glossary, recent, cancel)?;
            out.push_str(&fixed);
        }
        Ok(out)
    }
}

/// Character range that actually differs between the source span and the
/// candidate replacement. Ambiguity evidence must overlap these positions:
/// a correct word elsewhere in a longer candidate span (for example 弱水 in
/// 弱水山千) is not evidence against changing 山 → 三.
fn changed_range(candidate: &CorrectionCandidate, text_chars: &[char]) -> (usize, usize) {
    let replacement: Vec<char> = candidate.replacement.chars().collect();
    let mut changed = Vec::new();
    for offset in candidate.start..candidate.end {
        let repl = replacement.get(offset - candidate.start);
        if text_chars.get(offset) != repl {
            changed.push(offset);
        }
    }
    match (changed.first(), changed.last()) {
        (Some(&start), Some(&end)) => (start, end + 1),
        _ => (candidate.start, candidate.end),
    }
}

/// Whether every jieba token in `word` is nominal. Used to keep a
/// name-like context from turning into a verb phrase (e.g. 伯拉勒私 → 伯拉勒死).
fn is_nominal_word(word: &str) -> bool {
    let tags = jieba().tag(word, false);
    !tags.is_empty() && tags.iter().all(|t| t.tag.starts_with('n'))
}

/// Character ranges of multi-character nouns in `text`, marked as proper names
/// when jieba classifies them as person/place/organization/other-proper tokens.
/// Used to keep ordinary-vocabulary corrections from rewriting an established
/// noun into a different phrase unless the contextual model has strong evidence.
fn noun_ranges(text: &str) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    let mut char_start = 0usize;
    for token in jieba().tokenize(text, jieba_rs::TokenizeMode::Default, false) {
        let len = token.word.chars().count();
        let char_end = char_start + len;
        if len >= 2 {
            let tag = jieba()
                .tag(token.word, false)
                .into_iter()
                .next()
                .map(|t| t.tag)
                .unwrap_or("");
            if tag.starts_with('n') {
                let proper = tag.starts_with("nr")
                    || tag.starts_with("ns")
                    || tag.starts_with("nt")
                    || tag.starts_with("nz");
                out.push((char_start, char_end, proper));
            }
        }
        char_start = char_end;
    }
    out
}

/// Best jieba dictionary word (2–4 chars, all Han) containing position `ci`
/// with that character replaced by `c`. Returns `(frequency, word)` of the
/// most frequent supporting word.
fn word_support(chars: &[char], ci: usize, c: char) -> Option<(usize, String)> {
    let n = chars.len();
    let mut best: Option<(usize, String)> = None;
    for len in 2..=4usize {
        if len > n {
            break;
        }
        let min_start = ci.saturating_sub(len - 1);
        for start in min_start..=ci {
            let end = start + len;
            if end > n || ci >= end {
                continue;
            }
            let mut word = String::with_capacity(len * 3);
            let mut all_han = true;
            for k in start..end {
                let ch = if k == ci { c } else { chars[k] };
                if !is_han(ch) {
                    all_han = false;
                    break;
                }
                word.push(ch);
            }
            if !all_han || !jieba().has_word(&word) {
                continue;
            }
            let freq = jieba().suggest_freq(&word);
            if best.as_ref().map_or(true, |(f, _)| freq > *f) {
                best = Some((freq, word));
            }
        }
    }
    best
}

/// Whether replacing `chars[ci]` with `cand` would complete a recent proper
/// name. Used only as a ranking signal for an already-valid homophone candidate.
fn completes_recent_term(chars: &[char], ci: usize, cand: char, recent: &[String]) -> bool {
    if recent.is_empty() {
        return false;
    }
    let mut next = chars.to_vec();
    next[ci] = cand;
    for term in recent {
        let tchars: Vec<char> = term.chars().collect();
        if tchars.len() > next.len() || tchars.is_empty() {
            continue;
        }
        for start in 0..=next.len() - tchars.len() {
            if start <= ci
                && ci < start + tchars.len()
                && next[start..start + tchars.len()] == tchars[..]
            {
                return true;
            }
        }
    }
    false
}

/// Whether the character at `ci` is a preposition token directly followed by
/// a verb-like token. This is a syntactic cue, not a word-specific rule.
fn prepositional_before_verb(chars: &[char], ci: usize) -> bool {
    let text: String = chars.iter().collect();
    let words = jieba().cut(&text, false);
    let mut offset = 0usize;
    for (idx, word) in words.iter().enumerate() {
        let len = word.word.chars().count();
        if ci >= offset && ci < offset + len {
            let tag = jieba()
                .tag(word.word, false)
                .into_iter()
                .next()
                .map(|t| t.tag)
                .unwrap_or("");
            if tag != "p" {
                return false;
            }
            let next = words[idx + 1..]
                .iter()
                .map(|t| t.word)
                .find(|w| !w.trim().is_empty());
            let Some(next) = next else {
                return false;
            };
            let next_tag = jieba()
                .tag(next, false)
                .into_iter()
                .next()
                .map(|t| t.tag)
                .unwrap_or("");
            return next_tag.starts_with('v');
        }
        offset += len;
    }
    false
}

/// Split text into sentence-sized chunks (byte ranges) so each forward pass
/// stays short. Splits after sentence-ending punctuation or at `MAX_CHUNK_CHARS`.
fn chunk_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    let mut count = 0usize;
    for (idx, ch) in text.char_indices() {
        count += 1;
        let end_byte = idx + ch.len_utf8();
        let is_break = matches!(ch, '。' | '！' | '？' | '!' | '?' | '；' | ';' | '\n');
        if is_break || count >= MAX_CHUNK_CHARS {
            ranges.push((start, end_byte));
            start = end_byte;
            count = 0;
        }
    }
    if start < text.len() {
        ranges.push((start, text.len()));
    }
    if ranges.is_empty() {
        ranges.push((0, text.len()));
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn model_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("models/zh-lm")
    }

    #[test]
    fn near_syllable_rules() {
        assert!(near_plain("pin", "ping"));
        assert!(near_plain("mai", "mian"));
        assert!(!near_plain("shi", "si"));
        assert!(!near_plain("gong", "yuan"));
    }

    #[test]
    fn nasal_candidate_scope_contains_front_back_pair() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(VOCAB_FILE).is_file() {
            eprintln!("skip: zh-lm model missing");
            return;
        }
        let engine = Engine::load(&dir).expect("load zh-lm");
        let nasals = engine.candidates('征', CandidateScope::Nasal);
        assert!(
            nasals.iter().any(|(ch, _)| *ch == '真'),
            "zheng -> zhen should be a nasal candidate"
        );
        let exact = engine.candidates('征', CandidateScope::Exact);
        assert!(!exact.iter().any(|(ch, _)| *ch == '真'));
    }

    #[test]
    fn chunk_ranges_split_sentences() {
        let text = "第一句。第二句！";
        let ranges = chunk_ranges(text);
        assert_eq!(ranges.len(), 2);
        assert_eq!(&text[ranges[0].0..ranges[0].1], "第一句。");
        assert_eq!(&text[ranges[1].0..ranges[1].1], "第二句！");
    }

    #[test]
    fn frozen_model_gain_matches_generator_mask_schedule() {
        let mut engine = Engine::load(&model_dir()).expect("load zh_lm");
        let text = "他以经离开了公司";
        let selection = engine
            .correct_with_candidates_traced(text, Vec::new(), Vec::new(), None, &[], None)
            .expect("generate model candidates");
        let generated = selection
            .candidates
            .iter()
            .find(|cand| cand.source == CandidateSource::Model && cand.replacement == "已")
            .cloned()
            .expect("generic model candidate");

        let frozen = crate::correct::correct_with_frozen_candidates_diagnostics(
            text,
            text,
            text,
            vec![generated.clone()],
            None,
            &[],
            &mut engine,
            None,
            1,
            &[],
        )
        .expect("frozen rerun");
        let rescored = frozen
            .groups
            .iter()
            .flat_map(|group| group.candidates.iter())
            .find(|cand| cand.text == "已")
            .expect("frozen model candidate remains visible");
        assert!(
            (rescored.model_gain - generated.model_gain).abs() < 0.0001,
            "frozen gain {} != generator gain {}",
            rescored.model_gain,
            generated.model_gain
        );
    }

    #[test]
    fn frozen_model_gain_matches_generator_across_chunks() {
        let mut engine = Engine::load(&model_dir()).expect("load zh_lm");
        let text = "他以经离开了公司。他以经离开了公司。";
        let selection = engine
            .correct_with_candidates_traced(text, Vec::new(), Vec::new(), None, &[], None)
            .expect("generate model candidates");
        let generated: Vec<CorrectionCandidate> = selection
            .candidates
            .iter()
            .filter(|cand| cand.source == CandidateSource::Model)
            .cloned()
            .collect();
        assert!(
            generated.len() >= 2,
            "expected model candidates in both chunks"
        );

        let frozen = crate::correct::correct_with_frozen_candidates_diagnostics(
            text,
            text,
            text,
            generated.clone(),
            None,
            &[],
            &mut engine,
            None,
            1,
            &[],
        )
        .expect("frozen rerun");

        for candidate in generated {
            let rescored = frozen
                .groups
                .iter()
                .find(|group| group.start == candidate.start && group.end == candidate.end)
                .and_then(|group| {
                    group
                        .candidates
                        .iter()
                        .find(|item| item.text == candidate.replacement)
                })
                .expect("frozen model candidate remains visible");
            assert!(
                (rescored.model_gain - candidate.model_gain).abs() < 0.0001,
                "chunk candidate {} at {} frozen gain {} != generator gain {}",
                candidate.replacement,
                candidate.start,
                rescored.model_gain,
                candidate.model_gain
            );
        }
    }

    #[test]
    fn word_support_uses_dictionary() {
        let chars: Vec<char> = "我们去公圆散步".chars().collect();
        assert!(word_support(&chars, 4, '圆').is_none());
        let (freq, _) = word_support(&chars, 4, '园').expect("公园");
        assert!(freq >= MIN_NEW_WORD_FREQ);
    }

    #[test]
    fn recent_term_completion_is_only_a_hint() {
        let chars: Vec<char> = "阿尔萨丝".chars().collect();
        let recent = vec!["阿尔萨斯".to_string()];
        assert!(completes_recent_term(&chars, 3, '斯', &recent));
        assert!(!completes_recent_term(&chars, 3, '洒', &recent));
        assert!(!completes_recent_term(&chars, 3, '斯', &[]));
    }

    #[test]
    fn prepositional_verb_context() {
        let chars: Vec<char> = "请在检查一遍代码".chars().collect();
        assert!(prepositional_before_verb(&chars, 1));
        let chars: Vec<char> = "这个接口用鉴权".chars().collect();
        assert!(!prepositional_before_verb(&chars, 5));
        let chars: Vec<char> = "我在写代码".chars().collect();
        assert!(prepositional_before_verb(&chars, 1));
    }

    #[test]
    fn corrects_homophones_local() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(VOCAB_FILE).is_file() {
            eprintln!("skip: zh-lm model missing");
            return;
        }
        let mut engine = Engine::load(&dir).expect("load zh-lm");
        let cases = [
            (
                "今天天气很好，我们去公圆散步。",
                "今天天气很好，我们去公园散步。",
            ),
            ("我们明天要开一个视屏会议。", "我们明天要开一个视频会议。"),
            (
                "他的成绩很好，老师经常表杨他。",
                "他的成绩很好，老师经常表扬他。",
            ),
            ("这个问题的答案很明现。", "这个问题的答案很明显。"),
            ("请把文件发给我，我在线等。", "请把文件发给我，我在线等。"),
            ("请在检查一遍代码", "请再检查一遍代码"),
            ("请在核对一下数据", "请再核对一下数据"),
            (
                "请把文件在发一遍，我刚才没收到",
                "请把文件再发一遍，我刚才没收到",
            ),
            ("我在吃饭", "我在吃饭"),
            ("我在写代码", "我在写代码"),
            ("他在学习中文", "他在学习中文"),
            ("这个 API 返回 200 状态码", "这个 API 返回 200 状态码"),
            ("这个接口用 OAuth2 鉴权", "这个接口用 OAuth2 鉴权"),
            (
                "我今天要去公司开会，不要迟道。",
                "我今天要去公司开会，不要迟到。",
            ),
            (
                "今年的产量比去年增张了百分之十。",
                "今年的产量比去年增长了百分之十。",
            ),
            (
                "他每天早上都去操厂锻炼身体。",
                "他每天早上都去操场锻炼身体。",
            ),
            ("请把这份报告发给经里。", "请把这份报告发给经理。"),
            (
                "今天天气很好，我们去公园散步。",
                "今天天气很好，我们去公园散步。",
            ),
            (
                "这个项目的进度比计划提前了两天。",
                "这个项目的进度比计划提前了两天。",
            ),
            (
                "这本书的价格有点贵，但是内容很实用。",
                "这本书的价格有点贵，但是内容很实用。",
            ),
            (
                "会议定在明天下午三点，请大家准时参加。",
                "会议定在明天下午三点，请大家准时参加。",
            ),
            (
                "这款软件的界面很友好，功能也很实用。",
                "这款软件的界面很友好，功能也很实用。",
            ),
            (
                "我们下周去北京出差，顺便看一下老朋友。",
                "我们下周去北京出差，顺便看一下老朋友。",
            ),
        ];
        let mut mismatches: Vec<(String, String, String)> = Vec::new();
        for (input, expected) in cases {
            let t0 = Instant::now();
            let got = engine
                .correct_with_recent(input, None, &[], None)
                .expect("correct");
            println!(
                "{:.2}s: {} -> {} (expect {})",
                t0.elapsed().as_secs_f32(),
                input,
                got,
                expected
            );
            if got != expected {
                mismatches.push((input.to_string(), got, expected.to_string()));
            }
        }
        assert!(mismatches.is_empty(), "mismatches: {mismatches:?}");
    }

    #[test]
    fn corrects_front_back_nasal_errors_local() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(VOCAB_FILE).is_file() {
            eprintln!("skip: zh-lm model missing");
            return;
        }
        let mut engine = Engine::load(&dir).expect("load zh-lm");
        let cases = [
            ("这件衣服很星，我很喜欢。", "这件衣服很新，我很喜欢。"),
            ("他有一颗善良的星。", "他有一颗善良的心。"),
            ("该上船睡觉了。", "该上床睡觉了。"),
            ("祝你称星如意。", "祝你称心如意。"),
            ("今天的天气很翁暖。", "今天的天气很温暖。"),
            ("他每天都去操厂锻炼。", "他每天都去操场锻炼。"),
            ("这里有一个展览光。", "这里有一个展览馆。"),
            ("黄迎大家参加会议。", "欢迎大家参加会议。"),
            ("这件事情需要认正处理。", "这件事情需要认真处理。"),
            ("这件衣服很合生。", "这件衣服很合身。"),
            ("这件衣服很干净。", "这件衣服很干净。"),
            ("欢迎大家参加会议。", "欢迎大家参加会议。"),
            ("这里有一个展览馆。", "这里有一个展览馆。"),
        ];
        for (input, expected) in cases {
            let got = engine
                .correct_with_candidates(input, Vec::new(), None, &[], None)
                .expect("candidate correction");
            assert_eq!(got, expected, "input: {input}");
        }

        let selection = engine
            .correct_with_candidates_traced(
                "他有一颗善良的星。",
                Vec::new(),
                Vec::new(),
                None,
                &[],
                None,
            )
            .expect("traced candidate correction");
        let nasal = selection
            .candidates
            .iter()
            .find(|cand| cand.replacement == "心")
            .expect("nasal candidate");
        assert!(!nasal.exact_pinyin);
        assert_eq!(nasal.pinyin_relation, "near");
        assert!(nasal.near_count >= 1);
    }

    #[test]
    fn weak_water_phrase_recall_selection_and_ambiguity() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(VOCAB_FILE).is_file() {
            eprintln!("skip: zh-lm model missing");
            return;
        }
        let mut engine = Engine::load(&dir).expect("load zh-lm");
        let glossary = Glossary::new_mixed(["弱水三千"], Vec::<String>::new());
        for text in [
            "我问弱水山千。",
            "我问弱水山前。",
            "我不问弱水三千。",
            "弱水山千。",
        ] {
            let trace = crate::correct::correct_with_model_traced(
                text,
                text,
                false,
                Some(&glossary),
                &[],
                Some(&mut engine),
                None,
            )
            .expect("correct");
            println!(
                "{text} -> {} decisions={:?}",
                trace.corrected_text,
                trace
                    .decisions
                    .iter()
                    .map(|d| (d.decision, d.original.as_str(), d.selected.as_deref()))
                    .collect::<Vec<_>>()
            );
            for group in &trace.groups {
                for c in &group.candidates {
                    println!(
                        "  {} -> {} kind={:?} relation={} gain={:.2} evidence={:?}",
                        group.original, c.text, c.kind, c.pinyin_relation, c.model_gain, c.evidence
                    );
                }
            }
        }
    }

    #[test]
    fn long_context_near_phrase_and_common_relaxed_thresholds() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(VOCAB_FILE).is_file() {
            eprintln!("skip: zh-lm model missing");
            return;
        }
        let mut engine = Engine::load(&dir).expect("load zh-lm");

        // Long-context gains are lower than isolated-sentence gains. The
        // complete lexicon entry still has to clear a positive MLM margin.
        let text = "我不问弱水山千，几人能为我愿轮回百转之秋，陪你续前缘窗前。";
        let mut near = CorrectionCandidate::new(
            3,
            7,
            "弱水山千",
            "弱水三千".to_string(),
            CandidateSource::Glossary,
            138,
            Some(MatchKind::NearPhrase),
            false,
        );
        near.canonical = true;
        let selection = engine
            .correct_with_candidates_impl(
                text,
                vec![near],
                Vec::new(),
                None,
                &[],
                None,
                None,
                true,
                &[],
            )
            .expect("score near-phrase candidate");
        assert_eq!(
            selection.corrected_text,
            "我不问弱水三千，几人能为我愿轮回百转之秋，陪你续前缘窗前。"
        );

        let text = "装备搭配和附魔无线符练级过程中必选锻造专业，12到25级可以获取全套保护的装备。该配方为无线幅新增，通过后勤管理储蓄机关用板条箱换期内必活诀。所需材料均可以在排名行直接购买30到50级首选同样方式制造的守望者套装自计开始可以提升后勤不声望，以解锁更高等于图纸，不会松声望的兄弟可以等我后续更新声望专题视频，除锻造制造的保护者。守亡者头螺外，也可以在拍卖好购买防御者磁条的绿色装备、武器和盾牌。另外，推荐优先使用剃刀沼泽血色修刀院副本铲除的法伤武器。";
        let mut common = CorrectionCandidate::new(
            163,
            166,
            "守亡者",
            "守望者".to_string(),
            CandidateSource::Glossary,
            104,
            Some(MatchKind::CommonRelaxed),
            true,
        );
        common.canonical = true;
        let selection = engine
            .correct_with_candidates_impl(
                text,
                vec![common],
                Vec::new(),
                None,
                &[],
                None,
                None,
                true,
                &[],
            )
            .expect("score common-relaxed candidate");
        assert!(selection.corrected_text.contains("守望者头螺"));
    }

    #[test]
    fn protects_exact_wow_terms_from_model_edits() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(VOCAB_FILE).is_file() {
            return;
        }
        let mut engine = Engine::load(&dir).expect("load zh-lm");
        let glossary = Glossary::new([
            "纳克萨玛斯",
            "格鲁尔",
            "祖阿曼",
            "奥妮克希亚",
            "玛拉顿",
            "嗜血",
            "经典旧世",
        ]);
        let text = "我们打纳克萨玛斯，格鲁尔在祖阿曼，奥妮克希亚和玛拉顿开嗜血，经典旧世";
        let got = engine
            .correct_with_recent(text, Some(&glossary), &[], None)
            .expect("correct");
        assert_eq!(got, text);
    }

    #[test]
    fn candidate_pipeline_does_not_normalize_proper_names() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(VOCAB_FILE).is_file() {
            return;
        }
        let mut engine = Engine::load(&dir).expect("load zh-lm");
        for text in [
            "杜母和诺布多在伯拉勒斯",
            "地渊孢林和奥妮克希亚",
            "这个剧情和索蜡查有关",
        ] {
            let got = engine
                .correct_with_candidates(text, Vec::new(), None, &[], None)
                .expect("candidate correction");
            assert_eq!(got, text);
        }
    }

    #[test]
    fn protects_glossary_terms_local() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(VOCAB_FILE).is_file() {
            return;
        }
        let mut engine = Engine::load(&dir).expect("load zh-lm");
        let glossary = Glossary::new(["霜之哀伤", "灰烬使者"]);
        let text = "我拿到了霜之哀伤和灰烬使者。";
        let got = engine
            .correct_with_recent(text, Some(&glossary), &[], None)
            .expect("correct");
        assert_eq!(got, text);
    }
}
