//! SenseVoice-Small speech-to-text (FunASR ONNX export, Chinese-focused).
//!
//! Port of the sherpa-onnx inference path:
//! - Kaldi-style 80-dim log-mel fbank (25ms Hamming window, 10ms shift,
//!   pre-emphasis 0.97, Kaldi mel scale 20–8000Hz)
//! - LFR frame stacking (7 frames, shift 6) + CMVN from model metadata
//! - SenseVoice encoder/CTC ONNX (int8) + greedy CTC decoding
//!
//! Produces the same `Transcription` shape as Whisper and reuses the existing
//! simplified-Chinese conversion, homophone correction and hotword glossary.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use character_converter::traditional_to_simplified;
use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;
use realfft::RealFftPlanner;

use crate::stt::{resample_linear, Segment, Transcription};

pub const MODEL_FILE: &str = "model.int8.onnx";
pub const TOKENS_FILE: &str = "tokens.txt";
pub const MODEL_FILES: &[&str] = &[MODEL_FILE, TOKENS_FILE];

const TARGET_RATE: u32 = 16000;
const FRAME_LENGTH_MS: f32 = 25.0;
const FRAME_SHIFT_MS: f32 = 10.0;
const NUM_MELS: usize = 80;
const LOW_FREQ: f32 = 20.0;
const HIGH_FREQ: f32 = 8000.0;
const PREEMPH: f32 = 0.97;
/// Long recordings are split into chunks of at most this many seconds.
const MAX_CHUNK_SECS: f32 = 28.0;

pub struct Engine {
    _env: ort::environment::Environment,
    session: Session,
    /// id -> token text (SentencePiece pieces, ``▁`` marks a space)
    tokens: Vec<String>,
    blank_id: i64,
    window_size: usize,
    window_shift: usize,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    normalize_samples: bool,
    lang_auto: i32,
    lang_zh: i32,
    lang_en: i32,
    with_itn: i32,
    mel_bank: Vec<Vec<(usize, f32)>>,
    window: Vec<f32>,
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self, String> {
        for name in MODEL_FILES {
            let path = dir.join(name);
            if !path.is_file() {
                return Err(format!(
                    "找不到 SenseVoice 模型文件 {name}: {}",
                    path.display()
                ));
            }
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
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
            .map_err(|e| format!("加载 SenseVoice 模型失败: {e}"))?;

        let (
            window_size,
            window_shift,
            normalize_samples,
            blank_id,
            lang_auto,
            lang_zh,
            lang_en,
            with_itn,
            neg_mean,
            inv_stddev,
        ) = {
            let meta = session
                .metadata()
                .map_err(|e| format!("读取 SenseVoice 模型元数据失败: {e}"))?;
            let get = |key: &str| -> Result<String, String> {
                meta.custom(key)
                    .ok_or_else(|| format!("SenseVoice 模型元数据缺少 {key}"))
            };
            let parse_int = |key: &str, default: Option<i64>| -> Result<i64, String> {
                match meta.custom(key) {
                    Some(v) => v
                        .trim()
                        .parse::<i64>()
                        .map_err(|e| format!("SenseVoice 元数据 {key} 无效: {e}")),
                    None => default.ok_or_else(|| format!("SenseVoice 模型元数据缺少 {key}")),
                }
            };
            let window_size = parse_int("lfr_window_size", None)? as usize;
            let window_shift = parse_int("lfr_window_shift", None)? as usize;
            if window_size == 0 || window_shift == 0 {
                return Err("SenseVoice 模型元数据 LFR 参数无效".to_string());
            }
            let normalize_samples = parse_int("normalize_samples", Some(1))? != 0;
            let blank_id = parse_int("blank_id", Some(0))?;
            let lang_auto = parse_int("lang_auto", Some(0))? as i32;
            let lang_zh = parse_int("lang_zh", Some(3))? as i32;
            let lang_en = parse_int("lang_en", Some(4))? as i32;
            let with_itn = parse_int("with_itn", None)? as i32;
            let neg_mean = parse_float_vec(&get("neg_mean")?, "neg_mean")?;
            let inv_stddev = parse_float_vec(&get("inv_stddev")?, "inv_stddev")?;
            let expect_dim = NUM_MELS * window_size;
            if neg_mean.len() != expect_dim || inv_stddev.len() != expect_dim {
                return Err(format!(
                    "SenseVoice CMVN 维度不符（期望 {expect_dim}，实际 {} / {}）",
                    neg_mean.len(),
                    inv_stddev.len()
                ));
            }
            (
                window_size,
                window_shift,
                normalize_samples,
                blank_id,
                lang_auto,
                lang_zh,
                lang_en,
                with_itn,
                neg_mean,
                inv_stddev,
            )
        };

        let tokens = read_tokens(&dir.join(TOKENS_FILE))?;
        crate::diag::log(&format!(
            "sensevoice model loaded: {:.2}s {}",
            loaded_at.elapsed().as_secs_f32(),
            dir.display()
        ));

        Ok(Self {
            _env: env,
            session,
            tokens,
            blank_id,
            window_size,
            window_shift,
            neg_mean,
            inv_stddev,
            normalize_samples,
            lang_auto,
            lang_zh,
            lang_en,
            with_itn,
            mel_bank: build_mel_bank(),
            window: build_hamming_window(),
        })
    }

    fn lang_id(&self, language: &str) -> i32 {
        let base = language.split(['-', '_']).next().unwrap_or("");
        match base {
            "zh" => self.lang_zh,
            "en" => self.lang_en,
            _ => self.lang_auto,
        }
    }

    /// Extract LFR-stacked, CMVN-normalized features for 16kHz mono samples.
    /// Returns `(num_frames, features)` with `features.len() == num_frames * 560`.
    fn compute_features(&self, samples_16k: &[f32]) -> (usize, Vec<f32>) {
        let scaled: Vec<f32> = if self.normalize_samples {
            samples_16k.to_vec()
        } else {
            // Model metadata says inputs should be in [-32768, 32767].
            samples_16k.iter().map(|v| v * 32768.0).collect()
        };
        let feat_dim = NUM_MELS * self.window_size;
        let fbank = compute_fbank(&scaled, &self.window, &self.mel_bank);
        if fbank.is_empty() {
            return (0, Vec::new());
        }
        let (frames, out) = apply_lfr_cmvn(
            &fbank,
            self.window_size,
            self.window_shift,
            &self.neg_mean,
            &self.inv_stddev,
        );
        debug_assert_eq!(out.len(), frames * feat_dim);
        (frames, out)
    }

    fn transcribe_chunk(
        &mut self,
        samples_16k: &[f32],
        language: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
            return Err("已取消转写".to_string());
        }
        let (num_frames, features) = self.compute_features(samples_16k);
        if num_frames == 0 {
            return Ok(String::new());
        }
        let feat_dim = NUM_MELS * self.window_size;
        let x = Tensor::from_array((
            vec![1i64, num_frames as i64, feat_dim as i64],
            features,
        ))
        .map_err(|e| format!("构造 SenseVoice 输入失败: {e}"))?;
        let x_length = Tensor::from_array((vec![1i64], vec![num_frames as i32]))
            .map_err(|e| format!("构造输入长度失败: {e}"))?;
        let lang = Tensor::from_array((vec![1i64], vec![self.lang_id(language)]))
            .map_err(|e| format!("构造语言输入失败: {e}"))?;
        let text_norm = Tensor::from_array((vec![1i64], vec![self.with_itn]))
            .map_err(|e| format!("构造文本规范化输入失败: {e}"))?;
        let out = self
            .session
            .run(ort::inputs![
                "x" => x,
                "x_length" => x_length,
                "language" => lang,
                "text_norm" => text_norm,
            ])
            .map_err(|e| format!("SenseVoice 推理失败: {e}"))?;
        if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
            return Err("已取消转写".to_string());
        }
        let (shape, logits) = out["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取 SenseVoice 输出失败: {e}"))?;
        let frames = shape.get(1).copied().unwrap_or(0) as usize;
        let vocab = shape.get(2).copied().unwrap_or(0) as usize;
        if frames == 0 || vocab == 0 || logits.len() < frames * vocab {
            return Err("SenseVoice 输出尺寸异常".to_string());
        }

        // CTC greedy decode: collapse repeats and drop blanks.
        let mut ids: Vec<i64> = Vec::new();
        let mut prev: i64 = -1;
        for t in 0..frames {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let mut best = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best = i;
                }
            }
            let id = best as i64;
            if id != self.blank_id && id != prev {
                ids.push(id);
            }
            prev = id;
        }
        // The first four emitted tokens are language / emotion / event / ITN
        // markers, not transcript text (same convention as sherpa-onnx).
        let start = if ids.len() >= 4 { 4 } else { 0 };
        let mut text = String::new();
        for &id in &ids[start..] {
            let Some(tok) = self.tokens.get(id as usize) else {
                continue;
            };
            if tok.starts_with("<|") && tok.ends_with("|>") {
                continue;
            }
            if matches!(tok.as_str(), "<unk>" | "<s>" | "</s>" | "<pad>") {
                continue;
            }
            for ch in tok.chars() {
                text.push(if ch == '▁' { ' ' } else { ch });
            }
        }
        Ok(text)
    }

    /// Transcribe 16kHz mono f32 samples; returns text with punctuation and
    /// ITN applied by the model, without the app's post-correction.
    pub fn transcribe(
        &mut self,
        samples_16k: &[f32],
        language: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        let chunks = chunk_ranges(samples_16k, TARGET_RATE);
        let mut parts: Vec<String> = Vec::new();
        for (start, end) in chunks {
            if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let text = self.transcribe_chunk(&samples_16k[start..end], language, cancel)?;
            if !text.trim().is_empty() {
                parts.push(text);
            }
        }
        Ok(clean_text(&parts.join(" ")))
    }
}

fn parse_float_vec(s: &str, name: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let v: f32 = part
            .parse()
            .map_err(|e| format!("SenseVoice 元数据 {name} 解析失败: {e}"))?;
        out.push(v);
    }
    Ok(out)
}

fn read_tokens(path: &Path) -> Result<Vec<String>, String> {
    use std::io::BufRead;
    let file = std::fs::File::open(path)
        .map_err(|e| format!("打开 {} 失败: {e}", path.display()))?;
    let reader = std::io::BufReader::new(file);
    let mut entries: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;
    for line in reader.lines() {
        let line = line.map_err(|e| format!("读取 {} 失败: {e}", path.display()))?;
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((tok, id_str)) = line.rsplit_once(' ').or_else(|| line.rsplit_once('\t')) else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<usize>() else {
            continue;
        };
        max_id = max_id.max(id);
        entries.push((id, tok.to_string()));
    }
    if entries.is_empty() {
        return Err(format!("{} 内容为空", path.display()));
    }
    let mut tokens = vec![String::new(); max_id + 1];
    for (id, tok) in entries {
        tokens[id] = tok;
    }
    Ok(tokens)
}

fn mel_scale(freq: f32) -> f32 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

fn build_hamming_window() -> Vec<f32> {
    let n = (TARGET_RATE as f32 * FRAME_LENGTH_MS / 1000.0).round() as usize;
    (0..n)
        .map(|i| {
            let a = 2.0 * std::f32::consts::PI / (n as f32 - 1.0);
            0.54 - 0.46 * (a * i as f32).cos()
        })
        .collect()
}

/// Kaldi/knf MelBanks: 80 triangular filters from 20Hz to 8000Hz over 256 FFT bins.
fn build_mel_bank() -> Vec<Vec<(usize, f32)>> {
    let window_length_padded = 512usize;
    let num_fft_bins = window_length_padded / 2;
    let fft_bin_width = TARGET_RATE as f32 / window_length_padded as f32;
    let mel_low = mel_scale(LOW_FREQ);
    let mel_high = mel_scale(HIGH_FREQ);
    let delta = (mel_high - mel_low) / (NUM_MELS + 1) as f32;
    let mut bank = Vec::with_capacity(NUM_MELS);
    for bin in 0..NUM_MELS {
        let left = mel_low + bin as f32 * delta;
        let center = mel_low + (bin + 1) as f32 * delta;
        let right = mel_low + (bin + 2) as f32 * delta;
        let mut weights = Vec::new();
        for i in 0..num_fft_bins {
            let freq = fft_bin_width * i as f32;
            let mel = mel_scale(freq);
            if mel > left && mel < right {
                let w = if mel <= center {
                    (mel - left) / (center - left)
                } else {
                    (right - mel) / (right - center)
                };
                weights.push((i, w));
            }
        }
        bank.push(weights);
    }
    bank
}

/// Matches kaldi-native-fbank FbankComputer with SenseVoice's options:
/// 25ms Hamming window, 10ms shift, snip_edges, DC removal, pre-emphasis 0.97,
/// power spectrum, Kaldi mel bank, natural log clamped at FLT_EPSILON.
fn compute_fbank(samples: &[f32], window: &[f32], mel_bank: &[Vec<(usize, f32)>]) -> Vec<f32> {
    let frame_length = window.len();
    let frame_shift = (TARGET_RATE as f32 * FRAME_SHIFT_MS / 1000.0).round() as usize;
    if frame_length == 0 || samples.len() < frame_length {
        return Vec::new();
    }
    let num_frames = 1 + (samples.len() - frame_length) / frame_shift;
    let padded = 512usize;
    let bins = padded / 2 + 1;

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(padded);
    let mut fft_in = r2c.make_input_vec();
    let mut fft_out = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut power = vec![0f32; bins];
    let mut frame = vec![0f32; frame_length];
    let mut feats = vec![0f32; num_frames * NUM_MELS];

    for t in 0..num_frames {
        let start = t * frame_shift;
        frame.copy_from_slice(&samples[start..start + frame_length]);
        // remove_dc_offset
        let mean = frame.iter().sum::<f32>() / frame_length as f32;
        for v in frame.iter_mut() {
            *v -= mean;
        }
        // pre-emphasis
        for i in (1..frame_length).rev() {
            frame[i] -= PREEMPH * frame[i - 1];
        }
        frame[0] -= PREEMPH * frame[0];
        // window + zero padding
        for i in 0..padded {
            fft_in[i] = if i < frame_length {
                frame[i] * window[i]
            } else {
                0.0
            };
        }
        if r2c
            .process_with_scratch(&mut fft_in, &mut fft_out, &mut scratch)
            .is_err()
        {
            return Vec::new();
        }
        for (k, c) in fft_out.iter().enumerate() {
            power[k] = c.re * c.re + c.im * c.im;
        }
        let row = &mut feats[t * NUM_MELS..(t + 1) * NUM_MELS];
        for (bin, filter) in mel_bank.iter().enumerate() {
            let mut energy = 0f32;
            for &(k, w) in filter {
                energy += w * power[k];
            }
            row[bin] = energy.max(f32::EPSILON).ln();
        }
    }
    feats
}

/// LFR (stack `window_size` fbank frames with `window_shift` stride, repeating
/// edge frames) followed by per-dimension CMVN.
fn apply_lfr_cmvn(
    fbank: &[f32],
    window_size: usize,
    window_shift: usize,
    neg_mean: &[f32],
    inv_stddev: &[f32],
) -> (usize, Vec<f32>) {
    let input_frames = fbank.len() / NUM_MELS;
    if input_frames == 0 {
        return (0, Vec::new());
    }
    let output_frames = 1 + (input_frames - 1) / window_shift;
    let output_dim = NUM_MELS * window_size;
    let left_context = (window_size - 1) / 2;
    let mut out = vec![0f32; output_frames * output_dim];
    for i in 0..output_frames {
        let center = i * window_shift;
        let left_padding = if center < left_context {
            left_context - center
        } else {
            0
        };
        let first_input = if center < left_context {
            0
        } else {
            center - left_context
        };
        let dst = &mut out[i * output_dim..(i + 1) * output_dim];
        for j in 0..window_size {
            let input_frame = if j >= left_padding {
                let offset = j - left_padding;
                let idx = first_input + offset;
                idx.min(input_frames - 1)
            } else {
                0
            };
            let src = &fbank[input_frame * NUM_MELS..(input_frame + 1) * NUM_MELS];
            let target = &mut dst[j * NUM_MELS..(j + 1) * NUM_MELS];
            target.copy_from_slice(src);
        }
        for k in 0..output_dim {
            dst[k] = (dst[k] + neg_mean[k]) * inv_stddev[k];
        }
    }
    (output_frames, out)
}

/// Split long audio into chunks of at most `MAX_CHUNK_SECS`, cutting at the
/// quietest 20ms window near the boundary to avoid splitting mid-syllable.
fn chunk_ranges(samples: &[f32], sample_rate: u32) -> Vec<(usize, usize)> {
    let rate_f = sample_rate as f32;
    let max_len = (MAX_CHUNK_SECS * rate_f) as usize;
    if samples.len() <= max_len {
        return vec![(0, samples.len())];
    }
    let search = (2.0 * rate_f) as usize;
    let min_cut = (0.5 * rate_f) as usize;
    let step = (0.01 * rate_f).max(1.0) as usize;
    let win = (0.02 * rate_f).max(1.0) as usize;
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while samples.len() - start > max_len {
        let end_limit = start + max_len;
        let search_start = end_limit.saturating_sub(search).max(start + min_cut);
        let mut best_pos = end_limit;
        let mut best_energy = f32::INFINITY;
        let mut pos = search_start;
        while pos + win <= end_limit && pos + win <= samples.len() {
            let energy: f32 = samples[pos..pos + win].iter().map(|v| v * v).sum();
            if energy < best_energy {
                best_energy = energy;
                best_pos = pos + win / 2;
            }
            pos += step;
        }
        let cut = best_pos.clamp(start + 1, samples.len());
        ranges.push((start, cut));
        start = cut;
    }
    if start < samples.len() {
        ranges.push((start, samples.len()));
    }
    ranges
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FFFF
    )
}

fn is_fullwidth_punct(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '！' | '？' | '；' | '：' | '、' | '（' | '）' | '【' | '】'
            | '《' | '》' | '「' | '」' | '『' | '』' | '“' | '”' | '…' | '—'
    )
}

/// Normalize SentencePiece spacing: collapse whitespace, drop spaces between
/// CJK characters / next to full-width punctuation, trim ends.
fn clean_text(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            // Skip the whole whitespace run, then decide whether the space
            // is needed between the previous and next real character.
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            let next = chars.get(i).copied();
            let prev = out.chars().last();
            let keep = match (prev, next) {
                (Some(p), Some(n)) => {
                    let no_space = (is_cjk(p) && is_cjk(n))
                        || is_fullwidth_punct(n)
                        || is_fullwidth_punct(p)
                        || matches!(p, '(' | '「' | '《' | '“')
                        || matches!(n, ',' | '.' | '!' | '?' | ';' | ':' | ')' | '）')
                        || (matches!(p, ',' | '.' | '!' | '?' | ';' | ':' | '(') && is_cjk(n));
                    !no_space
                }
                _ => false,
            };
            if keep {
                out.push(' ');
            }
        } else {
            out.push(ch);
            i += 1;
        }
    }
    out.trim().to_string()
}

fn post_correct(
    text: &str,
    is_zh: bool,
    correct_zh: bool,
    hotwords: &crate::hotwords::HotwordSet,
    recent: &[String],
) -> String {
    if !is_zh {
        return text.to_string();
    }
    let simplified = traditional_to_simplified(text).into_owned();
    let fixed =
        crate::correct::correct_zh_with_recent(&simplified, correct_zh, Some(&hotwords.glossary), recent);
    if fixed != simplified {
        crate::diag::log(&format!("zh correction: {simplified} -> {fixed}"));
    }
    fixed
}

/// Transcribe mono f32 samples recorded at `sample_rate` Hz.
pub fn transcribe_samples(
    engine: &mut Engine,
    mono: &[f32],
    sample_rate: u32,
    language: &str,
    duration: f64,
    correct_zh: bool,
    hotwords: &crate::hotwords::HotwordSet,
    recent: &[String],
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcription, String> {
    let owned;
    let samples: &[f32] = if sample_rate == TARGET_RATE {
        mono
    } else {
        owned = resample_linear(mono, sample_rate, TARGET_RATE);
        &owned
    };
    let is_zh = language.split(['-', '_']).next().unwrap_or("") == "zh";
    let started = Instant::now();
    crate::diag::log(&format!(
        "sensevoice start: lang={language} duration={duration:.2}s samples={}",
        samples.len()
    ));
    let raw = engine.transcribe(samples, language, cancel.as_deref())?;
    crate::diag::log(&format!(
        "sensevoice done: {:.2}s",
        started.elapsed().as_secs_f32()
    ));
    let text = post_correct(&raw, is_zh, correct_zh, hotwords, recent);
    crate::diag::log(&format!(
        "sensevoice result: chars={}",
        text.chars().count()
    ));
    let segments = if text.is_empty() {
        Vec::new()
    } else {
        vec![Segment {
            start: 0.0,
            end: duration,
            text: text.clone(),
        }]
    };
    Ok(Transcription {
        text,
        raw_text: raw,
        language: language.to_string(),
        duration,
        segments,
    })
}

/// Transcribe an audio file of any supported format.
pub fn transcribe_file(
    engine: &mut Engine,
    audio_path: &Path,
    language: &str,
    correct_zh: bool,
    hotwords: &crate::hotwords::HotwordSet,
    recent: &[String],
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcription, String> {
    if !audio_path.is_file() {
        return Err(format!("找不到音频文件: {}", audio_path.display()));
    }
    let (mono, rate) = crate::stt::decode_mono(audio_path)?;
    let duration = mono.len() as f64 / rate as f64;
    transcribe_samples(
        engine,
        &mono,
        rate,
        language,
        duration,
        correct_zh,
        hotwords,
        recent,
        cancel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn model_dir() -> PathBuf {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        root.join("models/sensevoice")
    }

    #[test]
    fn hamming_window_matches_25ms() {
        let w = build_hamming_window();
        assert_eq!(w.len(), 400);
        assert!((w[0] - 0.08).abs() < 1e-5);
        assert!(w[199] > 0.9999 && w[200] > 0.9999);
    }

    #[test]
    fn lfr_cmvn_shapes_and_edge_padding() {
        // 4 input frames -> 1 output frame with window 7 / shift 6?
        // output_frames = 1 + (4-1)/6 = 1; edge frames repeat first/last.
        let frames = 4usize;
        let mut fbank = vec![0f32; frames * NUM_MELS];
        for t in 0..frames {
            for m in 0..NUM_MELS {
                fbank[t * NUM_MELS + m] = (t + 1) as f32 + m as f32 * 0.01;
            }
        }
        let window_size = 7usize;
        let window_shift = 6usize;
        let dim = NUM_MELS * window_size;
        let neg_mean = vec![0f32; dim];
        let inv_stddev = vec![1f32; dim];
        let (frames_out, out) =
            apply_lfr_cmvn(&fbank, window_size, window_shift, &neg_mean, &inv_stddev);
        assert_eq!(frames_out, 1);
        assert_eq!(out.len(), dim);
        // left_context = 3, center = 0 -> first 3 slots pad frame 0,
        // then frames 0..=3 fill slots 3..=6.
        for j in 0..7 {
            let expect_frame = if j < 3 { 0 } else { j - 3 };
            assert_eq!(out[j * NUM_MELS], (expect_frame + 1) as f32);
        }
    }

    #[test]
    fn clean_text_spacing() {
        assert_eq!(clean_text(" 你好   世界 "), "你好世界");
        assert_eq!(clean_text("你好 , 世界 !"), "你好,世界!");
        assert_eq!(clean_text("I  love  you"), "I love you");
        assert_eq!(clean_text("测试  it works"), "测试 it works");
    }

    #[test]
    fn chunk_ranges_short_audio_single_chunk() {
        let samples = vec![0f32; 16000 * 5];
        assert_eq!(chunk_ranges(&samples, 16000), vec![(0, 80000)]);
    }

    #[test]
    fn transcribe_samples_local() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(TOKENS_FILE).is_file() {
            eprintln!("skip: SenseVoice model missing");
            return;
        }
        let mut engine = Engine::load(&dir).expect("load sensevoice");
        let samples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
        for name in ["test_mixed.wav", "my_voice.wav"] {
            let path = samples_dir.join(name);
            if !path.is_file() {
                continue;
            }
            let t0 = Instant::now();
            let res = transcribe_file(
                &mut engine,
                &path,
                "zh",
                true,
                &crate::hotwords::HotwordSet::empty(),
                &[],
                None,
            )
            .expect("sensevoice transcribe");
            println!(
                "{}: {:.2}s -> [{}]",
                name,
                t0.elapsed().as_secs_f32(),
                res.text
            );
            assert!(!res.text.trim().is_empty());
        }
    }
}
