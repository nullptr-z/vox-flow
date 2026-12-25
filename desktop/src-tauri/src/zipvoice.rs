//! ZipVoice zero-shot TTS engine (ONNX Runtime, no Python).
//!
//! Port of the sherpa-onnx ZipVoice inference path:
//! - lexicon tokenizer (Chinese pinyin + English CMU-style lexicon)
//! - prompt mel-spectrogram front-end (log-mel, librosa-style mel banks)
//! - text encoder + flow-matching decoder (int8 ONNX)
//! - Vocos vocoder (ONNX) + ISTFT
//!
//! Given a reference recording and its transcript, any text can be synthesized
//! in the reference speaker's voice.

use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;
use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;
use unicode_normalization::UnicodeNormalization;

pub const SR: u32 = 24000;

const N_FFT: usize = 1024;
const HOP: usize = 256;
const FEAT_DIM: usize = 100;
const BINS: usize = N_FFT / 2 + 1;
const FEAT_SCALE: f32 = 0.1;
const T_SHIFT: f32 = 0.5;
const TARGET_RMS: f32 = 0.1;
const GUIDANCE_SCALE: f32 = 1.0;
const NUM_STEPS: usize = 4;
const MIN_WORDS: usize = 5;
const MAX_WORDS: usize = 20;

pub const ENCODER_FILE: &str = "encoder.int8.onnx";
pub const DECODER_FILE: &str = "decoder.int8.onnx";
pub const VOCODER_FILE: &str = "vocos_24khz.onnx";
pub const TOKENS_FILE: &str = "tokens.txt";
pub const LEXICON_FILE: &str = "lexicon.txt";
pub const LEXICON_EN_FILE: &str = "lexicon-en-us.txt";

pub const MODEL_FILES: &[&str] = &[
    ENCODER_FILE,
    DECODER_FILE,
    VOCODER_FILE,
    TOKENS_FILE,
    LEXICON_FILE,
    LEXICON_EN_FILE,
];

pub struct Engine {
    _env: ort::environment::Environment,
    encoder: Session,
    decoder: Session,
    vocoder: Session,
    tokens: HashMap<String, i64>,
    lexicon: HashMap<String, Vec<i64>>,
    max_lexicon_phrase_len: usize,
    /// Sparse mel filter bank: `mel_bank[bin]` is `(fft_bin, weight)`.
    mel_bank: Vec<Vec<(usize, f32)>>,
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self, String> {
        for name in MODEL_FILES {
            let path = dir.join(name);
            if !path.is_file() {
                return Err(format!(
                    "找不到 ZipVoice 模型文件 {name}: {}",
                    path.display()
                ));
            }
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4);
        let env = crate::onnx::env()?;
        let load_session = |path: &Path, label: &str| -> Result<Session, String> {
            Session::builder(&env)
                .map_err(|e| format!("创建 ONNX 会话失败: {e}"))?
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .map_err(|e| format!("设置 CPU 执行设备失败: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| format!("设置 ONNX 线程失败: {e}"))?
                .commit_from_file(path)
                .map_err(|e| format!("加载 {label} 失败: {e}"))
        };
        let encoder = load_session(&dir.join(ENCODER_FILE), ENCODER_FILE)?;
        let decoder = load_session(&dir.join(DECODER_FILE), DECODER_FILE)?;
        let vocoder = load_session(&dir.join(VOCODER_FILE), VOCODER_FILE)?;

        let tokens = read_tokens(&dir.join(TOKENS_FILE))?;
        let mut lexicon = HashMap::new();
        let mut max_len = 1usize;
        load_lexicon(
            &dir.join(LEXICON_FILE),
            &tokens,
            &mut lexicon,
            &mut max_len,
        )?;
        load_lexicon(
            &dir.join(LEXICON_EN_FILE),
            &tokens,
            &mut lexicon,
            &mut max_len,
        )?;
        Ok(Self {
            _env: env,
            encoder,
            decoder,
            vocoder,
            tokens,
            lexicon,
            max_lexicon_phrase_len: max_len,
            mel_bank: build_mel_filters(),
        })
    }

    /// Zero-shot synthesis. `prompt_pcm` must be 24 kHz mono f32 and
    /// `prompt_text` its exact transcript. `language` selects digit reading
    /// (Chinese vs English); text tokenization always uses both lexicons.
    pub fn synthesize(
        &mut self,
        text: &str,
        prompt_text: &str,
        prompt_pcm: &[f32],
        language: &str,
    ) -> Result<Vec<f32>, String> {
        if prompt_pcm.is_empty() {
            return Err("参考音频为空".to_string());
        }
        let zh = is_zh_language(language);
        let prompt_tokens = self.tokenize_text(prompt_text, zh);
        if prompt_tokens.is_empty() {
            return Err(
                "参考文本无法转换为音素，请重新录入音色或确认参考文本内容".to_string()
            );
        }
        let prompt_features = self.compute_prompt_features(prompt_pcm)?;
        let prompt_len = prompt_features.len() / FEAT_DIM;
        if prompt_len == 0 {
            return Err("参考音频太短，无法提取特征".to_string());
        }

        let sentences = chunk_text(text, zh);
        if sentences.is_empty() {
            return Err("待合成文本为空".to_string());
        }

        let mut out: Vec<f32> = Vec::new();
        let mut last_err: Option<String> = None;
        for sentence in sentences {
            let tokens = self.tokenize_text(&sentence, zh);
            if tokens.is_empty() {
                continue;
            }
            match self.process(&tokens, &prompt_tokens, &prompt_features, prompt_len) {
                Ok(mut samples) => out.append(&mut samples),
                Err(e) => last_err = Some(e),
            }
        }
        if out.is_empty() {
            return Err(last_err.unwrap_or_else(|| {
                "文本无法转换为音素（可能包含词典未收录的字词）".to_string()
            }));
        }
        Ok(out)
    }

    fn process(
        &mut self,
        tokens: &[i64],
        prompt_tokens: &[i64],
        prompt_features: &[f32],
        prompt_len: usize,
    ) -> Result<Vec<f32>, String> {
        let tokens_t = Tensor::from_array((
            vec![1i64, tokens.len() as i64],
            tokens.to_vec(),
        ))
        .map_err(|e| format!("构造输入张量失败: {e}"))?;
        let prompt_tokens_t = Tensor::from_array((
            vec![1i64, prompt_tokens.len() as i64],
            prompt_tokens.to_vec(),
        ))
        .map_err(|e| format!("构造参考音素张量失败: {e}"))?;
        let prompt_len_t = Tensor::from_array(((), vec![prompt_len as i64]))
            .map_err(|e| format!("构造参考长度张量失败: {e}"))?;
        let speed_t = Tensor::from_array(((), vec![1f32]))
            .map_err(|e| format!("构造语速张量失败: {e}"))?;

        let enc_out = self
            .encoder
            .run(ort::inputs![
                "tokens" => tokens_t,
                "prompt_tokens" => prompt_tokens_t,
                "prompt_features_len" => prompt_len_t,
                "speed" => speed_t,
            ])
            .map_err(|e| format!("文本编码失败: {e}"))?;
        let (text_shape, text_data) = enc_out["text_condition"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取文本编码结果失败: {e}"))?;
        let text_cond: Vec<f32> = text_data.to_vec();
        let num_frames = *text_shape
            .get(1)
            .ok_or_else(|| "文本编码输出维度异常".to_string())? as usize;
        if num_frames <= prompt_len {
            return Err(
                "文本太短或参考音频太长，模型无法生成长度合适的语音；请使用更短的参考音频或稍长的文本"
                    .to_string(),
            );
        }
        if text_cond.len() != num_frames * FEAT_DIM {
            return Err("文本编码输出尺寸异常".to_string());
        }

        let n = num_frames * FEAT_DIM;
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x2026_1224);
        let mut x = standard_normal(n, seed);

        let mut speech_cond = vec![0f32; n];
        let prompt_elems = prompt_len * FEAT_DIM;
        speech_cond[..prompt_elems].copy_from_slice(&prompt_features[..prompt_elems]);

        let mut timesteps = Vec::with_capacity(NUM_STEPS + 1);
        for i in 0..=NUM_STEPS {
            let t = i as f32 / NUM_STEPS as f32;
            timesteps.push(T_SHIFT * t / (1.0 + (T_SHIFT - 1.0) * t));
        }

        for step in 0..NUM_STEPS {
            let t_t = Tensor::from_array(((), vec![timesteps[step]]))
                .map_err(|e| format!("构造时间步张量失败: {e}"))?;
            let x_t = Tensor::from_array((vec![1i64, num_frames as i64, FEAT_DIM as i64], x.clone()))
                .map_err(|e| format!("构造噪声张量失败: {e}"))?;
            let text_t = Tensor::from_array((
                vec![1i64, num_frames as i64, FEAT_DIM as i64],
                text_cond.clone(),
            ))
            .map_err(|e| format!("构造文本条件张量失败: {e}"))?;
            let speech_t = Tensor::from_array((
                vec![1i64, num_frames as i64, FEAT_DIM as i64],
                speech_cond.clone(),
            ))
            .map_err(|e| format!("构造语音条件张量失败: {e}"))?;
            let guidance_t = Tensor::from_array(((), vec![GUIDANCE_SCALE]))
                .map_err(|e| format!("构造引导系数张量失败: {e}"))?;
            let dec_out = self
                .decoder
                .run(ort::inputs![
                    "t" => t_t,
                    "x" => x_t,
                    "text_condition" => text_t,
                    "speech_condition" => speech_t,
                    "guidance_scale" => guidance_t,
                ])
                .map_err(|e| format!("生成语音特征失败: {e}"))?;
            let (_, v) = dec_out["v"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("读取生成特征失败: {e}"))?;
            if v.len() != n {
                return Err("生成特征尺寸异常".to_string());
            }
            let dt = timesteps[step + 1] - timesteps[step];
            for (xi, vi) in x.iter_mut().zip(v.iter()) {
                *xi += *vi * dt;
            }
        }

        let kept = num_frames - prompt_len;
        // (kept, FEAT_DIM) -> (FEAT_DIM, kept), undo feat_scale.
        let inv_scale = 1.0 / FEAT_SCALE;
        let mut mel = vec![0f32; FEAT_DIM * kept];
        for t in 0..kept {
            let src = (prompt_len + t) * FEAT_DIM;
            for c in 0..FEAT_DIM {
                mel[c * kept + t] = x[src + c] * inv_scale;
            }
        }
        let mel_t = Tensor::from_array((
            vec![1i64, FEAT_DIM as i64, kept as i64],
            mel,
        ))
        .map_err(|e| format!("构造声码器输入失败: {e}"))?;
        let voc_out = self
            .vocoder
            .run(ort::inputs!["mels" => mel_t])
            .map_err(|e| format!("声码器推理失败: {e}"))?;

        let (mag_shape, mag) = voc_out["mag"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取声码器幅度失败: {e}"))?;
        let (_, cos_x) = voc_out["x"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取声码器相位失败: {e}"))?;
        let (_, sin_y) = voc_out["y"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取声码器相位失败: {e}"))?;

        let bins = *mag_shape
            .get(1)
            .ok_or_else(|| "声码器输出维度异常".to_string())? as usize;
        let frames = *mag_shape
            .get(2)
            .ok_or_else(|| "声码器输出维度异常".to_string())? as usize;
        if bins != BINS || mag.len() < bins * frames {
            return Err("声码器输出尺寸异常".to_string());
        }

        let mut real = vec![0f32; frames * bins];
        let mut imag = vec![0f32; frames * bins];
        for frame in 0..frames {
            for bin in 0..bins {
                let idx = bin * frames + frame;
                let m = mag[idx];
                real[frame * bins + bin] = m * cos_x[idx];
                imag[frame * bins + bin] = m * sin_y[idx];
            }
        }
        Ok(istft(&real, &imag, frames, bins))
    }

    fn compute_prompt_features(&self, pcm: &[f32]) -> Result<Vec<f32>, String> {
        let mut scaled = pcm.to_vec();
        let rms = (scaled.iter().map(|s| *s as f64 * *s as f64).sum::<f64>()
            / scaled.len() as f64)
            .sqrt() as f32;
        if rms < TARGET_RMS && rms > 0.0 {
            let gain = TARGET_RMS / rms;
            for s in &mut scaled {
                *s *= gain;
            }
        }
        if scaled.len() < N_FFT / 2 + 1 {
            return Err("参考音频太短".to_string());
        }
        let pad = N_FFT / 2;
        let n = scaled.len();
        let mut padded = vec![0f32; n + 2 * pad];
        // Reflect padding (matches torch.stft center=True / knf Stft).
        for j in 0..pad {
            padded[j] = scaled[pad - j];
            padded[pad + n + j] = scaled[n - 2 - j];
        }
        padded[pad..pad + n].copy_from_slice(&scaled);
        let frames = 1 + (padded.len() - N_FFT) / HOP;

        let window: Vec<f32> = (0..N_FFT)
            .map(|i| {
                0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos()
            })
            .collect();
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(N_FFT);
        let mut input = r2c.make_input_vec();
        let mut output = r2c.make_output_vec();
        let mut scratch = r2c.make_scratch_vec();
        let mut mag = vec![0f32; BINS];
        let mut feats = vec![0f32; frames * FEAT_DIM];

        for t in 0..frames {
            let start = t * HOP;
            for i in 0..N_FFT {
                input[i] = padded[start + i] * window[i];
            }
            r2c.process_with_scratch(&mut input, &mut output, &mut scratch)
                .map_err(|e| format!("STFT 失败: {e}"))?;
            for k in 0..BINS {
                let c = output[k];
                mag[k] = (c.re * c.re + c.im * c.im).sqrt();
            }
            let row = &mut feats[t * FEAT_DIM..(t + 1) * FEAT_DIM];
            for (bin, filter) in self.mel_bank.iter().enumerate() {
                let mut energy = 0f32;
                for &(k, w) in filter {
                    energy += w * mag[k];
                }
                row[bin] = (energy + 1e-10f32).ln() * FEAT_SCALE;
            }
        }
        Ok(feats)
    }

    fn tokenize_text(&self, text: &str, zh: bool) -> Vec<i64> {
        let normalized = normalize_tts_text(text, zh);
        let words = split_utf8_words(&normalized);
        let mut ids: Vec<i64> = Vec::new();
        let mut i = 0usize;
        let n = words.len();
        while i < n {
            let w = words[i].as_str();
            if w == " " {
                if let Some(&id) = self.tokens.get(" ") {
                    ids.push(id);
                }
                i += 1;
                continue;
            }
            if is_punct_word(w) {
                if let Some(&id) = self.tokens.get(w) {
                    ids.push(id);
                }
                i += 1;
                continue;
            }
            let mut found = false;
            let max_try = self.max_lexicon_phrase_len.min(n - i);
            for len in (1..=max_try).rev() {
                let mut phrase = String::new();
                for j in i..i + len {
                    let prev_cjk = phrase.chars().last().map(is_cjk).unwrap_or(false);
                    let curr_cjk = words[j].chars().next().map(is_cjk).unwrap_or(false);
                    if j > i && !(prev_cjk && curr_cjk) {
                        phrase.push(' ');
                    }
                    phrase.push_str(&normalize_lexicon_key(&words[j]));
                }
                if let Some(phones) = self.lexicon.get(&phrase) {
                    ids.extend_from_slice(phones);
                    i += len;
                    found = true;
                    break;
                }
            }
            if found {
                continue;
            }
            if contains_cjk(w) {
                for ch in w.chars() {
                    let key = normalize_lexicon_key(&ch.to_string());
                    if let Some(phones) = self.lexicon.get(&key) {
                        ids.extend_from_slice(phones);
                    }
                }
            } else if w.contains('-') {
                for part in split_string_and_trim(w, '-') {
                    let key = normalize_lexicon_key(&part);
                    if let Some(phones) = self.lexicon.get(&key) {
                        ids.extend_from_slice(phones);
                    }
                }
            }
            i += 1;
        }
        ids
    }
}

/// Normalize text, split into sentences/chunks the same way sherpa-onnx does.
fn chunk_text(text: &str, zh: bool) -> Vec<String> {
    let normalized = normalize_tts_text(text, zh);
    let sentences = split_by_all_punctuation(&normalized);
    if sentences.is_empty() {
        return Vec::new();
    }
    let merged = merge_short_sentences_by_words(&sentences, MIN_WORDS);
    let mut chunks = Vec::new();
    for s in merged {
        chunks.extend(split_long_sentence_by_words(&s, MAX_WORDS));
    }
    // Merge punctuation-only chunks into the previous chunk.
    let mut out: Vec<String> = Vec::new();
    for s in chunks {
        let trimmed = trim_ascii(&s);
        let all_punct = !trimmed.is_empty()
            && trimmed
                .chars()
                .all(|c| matches!(c, ',' | '.' | '!' | '?' | ';' | ':' | ' '));
        if all_punct && !out.is_empty() {
            out.last_mut().unwrap().push_str(trimmed);
        } else {
            out.push(s);
        }
    }
    out
}

fn normalize_tts_text(text: &str, zh: bool) -> String {
    let with_digits = normalize_digits(text, zh);
    let replaced = replace_punctuations(&with_digits);
    replaced.nfc().collect()
}

fn replace_punctuations(s: &str) -> String {
    let mut result = s.to_string();
    for (from, to) in [
        ("，", ","),
        ("、", ","),
        ("；", ";"),
        ("：", ","),
        (":", ","),
        ("。", "."),
        ("？", "?"),
        ("！", "!"),
        ("…", "..."),
    ] {
        result = result.replace(from, to);
    }
    result
}

/* ---------------- number normalization ---------------- */

fn is_zh_language(language: &str) -> bool {
    language
        .split(['-', '_'])
        .next()
        .unwrap_or("")
        .eq_ignore_ascii_case("zh")
}

fn to_ascii_digit(c: char) -> Option<char> {
    match c {
        '0'..='9' => Some(c),
        '０'..='９' => char::from_u32(c as u32 - '０' as u32 + '0' as u32),
        _ => None,
    }
}

fn normalize_digits(text: &str, zh: bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() * 2);
    let mut i = 0usize;
    while i < chars.len() {
        let Some(first) = to_ascii_digit(chars[i]) else {
            out.push(chars[i]);
            i += 1;
            continue;
        };
        // Collect an integer/decimal number starting here.
        let start = i;
        let mut digits = String::new();
        digits.push(first);
        i += 1;
        while i < chars.len() {
            if let Some(d) = to_ascii_digit(chars[i]) {
                digits.push(d);
                i += 1;
            } else {
                break;
            }
        }
        let mut frac = String::new();
        if i + 1 < chars.len() && chars[i] == '.' {
            if let Some(d) = to_ascii_digit(chars[i + 1]) {
                i += 1;
                while i < chars.len() {
                    if let Some(d) = to_ascii_digit(chars[i]) {
                        frac.push(d);
                        i += 1;
                    } else {
                        break;
                    }
                }
                let _ = d;
            }
        }
        let _ = start;
        let next = chars.get(i).copied();
        let is_percent = matches!(next, Some('%') | Some('％'));
        if is_percent {
            i += 1;
        }
        if zh {
            let is_year = frac.is_empty()
                && digits.len() == 4
                && matches!(next, Some('年'));
            let measure_unit = matches!(
                next,
                Some('月') | Some('日') | Some('号') | Some('时') | Some('分') | Some('秒') | Some('年')
            );
            let leading_zero_code =
                digits.len() > 1 && digits.starts_with('0') && !measure_unit;
            let reading = if is_year || leading_zero_code || digits.len() > 15 {
                digits_to_zh(&digits)
            } else {
                let val: u64 = digits.parse().unwrap_or(0);
                let mut s = int_to_zh(val);
                if !frac.is_empty() {
                    s.push('点');
                    s.push_str(&digits_to_zh(&frac));
                }
                s
            };
            if is_percent {
                out.push_str("百分之");
            }
            out.push_str(&reading);
        } else {
            let mut reading = if digits.len() > 1 && digits.starts_with('0') {
                digits_to_en(&digits)
            } else if digits.len() > 15 {
                digits_to_en(&digits)
            } else {
                let val: u64 = digits.parse().unwrap_or(0);
                let mut s = int_to_en(val);
                if !frac.is_empty() {
                    s.push_str(" point ");
                    s.push_str(&digits_to_en(&frac));
                }
                s
            };
            if is_percent {
                reading.push_str(" percent");
            }
            out.push_str(&reading);
        }
    }
    out
}

const ZH_DIGITS: [&str; 10] = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];

fn digits_to_zh(digits: &str) -> String {
    digits
        .chars()
        .filter_map(|c| c.to_digit(10))
        .map(|d| ZH_DIGITS[d as usize])
        .collect()
}

fn zh_section(sec: u32) -> String {
    let mut out = String::new();
    let mut zero_pending = false;
    let mut started = false;
    for (div, unit) in [(1000u32, "千"), (100u32, "百"), (10u32, "十"), (1u32, "")] {
        let d = (sec / div) % 10;
        if d == 0 {
            if started {
                zero_pending = true;
            }
        } else {
            if zero_pending {
                out.push('零');
                zero_pending = false;
            }
            if !(div == 10 && d == 1 && !started) {
                out.push_str(ZH_DIGITS[d as usize]);
            }
            out.push_str(unit);
            started = true;
        }
    }
    out
}

fn int_to_zh(n: u64) -> String {
    if n == 0 {
        return "零".to_string();
    }
    if n >= 10_000_000_000_000_000 {
        return digits_to_zh(&n.to_string());
    }
    const BIG: [&str; 4] = ["", "万", "亿", "万亿"];
    let mut sections: Vec<(u64, usize)> = Vec::new();
    let mut v = n;
    let mut idx = 0;
    while v > 0 {
        sections.push((v % 10000, idx));
        v /= 10000;
        idx += 1;
    }
    let mut out = String::new();
    let mut need_zero = false;
    for &(sec, idx) in sections.iter().rev() {
        if sec == 0 {
            if !out.is_empty() {
                need_zero = true;
            }
            continue;
        }
        if need_zero {
            if !out.ends_with('零') {
                out.push('零');
            }
            need_zero = false;
        }
        if !out.is_empty() && sec < 1000 && !out.ends_with('零') {
            out.push('零');
        }
        out.push_str(&zh_section(sec as u32));
        out.push_str(BIG[idx]);
    }
    out
}

const EN_ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
];
const EN_TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

fn digits_to_en(digits: &str) -> String {
    digits
        .chars()
        .filter_map(|c| c.to_digit(10))
        .map(|d| EN_ONES[d as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn en_below_1000(n: u64) -> String {
    let mut parts: Vec<String> = Vec::new();
    if n >= 100 {
        parts.push(format!("{} hundred", EN_ONES[(n / 100) as usize]));
        let rest = n % 100;
        if rest > 0 {
            parts.push(en_below_100(rest));
        }
    } else if n > 0 {
        parts.push(en_below_100(n));
    }
    parts.join(" ")
}

fn en_below_100(n: u64) -> String {
    if n < 20 {
        EN_ONES[n as usize].to_string()
    } else {
        let t = EN_TENS[(n / 10) as usize];
        let o = n % 10;
        if o > 0 {
            format!("{} {}", t, EN_ONES[o as usize])
        } else {
            t.to_string()
        }
    }
}

fn int_to_en(n: u64) -> String {
    if n == 0 {
        return "zero".to_string();
    }
    if n >= 1_000_000_000_000 {
        return digits_to_en(&n.to_string());
    }
    let groups = [
        (1_000_000_000u64, "billion"),
        (1_000_000u64, "million"),
        (1_000u64, "thousand"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rest = n;
    for (div, name) in groups {
        let q = rest / div;
        rest %= div;
        if q > 0 {
            parts.push(format!("{} {}", en_below_1000(q), name));
        }
    }
    if rest > 0 {
        parts.push(en_below_1000(rest));
    }
    parts.join(" ")
}

/* ---------------- text splitting / lexicon tokenization ---------------- */

fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    (0x1100..=0x11FF).contains(&cp)
        || (0x2E80..=0xA4CF).contains(&cp)
        || (0xA840..=0xD7AF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFE30..=0xFE4F).contains(&cp)
        || (0xFF65..=0xFFDC).contains(&cp)
        || (0x20000..=0x2FFFF).contains(&cp)
}

fn contains_cjk(s: &str) -> bool {
    s.chars().any(is_cjk)
}

fn is_sentence_boundary(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '。' | '！' | '？')
}

fn is_chunk_boundary(c: char) -> bool {
    is_sentence_boundary(c) || matches!(c, ',' | ';' | ':' | '，' | '；' | '：')
}

fn is_ascii_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0c' | '\x0b')
}

fn is_punct_char(c: char) -> bool {
    let cp = c as u32;
    (0x21..=0x2F).contains(&cp)
        || (0x3A..=0x40).contains(&cp)
        || (0x5B..=0x60).contains(&cp)
        || (0x7B..=0x7E).contains(&cp)
        || (0x3000..=0x303F).contains(&cp)
        || (0xFF01..=0xFF0F).contains(&cp)
        || (0xFF1A..=0xFF20).contains(&cp)
        || (0xFF3B..=0xFF40).contains(&cp)
        || (0xFF5B..=0xFF65).contains(&cp)
}

fn is_punct_word(s: &str) -> bool {
    let mut chars = s.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => matches!(c, ',' | '.' | ';' | ':' | '!' | '?'),
        _ => false,
    }
}

fn trim_ascii(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_ascii_whitespace())
}

fn split_by_all_punctuation(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, sentences: &mut Vec<String>| {
        let s = trim_ascii(cur).to_string();
        if !s.is_empty() {
            sentences.push(s);
        }
        cur.clear();
    };
    for c in text.chars() {
        cur.push(c);
        if is_chunk_boundary(c) {
            flush(&mut cur, &mut sentences);
        }
    }
    flush(&mut cur, &mut sentences);
    sentences
}

fn count_words(text: &str) -> usize {
    let mut count = 0usize;
    let mut in_word = false;
    for c in text.chars() {
        if is_cjk(c) || is_sentence_boundary(c) {
            count += 1;
            in_word = false;
        } else if is_ascii_space(c)
            || matches!(c, ',' | ';' | ':' | '，' | '；' | '：')
        {
            in_word = false;
        } else if !in_word {
            count += 1;
            in_word = true;
        }
    }
    count
}

fn merge_short_sentences_by_words(sentences: &[String], min_words: usize) -> Vec<String> {
    let mut merged = Vec::new();
    let mut buffer = String::new();
    for s in sentences {
        let piece = trim_ascii(s);
        if piece.is_empty() {
            continue;
        }
        buffer.push_str(piece);
        if count_words(&buffer) >= min_words {
            merged.push(trim_ascii(&buffer).to_string());
            buffer.clear();
        }
    }
    if !buffer.is_empty() {
        merged.push(trim_ascii(&buffer).to_string());
    }
    merged
}

fn split_long_sentence_by_words(sentence: &str, max_words: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    if max_words == 0 {
        return chunks;
    }
    let s = trim_ascii(sentence);
    if s.is_empty() {
        return chunks;
    }
    let u32: Vec<char> = s.chars().collect();
    let mut start = 0usize;
    let len = u32.len();
    while start < len {
        let mut word_count = 0usize;
        let mut in_word = false;
        let mut end = start;
        for i in start..len {
            let c = u32[i];
            if is_cjk(c) || is_sentence_boundary(c) {
                word_count += 1;
                in_word = false;
            } else if is_ascii_space(c)
                || matches!(c, ',' | ';' | ':' | '，' | '；' | '：')
            {
                in_word = false;
            } else if !in_word {
                word_count += 1;
                in_word = true;
            }
            if word_count > max_words {
                break;
            }
            end = i + 1;
        }
        if end >= len {
            let piece: String = u32[start..].iter().collect();
            let piece = trim_ascii(&piece).to_string();
            if !piece.is_empty() {
                chunks.push(piece);
            }
            break;
        }
        let mut split_pos = end;
        let mut found = false;
        for i in (start + 1..=end).rev() {
            let c = u32[i - 1];
            if is_ascii_space(c) {
                split_pos = i - 1;
                found = true;
                break;
            }
            if is_chunk_boundary(c) {
                split_pos = i;
                found = true;
                break;
            }
        }
        if !found || split_pos <= start {
            split_pos = end;
        }
        let piece: String = u32[start..split_pos].iter().collect();
        let piece = trim_ascii(&piece).to_string();
        if !piece.is_empty() {
            chunks.push(piece);
        }
        start = split_pos;
        while start < len && is_ascii_space(u32[start]) {
            start += 1;
        }
    }
    chunks
}

fn normalize_nfc(s: &str) -> String {
    s.nfc().collect()
}

fn normalize_lexicon_key(s: &str) -> String {
    let lower = normalize_nfc(s).to_lowercase();
    normalize_nfc(&lower)
}

/// Split text into per-character pieces, merging ASCII letter runs into words
/// (mirrors sherpa-onnx `SplitUtf8` + `MergeCharactersIntoWords`).
fn split_utf8_words(text: &str) -> Vec<String> {
    let mut ans: Vec<String> = Vec::new();
    let mut pending = String::new();
    let flush = |pending: &mut String, ans: &mut Vec<String>| {
        if !pending.is_empty() {
            ans.push(std::mem::take(pending));
        }
    };
    for ch in text.chars() {
        let len = ch.len_utf8();
        if len == 1 {
            if is_punct_char(ch) || is_ascii_space(ch) {
                flush(&mut pending, &mut ans);
                if !is_ascii_space(ch) {
                    ans.push(ch.to_string());
                }
            } else {
                pending.push(ch);
            }
        } else if len == 2 && ch.is_alphabetic() {
            pending.push(ch);
        } else {
            flush(&mut pending, &mut ans);
            ans.push(ch.to_string());
        }
    }
    flush(&mut pending, &mut ans);
    ans
}

fn split_string_and_trim(s: &str, delim: char) -> Vec<String> {
    s.split(delim)
        .map(|p| trim_ascii(p).to_string())
        .filter(|p| !p.is_empty())
        .collect()
}

fn is_lexicon_word_char(c: char) -> bool {
    c.is_alphanumeric()
        || matches!(c as u32,
            0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF |
            0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

fn count_lexicon_phrase_words(key: &str) -> usize {
    let mut count = 0usize;
    let mut in_run = false;
    for c in key.chars() {
        if is_lexicon_word_char(c) && !is_cjk(c) {
            if !in_run {
                in_run = true;
                count += 1;
            }
        } else {
            in_run = false;
            count += 1;
        }
    }
    count
}

fn read_tokens(path: &Path) -> Result<HashMap<String, i64>, String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("打开 {} 失败: {e}", path.display()))?;
    let reader = std::io::BufReader::new(file);
    let mut map = HashMap::new();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("读取 {} 失败: {e}", path.display()))?;
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let (tok, id) = match line.rsplit_once('\t') {
            Some((t, id)) => (t, id),
            None => continue,
        };
        let id: i64 = match id.trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        map.insert(tok.to_string(), id);
    }
    if map.is_empty() {
        return Err(format!("{} 内容为空", path.display()));
    }
    Ok(map)
}

fn load_lexicon(
    path: &Path,
    tokens: &HashMap<String, i64>,
    lexicon: &mut HashMap<String, Vec<i64>>,
    max_len: &mut usize,
) -> Result<(), String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("打开词典 {} 失败: {e}", path.display()))?;
    let reader = std::io::BufReader::new(file);
    for line in reader.lines() {
        let line = line.map_err(|e| format!("读取词典 {} 失败: {e}", path.display()))?;
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, phones): (String, Vec<String>) = if let Some(pos) = line.find("||") {
            let key = normalize_lexicon_key(trim_ascii(&line[..pos]));
            let phones = trim_ascii(&line[pos + 2..])
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
            (key, phones)
        } else {
            let mut parts = line.split_whitespace();
            let Some(word) = parts.next() else {
                continue;
            };
            let key = normalize_lexicon_key(word);
            (key, parts.map(|s| s.to_string()).collect())
        };
        if key.is_empty() || phones.is_empty() {
            continue;
        }
        let wc = count_lexicon_phrase_words(&key);
        if wc > *max_len {
            *max_len = wc;
        }
        let mut ids: Vec<i64> = Vec::new();
        for p in phones {
            // Split multi-codepoint phonemes unless they end with an ASCII
            // digit/letter (e.g. pinyin "zhong1" stays whole).
            let keep = p.chars().count() <= 1
                || p.chars().last().map(|c| c.is_ascii_alphanumeric()).unwrap_or(false);
            if keep {
                if let Some(&id) = tokens.get(&p) {
                    ids.push(id);
                }
            } else {
                for ch in p.chars() {
                    if let Some(&id) = tokens.get(&ch.to_string()) {
                        ids.push(id);
                    }
                }
            }
        }
        lexicon.insert(key, ids);
    }
    Ok(())
}

/* ---------------- mel filter bank (knf librosa mode) ---------------- */

fn mel_scale(freq: f32) -> f32 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

fn inverse_mel_scale(mel: f32) -> f32 {
    700.0 * ((mel / 1127.0).exp() - 1.0)
}

fn build_mel_filters() -> Vec<Vec<(usize, f32)>> {
    let num_bins = FEAT_DIM;
    let sample_freq = SR as f32;
    let fft_bin_width = sample_freq / N_FFT as f32;
    let mel_low = mel_scale(0.0);
    let mel_high = mel_scale(sample_freq / 2.0);
    let delta = (mel_high - mel_low) / (num_bins + 1) as f32;
    let num_fft_bins = N_FFT / 2;
    let mut filters = Vec::with_capacity(num_bins);
    for bin in 0..num_bins {
        let left_mel = mel_low + bin as f32 * delta;
        let center_mel = mel_low + (bin + 1) as f32 * delta;
        let right_mel = mel_low + (bin + 2) as f32 * delta;
        let left_hz = inverse_mel_scale(left_mel);
        let center_hz = inverse_mel_scale(center_mel);
        let right_hz = inverse_mel_scale(right_mel);
        let mut filter = Vec::new();
        for i in 0..=num_fft_bins {
            let hz = fft_bin_width * i as f32;
            if hz > left_hz && hz < right_hz {
                let weight = if hz <= center_hz {
                    (hz - left_hz) / (center_hz - left_hz)
                } else {
                    (right_hz - hz) / (right_hz - center_hz)
                };
                if weight != 0.0 {
                    filter.push((i, weight));
                }
            }
        }
        filters.push(filter);
    }
    filters
}

/* ---------------- ISTFT (knf compatible) ---------------- */

fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())
        .collect()
}

fn istft(real: &[f32], imag: &[f32], frames: usize, bins: usize) -> Vec<f32> {
    if frames == 0 {
        return Vec::new();
    }
    let num_samples = N_FFT + (frames - 1) * HOP;
    let window = hann_window(N_FFT);
    let mut samples = vec![0f32; num_samples];
    let mut planner = RealFftPlanner::<f32>::new();
    let c2r = planner.plan_fft_inverse(N_FFT);
    let mut spectrum = c2r.make_input_vec();
    let mut output = c2r.make_output_vec();
    let mut scratch = c2r.make_scratch_vec();
    let scale = 1.0 / N_FFT as f32;

    for frame in 0..frames {
        let base = frame * bins;
        for k in 0..BINS.min(bins) {
            let re = real[base + k];
            let im = if k == 0 || k == BINS - 1 {
                0.0
            } else {
                imag[base + k]
            };
            spectrum[k] = Complex32::new(re, im);
        }
        if let Err(e) = c2r.process_with_scratch(&mut spectrum, &mut output, &mut scratch) {
            let _ = e;
            continue;
        }
        let start = frame * HOP;
        for i in 0..N_FFT {
            samples[start + i] += output[i] * scale * window[i];
        }
    }

    let mut denominator = vec![0f32; num_samples];
    for frame in 0..frames {
        let start = frame * HOP;
        for i in 0..N_FFT {
            denominator[start + i] += window[i] * window[i];
        }
    }
    for (s, d) in samples.iter_mut().zip(denominator.iter()) {
        if *d != 0.0 {
            *s /= *d;
        }
    }
    let trim = N_FFT / 2;
    if num_samples <= 2 * trim {
        return Vec::new();
    }
    samples[trim..num_samples - trim].to_vec()
}

/* ---------------- random normal ---------------- */

fn standard_normal(len: usize, seed: u64) -> Vec<f32> {
    struct Rng(u64);
    impl Rng {
        fn next_unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
    }
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = rng.next_unit();
        let u2 = rng.next_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

#[cfg(test)]
#[path = "zipvoice_tests.rs"]
mod tests;
