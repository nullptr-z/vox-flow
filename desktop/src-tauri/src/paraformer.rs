//! Paraformer-zh speech-to-text (FunASR ONNX export, Chinese-focused).
//!
//! Uses the same Kaldi-style fbank / LFR / CMVN front-end as the SenseVoice
//! engine, then a non-autoregressive Paraformer decoder with greedy search.
//! Hotword context cannot be injected into this model; the shared correction
//! pipeline still applies below.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;

use crate::sensevoice::{
    apply_lfr_cmvn, build_hamming_window, build_mel_bank, chunk_ranges, clean_text, compute_fbank,
    read_tokens,
};
use crate::stt::{resample_linear, Segment, Transcription};

pub const MODEL_FILE: &str = "model.int8.onnx";
pub const TOKENS_FILE: &str = "tokens.txt";
pub const MODEL_FILES: &[&str] = &[MODEL_FILE, TOKENS_FILE];

const TARGET_RATE: u32 = 16000;

pub struct Engine {
    _env: ort::environment::Environment,
    session: Session,
    tokens: Vec<String>,
    eos_id: usize,
    window_size: usize,
    window_shift: usize,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    mel_bank: Vec<Vec<(usize, f32)>>,
    window: Vec<f32>,
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self, String> {
        for name in MODEL_FILES {
            let path = dir.join(name);
            if !path.is_file() {
                return Err(format!(
                    "找不到 Paraformer 模型文件 {name}: {}",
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
            .map_err(|e| format!("加载 Paraformer 模型失败: {e}"))?;
        let (window_size, window_shift, neg_mean, inv_stddev) = {
            let meta = session
                .metadata()
                .map_err(|e| format!("读取 Paraformer 模型元数据失败: {e}"))?;
            let get = |key: &str| -> Result<String, String> {
                meta.custom(key)
                    .ok_or_else(|| format!("Paraformer 模型元数据缺少 {key}"))
            };
            let parse_usize = |key: &str| -> Result<usize, String> {
                get(key)?
                    .trim()
                    .parse::<usize>()
                    .map_err(|e| format!("Paraformer 元数据 {key} 无效: {e}"))
            };
            let window_size = parse_usize("lfr_window_size")?;
            let window_shift = parse_usize("lfr_window_shift")?;
            if window_size == 0 || window_shift == 0 {
                return Err("Paraformer 元数据 LFR 参数无效".to_string());
            }
            (
                window_size,
                window_shift,
                parse_floats(&get("neg_mean")?, "neg_mean")?,
                parse_floats(&get("inv_stddev")?, "inv_stddev")?,
            )
        };
        let expected_dim = 80 * window_size;
        if neg_mean.len() != expected_dim || inv_stddev.len() != expected_dim {
            return Err(format!(
                "Paraformer CMVN 维度不符（期望 {expected_dim}，实际 {} / {}）",
                neg_mean.len(),
                inv_stddev.len()
            ));
        }
        let tokens = read_tokens(&dir.join(TOKENS_FILE))?;
        let eos_id = tokens
            .iter()
            .position(|t| t == "</s>")
            .unwrap_or(tokens.len());
        crate::diag::log(&format!(
            "paraformer model loaded: {:.2}s {}",
            loaded_at.elapsed().as_secs_f32(),
            dir.display()
        ));
        Ok(Self {
            _env: env,
            session,
            tokens,
            eos_id,
            window_size,
            window_shift,
            neg_mean,
            inv_stddev,
            mel_bank: build_mel_bank(),
            window: build_hamming_window(),
        })
    }

    fn transcribe_chunk(
        &mut self,
        samples_16k: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
            return Err("已取消转写".to_string());
        }
        // Paraformer expects samples in [-32768, 32767].
        let scaled: Vec<f32> = samples_16k.iter().map(|v| v * 32768.0).collect();
        let fbank = compute_fbank(&scaled, &self.window, &self.mel_bank);
        let (frames, features) = apply_lfr_cmvn(
            &fbank,
            self.window_size,
            self.window_shift,
            &self.neg_mean,
            &self.inv_stddev,
        );
        if frames == 0 {
            return Ok(String::new());
        }
        let feat_dim = 80 * self.window_size;
        let speech = Tensor::from_array((vec![1i64, frames as i64, feat_dim as i64], features))
            .map_err(|e| format!("构造 Paraformer 输入失败: {e}"))?;
        let speech_lengths = Tensor::from_array((vec![1i64], vec![frames as i32]))
            .map_err(|e| format!("构造输入长度失败: {e}"))?;
        let out = self
            .session
            .run(ort::inputs![
                "speech" => speech,
                "speech_lengths" => speech_lengths,
            ])
            .map_err(|e| format!("Paraformer 推理失败: {e}"))?;
        if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
            return Err("已取消转写".to_string());
        }
        let (shape, logits) = out["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取 Paraformer 输出失败: {e}"))?;
        let num_tokens = shape.get(1).copied().unwrap_or(0) as usize;
        let vocab = shape.get(2).copied().unwrap_or(0) as usize;
        if num_tokens == 0 || vocab == 0 || logits.len() < num_tokens * vocab {
            return Err("Paraformer 输出尺寸异常".to_string());
        }

        let mut ids = Vec::new();
        for t in 0..num_tokens {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let mut best = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best = i;
                }
            }
            if best == self.eos_id {
                break;
            }
            ids.push(best);
        }
        Ok(decode_tokens(&self.tokens, &ids))
    }

    /// Transcribe 16kHz mono f32 samples; Chinese conversion and contextual
    /// correction are applied later by the shared state pipeline.
    pub fn transcribe(
        &mut self,
        samples_16k: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        let mut parts = Vec::new();
        for (start, end) in chunk_ranges(samples_16k, TARGET_RATE) {
            if cancel.map_or(false, |f| f.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let text = self.transcribe_chunk(&samples_16k[start..end], cancel)?;
            if !text.trim().is_empty() {
                parts.push(text);
            }
        }
        Ok(clean_text(&parts.join(" ")))
    }
}

fn parse_floats(s: &str, name: &str) -> Result<Vec<f32>, String> {
    s.split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim()
                .parse::<f32>()
                .map_err(|e| format!("Paraformer 元数据 {name} 解析失败: {e}"))
        })
        .collect()
}

fn is_special_token(token: &str) -> bool {
    matches!(
        token,
        "<blank>" | "<s>" | "</s>" | "<unk>" | "<OOV>" | "sil"
    )
}

/// Match sherpa-onnx's Paraformer symbol-table conversion: `@@` continues a
/// word, ASCII tokens get spaces, and CJK tokens stay adjacent.
fn decode_tokens(tokens: &[String], ids: &[usize]) -> String {
    let mut text = String::new();
    let mut mergeable = false;
    let mut prev_ascii = false;
    for &id in ids {
        let Some(sym) = tokens.get(id) else {
            continue;
        };
        let first_ascii = sym.as_bytes().first().map_or(false, |b| *b < 0x80);
        if is_special_token(sym) {
            prev_ascii = first_ascii;
            continue;
        }
        if let Some(base) = sym.strip_suffix("@@") {
            if !mergeable && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(base);
            mergeable = true;
        } else if first_ascii {
            if mergeable {
                mergeable = false;
            } else if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(sym);
        } else {
            mergeable = false;
            if prev_ascii && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(sym);
        }
        prev_ascii = first_ascii;
    }
    clean_text(&text)
}

/// Transcribe mono f32 samples recorded at `sample_rate` Hz.
pub fn transcribe_samples(
    engine: &mut Engine,
    mono: &[f32],
    sample_rate: u32,
    language: &str,
    duration: f64,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcription, String> {
    let owned;
    let samples: &[f32] = if sample_rate == TARGET_RATE {
        mono
    } else {
        owned = resample_linear(mono, sample_rate, TARGET_RATE);
        &owned
    };
    let started = Instant::now();
    crate::diag::log(&format!(
        "paraformer start: lang={language} duration={duration:.2}s samples={}",
        samples.len()
    ));
    let raw = engine.transcribe(samples, cancel.as_deref())?;
    crate::diag::log(&format!(
        "paraformer done: {:.2}s",
        started.elapsed().as_secs_f32()
    ));
    crate::diag::log(&format!("paraformer result: chars={}", raw.chars().count()));
    let segments = if raw.is_empty() {
        Vec::new()
    } else {
        vec![Segment {
            start: 0.0,
            end: duration,
            text: raw.clone(),
        }]
    };
    Ok(Transcription {
        text: raw.clone(),
        raw_text: raw,
        language: language.to_string(),
        duration,
        segments,
        correction: None,
    })
}

/// Transcribe an audio file of any supported format.
pub fn transcribe_file(
    engine: &mut Engine,
    audio_path: &Path,
    language: &str,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcription, String> {
    if !audio_path.is_file() {
        return Err(format!("找不到音频文件: {}", audio_path.display()));
    }
    let (mono, rate) = crate::stt::decode_mono(audio_path)?;
    let duration = mono.len() as f64 / rate as f64;
    transcribe_samples(engine, &mono, rate, language, duration, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn model_dir() -> PathBuf {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        root.join("models/paraformer-zh")
    }

    #[test]
    fn merges_ascii_continuations_and_cjk() {
        let tokens = [
            "<blank>", "<s>", "</s>", "<OOV>", "你", "好", "@@", "it", "should", "工", "作",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>();
        assert_eq!(decode_tokens(&tokens, &[4, 5]), "你好");
        assert_eq!(decode_tokens(&tokens, &[7, 8, 9, 10]), "it should 工作");
    }

    #[test]
    fn transcribe_samples_local() {
        let dir = model_dir();
        if !dir.join(MODEL_FILE).is_file() || !dir.join(TOKENS_FILE).is_file() {
            eprintln!("skip: Paraformer model missing");
            return;
        }
        let mut engine = Engine::load(&dir).expect("load paraformer");
        let samples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
        for name in ["test_mixed.wav", "my_voice.wav"] {
            let path = samples_dir.join(name);
            if !path.is_file() {
                continue;
            }
            let t0 = Instant::now();
            let res =
                transcribe_file(&mut engine, &path, "zh", None).expect("paraformer transcribe");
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
