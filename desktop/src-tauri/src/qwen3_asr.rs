//! Qwen3-ASR speech-to-text through sherpa-onnx's offline Rust API.
//!
//! Qwen3-ASR performs its own feature extraction and autoregressive decoding,
//! and emits punctuation natively. The app still applies conservative Chinese
//! number normalization and its shared correction pipeline afterwards.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use sherpa_onnx::{OfflineQwen3ASRModelConfig, OfflineRecognizer, OfflineRecognizerConfig};

use crate::stt::{resample_linear, Segment, Transcription};

const TARGET_RATE: u32 = 16000;
const MAX_TOTAL_LEN: i32 = 512;
const MAX_NEW_TOKENS: i32 = 256;
// The exported decoder has a 512-token KV cache. Keep audio short enough to
// leave room for prompt tokens and generated text.
const MAX_CHUNK_SECS: f32 = 15.0;

pub struct Engine {
    recognizer: OfflineRecognizer,
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self, String> {
        for file in crate::qwen3_asr_store::MODEL_FILES {
            let path = dir.join(file.name);
            if !path.is_file() {
                return Err(format!(
                    "找不到 Qwen3-ASR 模型文件 {}: {}",
                    file.name,
                    path.display()
                ));
            }
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4) as i32;
        let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let mut config = OfflineRecognizerConfig::default();
        config.model_config.qwen3_asr = OfflineQwen3ASRModelConfig {
            conv_frontend: Some(path("conv_frontend.onnx")),
            encoder: Some(path("encoder.int8.onnx")),
            decoder: Some(path("decoder.int8.onnx")),
            tokenizer: Some(path("tokenizer")),
            max_total_len: MAX_TOTAL_LEN,
            max_new_tokens: MAX_NEW_TOKENS,
            ..Default::default()
        };
        config.model_config.tokens = Some(String::new());
        config.model_config.provider = Some("cpu".to_string());
        config.model_config.num_threads = threads;
        let started = Instant::now();
        let recognizer = OfflineRecognizer::create(&config)
            .ok_or_else(|| "创建 Qwen3-ASR 识别器失败，请确认模型文件完整".to_string())?;
        crate::diag::log(&format!(
            "qwen3-asr model loaded: {:.2}s {}",
            started.elapsed().as_secs_f32(),
            dir.display()
        ));
        Ok(Self { recognizer })
    }

    fn transcribe_chunk(&self, samples_16k: &[f32], language: &str, hotwords: &str) -> String {
        let stream = self.recognizer.create_stream();
        if !hotwords.is_empty() {
            stream.set_option("hotwords", hotwords);
        }
        if let Some(language) = qwen_language(language) {
            stream.set_option("language", language);
        }
        stream.accept_waveform(TARGET_RATE as i32, samples_16k);
        self.recognizer.decode(&stream);
        stream.get_result().map(|r| r.text).unwrap_or_default()
    }

    /// Transcribe 16kHz mono samples. Long audio is split at quiet boundaries.
    pub fn transcribe(
        &self,
        samples_16k: &[f32],
        language: &str,
        hotwords: &[String],
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        if samples_16k.is_empty() {
            return Ok(String::new());
        }
        let hotwords = hotwords.join(",").replace('\0', "");
        let mut parts = Vec::new();
        for (start, end) in
            crate::sensevoice::chunk_ranges_with_limit(samples_16k, TARGET_RATE, MAX_CHUNK_SECS)
        {
            if cancel.map_or(false, |flag| flag.load(Ordering::Relaxed)) {
                return Err("已取消转写".to_string());
            }
            let text = self.transcribe_chunk(&samples_16k[start..end], language, &hotwords);
            if !text.trim().is_empty() {
                parts.push(text);
            }
        }
        Ok(crate::sensevoice::clean_text(&parts.join(" ")))
    }
}

fn qwen_language(language: &str) -> Option<&'static str> {
    match language.split(['-', '_']).next().unwrap_or("") {
        "zh" => Some("Chinese"),
        "en" => Some("English"),
        _ => None,
    }
}

/// Transcribe mono f32 samples recorded at `sample_rate` Hz.
pub fn transcribe_samples(
    engine: &Engine,
    mono: &[f32],
    sample_rate: u32,
    language: &str,
    duration: f64,
    hotwords: &[String],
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
        "qwen3-asr start: lang={language} duration={duration:.2}s samples={} hotwords={}",
        samples.len(),
        hotwords.len()
    ));
    let raw = engine.transcribe(samples, language, hotwords, cancel.as_deref())?;
    crate::diag::log(&format!(
        "qwen3-asr done: {:.2}s chars={}",
        started.elapsed().as_secs_f32(),
        raw.chars().count()
    ));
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
    engine: &Engine,
    audio_path: &Path,
    language: &str,
    hotwords: &[String],
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcription, String> {
    if !audio_path.is_file() {
        return Err(format!("找不到音频文件: {}", audio_path.display()));
    }
    let (mono, rate) = crate::stt::decode_mono(audio_path)?;
    let duration = mono.len() as f64 / rate as f64;
    transcribe_samples(engine, &mono, rate, language, duration, hotwords, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn model_dir() -> PathBuf {
        if let Some(dir) = std::env::var_os("VOX_FLOW_QWEN3_ASR_DIR") {
            return PathBuf::from(dir);
        }
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen3-asr")
    }

    #[test]
    fn maps_app_language_to_qwen_prompt_names() {
        assert_eq!(qwen_language("zh"), Some("Chinese"));
        assert_eq!(qwen_language("zh-CN"), Some("Chinese"));
        assert_eq!(qwen_language("en"), Some("English"));
        assert_eq!(qwen_language("auto"), None);
    }

    #[test]
    fn transcribe_samples_local() {
        let dir = model_dir();
        if !crate::qwen3_asr_store::MODEL_FILES
            .iter()
            .all(|file| dir.join(file.name).is_file())
        {
            eprintln!("skip: Qwen3-ASR model missing");
            return;
        }
        let engine = Engine::load(&dir).expect("load qwen3-asr");
        let samples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples");
        let mut cases: Vec<(String, std::path::PathBuf)> = ["test_mixed.wav", "my_voice.wav"]
            .iter()
            .map(|name| ((*name).to_string(), samples_dir.join(name)))
            .collect();
        // Optional long samples from the official package exercise chunk splits.
        for name in ["raokouling.wav", "qiqiu1.wav"] {
            cases.push((
                format!("test_wavs/{name}"),
                dir.join("test_wavs").join(name),
            ));
        }
        for (name, path) in cases {
            if !path.is_file() {
                continue;
            }
            let started = Instant::now();
            // Exercise Qwen's stream-option hotword path on every sample.
            let hotwords = vec!["Vox Flow".to_string(), "语音转写".to_string()];
            let result = transcribe_file(&engine, &path, "zh", &hotwords, None)
                .expect("qwen3-asr transcribe");
            println!(
                "{}: {:.2}s -> [{}]",
                name,
                started.elapsed().as_secs_f32(),
                result.text
            );
            assert!(!result.text.trim().is_empty());
        }
    }
}
