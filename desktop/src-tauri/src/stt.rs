//! Local speech-to-text: symphonia decodes audio, whisper-rs (whisper.cpp) transcribes.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use character_converter::traditional_to_simplified;
use serde::Serialize;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use std::sync::Once;

static LOG_INIT: Once = Once::new();

fn silence_whisper_logs() {
    LOG_INIT.call_once(whisper_rs::install_logging_hooks);
}

const TARGET_RATE: u32 = 16000;
const ZH_INITIAL_PROMPT: &str = "以下是一段中文普通话语音。";

#[derive(Debug, Serialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct Transcription {
    pub text: String,
    /// Raw ASR text before deterministic/model correction. Used as trusted
    /// evidence for recent-term observation.
    pub raw_text: String,
    pub language: String,
    pub duration: f64,
    pub segments: Vec<Segment>,
}

/// Decode any supported audio file into native-rate mono f32 samples.
pub(crate) fn decode_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let file = std::fs::File::open(path).map_err(|e| format!("打开音频文件失败: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("无法识别音频格式: {e}"))?;

    let (track_id, mut decoder) = {
        let track = format
            .default_track(TrackType::Audio)
            .ok_or("音频文件中没有音轨")?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .ok_or("无法读取音频编码参数")?;
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|e| format!("不支持的音频编码: {e}"))?;
        (track.id, decoder)
    };

    let mut mono: Vec<f32> = Vec::new();
    let mut rate: u32 = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(SymphoniaError::IoError(_)) => break,
            Err(e) => return Err(format!("读取音频失败: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let spec = buf.spec();
                rate = spec.rate();
                let channels = spec.channels().count().max(1) as f32;
                let mut interleaved: Vec<f32> = Vec::new();
                buf.copy_to_vec_interleaved(&mut interleaved);
                for frame in interleaved.chunks(channels as usize) {
                    let sum: f32 = frame.iter().sum();
                    mono.push(sum / channels);
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(_)) => break,
            Err(e) => return Err(format!("解码音频失败: {e}")),
        }
    }

    if rate == 0 || mono.is_empty() {
        return Err("未能从音频文件中解码出声音数据".to_string());
    }
    Ok((mono, rate))
}

/// Decode any supported audio file into 16kHz mono f32 samples.
fn decode_audio(path: &Path) -> Result<(Vec<f32>, f64), String> {
    let (mono, rate) = decode_mono(path)?;
    let duration = mono.len() as f64 / rate as f64;
    let samples = if rate == TARGET_RATE {
        mono
    } else {
        resample_linear(&mono, rate, TARGET_RATE)
    };
    Ok((samples, duration))
}

pub(crate) fn resample_linear(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if input.is_empty() || from == to {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 / ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = input.get(idx).copied().unwrap_or(0.0);
        let b = input.get(idx + 1).copied().unwrap_or(a);
        out.push(a + (b - a) * frac);
    }
    out
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3000..=0x303F | 0xFF00..=0xFFEF
    )
}

fn needs_space(prev: char, next: char) -> bool {
    if prev.is_ascii_alphanumeric() && (is_cjk(next) || next.is_ascii_alphanumeric()) {
        return true;
    }
    next.is_ascii_alphanumeric()
        && (is_cjk(prev) || matches!(prev, '，' | '。' | '！' | '？' | '；' | '：' | '、'))
}

fn join_segments(segments: &[Segment]) -> String {
    let mut out = String::new();
    for seg in segments {
        if let (Some(prev), Some(next)) = (out.chars().last(), seg.text.chars().next()) {
            if needs_space(prev, next) {
                out.push(' ');
            }
        }
        out.push_str(&seg.text);
    }
    out.trim().to_string()
}

pub fn transcribe_file(
    model_path: &Path,
    audio_path: &Path,
    language: &str,
    correct_zh: bool,
    hotwords: &crate::hotwords::HotwordSet,
    recent: &[String],
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcription, String> {
    if !model_path.is_file() {
        return Err(format!("找不到语音模型: {}", model_path.display()));
    }
    if !audio_path.is_file() {
        return Err(format!("找不到音频文件: {}", audio_path.display()));
    }
    let (samples, duration) = decode_audio(audio_path)?;
    transcribe_samples(
        model_path,
        &samples,
        TARGET_RATE,
        language,
        duration,
        correct_zh,
        hotwords,
        recent,
        cancel,
    )
}

/// Load a whisper.cpp model into a reusable context.
pub fn load_context(model_path: &Path) -> Result<WhisperContext, String> {
    if !model_path.is_file() {
        return Err(format!("找不到语音模型: {}", model_path.display()));
    }
    silence_whisper_logs();
    crate::diag::log(&format!(
        "whisper {} | {}",
        whisper_rs::get_whisper_version(),
        whisper_rs::print_system_info()
    ));
    let model_str = model_path
        .to_str()
        .ok_or("模型路径包含非法字符")?;
    let loaded_at = std::time::Instant::now();
    let ctx = WhisperContext::new_with_params(model_str, WhisperContextParameters::default())
        .map_err(|e| format!("加载模型失败: {e}"))?;
    crate::diag::log(&format!(
        "model loaded: {:.2}s {}",
        loaded_at.elapsed().as_secs_f32(),
        model_path.display()
    ));
    Ok(ctx)
}

/// Transcribe mono f32 samples recorded at `sample_rate` Hz.
pub fn transcribe_samples(
    model_path: &Path,
    mono: &[f32],
    sample_rate: u32,
    language: &str,
    duration: f64,
    correct_zh: bool,
    hotwords: &crate::hotwords::HotwordSet,
    recent: &[String],
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcription, String> {
    let ctx = load_context(model_path)?;
    transcribe_with_ctx(
        &ctx,
        mono,
        sample_rate,
        language,
        duration,
        correct_zh,
        hotwords,
        recent,
        cancel,
    )
}

/// Encoder context (in 20ms positions) used for a clip of `duration` seconds.
///
/// Whisper always encodes a padded 30s window (1500 positions) regardless of
/// clip length, so trimming it to the clip length speeds up short clips. The
/// floor matters: very small contexts (e.g. 192 for a 2s clip) lose so much
/// context around the speech that recognition collapses to "听不清"-style
/// output. Keep the 768-position floor used by the upstream dynamic-audio-ctx
/// proposal, plus a 2.56s safety margin above the clip duration.
fn audio_ctx_for(duration: f64) -> i32 {
    let needed = (duration * 50.0).ceil() as i32 + 128;
    (((needed.clamp(768, 1500) + 31) / 32) * 32).min(1500)
}

unsafe extern "C" fn abort_on_flag(data: *mut std::ffi::c_void) -> bool {
    if data.is_null() {
        return false;
    }
    let flag = &*(data as *const AtomicBool);
    flag.load(Ordering::Relaxed)
}

/// Transcribe using an already-loaded model context (avoids reloading the model each call).
pub fn transcribe_with_ctx(
    ctx: &WhisperContext,
    mono: &[f32],
    sample_rate: u32,
    language: &str,
    duration: f64,
    correct_zh: bool,
    hotwords: &crate::hotwords::HotwordSet,
    recent: &[String],
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Transcription, String> {
    silence_whisper_logs();
    let owned;
    let samples: &[f32] = if sample_rate == TARGET_RATE {
        mono
    } else {
        owned = resample_linear(mono, sample_rate, TARGET_RATE);
        &owned
    };

    let mut state = ctx.create_state().map_err(|e| format!("初始化模型失败: {e}"))?;

    let is_zh = language.split(['-', '_']).next().unwrap_or("") == "zh";

    // Greedy decoding costs a fraction of beam search (5 beams decode the
    // window five times) and keeps push-to-talk responsive on CPU-only hosts.
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_language(Some(language));
    params.set_translate(false);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    // SMT siblings share the same execution units, so whisper scales best up
    // to the number of physical cores (half of the logical processors).
    let logical = std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(4);
    let threads = (logical / 2).clamp(2, 8);
    params.set_n_threads(threads);
    let audio_ctx = audio_ctx_for(duration);
    params.set_audio_ctx(audio_ctx);
    if is_zh {
        let prompt = crate::hotwords::build_initial_prompt(ZH_INITIAL_PROMPT, &hotwords.prompt_terms);
        params.set_initial_prompt(&prompt);
        if !hotwords.prompt_terms.is_empty() {
            // Do not carry the prompt into every 30s decode window: long audio
            // relies on whisper.cpp's previous-text conditioning for coherent
            // punctuation and sentence boundaries, which carry_initial_prompt
            // would displace.
            crate::diag::log(&format!("initial prompt: {prompt}"));
        }
    }

    // Pass a raw pointer to the AtomicBool instead of whisper-rs's
    // `set_abort_callback_safe`: its trampoline casts the user-data pointer to
    // the closure type while it actually points to a boxed fat pointer, so the
    // callback reads garbage and makes whisper abort with GenericError(-6).
    // `cancel` stays alive for the whole call below.
    if let Some(flag) = cancel.as_ref() {
        unsafe {
            params.set_abort_callback(Some(abort_on_flag));
            params.set_abort_callback_user_data(Arc::as_ptr(flag) as *mut std::ffi::c_void);
        }
    }

    crate::diag::log(&format!(
        "transcribe start: lang={language} duration={duration:.2}s samples={} threads={threads}/{logical} audio_ctx={audio_ctx}",
        samples.len()
    ));
    let started = std::time::Instant::now();
    let full_res = state.full(params, samples);
    if cancel
        .as_ref()
        .map_or(false, |f| f.load(Ordering::Relaxed))
    {
        crate::diag::log("transcribe cancelled by user");
        return Err("已取消转写".to_string());
    }
    full_res.map_err(|e| {
        crate::diag::log(&format!("transcribe failed: {e}"));
        format!("转写失败: {e}")
    })?;
    crate::diag::log(&format!(
        "transcribe done: {:.2}s",
        started.elapsed().as_secs_f32()
    ));

    let mut segments = Vec::new();
    let mut total_tokens = 0i32;
    for seg in state.as_iter() {
        total_tokens += seg.n_tokens();
        let raw = seg
            .to_str_lossy()
            .map_err(|e| format!("读取转写结果失败: {e}"))?
            .into_owned();
        let text = if is_zh {
            traditional_to_simplified(&raw).into_owned()
        } else {
            raw
        };
        segments.push(Segment {
            start: seg.start_timestamp() as f64 / 100.0,
            end: seg.end_timestamp() as f64 / 100.0,
            text,
        });
    }

    let mut text = join_segments(&segments);
    let raw_text = text.clone();
    if is_zh {
        let fixed = crate::correct::correct_zh_with_recent(
            &text,
            correct_zh,
            Some(&hotwords.glossary),
            recent,
        );
        if fixed != text {
            crate::diag::log(&format!("zh correction: {text} -> {fixed}"));
            text = fixed;
        }
    }
    crate::diag::log(&format!(
        "transcribe result: segments={} tokens={} chars={}",
        segments.len(),
        total_tokens,
        text.chars().count()
    ));
    Ok(Transcription {
        text,
        raw_text,
        language: language.to_string(),
        duration,
        segments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Instant;

    fn paths() -> (PathBuf, PathBuf) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        (
            root.join("models/whisper-cpp/ggml-medium-q5_0.bin"),
            root.join("samples"),
        )
    }

    #[test]
    fn audio_ctx_has_safe_floor_and_ceiling() {
        // Short push-to-talk clips must not shrink below the safe floor.
        assert_eq!(audio_ctx_for(0.5), 768);
        assert_eq!(audio_ctx_for(2.0), 768);
        assert_eq!(audio_ctx_for(10.0), 768);
        // Longer clips grow with duration, rounded up to a multiple of 32.
        assert_eq!(audio_ctx_for(15.0), 896);
        // Never exceed the model's 1500-position encoder context.
        assert_eq!(audio_ctx_for(30.0), 1500);
        assert_eq!(audio_ctx_for(120.0), 1500);
    }

    #[test]
    fn transcribe_samples_local() {
        let (model, samples_dir) = paths();
        if !model.is_file() {
            eprintln!("skip: model missing");
            return;
        }
        for name in ["test_mixed.wav", "my_voice.wav"] {
            let path = samples_dir.join(name);
            if !path.is_file() {
                continue;
            }
            let t0 = Instant::now();
            let res = transcribe_file(&model, &path, "zh", true, &crate::hotwords::HotwordSet::empty(), &[], None).expect("transcribe failed");
            println!(
                "{}: {:.1}s -> [{}] {:?}",
                name,
                t0.elapsed().as_secs_f32(),
                res.text,
                res.segments.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>()
            );
        }
    }




    #[test]
    fn inactive_cancel_flag_does_not_break_transcription() {
        let (model, samples_dir) = paths();
        let path = samples_dir.join("test_mixed.wav");
        if !model.is_file() || !path.is_file() {
            eprintln!("skip: model or sample missing");
            return;
        }
        let flag = Arc::new(AtomicBool::new(false));
        let res = transcribe_file(
            &model,
            &path,
            "zh",
            true,
            &crate::hotwords::HotwordSet::empty(),
            &[],
            Some(flag),
        )
        .expect("transcription with an inactive cancel flag should succeed");
        assert!(!res.text.is_empty());
    }

    #[test]
    fn cancel_flag_aborts_transcription() {
        let (model, samples_dir) = paths();
        let path = samples_dir.join("test_mixed.wav");
        if !model.is_file() || !path.is_file() {
            eprintln!("skip: model or sample missing");
            return;
        }
        let flag = Arc::new(AtomicBool::new(true));
        let err = transcribe_file(
            &model,
            &path,
            "zh",
            true,
            &crate::hotwords::HotwordSet::empty(),
            &[],
            Some(flag),
        )
        .expect_err("cancelled transcription should fail");
        assert!(err.contains("已取消转写"), "unexpected error: {err}");
    }
}
