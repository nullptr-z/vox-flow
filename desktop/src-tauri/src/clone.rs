//! Voice profile management for ZipVoice zero-shot cloning.
//!
//! Enrollment saves the reference recording (resampled to 24 kHz mono WAV) and
//! its transcript (auto-transcribed with whisper.cpp) next to a small JSON
//! profile (`voices/<id>.json`). Synthesis later feeds the reference audio +
//! transcript + target text to the ZipVoice engine, which synthesizes speech
//! directly in the reference speaker's voice.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

use crate::state::{find_model, transcribe_cached, AppState};
use crate::stt;

pub use crate::zipvoice::SR;

/// Recommended/maximum reference clip length; long prompts slow inference and
/// can make short target sentences fail duration estimation.
const MIN_REFERENCE_SECS: f64 = 1.0;
const MAX_REFERENCE_SECS: f64 = 15.0;
const MAX_TOTAL_SECS: f64 = 15.0;
const MIN_PROMPT_HINT: &str = "请选择 3–15 秒清晰的说话人声音";
const LEGACY_ERROR: &str =
    "该音色是旧版档案（不含参考音频），请重新录入音色以使用新的零样本克隆模型";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    pub created_at: u64,
    /// Exact transcript of the reference audio.
    #[serde(default)]
    pub reference_text: String,
    /// File name (inside the voices directory) of the 24 kHz reference WAV.
    #[serde(default)]
    pub reference_audio: String,
    /// Language used to transcribe the reference audio ("zh" / "en").
    #[serde(default)]
    pub language: String,
    /// Legacy OpenVoice fields kept so old profiles still deserialize.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub embedding: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spectrum: Vec<f32>,
}

impl VoiceProfile {
    fn has_reference(&self) -> bool {
        !self.reference_text.trim().is_empty() && is_safe_audio_name(&self.reference_audio)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceProfileSummary {
    pub id: String,
    pub name: String,
    pub created_at: u64,
    pub reference_text: String,
    pub legacy: bool,
}

impl From<&VoiceProfile> for VoiceProfileSummary {
    fn from(p: &VoiceProfile) -> Self {
        Self {
            id: p.id.clone(),
            name: p.name.clone(),
            created_at: p.created_at,
            reference_text: p.reference_text.clone(),
            legacy: !p.has_reference(),
        }
    }
}

/// Locate the ZipVoice ONNX model directory: env override, runtime downloads
/// directory, bundled resources, beside the executable, or the development
/// project directory.
pub fn find_model_dir(app: &AppHandle) -> Result<PathBuf, String> {
    if let Ok(dir) = std::env::var("VOX_FLOW_ZIPVOICE_DIR") {
        let dir = PathBuf::from(dir);
        if model_dir_valid(&dir) {
            return Ok(dir);
        }
        return Err(format!(
            "VOX_FLOW_ZIPVOICE_DIR 指向的目录缺少 ZipVoice 模型文件: {}",
            dir.display()
        ));
    }
    if let Some(dir) = crate::models::find_zipvoice(app) {
        return Ok(dir);
    }
    Err(
        "找不到 ZipVoice 音色克隆模型，请在「设置 → 模型文件」中下载".to_string(),
    )
}

fn model_dir_valid(dir: &Path) -> bool {
    crate::zipvoice::MODEL_FILES
        .iter()
        .all(|f| dir.join(f).is_file())
}

pub(crate) fn voices_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_config_dir()
        .map_err(|e| format!("无法获取配置目录: {e}"))?
        .join("voices");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建音色目录失败: {e}"))?;
    Ok(dir)
}

fn sanitize_id(id: &str) -> Option<&str> {
    let ok = !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    ok.then_some(id)
}

fn is_safe_audio_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 80
        && name.ends_with(".wav")
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn list_profiles(app: &AppHandle) -> Vec<VoiceProfileSummary> {
    let Ok(dir) = voices_dir(app) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out: Vec<VoiceProfileSummary> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if path.extension().and_then(|x| x.to_str()) != Some("json") {
                return None;
            }
            let text = std::fs::read_to_string(&path).ok()?;
            let profile: VoiceProfile = serde_json::from_str(&text).ok()?;
            let mut summary = VoiceProfileSummary::from(&profile);
            if !summary.legacy && !dir.join(&profile.reference_audio).is_file() {
                summary.legacy = true;
            }
            Some(summary)
        })
        .collect();
    out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    out
}

pub fn load_profile(app: &AppHandle, id: &str) -> Result<VoiceProfile, String> {
    let id = sanitize_id(id).ok_or_else(|| "音色 ID 非法".to_string())?;
    let dir = voices_dir(app)?;
    let path = dir.join(format!("{id}.json"));
    let text = std::fs::read_to_string(&path).map_err(|e| format!("读取音色档案失败: {e}"))?;
    let profile: VoiceProfile =
        serde_json::from_str(&text).map_err(|e| format!("音色档案格式错误: {e}"))?;
    if !profile.has_reference() || !dir.join(&profile.reference_audio).is_file() {
        return Err(LEGACY_ERROR.to_string());
    }
    Ok(profile)
}

pub fn delete_profile(app: &AppHandle, id: &str) -> Result<(), String> {
    let id = sanitize_id(id).ok_or_else(|| "音色 ID 非法".to_string())?;
    let dir = voices_dir(app)?;
    let path = dir.join(format!("{id}.json"));
    if let Ok(text) = std::fs::read_to_string(&path) {
        if let Ok(profile) = serde_json::from_str::<VoiceProfile>(&text) {
            if is_safe_audio_name(&profile.reference_audio) {
                let _ = std::fs::remove_file(dir.join(&profile.reference_audio));
            }
        }
    }
    let _ = std::fs::remove_file(dir.join(format!("{id}.spk")));
    let _ = std::fs::remove_file(dir.join(format!("{id}.rvq")));
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("删除音色失败: {e}")),
    }
}

/// Cached Qwen3-TTS voice reference for a profile.
pub struct Qwen3VoiceRef {
    pub spk_emb: Vec<f32>,
    /// Reference RVQ codes `[num_codebooks, ref_t]` row-major (empty if never
    /// extracted).
    pub codes: Vec<i32>,
    pub ref_t: i32,
}

fn read_spk_cache(path: &Path) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() != crate::qwen3tts::SPK_DIM * 4 {
        return None;
    }
    let vals: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    vals.iter().all(|v| v.is_finite()).then_some(vals)
}

fn write_spk_cache(path: &Path, spk: &[f32]) {
    let mut bytes = Vec::with_capacity(spk.len() * 4);
    for v in spk {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let _ = std::fs::write(path, bytes);
}

/// RVQ cache layout: little-endian i32 `num_codebooks`, `ref_t`, then the
/// codes `[num_codebooks, ref_t]` row-major.
fn read_rvq_cache(path: &Path) -> Option<(Vec<i32>, i32)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 8 || (bytes.len() - 8) % 4 != 0 {
        return None;
    }
    let ints: Vec<i32> = bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let num_codebooks = ints[0];
    let ref_t = ints[1];
    if num_codebooks <= 0 || ref_t <= 0 {
        return None;
    }
    if ints.len() - 2 != num_codebooks as usize * ref_t as usize {
        return None;
    }
    Some((ints[2..].to_vec(), ref_t))
}

fn write_rvq_cache(path: &Path, num_codebooks: i32, ref_t: i32, codes: &[i32]) {
    let mut bytes = Vec::with_capacity((codes.len() + 2) * 4);
    bytes.extend_from_slice(&num_codebooks.to_le_bytes());
    bytes.extend_from_slice(&ref_t.to_le_bytes());
    for &c in codes {
        bytes.extend_from_slice(&c.to_le_bytes());
    }
    let _ = std::fs::write(path, bytes);
}

/// Load (or lazily extract and cache) the Qwen3-TTS voice reference for a
/// profile: the speaker embedding in `voices/<id>.spk` and, when `need_codes`
/// is set, the ICL RVQ codes in `voices/<id>.rvq`.
pub fn qwen3_voice_ref(
    app: &AppHandle,
    state: &AppState,
    profile: &VoiceProfile,
    need_codes: bool,
) -> Result<Qwen3VoiceRef, String> {
    let id = sanitize_id(&profile.id).ok_or_else(|| "音色 ID 非法".to_string())?;
    let dir = voices_dir(app)?;
    let spk_path = dir.join(format!("{id}.spk"));
    let rvq_path = dir.join(format!("{id}.rvq"));

    let cached_spk = read_spk_cache(&spk_path);
    let cached_rvq = if need_codes {
        read_rvq_cache(&rvq_path)
    } else {
        None
    };
    if let Some(spk_emb) = cached_spk {
        let (codes, ref_t) = cached_rvq.unwrap_or((Vec::new(), 0));
        if !need_codes || !codes.is_empty() {
            return Ok(Qwen3VoiceRef {
                spk_emb,
                codes,
                ref_t,
            });
        }
    }

    let wav_path = dir.join(&profile.reference_audio);
    let pcm = load_reference_clip(&wav_path)?;
    let vref = crate::state::with_qwen3_engine(app, state, |engine| {
        engine.extract_voice_ref_full(&pcm)
    })?;
    if vref.spk_emb.len() != crate::qwen3tts::SPK_DIM {
        return Err(format!(
            "提取的音色向量维度异常（{}，期望 {}），请检查 Qwen3-TTS 模型版本",
            vref.spk_emb.len(),
            crate::qwen3tts::SPK_DIM
        ));
    }
    write_spk_cache(&spk_path, &vref.spk_emb);
    let has_codes = vref.ref_t > 0
        && vref.num_codebooks > 0
        && vref.codes.len() == vref.num_codebooks as usize * vref.ref_t as usize;
    if has_codes {
        write_rvq_cache(&rvq_path, vref.num_codebooks, vref.ref_t, &vref.codes);
    }
    Ok(Qwen3VoiceRef {
        spk_emb: vref.spk_emb,
        codes: if need_codes && has_codes {
            vref.codes
        } else {
            Vec::new()
        },
        ref_t: if need_codes && has_codes { vref.ref_t } else { 0 },
    })
}

/// Strip leading/trailing silence from a 24 kHz clip. Long pauses dilute the
/// reference speaking-rate estimate and make ZipVoice align text to silence.
fn trim_silence(pcm: &[f32]) -> Vec<f32> {
    const FRAME: usize = (SR as usize * 20) / 1000; // 20 ms
    if pcm.len() <= FRAME * 2 {
        return pcm.to_vec();
    }
    let rms: Vec<f32> = pcm
        .chunks(FRAME)
        .map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt())
        .collect();
    let peak = rms.iter().copied().fold(0f32, f32::max);
    if peak <= 0.0 {
        return pcm.to_vec();
    }
    let threshold = (peak * 0.03).max(0.001);
    let Some(first) = rms.iter().position(|&r| r > threshold) else {
        return pcm.to_vec();
    };
    let Some(last) = rms.iter().rposition(|&r| r > threshold) else {
        return pcm.to_vec();
    };
    let pad = (SR as usize * 80) / 1000; // 80 ms padding
    let start = (first * FRAME).saturating_sub(pad);
    let end = ((last + 1) * FRAME + pad).min(pcm.len());
    if end > start {
        pcm[start..end].to_vec()
    } else {
        pcm.to_vec()
    }
}

fn load_reference_clip(path: &Path) -> Result<Vec<f32>, String> {
    if !path.is_file() {
        return Err(format!("找不到音频文件: {}", path.display()));
    }
    let (mono, rate) = stt::decode_mono(path)?;
    let pcm = if rate == SR {
        mono
    } else {
        crate::resample::resample_sinc(&mono, rate, SR)
    };
    if pcm.is_empty() {
        return Err(format!("音频文件为空: {}", path.display()));
    }
    let mut pcm = trim_silence(&pcm);
    // Quiet reference clips (e.g. phone recordings or Windows loopback
    // captures at low volume) clone poorly; normalize before saving/extracting.
    crate::loudness::boost_quiet(&mut pcm);
    Ok(pcm)
}

/// Enroll a single reference recording.
pub fn enroll(
    app: &AppHandle,
    state: &AppState,
    audio_path: &Path,
    name: Option<String>,
    language: &str,
    reference_text: Option<String>,
) -> Result<VoiceProfileSummary, String> {
    if !audio_path.is_file() {
        return Err(format!("找不到参考音频: {}", audio_path.display()));
    }
    let pcm = load_reference_clip(audio_path)?;
    let duration = pcm.len() as f64 / SR as f64;
    if duration < MIN_REFERENCE_SECS {
        return Err(format!("参考音频太短，{MIN_PROMPT_HINT}"));
    }
    if duration > MAX_REFERENCE_SECS {
        return Err(format!(
            "参考音频过长（{:.1} 秒，最长 {:.0} 秒），{MIN_PROMPT_HINT}",
            duration, MAX_REFERENCE_SECS
        ));
    }
    let fallback = audio_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("我的音色")
        .to_string();
    save_profile(app, state, &pcm, name, &fallback, language, reference_text)
}

/// Enroll a voice from multiple recordings (e.g. captured chat voice messages),
/// concatenating them with a short silence gap as the clone prompt.
fn load_merged_clips(paths: &[PathBuf]) -> Result<Vec<f32>, String> {
    if paths.is_empty() {
        return Err("请选择至少一段收录音频".to_string());
    }
    let gap = vec![0f32; (SR as f32 * 0.15) as usize];
    let mut pcm: Vec<f32> = Vec::new();
    for path in paths {
        let part = load_reference_clip(path)?;
        if !pcm.is_empty() {
            pcm.extend_from_slice(&gap);
        }
        pcm.extend_from_slice(&part);
        if pcm.len() as f64 / SR as f64 > MAX_TOTAL_SECS + 5.0 {
            return Err(format!(
                "参考音频总长超过 {:.0} 秒，请减少所选片段（建议 3–10 秒清晰人声）",
                MAX_TOTAL_SECS
            ));
        }
    }
    Ok(pcm)
}

fn validate_total_duration(pcm: &[f32]) -> Result<(), String> {
    let duration = pcm.len() as f64 / SR as f64;
    if duration < MIN_REFERENCE_SECS {
        return Err(format!("参考音频太短，{MIN_PROMPT_HINT}"));
    }
    if duration > MAX_TOTAL_SECS {
        return Err(format!(
            "所选片段总长 {:.1} 秒，超过 {:.0} 秒上限，请减少所选片段",
            duration, MAX_TOTAL_SECS
        ));
    }
    Ok(())
}

pub fn enroll_paths(
    app: &AppHandle,
    state: &AppState,
    paths: &[PathBuf],
    name: Option<String>,
    language: &str,
    reference_text: Option<String>,
) -> Result<VoiceProfileSummary, String> {
    let pcm = load_merged_clips(paths)?;
    validate_total_duration(&pcm)?;
    let fallback = paths[0]
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("我的音色")
        .to_string();
    save_profile(
        app,
        state,
        &pcm,
        name,
        &fallback,
        language,
        reference_text,
    )
}

/// Transcribe a reference clip (or merged corpus clips) without saving a profile.
pub fn preview_reference_text(
    app: &AppHandle,
    state: &AppState,
    audio_path: Option<&Path>,
    paths: &[PathBuf],
    language: &str,
) -> Result<String, String> {
    let pcm = if let Some(path) = audio_path {
        let pcm = load_reference_clip(path)?;
        let duration = pcm.len() as f64 / SR as f64;
        if duration < MIN_REFERENCE_SECS {
            return Err(format!("参考音频太短，{MIN_PROMPT_HINT}"));
        }
        if duration > MAX_REFERENCE_SECS {
            return Err(format!(
                "参考音频过长（{:.1} 秒，最长 {:.0} 秒），{MIN_PROMPT_HINT}",
                duration, MAX_REFERENCE_SECS
            ));
        }
        pcm
    } else {
        let pcm = load_merged_clips(paths)?;
        validate_total_duration(&pcm)?;
        pcm
    };
    transcribe_reference(app, state, &pcm, language)
}

/// Update the reference transcript of an existing profile (e.g. after manual
/// correction of Whisper errors).
pub fn update_reference_text(
    app: &AppHandle,
    id: &str,
    reference_text: &str,
) -> Result<VoiceProfileSummary, String> {
    let id = sanitize_id(id).ok_or_else(|| "音色 ID 非法".to_string())?;
    let text = reference_text.trim().to_string();
    if text.is_empty() {
        return Err("参考文本不能为空".to_string());
    }
    let dir = voices_dir(app)?;
    let path = dir.join(format!("{id}.json"));
    let raw = std::fs::read_to_string(&path).map_err(|e| format!("读取音色档案失败: {e}"))?;
    let mut profile: VoiceProfile =
        serde_json::from_str(&raw).map_err(|e| format!("音色档案格式错误: {e}"))?;
    if !profile.has_reference() || !dir.join(&profile.reference_audio).is_file() {
        return Err(LEGACY_ERROR.to_string());
    }
    profile.reference_text = text;
    let json = serde_json::to_string(&profile).map_err(|e| format!("序列化音色失败: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("保存音色失败: {e}"))?;
    Ok(VoiceProfileSummary::from(&profile))
}

fn transcribe_reference(
    app: &AppHandle,
    state: &AppState,
    pcm: &[f32],
    language: &str,
) -> Result<String, String> {
    let model = find_model(app)?;
    let duration = pcm.len() as f64 / SR as f64;
    let pcm16 = crate::resample::resample_sinc(pcm, SR, 16000);
    state.transcribe_cancel.store(false, std::sync::atomic::Ordering::Relaxed);
    let tr = transcribe_cached(app, state, &model, &pcm16, 16000, language, duration)?;
    let text = tr.text.trim().to_string();
    if text.is_empty() {
        return Err("未能识别参考音频中的人声，请换一段更清晰的录音".to_string());
    }
    Ok(text)
}

fn save_profile(
    app: &AppHandle,
    state: &AppState,
    pcm: &[f32],
    name: Option<String>,
    fallback: &str,
    language: &str,
    reference_text: Option<String>,
) -> Result<VoiceProfileSummary, String> {
    let reference_text = match reference_text {
        Some(t) if !t.trim().is_empty() => t.trim().to_string(),
        _ => transcribe_reference(app, state, pcm, language)?,
    };

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let dir = voices_dir(app)?;
    let mut id = format!("v{now}");
    while dir.join(format!("{id}.json")).exists() || dir.join(format!("{id}.wav")).exists() {
        id.push('x');
    }
    let name = name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string());
    let name: String = name.chars().take(32).collect();

    let audio_name = format!("{id}.wav");
    let audio_path = dir.join(&audio_name);
    write_wav(&audio_path, pcm, SR)?;

    let profile = VoiceProfile {
        id: id.clone(),
        name,
        created_at: now,
        reference_text,
        reference_audio: audio_name,
        language: language.to_string(),
        embedding: Vec::new(),
        spectrum: Vec::new(),
    };
    let json = match serde_json::to_string(&profile) {
        Ok(j) => j,
        Err(e) => {
            let _ = std::fs::remove_file(&audio_path);
            return Err(format!("序列化音色失败: {e}"));
        }
    };
    if let Err(e) = std::fs::write(dir.join(format!("{id}.json")), json) {
        let _ = std::fs::remove_file(&audio_path);
        return Err(format!("保存音色失败: {e}"));
    }
    Ok(VoiceProfileSummary::from(&profile))
}

/// Write mono 16-bit PCM WAV.
pub fn write_wav(path: &Path, samples: &[f32], rate: u32) -> Result<(), String> {
    let data_len = (samples.len() * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&rate.to_le_bytes());
    buf.extend_from_slice(&(rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, buf).map_err(|e| format!("写入音频文件失败: {e}"))
}

#[cfg(test)]
#[path = "clone_tests.rs"]
mod tests;
