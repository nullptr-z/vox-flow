//! One-time voice enrollment + lightweight tone-colour cloning.
//!
//! Uses OpenVoice V2's tone-colour converter exported to ONNX (MIT licensed, ~66 MB):
//! - Enrollment runs once: a reference recording is encoded into a 256-dim speaker
//!   embedding and saved as a small JSON profile (`voices/<id>.json`).
//! - Synthesis reuses that saved embedding; no cloning model is needed at inference.
//!   The base speech comes from the existing system TTS (`say` / SAPI), and the
//!   converter re-voices it with the enrolled tone colour.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;
use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

use crate::stt;

pub const SR: u32 = 22050;
const N_FFT: usize = 1024;
const HOP: usize = 256;
const PAD: usize = (N_FFT - HOP) / 2;
const BINS: usize = N_FFT / 2 + 1;
const EMBED_DIM: usize = 256;
const CONVERTER_FILE: &str = "converter.onnx";
const REF_ENCODER_FILE: &str = "ref_encoder.onnx";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    pub created_at: u64,
    pub embedding: Vec<f32>,
    /// Long-term energy fractions of the reference voice in [`EQ_BANDS`], used to
    /// compensate the tone converter's spectral tilt. Empty for older profiles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spectrum: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceProfileSummary {
    pub id: String,
    pub name: String,
    pub created_at: u64,
}

impl From<&VoiceProfile> for VoiceProfileSummary {
    fn from(p: &VoiceProfile) -> Self {
        Self {
            id: p.id.clone(),
            name: p.name.clone(),
            created_at: p.created_at,
        }
    }
}

/// Locate the OpenVoice ONNX model directory: env override, runtime downloads
/// directory, bundled resources, beside the executable, or the development
/// project directory.
pub fn find_model_dir(app: &AppHandle) -> Result<PathBuf, String> {
    if let Ok(dir) = std::env::var("VOX_FLOW_OPENVOICE_DIR") {
        let dir = PathBuf::from(dir);
        if model_dir_valid(&dir) {
            return Ok(dir);
        }
        return Err(format!(
            "VOX_FLOW_OPENVOICE_DIR 指向的目录缺少 {CONVERTER_FILE} / {REF_ENCODER_FILE}: {}",
            dir.display()
        ));
    }
    if let Some(dir) = crate::models::find_openvoice(app) {
        return Ok(dir);
    }
    Err(format!(
        "找不到音色克隆模型（{CONVERTER_FILE} / {REF_ENCODER_FILE}），请在「设置 → 模型文件」中下载"
    ))
}

fn model_dir_valid(dir: &Path) -> bool {
    dir.join(CONVERTER_FILE).is_file() && dir.join(REF_ENCODER_FILE).is_file()
}

fn voices_dir(app: &AppHandle) -> Result<PathBuf, String> {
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
            if profile.embedding.len() != EMBED_DIM {
                return None;
            }
            Some(VoiceProfileSummary::from(&profile))
        })
        .collect();
    out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    out
}

pub fn load_profile(app: &AppHandle, id: &str) -> Result<VoiceProfile, String> {
    let id = sanitize_id(id).ok_or_else(|| "音色 ID 非法".to_string())?;
    let path = voices_dir(app)?.join(format!("{id}.json"));
    let text = std::fs::read_to_string(&path).map_err(|e| format!("读取音色档案失败: {e}"))?;
    let profile: VoiceProfile =
        serde_json::from_str(&text).map_err(|e| format!("音色档案格式错误: {e}"))?;
    if profile.embedding.len() != EMBED_DIM {
        return Err("音色档案维度错误".to_string());
    }
    Ok(profile)
}

pub fn delete_profile(app: &AppHandle, id: &str) -> Result<(), String> {
    let id = sanitize_id(id).ok_or_else(|| "音色 ID 非法".to_string())?;
    let path = voices_dir(app)?.join(format!("{id}.json"));
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("删除音色失败: {e}")),
    }
}

/// ONNX Runtime sessions for the two OpenVoice V2 graphs.
pub struct Engine {
    _env: ort::environment::Environment,
    ref_encoder: Session,
    converter: Session,
}

impl Engine {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4);
        let env = crate::onnx::env()?;

        let ref_encoder = Session::builder(&env)
            .map_err(|e| format!("创建 ONNX 会话失败: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| format!("设置 CPU 执行设备失败: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("设置 ONNX 线程失败: {e}"))?
            .commit_from_file(dir.join(REF_ENCODER_FILE))
            .map_err(|e| format!("加载 {REF_ENCODER_FILE} 失败: {e}"))?;
        let converter = Session::builder(&env)
            .map_err(|e| format!("创建 ONNX 会话失败: {e}"))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| format!("设置 CPU 执行设备失败: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("设置 ONNX 线程失败: {e}"))?
            .commit_from_file(dir.join(CONVERTER_FILE))
            .map_err(|e| format!("加载 {CONVERTER_FILE} 失败: {e}"))?;

        Ok(Self {
            _env: env,
            ref_encoder,
            converter,
        })
    }

    /// Extract the 256-dim tone-colour embedding from 22.05 kHz mono PCM.
    pub fn embed_pcm(&mut self, pcm22: &[f32]) -> Result<Vec<f32>, String> {
        let (mags, frames) = spectrogram(pcm22)?;
        self.embed_spec(&mags, frames)
    }

    fn embed_spec(&mut self, mags: &[f32], frames: usize) -> Result<Vec<f32>, String> {
        // ref_encoder expects spec shaped [1, T, 513]; `mags` is already frame-major.
        let tensor = Tensor::from_array((
            vec![1i64, frames as i64, BINS as i64],
            mags.to_vec(),
        ))
        .map_err(|e| format!("构造输入张量失败: {e}"))?;
        let outputs = self
            .ref_encoder
            .run(ort::inputs!["spec" => tensor])
            .map_err(|e| format!("提取音色特征失败: {e}"))?;
        let se = &outputs["se"];
        let (_, data) = se
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取音色特征失败: {e}"))?;
        if data.len() != EMBED_DIM {
            return Err(format!("音色特征维度异常: {}", data.len()));
        }
        Ok(data.to_vec())
    }

    /// Re-voice `src_pcm` (22.05 kHz mono f32) with the enrolled speaker embedding.
    /// `tgt_spectrum` is the optional reference spectral balance from the profile.
    pub fn convert(
        &mut self,
        src_pcm: &[f32],
        tgt_embedding: &[f32],
        tgt_spectrum: Option<&[f32]>,
    ) -> Result<Vec<f32>, String> {
        if tgt_embedding.len() != EMBED_DIM {
            return Err("音色特征维度错误".to_string());
        }
        let (mags, frames) = spectrogram(src_pcm)?;
        let src_se = self.embed_spec(&mags, frames)?;

        // converter expects spec shaped [1, 513, T] (channel-major over frequency).
        let mut spec = vec![0f32; frames * BINS];
        for t in 0..frames {
            for k in 0..BINS {
                spec[k * frames + t] = mags[t * BINS + k];
            }
        }
        let noise = standard_normal(192 * frames, 0x2026_1224);
        let spec_t = Tensor::from_array((vec![1i64, BINS as i64, frames as i64], spec))
            .map_err(|e| format!("构造频谱张量失败: {e}"))?;
        let noise_t = Tensor::from_array((vec![1i64, 192, frames as i64], noise))
            .map_err(|e| format!("构造噪声张量失败: {e}"))?;
        let src_t = Tensor::from_array((vec![1i64, EMBED_DIM as i64, 1], src_se))
            .map_err(|e| format!("构造源音色张量失败: {e}"))?;
        let tgt_t =
            Tensor::from_array((vec![1i64, EMBED_DIM as i64, 1], tgt_embedding.to_vec()))
                .map_err(|e| format!("构造目标音色张量失败: {e}"))?;

        let outputs = self
            .converter
            .run(ort::inputs![
                "spec" => spec_t,
                "noise" => noise_t,
                "src_se" => src_t,
                "tgt_se" => tgt_t,
            ])
            .map_err(|e| format!("音色转换失败: {e}"))?;
        let wav = &outputs["wav"];
        let (_, data) = wav
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("读取合成音频失败: {e}"))?;
        Ok(finish_output(data.to_vec(), tgt_spectrum))
    }
}

/// Encode a reference recording once and persist the embedding as a voice profile.
pub fn enroll(
    app: &AppHandle,
    engine: &mut Engine,
    audio_path: &Path,
    name: Option<String>,
) -> Result<VoiceProfileSummary, String> {
    if !audio_path.is_file() {
        return Err(format!("找不到参考音频: {}", audio_path.display()));
    }
    let (mono, rate) = stt::decode_mono(audio_path)?;
    let duration = mono.len() as f64 / rate as f64;
    if duration < 1.0 {
        return Err("参考音频太短，请选择 3–30 秒清晰的说话人声音".to_string());
    }
    let pcm = if rate == SR {
        mono
    } else {
        resample_sinc(&mono, rate, SR)
    };
    let fallback = audio_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("我的音色")
        .to_string();
    save_profile(app, engine, &pcm, name, &fallback)
}

/// Enroll a voice from multiple recordings (e.g. captured chat voice messages),
/// concatenating them with a short silence gap as the clone corpus.
pub fn enroll_paths(
    app: &AppHandle,
    engine: &mut Engine,
    paths: &[PathBuf],
    name: Option<String>,
) -> Result<VoiceProfileSummary, String> {
    if paths.is_empty() {
        return Err("请选择至少一段收录音频".to_string());
    }
    let gap = vec![0f32; (SR as f32 * 0.15) as usize];
    let mut pcm: Vec<f32> = Vec::new();
    for path in paths {
        if !path.is_file() {
            return Err(format!("找不到音频文件: {}", path.display()));
        }
        let (mono, rate) = stt::decode_mono(path)?;
        let part = if rate == SR {
            mono
        } else {
            resample_sinc(&mono, rate, SR)
        };
        if !pcm.is_empty() && !part.is_empty() {
            pcm.extend_from_slice(&gap);
        }
        pcm.extend_from_slice(&part);
    }
    let duration = pcm.len() as f64 / SR as f64;
    if duration < 1.0 {
        return Err("参考音频太短，总计至少需要 1 秒清晰人声".to_string());
    }
    if duration > 120.0 {
        return Err("参考音频过长（超过 120 秒），请减少所选片段".to_string());
    }
    let fallback = paths[0]
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("我的音色")
        .to_string();
    save_profile(app, engine, &pcm, name, &fallback)
}

fn save_profile(
    app: &AppHandle,
    engine: &mut Engine,
    pcm: &[f32],
    name: Option<String>,
    fallback: &str,
) -> Result<VoiceProfileSummary, String> {
    let embedding = engine.embed_pcm(pcm)?;
    if embedding.iter().any(|v| !v.is_finite()) {
        return Err("提取出的音色特征无效".to_string());
    }
    let spectrum = spectral_balance(pcm).unwrap_or_default();

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let id = format!("v{now}");
    let name = name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string());
    let name: String = name.chars().take(32).collect();

    let profile = VoiceProfile {
        id: id.clone(),
        name,
        created_at: now,
        embedding,
        spectrum,
    };
    let path = voices_dir(app)?.join(format!("{id}.json"));
    let json = serde_json::to_string(&profile).map_err(|e| format!("序列化音色失败: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("保存音色失败: {e}"))?;
    Ok(VoiceProfileSummary::from(&profile))
}

pub use crate::resample::resample_sinc;

/// Spectral bands (Hz) used for output tilt compensation.
const EQ_BANDS: [(f32, f32); 4] = [
    (300.0, 1000.0),
    (1000.0, 3000.0),
    (3000.0, 6000.0),
    (6000.0, 9000.0),
];
const EQ_GAIN_MIN_DB: f32 = -6.0;
const EQ_GAIN_MAX_DB: f32 = 9.0;
const TARGET_RMS: f32 = 0.13;
const MAX_PEAK: f32 = 0.95;

/// Fraction of total spectral energy in each [`EQ_BANDS`] band.
fn spectral_balance(wav: &[f32]) -> Result<Vec<f32>, String> {
    let (mags, frames) = spectrogram(wav)?;
    let bin_hz = SR as f32 / N_FFT as f32;
    let total: f64 = mags.iter().map(|m| *m as f64 * *m as f64).sum();
    let mut out = Vec::with_capacity(EQ_BANDS.len());
    for (lo, hi) in EQ_BANDS {
        let k0 = (lo / bin_hz).ceil() as usize;
        let k1 = ((hi / bin_hz).floor() as usize).min(BINS - 1);
        let mut energy = 0f64;
        for t in 0..frames {
            let row = &mags[t * BINS..(t + 1) * BINS];
            for m in &row[k0..=k1] {
                let v = *m as f64;
                energy += v * v;
            }
        }
        out.push(if total > 0.0 {
            (energy / total) as f32
        } else {
            0.0
        });
    }
    Ok(out)
}

/// RBJ peaking EQ applied in place.
fn apply_peaking_eq(wav: &mut [f32], freq: f32, q: f32, gain_db: f32) {
    if gain_db.abs() < 0.1 || freq <= 0.0 || freq >= SR as f32 * 0.49 {
        return;
    }
    let a = 10f32.powf(gain_db / 40.0);
    let w0 = 2.0 * std::f32::consts::PI * freq / SR as f32;
    let alpha = w0.sin() / (2.0 * q);
    let cos_w0 = w0.cos();
    let norm = 1.0 + alpha / a;
    let b0 = (1.0 + alpha * a) / norm;
    let b1 = (-2.0 * cos_w0) / norm;
    let b2 = (1.0 - alpha * a) / norm;
    let a1 = (-2.0 * cos_w0) / norm;
    let a2 = (1.0 - alpha / a) / norm;

    let (mut x1, mut x2, mut y1, mut y2) = (0f32, 0f32, 0f32, 0f32);
    for s in wav.iter_mut() {
        let x0 = *s;
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        *s = y0;
    }
}

/// Output polish for converted speech.
///
/// OpenVoice V2's vocoder can shift the long-term spectrum well away from the
/// enrolled voice (typically losing several dB in the 1–6 kHz range), which makes
/// the result sound muffled/boxy and "electronic". If the profile carries the
/// reference spectral balance, match it with a gentle multi-band EQ; then
/// normalise the peak so cloned speech is as loud as the base TTS output.
fn finish_output(mut wav: Vec<f32>, tgt_spectrum: Option<&[f32]>) -> Vec<f32> {
    if wav.is_empty() {
        return wav;
    }
    if let Some(target) = tgt_spectrum {
        if target.len() == EQ_BANDS.len() {
            if let Ok(current) = spectral_balance(&wav) {
                for (i, (lo, hi)) in EQ_BANDS.iter().enumerate() {
                    if target[i] > 0.0 && current[i] > 0.0 {
                        let gain_db = (10.0 * (target[i] / current[i]).log10())
                            .clamp(EQ_GAIN_MIN_DB, EQ_GAIN_MAX_DB);
                        let center = (*lo * *hi).sqrt();
                        let q = center / (*hi - *lo);
                        apply_peaking_eq(&mut wav, center, q, gain_db);
                    }
                }
            }
        }
    }

    let rms = (wav.iter().map(|s| s * s).sum::<f32>() / wav.len() as f32).sqrt();
    if rms > 1e-4 && rms.is_finite() {
        let mut gain = TARGET_RMS / rms;
        let peak = wav.iter().fold(0f32, |m, s| m.max(s.abs()));
        if peak * gain > MAX_PEAK {
            gain = MAX_PEAK / peak;
        }
        for s in wav.iter_mut() {
            *s *= gain;
        }
    }
    wav
}

/// Short-time Fourier magnitude spectrogram matching OpenVoice's
/// `spectrogram_torch(center=False)` (reflect pad 384, periodic Hann 1024, hop 256).
/// Returns frame-major magnitudes `[T * 513]` and the frame count.
fn spectrogram(wav: &[f32]) -> Result<(Vec<f32>, usize), String> {
    if wav.len() <= PAD {
        return Err("音频太短，无法分析频谱".to_string());
    }
    let n = wav.len();
    let frames = 1 + (n - (N_FFT - 2 * PAD)) / HOP;
    let mut padded = Vec::with_capacity(n + 2 * PAD);
    for i in (1..=PAD).rev() {
        padded.push(wav[i]);
    }
    padded.extend_from_slice(wav);
    for i in (n - 1 - PAD..=n - 2).rev() {
        padded.push(wav[i]);
    }

    let win: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos())
        .collect();
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(N_FFT);
    let mut input = r2c.make_input_vec();
    let mut output = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut mags = vec![0f32; frames * BINS];

    for t in 0..frames {
        let start = t * HOP;
        for i in 0..N_FFT {
            input[i] = padded[start + i] * win[i];
        }
        r2c.process_with_scratch(&mut input, &mut output, &mut scratch)
            .map_err(|e| format!("STFT 失败: {e}"))?;
        for k in 0..BINS {
            let c = output[k];
            mags[t * BINS + k] = (c.re * c.re + c.im * c.im + 1e-6).sqrt();
        }
    }
    Ok((mags, frames))
}

/// Deterministic standard-normal samples (splitmix64 + Box-Muller).
fn standard_normal(len: usize, seed: u64) -> Vec<f32> {
    struct Rng(u64);
    impl Rng {
        fn next_unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            // (0, 1): avoid log(0)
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
