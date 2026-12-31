//! Model-file discovery and on-demand download management.
//!
//! Models are not bundled with the installer. Users download the required ones
//! from the settings screen; files land in `<app_data_dir>/models` (plus the
//! existing Piper model directory). Development checkouts under `models/` are
//! still recognised so local dev works without re-downloading.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::Serialize;
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, Manager};

pub struct WhisperModelSpec {
    pub key: &'static str,
    pub file: &'static str,
    pub label: &'static str,
    pub note: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// Selectable Whisper ggml models. All use the same whisper.cpp loader, so
/// switching models needs no inference-code changes.
pub const WHISPER_MODELS: &[WhisperModelSpec] = &[WhisperModelSpec {
    key: "medium",
    file: "ggml-medium-q5_0.bin",
    label: "Whisper 语音转写 · Medium（均衡）",
    note: "ggml-medium-q5_0 · 约 514MB · 多语言，速度与精度均衡",
    size: 539_212_467,
    sha256: "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
}];

pub fn whisper_spec(key: &str) -> Option<&'static WhisperModelSpec> {
    WHISPER_MODELS.iter().find(|m| m.key == key)
}

pub fn whisper_download_id(key: &str) -> String {
    format!("whisper:{key}")
}

const ZIPVOICE_ARCHIVE_TOP: &str = "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia";
const ZIPVOICE_ARCHIVE_SIZE: u64 = 109_162_785;
const ZIPVOICE_ARCHIVE_SHA256: &str =
    "77219c8b40f4ee8d73a7f902305ff6c1128ef9b54461c41b4ca6ed890b6c2803";
const ZIPVOICE_ARCHIVE_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2";
const ZIPVOICE_ENCODER_SIZE: u64 = 5_570_211;
const ZIPVOICE_ENCODER_SHA256: &str =
    "f2de9a761a85e5ddd125dee6e05bad1c7ee92c11b83b4d775dab216a6aa41379";
const ZIPVOICE_DECODER_SIZE: u64 = 124_657_100;
const ZIPVOICE_DECODER_SHA256: &str =
    "3cc2e08a96610d7ea1b227398e97cdbbe0414499741d3aec0b8113db2a2ab251";
const ZIPVOICE_TOKENS_SIZE: u64 = 2_570;
const ZIPVOICE_TOKENS_SHA256: &str =
    "ce98c1afc5f7a20c2484dffdd68a1fff0a4a2cc707328833750c4476c37cdbda";
const ZIPVOICE_LEXICON_SIZE: u64 = 1_727_147;
const ZIPVOICE_LEXICON_SHA256: &str =
    "c94b049d970e971acdc2a7e5e7b23ca594222a9d640e417c711f2ad1e7bb7d46";
const ZIPVOICE_VOCODER_SIZE: u64 = 54_157_409;
const ZIPVOICE_VOCODER_SHA256: &str =
    "bcb3b970e384161c4d634f0bb9e999ff1c471b34c9bc0b1049a5014065ed3cc0";
const ZIPVOICE_VOCODER_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos_24khz.onnx";
const ZIPVOICE_LEXICON_EN_SIZE: u64 = 6_305_773;
const ZIPVOICE_LEXICON_EN_SHA256: &str =
    "8b67ae549a465eee78f92ecb74644ad90c3c58ce65f19c68baf85878a10ef73a";
const ZIPVOICE_LEXICON_EN_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt";
const ZIPVOICE_TOTAL_DOWNLOAD: u64 =
    ZIPVOICE_ARCHIVE_SIZE + ZIPVOICE_VOCODER_SIZE + ZIPVOICE_LEXICON_EN_SIZE;

const QWEN3TTS_TOKENIZER_SIZE: u64 = 291_150_624;
const QWEN3TTS_TOKENIZER_SHA256: &str =
    "1883beeed99348fc35e23dd225e9082f93f6f8c109330a33d935baa8acdbfd94";
const QWEN3TTS_TALKER_SIZE: u64 = 1_219_245_248;
const QWEN3TTS_TALKER_SHA256: &str =
    "ea393ebaf2167ea23ce9fc18b093822851358a950d7075cd47ab4f6ce23e887d";
const QWEN3TTS_URLS: &[&str] = &[
    "https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/",
    "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/",
];
const QWEN3TTS_TOTAL_DOWNLOAD: u64 = QWEN3TTS_TOKENIZER_SIZE + QWEN3TTS_TALKER_SIZE;

const SENSEVOICE_MODEL_SIZE: u64 = 239_233_841;
const SENSEVOICE_MODEL_SHA256: &str =
    "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51";
const SENSEVOICE_TOKENS_SIZE: u64 = 315_894;
const SENSEVOICE_TOKENS_SHA256: &str =
    "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc";
const SENSEVOICE_URLS: &[&str] = &[
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/",
    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/",
];
const SENSEVOICE_TOTAL_DOWNLOAD: u64 = SENSEVOICE_MODEL_SIZE + SENSEVOICE_TOKENS_SIZE;

const PARAFORMER_MODEL_SIZE: u64 = 227_330_205;
const PARAFORMER_MODEL_SHA256: &str =
    "90bc03034ae1bef9575f8cc798cd1519c8be8aa9e8b458a033e32017ff4d584c";
const PARAFORMER_TOKENS_SIZE: u64 = 75_354;
const PARAFORMER_TOKENS_SHA256: &str =
    "6c0e3b35cece259829e6cb5b8d90d13db88f61ea3a2953d11898e4b2bfd7a2e2";
const PARAFORMER_URLS: &[&str] = &[
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-paraformer-zh-2024-03-09/resolve/main/",
    "https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-zh-2024-03-09/resolve/main/",
];
const PARAFORMER_TOTAL_DOWNLOAD: u64 = PARAFORMER_MODEL_SIZE + PARAFORMER_TOKENS_SIZE;

const PUNCTUATION_MODEL_SIZE: u64 = 75_519_198;
const PUNCTUATION_MODEL_SHA256: &str =
    "65a3fb9f5ad7bfb96bf69e0dc4481df97f6ee60513c1d94ce981ba6effd524b1";
const PUNCTUATION_URLS: &[&str] = &[
    "https://hf-mirror.com/ranger810/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8/resolve/main/",
    "https://huggingface.co/ranger810/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8/resolve/main/",
];
const PUNCTUATION_TOTAL_DOWNLOAD: u64 = PUNCTUATION_MODEL_SIZE;
const PARAFORMER_BUNDLE_TOTAL_DOWNLOAD: u64 =
    PARAFORMER_TOTAL_DOWNLOAD + PUNCTUATION_TOTAL_DOWNLOAD;

const ZH_LM_MODEL_SIZE: u64 = 103_551_774;
const ZH_LM_MODEL_SHA256: &str = "231bfd71483eaa0485aa8142f086f6d5bd1fe53a7e36395d05d88893a1b9642a";
const ZH_LM_VOCAB_SIZE: u64 = 109_540;
const ZH_LM_VOCAB_SHA256: &str = "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c";
const ZH_LM_BASE_URLS: &[&str] = &[
    "https://hf-mirror.com/onnx-community/chinese-roberta-wwm-ext-ONNX/resolve/main/",
    "https://huggingface.co/onnx-community/chinese-roberta-wwm-ext-ONNX/resolve/main/",
];
const ZH_LM_TOTAL_DOWNLOAD: u64 = ZH_LM_MODEL_SIZE + ZH_LM_VOCAB_SIZE;

#[derive(Debug, Clone, Serialize)]
pub struct ModelFileInfo {
    pub id: String,
    pub label: String,
    pub note: String,
    pub group: String,
    /// Required by the currently selected engine; missing required models
    /// trigger the first-run download guidance and the settings warning dot.
    pub required: bool,
    /// Part of the recommended Chinese bundle, pre-checked on first launch
    /// even when the model is not the currently active engine (e.g. ZipVoice
    /// stays available as a lightweight fallback).
    pub default_download: bool,
    pub installed: bool,
    /// Selected by the current settings (transcription / cloning engine, or
    /// the feature that consumes this model). This is what "使用中" means.
    pub active: bool,
}

#[derive(Clone, Serialize)]
struct ProgressPayload {
    id: String,
    phase: String,
    percent: u32,
    message: String,
    speed_bps: u64,
}

pub(crate) fn emit_progress(app: &AppHandle, id: &str, phase: &str, percent: u32, message: &str) {
    emit_progress_with_speed(app, id, phase, percent, message, 0);
}

fn emit_progress_with_speed(
    app: &AppHandle,
    id: &str,
    phase: &str,
    percent: u32,
    message: &str,
    speed_bps: u64,
) {
    let _ = app.emit(
        "model-download",
        ProgressPayload {
            id: id.to_string(),
            phase: phase.to_string(),
            percent: percent.min(100),
            message: message.to_string(),
            speed_bps,
        },
    );
}

/// Runtime directory for downloaded models (`<app_data_dir>/models`).
pub fn models_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("无法获取应用数据目录: {e}"))?
        .join("models");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    Ok(dir)
}

pub(crate) fn app_models_dir(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_data_dir().ok().map(|d| d.join("models"))
}

fn find_whisper_file(app: &AppHandle, file: &str) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("whisper-cpp").join(file));
        candidates.push(dir.join(file));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join(file));
        candidates.push(dir.join(file));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join(file));
            candidates.push(dir.join(file));
        }
    }
    let root = crate::state::repo_root();
    candidates.push(root.join("models").join("whisper-cpp").join(file));
    candidates.push(root.join("models").join(file));
    candidates.into_iter().find(|p| p.is_file())
}

/// Locate the selected Whisper model, falling back to any other installed
/// variant so an upgraded app with only the old Medium model keeps working.
pub fn find_whisper(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("VOX_FLOW_WHISPER_MODEL") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let selected = crate::settings::whisper_model(app);
    if let Some(spec) = whisper_spec(&selected) {
        if let Some(path) = find_whisper_file(app, spec.file) {
            return Some(path);
        }
    }
    WHISPER_MODELS
        .iter()
        .filter(|spec| spec.key != selected)
        .find_map(|spec| find_whisper_file(app, spec.file))
}

fn sensevoice_dir_valid(dir: &Path) -> bool {
    crate::sensevoice::MODEL_FILES
        .iter()
        .all(|f| dir.join(f).is_file())
}

pub fn find_sensevoice(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("VOX_FLOW_SENSEVOICE_DIR") {
        let dir = PathBuf::from(dir);
        if sensevoice_dir_valid(&dir) {
            return Some(dir);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("sensevoice"));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("sensevoice"));
        candidates.push(dir.join("sensevoice"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("sensevoice"));
            candidates.push(dir.join("sensevoice"));
        }
    }
    candidates.push(crate::state::repo_root().join("models").join("sensevoice"));
    candidates.into_iter().find(|d| sensevoice_dir_valid(d))
}

fn punctuation_dir_valid(dir: &Path) -> bool {
    crate::punctuation::MODEL_FILES
        .iter()
        .all(|f| dir.join(f).is_file())
}

/// Locate the downloaded CT-Transformer punctuation model directory.
pub fn find_punctuation(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("VOX_FLOW_PUNCTUATION_DIR") {
        let dir = PathBuf::from(dir);
        if punctuation_dir_valid(&dir) {
            return Some(dir);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("punctuation-zh-en"));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("punctuation-zh-en"));
        candidates.push(dir.join("punctuation-zh-en"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("punctuation-zh-en"));
            candidates.push(dir.join("punctuation-zh-en"));
        }
    }
    candidates.push(
        crate::state::repo_root()
            .join("models")
            .join("punctuation-zh-en"),
    );
    candidates.into_iter().find(|d| punctuation_dir_valid(d))
}

fn paraformer_dir_valid(dir: &Path) -> bool {
    crate::paraformer::MODEL_FILES
        .iter()
        .all(|f| dir.join(f).is_file())
}

/// Locate the downloaded Paraformer-zh ONNX model directory.
pub fn find_paraformer(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("VOX_FLOW_PARAFORMER_DIR") {
        let dir = PathBuf::from(dir);
        if paraformer_dir_valid(&dir) {
            return Some(dir);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("paraformer-zh"));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("paraformer-zh"));
        candidates.push(dir.join("paraformer-zh"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("paraformer-zh"));
            candidates.push(dir.join("paraformer-zh"));
        }
    }
    candidates.push(
        crate::state::repo_root()
            .join("models")
            .join("paraformer-zh"),
    );
    candidates.into_iter().find(|d| paraformer_dir_valid(d))
}

/// Locate the downloaded Qwen3-ASR ONNX model directory.
pub fn find_qwen3_asr(app: &AppHandle) -> Option<PathBuf> {
    crate::qwen3_asr_store::find(app)
}

/// Locate a downloaded hotword lexicon file (e.g. `wow.txt`) under
/// `models/hotwords/` in the app data dir, resources, or dev checkout.
fn zh_lm_dir_valid(dir: &Path) -> bool {
    crate::zh_lm::MODEL_FILES
        .iter()
        .all(|f| dir.join(f).is_file())
}

/// Locate the downloaded Chinese sentence-correction model directory.
pub fn find_zh_lm(app: &AppHandle) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("zh-lm"));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("zh-lm"));
        candidates.push(dir.join("zh-lm"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("zh-lm"));
            candidates.push(dir.join("zh-lm"));
        }
    }
    candidates.push(crate::state::repo_root().join("models").join("zh-lm"));
    candidates.into_iter().find(|d| zh_lm_dir_valid(d))
}

pub fn find_hotword(app: &AppHandle, file: &str) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("hotwords").join(file));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("hotwords").join(file));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("hotwords").join(file));
        }
    }
    candidates.push(
        crate::state::repo_root()
            .join("models")
            .join("hotwords")
            .join(file),
    );
    candidates.into_iter().find(|p| p.is_file())
}

fn zipvoice_dir_valid(dir: &Path) -> bool {
    crate::zipvoice::MODEL_FILES
        .iter()
        .all(|f| dir.join(f).is_file())
}

pub fn find_zipvoice(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("VOX_FLOW_ZIPVOICE_DIR") {
        let dir = PathBuf::from(dir);
        if zipvoice_dir_valid(&dir) {
            return Some(dir);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("zipvoice"));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("zipvoice"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("zipvoice"));
        }
    }
    candidates.push(crate::state::repo_root().join("models").join("zipvoice"));
    candidates.into_iter().find(|d| zipvoice_dir_valid(d))
}

fn qwen3tts_dir_valid(dir: &Path) -> bool {
    crate::qwen3tts::MODEL_FILES
        .iter()
        .all(|f| dir.join(f).is_file())
}

pub fn find_qwen3tts(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("VOX_FLOW_QWEN3TTS_DIR") {
        let dir = PathBuf::from(dir);
        if qwen3tts_dir_valid(&dir) {
            return Some(dir);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("qwen3tts"));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("qwen3tts"));
        candidates.push(dir.join("qwen3tts"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("qwen3tts"));
            candidates.push(dir.join("qwen3tts"));
        }
    }
    candidates.push(crate::state::repo_root().join("models").join("qwen3tts"));
    candidates.into_iter().find(|d| qwen3tts_dir_valid(d))
}

pub fn list(app: &AppHandle) -> Vec<ModelFileInfo> {
    let settings = crate::settings::snapshot(app);
    let qwen_selected = settings.clone_engine != "zipvoice";
    let sensevoice_selected = settings.stt_engine == "sensevoice";
    let paraformer_selected = settings.stt_engine == "paraformer";
    let qwen3_asr_selected = settings.stt_engine == "qwen3_asr";
    let whisper_selected = settings.stt_engine == "whisper";
    let selected_whisper = settings.whisper_model.as_str();
    let zh_lm_installed = find_zh_lm(app).is_some();
    let mut out = Vec::new();
    for spec in WHISPER_MODELS {
        out.push(ModelFileInfo {
            id: whisper_download_id(spec.key),
            label: spec.label.to_string(),
            note: spec.note.to_string(),
            group: "语音转写".to_string(),
            required: whisper_selected && spec.key == selected_whisper,
            default_download: false,
            installed: find_whisper_file(app, spec.file).is_some(),
            active: whisper_selected && spec.key == selected_whisper,
        });
    }
    out.push(ModelFileInfo {
        id: "sensevoice".to_string(),
        label: "SenseVoice 中文语音转写".to_string(),
        note: "约 228MB · 中文识别更准、速度更快，适合中文日常使用".to_string(),
        group: "语音转写".to_string(),
        required: sensevoice_selected,
        default_download: true,
        installed: find_sensevoice(app).is_some(),
        active: sensevoice_selected,
    });
    out.push(ModelFileInfo {
        id: "paraformer".to_string(),
        label: "Paraformer-zh 中文语音转写".to_string(),
        note: "约 289MB · 含标点恢复模型；自动补标点、转换数字，支持普通话与多种方言".to_string(),
        group: "语音转写".to_string(),
        required: paraformer_selected,
        default_download: false,
        installed: find_paraformer(app).is_some() && find_punctuation(app).is_some(),
        active: paraformer_selected,
    });
    out.push(ModelFileInfo {
        id: "qwen3_asr".to_string(),
        label: "Qwen3-ASR 多语言语音转写".to_string(),
        note: "约 838MB · 多语言与中文方言，原生标点；支持自定义热词提示".to_string(),
        group: "语音转写".to_string(),
        required: qwen3_asr_selected,
        default_download: false,
        installed: find_qwen3_asr(app).is_some(),
        active: qwen3_asr_selected,
    });
    out.push(ModelFileInfo {
        id: "zh_lm".to_string(),
        label: "整句同音纠错模型（可选）".to_string(),
        note: "约 99MB · 结合整句上下文修正同音错字；开启「整句纠错」开关时自动下载".to_string(),
        group: "转写纠错".to_string(),
        required: false,
        default_download: false,
        installed: zh_lm_installed,
        active: settings.zh_lm_correct,
    });
    out.extend([
        ModelFileInfo {
            id: "qwen3tts".to_string(),
            label: "Qwen3-TTS 声音克隆（高音质）".to_string(),
            note: "约 1.5GB · 音色更像本人，支持显卡加速；默认下载".to_string(),
            group: "音色克隆".to_string(),
            required: qwen_selected,
            default_download: true,
            installed: find_qwen3tts(app).is_some(),
            active: qwen_selected,
        },
        ModelFileInfo {
            id: "zipvoice".to_string(),
            label: "ZipVoice 声音克隆（轻量）".to_string(),
            note: "约 170MB · 体积小、纯 CPU 可用；默认下载".to_string(),
            group: "音色克隆".to_string(),
            required: !qwen_selected,
            default_download: true,
            installed: find_zipvoice(app).is_some(),
            active: !qwen_selected,
        },
    ]);
    for p in crate::hotwords::PACKS {
        out.push(ModelFileInfo {
            id: format!("hotword:{}", p.id),
            label: p.label.to_string(),
            note: p.note.to_string(),
            group: "热词组".to_string(),
            required: false,
            default_download: false,
            installed: find_hotword(app, p.file_name).is_some(),
            active: settings.hotword_packs.iter().any(|id| id == p.id),
        });
    }
    for p in crate::piper::list_presets(app) {
        let id = format!("piper:{}", p.id);
        out.push(ModelFileInfo {
            id: id.clone(),
            label: format!("Piper 语音 · {}", p.label),
            note: format!("{} · 可选（不装则使用系统 TTS）", p.note),
            group: "可选合成语音".to_string(),
            required: false,
            default_download: false,
            installed: p.installed,
            active: settings.voice == id,
        });
    }
    out
}

fn curl_command() -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = Command::new("curl.exe");
        cmd.creation_flags(0x08000000);
        cmd
    }
    #[cfg(not(windows))]
    {
        Command::new("curl")
    }
}

fn file_sha256(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("读取文件失败: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("读取文件失败: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

/// Download one file with a byte-progress event, resolved against a model's
/// overall expected byte count. Emits transfer speed alongside progress.
pub(crate) fn curl_download(
    app: &AppHandle,
    id: &str,
    url: &str,
    dest: &Path,
    done_before: u64,
    total: u64,
    label: &str,
) -> Result<(), String> {
    let mut cmd = curl_command();
    cmd.args([
        "-L",
        "--fail",
        "--silent",
        "--show-error",
        "--retry",
        "2",
        "--connect-timeout",
        "20",
    ]);
    if let Some(proxy) = crate::settings::proxy_url(app) {
        cmd.arg("--proxy").arg(proxy);
    }
    let mut child = cmd
        .arg("-o")
        .arg(dest)
        .arg(url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("启动下载失败: {e}"))?;

    let expected_this = total.saturating_sub(done_before);
    let mut last_percent = 101u32;
    let mut last_emit = Instant::now() - Duration::from_secs(1);
    let mut last_len = 0u64;
    let mut last_time = Instant::now();
    let mut speed_ema = 0f64;
    let mut last_seen_len = 0u64;
    let mut last_growth = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    let mut err = String::new();
                    if let Some(mut stderr) = child.stderr.take() {
                        let _ = stderr.read_to_string(&mut err);
                    }
                    let err = err.trim();
                    return Err(if err.is_empty() {
                        format!("下载失败: {label}")
                    } else {
                        format!("下载失败: {err}")
                    });
                }
                break;
            }
            Ok(None) => {
                let now = Instant::now();
                let len = dest.metadata().map(|m| m.len()).unwrap_or(0);
                if len != last_seen_len {
                    last_seen_len = len;
                    last_growth = now;
                }
                // Some mirrors deliver all bytes but keep the connection open,
                // leaving curl waiting forever after the file is complete.
                if expected_this > 0
                    && len >= expected_this
                    && now.duration_since(last_growth) >= Duration::from_secs(3)
                {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                // Abort truly stalled transfers so the mirror fallback can run.
                if expected_this > 0
                    && len < expected_this
                    && now.duration_since(last_growth) >= Duration::from_secs(60)
                {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("下载停滞超时: {label}"));
                }
                let dt = now.duration_since(last_time).as_secs_f64();
                if dt >= 0.2 {
                    let inst = len.saturating_sub(last_len) as f64 / dt;
                    speed_ema = if speed_ema <= 0.0 {
                        inst
                    } else {
                        speed_ema * 0.6 + inst * 0.4
                    };
                    last_len = len;
                    last_time = now;
                }
                let percent = if total > 0 {
                    ((done_before + len).min(total) * 100 / total) as u32
                } else {
                    0
                };
                if percent != last_percent
                    || now.duration_since(last_emit) >= Duration::from_millis(500)
                {
                    last_percent = percent;
                    last_emit = now;
                    let speed_bps = speed_ema.max(0.0) as u64;
                    emit_progress_with_speed(
                        app,
                        id,
                        "progress",
                        percent,
                        &format!("正在下载 {label} · {percent}%"),
                        speed_bps,
                    );
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(format!("等待下载失败: {e}"));
            }
        }
    }
    Ok(())
}

pub(crate) fn download_from_mirrors(
    app: &AppHandle,
    id: &str,
    urls: &[String],
    dest: &Path,
    done_before: u64,
    total: u64,
    label: &str,
) -> Result<(), String> {
    let mut last_err = String::new();
    for url in urls {
        let _ = std::fs::remove_file(dest);
        match curl_download(app, id, url, dest, done_before, total, label) {
            Ok(()) => return Ok(()),
            Err(e) => last_err = e,
        }
    }
    let _ = std::fs::remove_file(dest);
    Err(last_err)
}

pub(crate) fn verify_file(
    path: &Path,
    expected_size: u64,
    expected_sha: &str,
    label: &str,
) -> Result<(), String> {
    let size = path
        .metadata()
        .map(|m| m.len())
        .map_err(|e| format!("下载结果缺失: {e}"))?;
    if size != expected_size {
        return Err(format!(
            "{label} 文件大小不符（期望 {expected_size} 字节，实际 {size} 字节）"
        ));
    }
    let sha = file_sha256(path)?;
    if !sha.eq_ignore_ascii_case(expected_sha) {
        return Err(format!("{label} 校验失败（SHA256 不匹配）"));
    }
    Ok(())
}

fn download_whisper(app: &AppHandle, spec: &WhisperModelSpec) -> Result<(), String> {
    let dir = models_dir(app)?.join("whisper-cpp");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    let id = whisper_download_id(spec.key);
    let dest = dir.join(spec.file);
    let tmp = dir.join(format!("{}.part", spec.file));
    let size_mb = spec.size / (1024 * 1024);
    emit_progress(
        app,
        &id,
        "start",
        0,
        &format!("正在准备下载 {}（约 {size_mb}MB）…", spec.label),
    );
    let urls: Vec<String> = [
        format!(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}",
            spec.file
        ),
        format!(
            "https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/{}",
            spec.file
        ),
    ]
    .to_vec();
    download_from_mirrors(app, &id, &urls, &tmp, 0, spec.size, spec.file)?;
    emit_progress(app, &id, "progress", 99, "正在校验模型文件…");
    verify_file(&tmp, spec.size, spec.sha256, spec.label)?;
    if dest.exists() {
        let _ = std::fs::remove_file(&dest);
    }
    std::fs::rename(&tmp, &dest).map_err(|e| format!("保存模型失败: {e}"))?;
    emit_progress(app, &id, "done", 100, "Whisper 模型已安装");
    Ok(())
}

pub(crate) fn tar_command() -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = Command::new("tar.exe");
        cmd.creation_flags(0x08000000);
        cmd
    }
    #[cfg(not(windows))]
    {
        Command::new("tar")
    }
}

fn download_zipvoice(app: &AppHandle) -> Result<(), String> {
    let dir = models_dir(app)?.join("zipvoice");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    let id = "zipvoice";
    emit_progress(
        app,
        id,
        "start",
        0,
        "正在下载 ZipVoice 克隆模型（约 170MB）…",
    );

    // 1) Download the model archive and extract the ONNX graphs + Chinese lexicons.
    let archive = dir.join("zipvoice.tar.bz2.part");
    let urls = vec![ZIPVOICE_ARCHIVE_URL.to_string()];
    download_from_mirrors(
        app,
        id,
        &urls,
        &archive,
        0,
        ZIPVOICE_TOTAL_DOWNLOAD,
        "ZipVoice 模型包",
    )?;
    emit_progress(app, id, "progress", 64, "正在校验模型包…");
    if let Err(e) = verify_file(
        &archive,
        ZIPVOICE_ARCHIVE_SIZE,
        ZIPVOICE_ARCHIVE_SHA256,
        "ZipVoice 模型包",
    ) {
        let _ = std::fs::remove_file(&archive);
        return Err(e);
    }

    let extract_dir = dir.join("extract.tmp");
    let _ = std::fs::remove_dir_all(&extract_dir);
    std::fs::create_dir_all(&extract_dir).map_err(|e| format!("创建解压目录失败: {e}"))?;
    emit_progress(app, id, "progress", 64, "正在解压模型…");
    let members: Vec<String> = [
        crate::zipvoice::ENCODER_FILE,
        crate::zipvoice::DECODER_FILE,
        crate::zipvoice::TOKENS_FILE,
        crate::zipvoice::LEXICON_FILE,
    ]
    .iter()
    .map(|name| format!("{ZIPVOICE_ARCHIVE_TOP}/{name}"))
    .collect();
    let output = tar_command()
        .arg("-x")
        .arg("-j")
        .arg("-f")
        .arg(&archive)
        .arg("-C")
        .arg(&extract_dir)
        .args(&members)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    let cleanup = || {
        let _ = std::fs::remove_dir_all(&extract_dir);
        let _ = std::fs::remove_file(&archive);
    };
    let output = match output {
        Ok(o) => o,
        Err(e) => {
            cleanup();
            return Err(format!("启动 tar 解压模型包失败: {e}"));
        }
    };
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
        cleanup();
        return Err(if err.is_empty() {
            "解压 ZipVoice 模型包失败".to_string()
        } else {
            format!("解压 ZipVoice 模型包失败: {err}")
        });
    }
    let src_dir = extract_dir.join(ZIPVOICE_ARCHIVE_TOP);
    let extracted: [(&str, u64, &str); 4] = [
        (
            crate::zipvoice::ENCODER_FILE,
            ZIPVOICE_ENCODER_SIZE,
            ZIPVOICE_ENCODER_SHA256,
        ),
        (
            crate::zipvoice::DECODER_FILE,
            ZIPVOICE_DECODER_SIZE,
            ZIPVOICE_DECODER_SHA256,
        ),
        (
            crate::zipvoice::TOKENS_FILE,
            ZIPVOICE_TOKENS_SIZE,
            ZIPVOICE_TOKENS_SHA256,
        ),
        (
            crate::zipvoice::LEXICON_FILE,
            ZIPVOICE_LEXICON_SIZE,
            ZIPVOICE_LEXICON_SHA256,
        ),
    ];
    for (name, size, sha) in extracted {
        let src = src_dir.join(name);
        if let Err(e) = verify_file(&src, size, sha, name) {
            cleanup();
            return Err(e);
        }
        let dest = dir.join(name);
        if dest.exists() {
            let _ = std::fs::remove_file(&dest);
        }
        if let Err(e) = std::fs::rename(&src, &dest) {
            cleanup();
            return Err(format!("保存模型文件失败: {e}"));
        }
    }
    let _ = std::fs::remove_dir_all(&extract_dir);
    let _ = std::fs::remove_file(&archive);

    // 2) Vocos vocoder (separate release asset).
    let vocoder_part = dir.join("vocos_24khz.onnx.part");
    download_from_mirrors(
        app,
        id,
        &[ZIPVOICE_VOCODER_URL.to_string()],
        &vocoder_part,
        ZIPVOICE_ARCHIVE_SIZE,
        ZIPVOICE_TOTAL_DOWNLOAD,
        crate::zipvoice::VOCODER_FILE,
    )?;
    emit_progress(app, id, "progress", 96, "正在校验 vocos_24khz.onnx…");
    if let Err(e) = verify_file(
        &vocoder_part,
        ZIPVOICE_VOCODER_SIZE,
        ZIPVOICE_VOCODER_SHA256,
        crate::zipvoice::VOCODER_FILE,
    ) {
        let _ = std::fs::remove_file(&vocoder_part);
        return Err(e);
    }
    let vocoder_dest = dir.join(crate::zipvoice::VOCODER_FILE);
    if vocoder_dest.exists() {
        let _ = std::fs::remove_file(&vocoder_dest);
    }
    std::fs::rename(&vocoder_part, &vocoder_dest).map_err(|e| format!("保存模型失败: {e}"))?;

    // 3) English lexicon.
    let lex_part = dir.join("lexicon-en-us.txt.part");
    download_from_mirrors(
        app,
        id,
        &[ZIPVOICE_LEXICON_EN_URL.to_string()],
        &lex_part,
        ZIPVOICE_ARCHIVE_SIZE + ZIPVOICE_VOCODER_SIZE,
        ZIPVOICE_TOTAL_DOWNLOAD,
        crate::zipvoice::LEXICON_EN_FILE,
    )?;
    emit_progress(app, id, "progress", 99, "正在校验 lexicon-en-us.txt…");
    if let Err(e) = verify_file(
        &lex_part,
        ZIPVOICE_LEXICON_EN_SIZE,
        ZIPVOICE_LEXICON_EN_SHA256,
        crate::zipvoice::LEXICON_EN_FILE,
    ) {
        let _ = std::fs::remove_file(&lex_part);
        return Err(e);
    }
    let lex_dest = dir.join(crate::zipvoice::LEXICON_EN_FILE);
    if lex_dest.exists() {
        let _ = std::fs::remove_file(&lex_dest);
    }
    std::fs::rename(&lex_part, &lex_dest).map_err(|e| format!("保存模型失败: {e}"))?;

    emit_progress(app, id, "done", 100, "ZipVoice 模型已安装");
    Ok(())
}

fn download_qwen3tts(app: &AppHandle) -> Result<(), String> {
    let dir = models_dir(app)?.join("qwen3tts");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    let id = "qwen3tts";
    emit_progress(
        app,
        id,
        "start",
        0,
        "正在下载 Qwen3-TTS 克隆模型（约 1.5GB）…",
    );
    let parts: [(&str, u64, &str); 2] = [
        (
            crate::qwen3tts::TOKENIZER_FILE,
            QWEN3TTS_TOKENIZER_SIZE,
            QWEN3TTS_TOKENIZER_SHA256,
        ),
        (
            crate::qwen3tts::TALKER_FILE,
            QWEN3TTS_TALKER_SIZE,
            QWEN3TTS_TALKER_SHA256,
        ),
    ];
    let mut done_before = 0u64;
    for (index, (name, size, sha)) in parts.iter().enumerate() {
        let tmp = dir.join(format!("{name}.part"));
        let urls: Vec<String> = QWEN3TTS_URLS
            .iter()
            .map(|base| format!("{base}{name}"))
            .collect();
        download_from_mirrors(
            app,
            id,
            &urls,
            &tmp,
            done_before,
            QWEN3TTS_TOTAL_DOWNLOAD,
            name,
        )?;
        let check_percent = if index == 0 { 19 } else { 99 };
        emit_progress(
            app,
            id,
            "progress",
            check_percent,
            &format!("正在校验 {name}…"),
        );
        if let Err(e) = verify_file(&tmp, *size, sha, name) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        let dest = dir.join(name);
        if dest.exists() {
            let _ = std::fs::remove_file(&dest);
        }
        std::fs::rename(&tmp, &dest).map_err(|e| format!("保存模型失败: {e}"))?;
        done_before += *size;
    }
    emit_progress(app, id, "done", 100, "Qwen3-TTS 模型已安装");
    Ok(())
}

fn download_sensevoice(app: &AppHandle) -> Result<(), String> {
    let dir = models_dir(app)?.join("sensevoice");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    let id = "sensevoice";
    emit_progress(
        app,
        id,
        "start",
        0,
        "正在下载 SenseVoice 中文识别模型（约 228MB）…",
    );
    let parts: [(&str, u64, &str); 2] = [
        (
            crate::sensevoice::MODEL_FILE,
            SENSEVOICE_MODEL_SIZE,
            SENSEVOICE_MODEL_SHA256,
        ),
        (
            crate::sensevoice::TOKENS_FILE,
            SENSEVOICE_TOKENS_SIZE,
            SENSEVOICE_TOKENS_SHA256,
        ),
    ];
    let mut done_before = 0u64;
    for (index, (name, size, sha)) in parts.iter().enumerate() {
        let tmp = dir.join(format!("{name}.part"));
        let urls: Vec<String> = SENSEVOICE_URLS
            .iter()
            .map(|base| format!("{base}{name}"))
            .collect();
        download_from_mirrors(
            app,
            id,
            &urls,
            &tmp,
            done_before,
            SENSEVOICE_TOTAL_DOWNLOAD,
            name,
        )?;
        let check_percent = if index == 0 { 99 } else { 100 };
        emit_progress(
            app,
            id,
            "progress",
            check_percent,
            &format!("正在校验 {name}…"),
        );
        if let Err(e) = verify_file(&tmp, *size, sha, name) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        let dest = dir.join(name);
        if dest.exists() {
            let _ = std::fs::remove_file(&dest);
        }
        std::fs::rename(&tmp, &dest).map_err(|e| format!("保存模型失败: {e}"))?;
        done_before += *size;
    }
    emit_progress(app, id, "done", 100, "SenseVoice 模型已安装");
    Ok(())
}

fn download_paraformer(app: &AppHandle) -> Result<(), String> {
    let dir = models_dir(app)?.join("paraformer-zh");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    let id = "paraformer";
    let total = PARAFORMER_BUNDLE_TOTAL_DOWNLOAD;
    emit_progress(
        app,
        id,
        "start",
        0,
        "正在下载 Paraformer-zh 中文识别与标点模型（约 289MB）…",
    );
    let parts: [(&str, u64, &str); 2] = [
        (
            crate::paraformer::MODEL_FILE,
            PARAFORMER_MODEL_SIZE,
            PARAFORMER_MODEL_SHA256,
        ),
        (
            crate::paraformer::TOKENS_FILE,
            PARAFORMER_TOKENS_SIZE,
            PARAFORMER_TOKENS_SHA256,
        ),
    ];
    let mut done_before = 0u64;
    for (index, (name, size, sha)) in parts.iter().enumerate() {
        let dest = dir.join(name);
        if verify_file(&dest, *size, sha, name).is_ok() {
            done_before += *size;
            continue;
        }
        let tmp = dir.join(format!("{name}.part"));
        let urls: Vec<String> = PARAFORMER_URLS
            .iter()
            .map(|base| format!("{base}{name}"))
            .collect();
        download_from_mirrors(app, id, &urls, &tmp, done_before, total, name)?;
        let check_percent = if index == 0 { 99 } else { 100 };
        emit_progress(
            app,
            id,
            "progress",
            check_percent,
            &format!("正在校验 {name}…"),
        );
        if let Err(e) = verify_file(&tmp, *size, sha, name) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if dest.exists() {
            let _ = std::fs::remove_file(&dest);
        }
        std::fs::rename(&tmp, &dest).map_err(|e| format!("保存模型失败: {e}"))?;
        done_before += *size;
    }
    download_punctuation_file(app, id, done_before, total)?;
    emit_progress(
        app,
        id,
        "done",
        100,
        "Paraformer-zh 模型已安装（含自动标点）",
    );
    Ok(())
}

fn download_punctuation_file(
    app: &AppHandle,
    id: &str,
    done_before: u64,
    total: u64,
) -> Result<(), String> {
    let dir = models_dir(app)?.join("punctuation-zh-en");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    let name = crate::punctuation::MODEL_FILE;
    let dest = dir.join(name);
    if verify_file(
        &dest,
        PUNCTUATION_MODEL_SIZE,
        PUNCTUATION_MODEL_SHA256,
        name,
    )
    .is_ok()
    {
        return Ok(());
    }
    emit_progress(
        app,
        id,
        "start",
        ((done_before as f64 / total as f64) * 100.0) as u32,
        "正在下载中文标点恢复模型（约 72MB）…",
    );
    let tmp = dir.join(format!("{name}.part"));
    let urls: Vec<String> = PUNCTUATION_URLS
        .iter()
        .map(|base| format!("{base}{name}"))
        .collect();
    download_from_mirrors(app, id, &urls, &tmp, done_before, total, name)?;
    emit_progress(app, id, "progress", 99, "正在校验中文标点模型…");
    if let Err(e) = verify_file(&tmp, PUNCTUATION_MODEL_SIZE, PUNCTUATION_MODEL_SHA256, name) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if dest.exists() {
        let _ = std::fs::remove_file(&dest);
    }
    std::fs::rename(&tmp, &dest).map_err(|e| format!("保存模型失败: {e}"))?;
    Ok(())
}

fn download_punctuation(app: &AppHandle) -> Result<(), String> {
    download_punctuation_file(app, "punctuation", 0, PUNCTUATION_TOTAL_DOWNLOAD)?;
    emit_progress(app, "punctuation", "done", 100, "中文标点模型已安装");
    Ok(())
}

fn download_zh_lm(app: &AppHandle) -> Result<(), String> {
    let dir = models_dir(app)?.join("zh-lm");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    let id = "zh_lm";
    emit_progress(app, id, "start", 0, "正在下载中文句子纠错模型（约 99MB）…");
    let parts: [(&str, &str, u64, &str); 2] = [
        (
            crate::zh_lm::MODEL_FILE,
            "onnx/model_int8.onnx",
            ZH_LM_MODEL_SIZE,
            ZH_LM_MODEL_SHA256,
        ),
        (
            crate::zh_lm::VOCAB_FILE,
            "vocab.txt",
            ZH_LM_VOCAB_SIZE,
            ZH_LM_VOCAB_SHA256,
        ),
    ];
    let mut done_before = 0u64;
    for (index, (name, remote, size, sha)) in parts.iter().enumerate() {
        let tmp = dir.join(format!("{name}.part"));
        let urls: Vec<String> = ZH_LM_BASE_URLS
            .iter()
            .map(|base| format!("{base}{remote}"))
            .collect();
        download_from_mirrors(
            app,
            id,
            &urls,
            &tmp,
            done_before,
            ZH_LM_TOTAL_DOWNLOAD,
            name,
        )?;
        let check_percent = if index == 0 { 99 } else { 100 };
        emit_progress(
            app,
            id,
            "progress",
            check_percent,
            &format!("正在校验 {name}…"),
        );
        if let Err(e) = verify_file(&tmp, *size, sha, name) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        let dest = dir.join(name);
        if dest.exists() {
            let _ = std::fs::remove_file(&dest);
        }
        std::fs::rename(&tmp, &dest).map_err(|e| format!("保存模型失败: {e}"))?;
        done_before += *size;
    }
    emit_progress(app, id, "done", 100, "中文句子纠错模型已安装");
    Ok(())
}

fn download_piper(app: &AppHandle, _id: &str, preset_id: &str) -> Result<(), String> {
    // piper_store emits start/progress/done events under `piper:<preset_id>`.
    crate::piper::download_preset(app, preset_id).map(|_| ())
}

fn download_hotword(app: &AppHandle, pack: &crate::hotwords::HotwordPack) -> Result<(), String> {
    let dir = models_dir(app)?.join("hotwords");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建热词目录失败: {e}"))?;
    let id = format!("hotword:{}", pack.id);
    emit_progress(app, &id, "start", 0, &format!("正在下载{}…", pack.label));
    let tmp = dir.join(format!("{}.part", pack.file_name));
    let urls: Vec<String> = pack.urls.iter().map(|u| u.to_string()).collect();
    download_from_mirrors(app, &id, &urls, &tmp, 0, pack.size_hint, pack.file_name)?;
    emit_progress(app, &id, "progress", 99, "正在校验热词包…");
    let count = match std::fs::read_to_string(&tmp) {
        Ok(text) => crate::hotwords::parse_pack_lexicon(pack, &text).len(),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("读取热词包失败: {e}"));
        }
    };
    if count < crate::hotwords::MIN_LEXICON_TERMS {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("热词包内容无效（仅解析到 {count} 条术语）"));
    }
    let dest = dir.join(pack.file_name);
    if dest.exists() {
        let _ = std::fs::remove_file(&dest);
    }
    std::fs::rename(&tmp, &dest).map_err(|e| format!("保存热词包失败: {e}"))?;
    emit_progress(
        app,
        &id,
        "done",
        100,
        &format!("{}已安装（{count} 条术语）", pack.label),
    );
    Ok(())
}

/// Download one model by id. Emits `model-download` progress events.
pub fn download(app: &AppHandle, id: &str) -> Result<(), String> {
    if id == "whisper" {
        return download_whisper(app, &WHISPER_MODELS[0]);
    }
    if let Some(key) = id.strip_prefix("whisper:") {
        let spec = whisper_spec(key).ok_or_else(|| format!("未知模型: {id}"))?;
        return download_whisper(app, spec);
    }
    if id == "qwen3tts" {
        return download_qwen3tts(app);
    }
    if id == "zipvoice" {
        return download_zipvoice(app);
    }
    if id == "sensevoice" {
        return download_sensevoice(app);
    }
    if id == "paraformer" {
        return download_paraformer(app);
    }
    if id == "qwen3_asr" {
        return crate::qwen3_asr_store::download(app);
    }
    if id == "punctuation" {
        return download_punctuation(app);
    }
    if id == "zh_lm" {
        return download_zh_lm(app);
    }
    if let Some(preset_id) = id.strip_prefix("piper:") {
        return download_piper(app, id, preset_id);
    }
    if let Some(pack_id) = id.strip_prefix("hotword:") {
        let pack =
            crate::hotwords::pack(pack_id).ok_or_else(|| format!("未知热词包: {pack_id}"))?;
        return download_hotword(app, pack);
    }
    Err(format!("未知模型: {id}"))
}
