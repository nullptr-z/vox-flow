//! Shared application state and engine/model caches.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_global_shortcut::Shortcut;
use whisper_rs::WhisperContext;

use crate::continuous;
use crate::settings::Settings;
use crate::stt::Transcription;

pub(crate) struct CachedModel {
    pub(crate) path: PathBuf,
    pub(crate) ctx: Arc<WhisperContext>,
}

pub(crate) struct ContinuousSession {
    pub(crate) continuous: continuous::Continuous,
    pub(crate) alive: Arc<AtomicBool>,
}

pub(crate) enum ActiveRecording {
    Mic(crate::recorder::Recording),
    Output(crate::capture::Capture),
}

impl ActiveRecording {
    pub fn is_output(&self) -> bool {
        matches!(self, Self::Output(_))
    }

    pub fn stop(self) -> Result<(Vec<f32>, u32), String> {
        match self {
            Self::Mic(r) => r.stop(),
            Self::Output(c) => c.stop(),
        }
    }
}

pub(crate) struct ActiveCorpusCapture {
    pub(crate) capture: crate::capture::Capture,
    pub(crate) started: std::time::Instant,
}

pub struct AppState {
    pub(crate) player: Mutex<Option<crate::player::Player>>,
    pub(crate) recording: Mutex<Option<ActiveRecording>>,
    pub(crate) continuous: Mutex<Option<ContinuousSession>>,
    pub(crate) corpus_capture: Mutex<Option<ActiveCorpusCapture>>,
    pub(crate) model: Mutex<Option<CachedModel>>,
    pub(crate) zipvoice_engine: Mutex<Option<(PathBuf, crate::zipvoice::Engine)>>,
    pub(crate) qwen3_engine: Mutex<Option<(PathBuf, crate::qwen3tts::Engine)>>,
    pub(crate) piper_engine: Mutex<Option<(PathBuf, crate::piper::Engine)>>,
    pub(crate) settings: Mutex<Settings>,
    pub(crate) status: Mutex<String>,
    pub(crate) speech_active: AtomicBool,
    pub(crate) record_shortcut: Mutex<Option<Shortcut>>,
    pub(crate) send_shortcut: Mutex<Option<Shortcut>>,
    /// Cache from (language, voice, text) to an already synthesized wav path.
    pub(crate) synth_cache: Mutex<HashMap<String, String>>,
    pub(crate) models_downloading: AtomicBool,
    /// Set by the cancel command; Whisper's abort callback polls this flag.
    pub(crate) transcribe_cancel: Arc<AtomicBool>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            player: Mutex::new(None),
            recording: Mutex::new(None),
            continuous: Mutex::new(None),
            corpus_capture: Mutex::new(None),
            model: Mutex::new(None),
            zipvoice_engine: Mutex::new(None),
            qwen3_engine: Mutex::new(None),
            piper_engine: Mutex::new(None),
            settings: Mutex::new(Settings::default()),
            status: Mutex::new("idle".to_string()),
            speech_active: AtomicBool::new(false),
            record_shortcut: Mutex::new(None),
            send_shortcut: Mutex::new(None),
            synth_cache: Mutex::new(HashMap::new()),
            models_downloading: AtomicBool::new(false),
            transcribe_cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Synthesis {
    pub(crate) output_path: String,
}

#[derive(Clone, Serialize)]
pub(crate) struct StatusPayload {
    pub(crate) state: String,
    /// Text currently being read aloud (only for `speaking`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) text: Option<String>,
}

#[derive(Clone, Serialize)]
pub(crate) struct CorpusStatusPayload {
    pub(crate) recording: bool,
    pub(crate) elapsed_ms: u64,
}

#[derive(Clone, Serialize)]
pub(crate) struct CorpusStateEvent {
    pub(crate) recording: bool,
}

pub(crate) fn repo_root() -> PathBuf {
    if let Ok(root) = std::env::var("VOX_FLOW_ROOT") {
        return PathBuf::from(root);
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

/// Locate the ggml Whisper model. Models are downloaded on demand from settings.
pub(crate) fn find_model(app: &AppHandle) -> Result<PathBuf, String> {
    crate::models::find_whisper(app).ok_or_else(|| {
        "找不到语音识别模型，请在「设置 → 模型文件」中一键下载".to_string()
    })
}

pub(crate) fn output_dir(app: &AppHandle) -> PathBuf {
    let base = app
        .path()
        .audio_dir()
        .or_else(|_| app.path().desktop_dir())
        .unwrap_or_else(|_| std::env::temp_dir());
    base.join("VoxFlow")
}

/// Emit status to all windows (used by the floating pill) and remember it.
pub(crate) fn emit_status(app: &AppHandle, state: &AppState, status: &str) {
    emit_status_with_text(app, state, status, None);
}

/// Like `emit_status`, but also carries the text being read aloud so the
/// floating pill can scroll it while `speaking`.
pub(crate) fn emit_status_with_text(
    app: &AppHandle,
    state: &AppState,
    status: &str,
    text: Option<&str>,
) {
    if let Ok(mut cur) = state.status.lock() {
        *cur = status.to_string();
    }
    set_floating_width(
        app,
        if status == "speaking" && text.is_some() {
            FLOATING_SPEAKING_WIDTH
        } else {
            FLOATING_WIDTH
        },
    );
    let _ = app.emit(
        "app-state",
        StatusPayload {
            state: status.to_string(),
            text: text.map(|t| t.to_string()),
        },
    );
}

/// Width of the floating pill at rest.
pub(crate) const FLOATING_WIDTH: f64 = 176.0;
/// Width while reading aloud, wide enough to scroll the spoken text.
const FLOATING_SPEAKING_WIDTH: f64 = 360.0;
const FLOATING_HEIGHT: f64 = 54.0;

/// Widen / restore the floating pill while keeping its right edge anchored.
fn set_floating_width(app: &AppHandle, width: f64) {
    let Some(win) = app.get_webview_window("floating") else {
        return;
    };
    let Ok(scale) = win.scale_factor() else {
        return;
    };
    let Ok(size) = win.inner_size() else {
        return;
    };
    let Ok(pos) = win.outer_position() else {
        return;
    };
    let target_w = (width * scale).round() as u32;
    if size.width == target_w {
        return;
    }
    let right = pos.x + size.width as i32;
    let _ = win.set_size(tauri::LogicalSize::new(width, FLOATING_HEIGHT));
    let _ = win.set_position(tauri::PhysicalPosition::new(
        right - target_w as i32,
        pos.y,
    ));
}

/// If the current status is `expected`, move to idle (or recording if continuous
/// speech is currently active). Used when a blocking operation finishes naturally.
pub(crate) fn settle_status(app: &AppHandle, expected: &str) {
    let state = app.state::<AppState>();
    let is_expected = state
        .status
        .lock()
        .map(|cur| cur.as_str() == expected)
        .unwrap_or(false);
    if !is_expected {
        return;
    }
    let next = if state.speech_active.load(Ordering::Relaxed) {
        "recording"
    } else {
        "idle"
    };
    emit_status(app, &state, next);
}

pub(crate) fn transcribe_cached(
    app: &AppHandle,
    state: &AppState,
    model_path: &Path,
    mono: &[f32],
    sample_rate: u32,
    language: &str,
    duration: f64,
) -> Result<Transcription, String> {
    let ctx = {
        let mut guard = state
            .model
            .lock()
            .map_err(|_| "模型状态异常".to_string())?;
        let need_load = match guard.as_ref() {
            Some(cached) => cached.path != model_path,
            None => true,
        };
        if need_load {
            let loaded = crate::stt::load_context(model_path)?;
            *guard = Some(CachedModel {
                path: model_path.to_path_buf(),
                ctx: Arc::new(loaded),
            });
        }
        guard
            .as_ref()
            .map(|c| c.ctx.clone())
            .ok_or_else(|| "模型加载失败".to_string())?
    };
    let (correct_zh, hotword_packs, custom_hotwords) = state
        .settings
        .lock()
        .map(|s| (s.zh_correct, s.hotword_packs.clone(), s.custom_hotwords.clone()))
        .unwrap_or((true, Vec::new(), Vec::new()));
    let hotwords = crate::hotwords::resolve(app, &hotword_packs, &custom_hotwords);
    crate::stt::transcribe_with_ctx(
        &ctx,
        mono,
        sample_rate,
        language,
        duration,
        correct_zh,
        &hotwords,
        Some(state.transcribe_cancel.clone()),
    )
}

/// Run `f` with the cached ZipVoice ONNX engine (loaded on first use).
pub(crate) fn with_zipvoice_engine<T>(
    app: &AppHandle,
    state: &AppState,
    f: impl FnOnce(&mut crate::zipvoice::Engine) -> Result<T, String>,
) -> Result<T, String> {
    let dir = crate::clone::find_model_dir(app)?;
    let mut guard = state
        .zipvoice_engine
        .lock()
        .map_err(|_| "克隆引擎状态异常".to_string())?;
    let need_load = match guard.as_ref() {
        Some((cached_dir, _)) => cached_dir != &dir,
        None => true,
    };
    if need_load {
        *guard = Some((dir.clone(), crate::zipvoice::Engine::load(&dir)?));
    }
    let (_, engine) = guard
        .as_mut()
        .ok_or_else(|| "克隆引擎加载失败".to_string())?;
    f(engine)
}

/// Run `f` with the cached Qwen3-TTS engine (loaded on first use).
pub(crate) fn with_qwen3_engine<T>(
    app: &AppHandle,
    state: &AppState,
    f: impl FnOnce(&mut crate::qwen3tts::Engine) -> Result<T, String>,
) -> Result<T, String> {
    let dir = crate::models::find_qwen3tts(app).ok_or_else(|| {
        "找不到 Qwen3-TTS 音色克隆模型，请在「设置 → 模型与语音」中下载 Qwen3-TTS 模型（约 1.5GB），或在克隆引擎中切换为 ZipVoice".to_string()
    })?;
    let mut guard = state
        .qwen3_engine
        .lock()
        .map_err(|_| "克隆引擎状态异常".to_string())?;
    let need_load = match guard.as_ref() {
        Some((cached_dir, _)) => cached_dir != &dir,
        None => true,
    };
    if need_load {
        *guard = Some((dir.clone(), crate::qwen3tts::Engine::load(Some(app), &dir)?));
    }
    let (_, engine) = guard
        .as_mut()
        .ok_or_else(|| "克隆引擎加载失败".to_string())?;
    f(engine)
}

/// Run `f` with the cached Piper ONNX engine for `id` (loaded on first use).
pub(crate) fn with_piper_engine<T>(
    app: &AppHandle,
    state: &AppState,
    id: &str,
    f: impl FnOnce(&mut crate::piper::Engine) -> Result<T, String>,
) -> Result<T, String> {
    let (onnx, config) = crate::piper::model_files(app, id)?;
    let mut guard = state
        .piper_engine
        .lock()
        .map_err(|_| "TTS 模型状态异常".to_string())?;
    let need_load = match guard.as_ref() {
        Some((cached, _)) => cached != &onnx,
        None => true,
    };
    if need_load {
        *guard = Some((onnx.clone(), crate::piper::Engine::load(&onnx, &config)?));
    }
    let (_, engine) = guard
        .as_mut()
        .ok_or_else(|| "TTS 模型加载失败".to_string())?;
    f(engine)
}

pub(crate) fn invalidate_piper_model_caches(state: &AppState) {
    if let Ok(mut guard) = state.piper_engine.lock() {
        *guard = None;
    }
    if let Ok(mut cache) = state.synth_cache.lock() {
        cache.clear();
    }
}
