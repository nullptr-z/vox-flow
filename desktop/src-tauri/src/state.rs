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
    pub(crate) mobile: Mutex<Option<crate::mobile::MobileServer>>,
    pub(crate) model: Mutex<Option<CachedModel>>,
    pub(crate) sensevoice_engine: Mutex<Option<(PathBuf, crate::sensevoice::Engine)>>,
    pub(crate) paraformer_engine: Mutex<Option<(PathBuf, crate::paraformer::Engine)>>,
    pub(crate) qwen3_asr_engine: Mutex<Option<(PathBuf, crate::qwen3_asr::Engine)>>,
    pub(crate) punctuation_engine: Mutex<Option<(PathBuf, crate::punctuation::Engine)>>,
    pub(crate) zh_lm_engine: Mutex<Option<(PathBuf, crate::zh_lm::Engine)>>,
    pub(crate) recent_terms: Mutex<crate::recent::RecentTerms>,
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
            mobile: Mutex::new(None),
            model: Mutex::new(None),
            sensevoice_engine: Mutex::new(None),
            paraformer_engine: Mutex::new(None),
            qwen3_asr_engine: Mutex::new(None),
            punctuation_engine: Mutex::new(None),
            zh_lm_engine: Mutex::new(None),
            recent_terms: Mutex::new(crate::recent::RecentTerms::default()),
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
    crate::models::find_whisper(app)
        .ok_or_else(|| "找不到语音识别模型，请在「设置 → 模型文件」中一键下载".to_string())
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
    // Expand/shrink around the pill's center so both edges move equally.
    let new_x = pos.x + (size.width as i32 - target_w as i32) / 2;
    let _ = win.set_size(tauri::LogicalSize::new(width, FLOATING_HEIGHT));
    let _ = win.set_position(tauri::PhysicalPosition::new(new_x, pos.y));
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

/// Check that a usable STT model is installed for the selected engine.
pub(crate) fn ensure_stt_model(app: &AppHandle) -> Result<(), String> {
    match crate::settings::stt_engine(app).as_str() {
        "sensevoice" => crate::models::find_sensevoice(app)
            .map(|_| ())
            .ok_or_else(|| {
                "找不到 SenseVoice 语音识别模型，请在「设置 → 模型与语音 → 模型文件」中下载"
                    .to_string()
            }),
        "paraformer" => {
            let model_ok = crate::models::find_paraformer(app).is_some();
            let punctuation_ok = crate::models::find_punctuation(app).is_some();
            if model_ok && punctuation_ok {
                Ok(())
            } else {
                Err(
                    "找不到 Paraformer-zh 中文识别或标点恢复模型，请在「设置 → 模型与语音 → 模型文件」中下载完整模型"
                        .to_string(),
                )
            }
        }
        "qwen3_asr" => crate::models::find_qwen3_asr(app)
            .map(|_| ())
            .ok_or_else(|| {
                "找不到 Qwen3-ASR 语音识别模型，请在「设置 → 模型与语音 → 模型文件」中下载"
                    .to_string()
            }),
        _ => find_model(app).map(|_| ()),
    }
}

/// Run `f` with the cached SenseVoice ONNX engine (loaded on first use).
fn with_sensevoice_engine<T>(
    app: &AppHandle,
    state: &AppState,
    f: impl FnOnce(&mut crate::sensevoice::Engine) -> Result<T, String>,
) -> Result<T, String> {
    let dir = crate::models::find_sensevoice(app).ok_or_else(|| {
        "找不到 SenseVoice 语音识别模型，请在「设置 → 模型与语音 → 模型文件」中下载".to_string()
    })?;
    let mut guard = state
        .sensevoice_engine
        .lock()
        .map_err(|_| "模型状态异常".to_string())?;
    let need_load = match guard.as_ref() {
        Some((cached_dir, _)) => cached_dir != &dir,
        None => true,
    };
    if need_load {
        let loaded = crate::sensevoice::Engine::load(&dir)?;
        *guard = Some((dir.clone(), loaded));
    }
    let (_, engine) = guard.as_mut().ok_or_else(|| "模型加载失败".to_string())?;
    f(engine)
}

/// Run `f` with the cached Paraformer ONNX engine (loaded on first use).
fn with_paraformer_engine<T>(
    app: &AppHandle,
    state: &AppState,
    f: impl FnOnce(&mut crate::paraformer::Engine) -> Result<T, String>,
) -> Result<T, String> {
    let dir = crate::models::find_paraformer(app).ok_or_else(|| {
        "找不到 Paraformer 语音识别模型，请在「设置 → 模型与语音 → 模型文件」中下载".to_string()
    })?;
    let mut guard = state
        .paraformer_engine
        .lock()
        .map_err(|_| "模型状态异常".to_string())?;
    let need_load = match guard.as_ref() {
        Some((cached_dir, _)) => cached_dir != &dir,
        None => true,
    };
    if need_load {
        let loaded = crate::paraformer::Engine::load(&dir)?;
        *guard = Some((dir.clone(), loaded));
    }
    let (_, engine) = guard.as_mut().ok_or_else(|| "模型加载失败".to_string())?;
    f(engine)
}

/// Run `f` with the cached Qwen3-ASR engine (loaded on first use).
fn with_qwen3_asr_engine<T>(
    app: &AppHandle,
    state: &AppState,
    f: impl FnOnce(&crate::qwen3_asr::Engine) -> Result<T, String>,
) -> Result<T, String> {
    let dir = crate::models::find_qwen3_asr(app).ok_or_else(|| {
        "找不到 Qwen3-ASR 语音识别模型，请在「设置 → 模型与语音 → 模型文件」中下载".to_string()
    })?;
    let mut guard = state
        .qwen3_asr_engine
        .lock()
        .map_err(|_| "模型状态异常".to_string())?;
    let need_load = match guard.as_ref() {
        Some((cached_dir, _)) => cached_dir != &dir,
        None => true,
    };
    if need_load {
        let loaded = crate::qwen3_asr::Engine::load(&dir)?;
        *guard = Some((dir.clone(), loaded));
    }
    let (_, engine) = guard.as_mut().ok_or_else(|| "模型加载失败".to_string())?;
    f(engine)
}

/// Run `f` with the cached Chinese punctuation ONNX engine (loaded on first use).
fn with_punctuation_engine<T>(
    app: &AppHandle,
    state: &AppState,
    f: impl FnOnce(&mut crate::punctuation::Engine) -> Result<T, String>,
) -> Result<T, String> {
    let dir = crate::models::find_punctuation(app).ok_or_else(|| {
        "找不到中文标点模型，请在「设置 → 模型与语音 → 模型文件」中下载".to_string()
    })?;
    let mut guard = state
        .punctuation_engine
        .lock()
        .map_err(|_| "标点模型状态异常".to_string())?;
    let need_load = match guard.as_ref() {
        Some((cached_dir, _)) => cached_dir != &dir,
        None => true,
    };
    if need_load {
        let loaded = crate::punctuation::Engine::load(&dir)?;
        *guard = Some((dir.clone(), loaded));
    }
    let (_, engine) = guard
        .as_mut()
        .ok_or_else(|| "标点模型加载失败".to_string())?;
    f(engine)
}

/// Run `f` with the cached Chinese sentence-correction ONNX engine (loaded on
/// first use).
fn with_zh_lm_engine<T>(
    app: &AppHandle,
    state: &AppState,
    f: impl FnOnce(&mut crate::zh_lm::Engine) -> Result<T, String>,
) -> Result<T, String> {
    let dir = crate::models::find_zh_lm(app).ok_or_else(|| "未安装中文句子纠错模型".to_string())?;
    let mut guard = state
        .zh_lm_engine
        .lock()
        .map_err(|_| "纠错模型状态异常".to_string())?;
    let need_load = match guard.as_ref() {
        Some((cached_dir, _)) => cached_dir != &dir,
        None => true,
    };
    if need_load {
        let loaded = crate::zh_lm::Engine::load(&dir)?;
        *guard = Some((dir.clone(), loaded));
    }
    let (_, engine) = guard
        .as_mut()
        .ok_or_else(|| "纠错模型加载失败".to_string())?;
    f(engine)
}

/// Apply the shared post-ASR correction pipeline. ASR engines keep their raw
/// output in `raw_text`; this function alone derives the user-visible `text`.
/// Chinese is first converted to simplified form for matching, then fixed typo
/// rules / hotword lexicons propose candidates and the optional context model
/// selects among them. Without a usable model, only conservative candidates
/// are applied.
fn apply_correction(
    app: &AppHandle,
    state: &AppState,
    tr: &mut Transcription,
    glossary: &crate::correct::Glossary,
    recent: &[String],
    source_text: &str,
) {
    if tr.language.split(['-', '_']).next().unwrap_or("") != "zh" || source_text.is_empty() {
        return;
    }
    let (typo_fixes, model_enabled) = state
        .settings
        .lock()
        .map(|s| (s.zh_correct, s.zh_lm_correct))
        .unwrap_or((true, true));
    let simplified = character_converter::traditional_to_simplified(source_text).into_owned();
    let asr_text = tr.raw_text.clone();
    let started = std::time::Instant::now();
    let cancel = state.transcribe_cancel.clone();
    let run_without_model = || {
        crate::correct::correct_with_model_traced(
            &asr_text,
            &simplified,
            typo_fixes,
            Some(glossary),
            recent,
            None,
            None,
        )
    };

    let result = if model_enabled && crate::models::find_zh_lm(app).is_some() {
        match with_zh_lm_engine(app, state, |engine| {
            crate::correct::correct_with_model_traced(
                &asr_text,
                &simplified,
                typo_fixes,
                Some(glossary),
                recent,
                Some(engine),
                Some(&cancel),
            )
        }) {
            Ok(fixed) => Ok(fixed),
            Err(e) => {
                crate::diag::log(&format!("zh-lm skipped, conservative fallback: {e}"));
                run_without_model()
            }
        }
    } else {
        run_without_model()
    };

    match result {
        Ok(trace) => {
            if trace.corrected_text != tr.raw_text {
                crate::diag::log(&format!(
                    "correction ({:.2}s): {} -> {}",
                    started.elapsed().as_secs_f32(),
                    tr.raw_text,
                    trace.corrected_text
                ));
            }
            tr.text = trace.corrected_text.clone();
            tr.correction = Some(trace);
        }
        Err(e) => {
            crate::diag::log(&format!("correction skipped: {e}"));
            tr.text = simplified;
        }
    }
}

pub(crate) fn transcribe_cached(
    app: &AppHandle,
    state: &AppState,
    mono: &[f32],
    sample_rate: u32,
    language: &str,
    duration: f64,
) -> Result<Transcription, String> {
    let (stt_engine, hotword_packs, custom_hotwords, recent_enabled) = state
        .settings
        .lock()
        .map(|s| {
            (
                s.stt_engine.clone(),
                s.hotword_packs.clone(),
                s.custom_hotwords.clone(),
                s.recent_hotwords,
            )
        })
        .unwrap_or((String::new(), Vec::new(), Vec::new(), false));
    let hotwords = crate::hotwords::resolve(app, &hotword_packs, &custom_hotwords);
    let mut result = match stt_engine.as_str() {
        "sensevoice" => with_sensevoice_engine(app, state, |engine| {
            crate::sensevoice::transcribe_samples(
                engine,
                mono,
                sample_rate,
                language,
                duration,
                Some(state.transcribe_cancel.clone()),
            )
        }),
        "paraformer" => with_paraformer_engine(app, state, |engine| {
            crate::paraformer::transcribe_samples(
                engine,
                mono,
                sample_rate,
                language,
                duration,
                Some(state.transcribe_cancel.clone()),
            )
        }),
        "qwen3_asr" => with_qwen3_asr_engine(app, state, |engine| {
            crate::qwen3_asr::transcribe_samples(
                engine,
                mono,
                sample_rate,
                language,
                duration,
                &hotwords.prompt_terms,
                Some(state.transcribe_cancel.clone()),
            )
        }),
        _ => {
            let model_path = find_model(app)?;
            let ctx = {
                let mut guard = state.model.lock().map_err(|_| "模型状态异常".to_string())?;
                let need_load = match guard.as_ref() {
                    Some(cached) => cached.path != model_path,
                    None => true,
                };
                if need_load {
                    let loaded = crate::stt::load_context(&model_path)?;
                    *guard = Some(CachedModel {
                        path: model_path.clone(),
                        ctx: Arc::new(loaded),
                    });
                }
                guard
                    .as_ref()
                    .map(|c| c.ctx.clone())
                    .ok_or_else(|| "模型加载失败".to_string())?
            };
            crate::stt::transcribe_with_ctx(
                &ctx,
                mono,
                sample_rate,
                language,
                duration,
                &hotwords,
                Some(state.transcribe_cancel.clone()),
            )
        }
    };
    finish_transcription(
        app,
        state,
        &mut result,
        &hotwords.glossary,
        recent_enabled,
        &stt_engine,
    );
    result
}

fn finish_transcription(
    app: &AppHandle,
    state: &AppState,
    result: &mut Result<Transcription, String>,
    glossary: &crate::correct::Glossary,
    recent_enabled: bool,
    stt_engine: &str,
) {
    let Ok(tr) = result.as_mut() else { return };
    let recent = if recent_enabled {
        state
            .recent_terms
            .lock()
            .map(|r| r.snapshot())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let is_chinese = tr.language.split(['-', '_']).next().unwrap_or("") == "zh";
    let source_text = match stt_engine {
        "paraformer" if is_chinese && !tr.raw_text.is_empty() => {
            let started = std::time::Instant::now();
            let normalized = crate::itn::normalize(&tr.raw_text);
            let punctuated = if crate::models::find_punctuation(app).is_some() {
                match with_punctuation_engine(app, state, |engine| engine.punctuate(&normalized)) {
                    Ok(text) => text,
                    Err(e) => {
                        crate::diag::log(&format!("punctuation skipped: {e}"));
                        normalized.clone()
                    }
                }
            } else {
                crate::diag::log("punctuation skipped: model not installed");
                normalized.clone()
            };
            crate::diag::log(&format!(
                "itn+punctuation ({:.2}s): {} -> {}",
                started.elapsed().as_secs_f32(),
                tr.raw_text,
                punctuated
            ));
            punctuated
        }
        // Qwen3-ASR has native punctuation; only normalize clear Chinese numbers.
        "qwen3_asr" if is_chinese && !tr.raw_text.is_empty() => {
            let normalized = crate::itn::normalize(&tr.raw_text);
            if normalized != tr.raw_text {
                crate::diag::log(&format!("qwen3-asr itn: {} -> {}", tr.raw_text, normalized));
            }
            normalized
        }
        _ => tr.raw_text.clone(),
    };
    apply_correction(app, state, tr, glossary, &recent, &source_text);
    if recent_enabled {
        if let Ok(mut recent) = state.recent_terms.lock() {
            recent.observe_text(glossary, &tr.raw_text);
        }
    }
}

/// Transcribe an audio file with the currently selected STT engine.
pub(crate) fn transcribe_audio_file(
    app: &AppHandle,
    state: &AppState,
    audio_path: &Path,
    language: &str,
) -> Result<Transcription, String> {
    let (stt_engine, hotword_packs, custom_hotwords, recent_enabled) = state
        .settings
        .lock()
        .map(|s| {
            (
                s.stt_engine.clone(),
                s.hotword_packs.clone(),
                s.custom_hotwords.clone(),
                s.recent_hotwords,
            )
        })
        .unwrap_or((String::new(), Vec::new(), Vec::new(), false));
    let hotwords = crate::hotwords::resolve(app, &hotword_packs, &custom_hotwords);
    state.transcribe_cancel.store(false, Ordering::Relaxed);
    let mut result = match stt_engine.as_str() {
        "sensevoice" => with_sensevoice_engine(app, state, |engine| {
            crate::sensevoice::transcribe_file(
                engine,
                audio_path,
                language,
                Some(state.transcribe_cancel.clone()),
            )
        }),
        "paraformer" => with_paraformer_engine(app, state, |engine| {
            crate::paraformer::transcribe_file(
                engine,
                audio_path,
                language,
                Some(state.transcribe_cancel.clone()),
            )
        }),
        "qwen3_asr" => with_qwen3_asr_engine(app, state, |engine| {
            crate::qwen3_asr::transcribe_file(
                engine,
                audio_path,
                language,
                &hotwords.prompt_terms,
                Some(state.transcribe_cancel.clone()),
            )
        }),
        _ => {
            let model = find_model(app)?;
            crate::stt::transcribe_file(
                &model,
                audio_path,
                language,
                &hotwords,
                Some(state.transcribe_cancel.clone()),
            )
        }
    };
    finish_transcription(
        app,
        state,
        &mut result,
        &hotwords.glossary,
        recent_enabled,
        &stt_engine,
    );
    result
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
