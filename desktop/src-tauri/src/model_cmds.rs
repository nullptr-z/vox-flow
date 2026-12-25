//! Model download, Piper TTS model management and corpus capture commands.

use std::path::Path;
use std::sync::atomic::Ordering;

use tauri::{AppHandle, Emitter, State};

use crate::state::{
    invalidate_piper_model_caches, ActiveCorpusCapture, AppState, CorpusStateEvent,
    CorpusStatusPayload,
};

#[tauri::command]
pub fn pick_piper_model() -> Option<String> {
    rfd::FileDialog::new()
        .add_filter("Piper 模型 (.onnx)", &["onnx"])
        .pick_file()
        .map(|p| p.to_string_lossy().into_owned())
}

#[tauri::command(async)]
pub fn list_piper_models(app: AppHandle) -> Vec<crate::piper::PiperModelSummary> {
    crate::piper::list_models(&app)
}

#[tauri::command(async)]
pub fn list_piper_presets(app: AppHandle) -> Vec<crate::piper::PiperPresetInfo> {
    crate::piper::list_presets(&app)
}

#[tauri::command(async)]
pub fn install_piper_model(
    app: AppHandle,
    state: State<'_, AppState>,
    path: String,
) -> Result<crate::piper::PiperModelSummary, String> {
    let summary = crate::piper::install_model_file(&app, Path::new(&path))?;
    invalidate_piper_model_caches(&state);
    Ok(summary)
}

#[tauri::command(async)]
pub fn download_piper_preset(
    app: AppHandle,
    state: State<'_, AppState>,
    preset_id: String,
) -> Result<crate::piper::PiperModelSummary, String> {
    let summary = crate::piper::download_preset(&app, &preset_id)?;
    invalidate_piper_model_caches(&state);
    Ok(summary)
}

#[tauri::command(async)]
pub fn delete_piper_model(
    app: AppHandle,
    state: State<'_, AppState>,
    id: String,
) -> Result<(), String> {
    crate::piper::delete_model(&app, &id)?;
    invalidate_piper_model_caches(&state);
    Ok(())
}

#[tauri::command(async)]
pub fn list_model_files(app: AppHandle) -> Vec<crate::models::ModelFileInfo> {
    crate::models::list(&app)
}

/// Download the selected model files sequentially, emitting `model-download` events.
#[tauri::command(async)]
pub fn download_model_files(
    app: AppHandle,
    state: State<'_, AppState>,
    ids: Vec<String>,
) -> Result<(), String> {
    if ids.is_empty() {
        return Err("请先勾选要下载的模型".to_string());
    }
    if state
        .models_downloading
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("已有模型正在下载中".to_string());
    }
    let mut errors = Vec::new();
    for id in &ids {
        if let Err(e) = crate::models::download(&app, id) {
            let _ = app.emit(
                "model-download",
                serde_json::json!({
                    "id": id,
                    "phase": "error",
                    "percent": 0,
                    "message": e,
                    "speed_bps": 0,
                }),
            );
            errors.push(format!("{id}: {e}"));
        }
    }
    state.models_downloading.store(false, Ordering::SeqCst);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("；"))
    }
}

#[tauri::command(async)]
pub fn system_capture_available() -> bool {
    crate::capture::available()
}

#[tauri::command(async)]
pub fn start_corpus_recording(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut guard = state
        .corpus_capture
        .lock()
        .map_err(|_| "收录状态异常".to_string())?;
    if guard.is_some() {
        return Err("已经在收录中".to_string());
    }
    let capture = crate::capture::start()?;
    *guard = Some(ActiveCorpusCapture {
        capture,
        started: std::time::Instant::now(),
    });
    drop(guard);
    let _ = app.emit("corpus-state", CorpusStateEvent { recording: true });
    Ok(())
}

#[tauri::command(async)]
pub fn stop_corpus_recording(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<crate::corpus::CorpusFile, String> {
    let active = state
        .corpus_capture
        .lock()
        .map_err(|_| "收录状态异常".to_string())?
        .take();
    let result = (|| -> Result<crate::corpus::CorpusFile, String> {
        let active = active.ok_or_else(|| "当前没有在收录".to_string())?;
        let (mut samples, rate) = active.capture.stop()?;
        let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
        if samples.is_empty() || peak < 1e-4 {
            crate::diag::log(&format!(
                "corpus capture silent: samples={} rate={rate} peak={peak:.5}",
                samples.len()
            ));
            #[cfg(target_os = "macos")]
            {
                return Err(if !crate::capture::is_bundled_app() {
                    "没有收录到声音：请确认正在播放声音；开发模式下权限归属终端/编辑器，请在「系统设置 → 隐私与安全性 → 录屏与系统声音」中允许终端/编辑器".to_string()
                } else {
                    "没有收录到声音：请确认正在播放声音；若首次使用，请在「系统设置 → 隐私与安全性 → 录屏与系统声音」中允许 Vox Flow".to_string()
                });
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Err("没有收录到声音：请确认系统正在播放声音后重试".to_string());
            }
        }
        // Low system/app volume makes WASAPI loopback (and other captures)
        // quiet; boost the clip so the saved recording and its preview are at
        // a normal listening level.
        let gain = crate::loudness::boost_quiet(&mut samples);
        crate::diag::log(&format!(
            "corpus capture: samples={} rate={rate} peak={peak:.5} gain={gain:.2}",
            samples.len()
        ));
        crate::corpus::save_recording(&app, &samples, rate)
    })();
    let _ = app.emit("corpus-state", CorpusStateEvent { recording: false });
    result
}

#[tauri::command]
pub fn get_corpus_status(state: State<'_, AppState>) -> CorpusStatusPayload {
    match state.corpus_capture.lock() {
        Ok(guard) => match guard.as_ref() {
            Some(active) => CorpusStatusPayload {
                recording: true,
                elapsed_ms: active.started.elapsed().as_millis() as u64,
            },
            None => CorpusStatusPayload {
                recording: false,
                elapsed_ms: 0,
            },
        },
        Err(_) => CorpusStatusPayload {
            recording: false,
            elapsed_ms: 0,
        },
    }
}

#[tauri::command(async)]
pub fn list_corpus_files(app: AppHandle) -> Vec<crate::corpus::CorpusFile> {
    crate::corpus::list_files(&app)
}

#[tauri::command(async)]
pub fn delete_corpus_file(app: AppHandle, path: String) -> Result<(), String> {
    crate::corpus::delete_file(&app, &path)
}

#[tauri::command(async)]
pub fn enroll_voice_from_corpus(
    app: AppHandle,
    state: State<'_, AppState>,
    paths: Vec<String>,
    name: Option<String>,
    language: Option<String>,
    reference_text: Option<String>,
) -> Result<crate::clone::VoiceProfileSummary, String> {
    let mut resolved = Vec::new();
    for p in &paths {
        resolved.push(crate::corpus::resolve_in_dir(&app, p)?);
    }
    let language = language
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "zh".to_string());
    crate::clone::enroll_paths(
        &app,
        &state,
        &resolved,
        name,
        &language,
        reference_text,
    )
}

/// Transcribe a reference clip or corpus selection so the user can review and
/// correct the text before saving a voice profile.
#[tauri::command(async)]
pub fn preview_reference_text(
    app: AppHandle,
    state: State<'_, AppState>,
    audio_path: Option<String>,
    paths: Option<Vec<String>>,
    language: Option<String>,
) -> Result<String, String> {
    let language = language
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "zh".to_string());
    let mut resolved = Vec::new();
    if let Some(list) = paths {
        for p in &list {
            resolved.push(crate::corpus::resolve_in_dir(&app, p)?);
        }
    }
    crate::clone::preview_reference_text(
        &app,
        &state,
        audio_path.as_deref().map(Path::new),
        &resolved,
        &language,
    )
}

#[tauri::command(async)]
pub fn open_corpus_dir(app: AppHandle) -> Result<(), String> {
    let dir = crate::corpus::corpus_dir(&app)?;
    crate::tts::reveal(&dir.to_string_lossy());
    Ok(())
}

#[tauri::command(async)]
pub fn open_voices_dir(app: AppHandle) -> Result<(), String> {
    let dir = crate::clone::voices_dir(&app)?;
    crate::tts::reveal(&dir.to_string_lossy());
    Ok(())
}
