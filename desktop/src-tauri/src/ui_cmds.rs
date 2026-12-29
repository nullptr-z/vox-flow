//! Window, tray-adjacent, settings, clipboard and voice-profile commands.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{
    AppHandle, Emitter, LogicalSize, Manager, PhysicalPosition, PhysicalSize, State,
};

use crate::audio_cmds::register_shortcuts;
use crate::settings::Settings;
use crate::state::AppState;
use crate::tts::Voice;

#[tauri::command]
pub fn show_main_window(app: AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

/// Ask the main window to start/stop recording (used by the floating pill click).
#[tauri::command]
pub fn toggle_recording(app: AppHandle) {
    let _ = app.emit("toggle-recording", ());
}

/// Make the floating window non-activating: clicking it must not activate the
/// app, otherwise macOS raises the main window (switching to the display /
/// Space where it lives).
///
/// Tauri's window is a plain `NSWindow`, and AppKit ignores
/// `NSWindowStyleMask::NonactivatingPanel` on non-`NSPanel` windows ("NSWindow
/// does not support nonactivating panel styleMask"), so the style-mask
/// approach does nothing. `_setPreventsActivation:` is the flag an
/// `NSPanel` with that style mask sets internally; setting it directly on the
/// window keeps clicks from activating the app while still delivering mouse
/// events to the webview.
#[cfg(target_os = "macos")]
pub(crate) fn make_floating_nonactivating(win: &tauri::WebviewWindow) {
    use objc2::msg_send;
    use objc2_app_kit::NSWindow;
    let Ok(ptr) = win.ns_window() else {
        return;
    };
    if ptr.is_null() {
        return;
    }
    let window: &NSWindow = unsafe { &*(ptr as *const NSWindow) };
    let _: () = unsafe { msg_send![window, _setPreventsActivation: true] };
    let _ = win.set_always_on_top(true);
}

pub(crate) fn position_floating(app: &AppHandle) {
    let Some(win) = app.get_webview_window("floating") else {
        return;
    };
    if let Ok(Some(monitor)) = win.primary_monitor() {
        let scale = monitor.scale_factor();
        let size = monitor.size();
        let pos = monitor.position();
        let w = (crate::state::FLOATING_WIDTH * scale) as i32;
        let x = pos.x + size.width as i32 - w - (24.0 * scale) as i32;
        let y = pos.y + (72.0 * scale) as i32;
        let _ = win.set_position(tauri::PhysicalPosition::new(x, y));
    }
}

/// Restore the user's last dragged position, falling back to the default
/// top-right corner when there is no saved position or the monitor layout has
/// changed. The saved X is the pill's center, so restoring remains correct
/// whether the window is at rest width or currently expanded for playback.
pub(crate) fn restore_or_position_floating(app: &AppHandle) {
    let Some(win) = app.get_webview_window("floating") else {
        return;
    };
    let saved = {
        let state = app.state::<AppState>();
        let guard = state.settings.lock().ok();
        guard.and_then(|s| s.floating_center_x.zip(s.floating_top_y))
    };
    if let Some((center_x, top_y)) = saved {
        if let Ok(size) = win.inner_size() {
            let w = size.width as i32;
            let h = size.height as i32;
            let x = center_x - w / 2;
            let visible = win
                .available_monitors()
                .map(|monitors| {
                    monitors.iter().any(|monitor| {
                        let pos = monitor.position();
                        let mon = monitor.size();
                        x >= pos.x
                            && top_y >= pos.y
                            && x + w <= pos.x + mon.width as i32
                            && top_y + h <= pos.y + mon.height as i32
                    })
                })
                .unwrap_or(false);
            if visible {
                let _ = win.set_position(tauri::PhysicalPosition::new(x, top_y));
                return;
            }
        }
    }
    position_floating(app);
}

/// Persist the current floating position. Called from a debounced `Moved`
/// handler, so programmatic moves (restore, center-anchored width changes)
/// settle before anything is written.
pub(crate) fn persist_floating_position(app: &AppHandle) -> Result<(), String> {
    let Some(win) = app.get_webview_window("floating") else {
        return Ok(());
    };
    let pos = win.outer_position().map_err(|e| e.to_string())?;
    let size = win.inner_size().map_err(|e| e.to_string())?;
    let center_x = pos.x + size.width as i32 / 2;
    let top_y = pos.y;
    let state = app.state::<AppState>();
    let _guard = crate::settings::lock_save();
    let mut next = state
        .settings
        .lock()
        .map_err(|_| "设置状态异常".to_string())?
        .clone();
    if next.floating_center_x == Some(center_x) && next.floating_top_y == Some(top_y) {
        return Ok(());
    }
    next.floating_center_x = Some(center_x);
    next.floating_top_y = Some(top_y);
    crate::settings::save_unlocked(app, &next)?;
    *state
        .settings
        .lock()
        .map_err(|_| "设置状态异常".to_string())? = next;
    Ok(())
}

static FLOATING_MOVE_GENERATION: AtomicU64 = AtomicU64::new(0);

pub(crate) fn schedule_floating_position_save(app: AppHandle) {
    let generation = FLOATING_MOVE_GENERATION.fetch_add(1, Ordering::AcqRel) + 1;
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(600));
        if FLOATING_MOVE_GENERATION.load(Ordering::Acquire) != generation {
            return;
        }
        if let Err(e) = persist_floating_position(&app) {
            crate::diag::log(&format!("floating position save failed: {e}"));
        }
    });
}

#[tauri::command]
pub fn save_floating_position(app: AppHandle) -> Result<(), String> {
    persist_floating_position(&app)
}

#[derive(Clone, Copy)]
struct SavedGeometry {
    size: PhysicalSize<u32>,
    position: PhysicalPosition<i32>,
}

static SETTINGS_GEOMETRY: Mutex<Option<SavedGeometry>> = Mutex::new(None);
static CORRECTION_GEOMETRY: Mutex<Option<SavedGeometry>> = Mutex::new(None);

fn set_expanded_window(
    app: &AppHandle,
    open: bool,
    slot: &Mutex<Option<SavedGeometry>>,
    width: f64,
    height: f64,
) -> Result<(), String> {
    let win = app
        .get_webview_window("main")
        .ok_or_else(|| "找不到主窗口".to_string())?;
    if open {
        let mut guard = slot.lock().map_err(|_| "窗口状态异常".to_string())?;
        if guard.is_none() {
            let size = win.inner_size().map_err(|e| e.to_string())?;
            let position = win.outer_position().map_err(|e| e.to_string())?;
            *guard = Some(SavedGeometry { size, position });
        }
        drop(guard);
        let _ = win.set_resizable(true);
        let resized = win
            .set_size(LogicalSize::new(width, height))
            .map_err(|e| e.to_string());
        let _ = win.set_resizable(false);
        let _ = win.center();
        resized?;
    } else {
        let saved = slot
            .lock()
            .map_err(|_| "窗口状态异常".to_string())?
            .take();
        let Some(saved) = saved else {
            return Ok(());
        };
        let _ = win.set_resizable(true);
        let size_result = win.set_size(saved.size).map_err(|e| e.to_string());
        let pos_result = win.set_position(saved.position).map_err(|e| e.to_string());
        let _ = win.set_resizable(false);
        size_result?;
        pos_result?;
    }
    Ok(())
}

/// Resize the main window for the full-screen settings view, or restore it.
#[tauri::command]
pub fn set_settings_window(app: AppHandle, open: bool) -> Result<(), String> {
    set_expanded_window(&app, open, &SETTINGS_GEOMETRY, 900.0, 760.0)
}

/// Resize the main window for the correction-trace view, or restore it.
#[tauri::command]
pub fn set_correction_window(app: AppHandle, open: bool) -> Result<(), String> {
    set_expanded_window(&app, open, &CORRECTION_GEOMETRY, 820.0, 680.0)
}

/// Open a native file picker for audio files.
#[tauri::command]
pub fn pick_audio() -> Option<String> {
    rfd::FileDialog::new()
        .add_filter(
            "音频",
            &[
                "wav", "mp3", "m4a", "aiff", "aif", "flac", "ogg", "mp4", "aac",
            ],
        )
        .pick_file()
        .map(|p| p.to_string_lossy().into_owned())
}

#[tauri::command]
pub fn get_settings(state: State<'_, AppState>) -> Result<Settings, String> {
    state
        .settings
        .lock()
        .map(|s| s.clone())
        .map_err(|_| "设置状态异常".to_string())
}

#[tauri::command(async)]
pub fn save_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    mut settings: Settings,
) -> Result<Settings, String> {
    settings.normalize();
    settings.validate()?;
    let old = state
        .settings
        .lock()
        .map_err(|_| "设置状态异常".to_string())?
        .clone();
    // The floating position is maintained by Rust (drag/restore), not by the
    // webview's settings form. Never let a stale full-settings snapshot from
    // the frontend erase a position saved after the page loaded.
    settings.floating_center_x = old.floating_center_x;
    settings.floating_top_y = old.floating_top_y;

    // Persist before applying side effects so a failed disk write is reported
    // to the UI instead of silently keeping the new values only in memory.
    // Hold the settings write lock until the in-memory snapshot is updated so
    // the floating-position writer cannot interleave a stale snapshot.
    let _save_guard = crate::settings::lock_save();
    crate::settings::save_unlocked(&app, &settings).map_err(|e| format!("保存设置失败: {e}"))?;
    crate::diag::log(&format!(
        "settings saved: clone_engine={} qwen3=({:.2},{:.2},{:.2},icl={}) zipvoice=({:.2},{:.2})",
        settings.clone_engine,
        settings.qwen3_temperature,
        settings.qwen3_repetition_penalty,
        settings.qwen3_subtalker_temperature,
        settings.qwen3_icl,
        settings.zipvoice_speed,
        settings.zipvoice_guidance
    ));

    if settings.hotkey != old.hotkey || settings.send_hotkey != old.send_hotkey {
        if let Err(e) = register_shortcuts(&app, &state, &settings, Some(&old)) {
            // Restore the previous shortcuts/settings on disk so the saved
            // state never disagrees with the active shortcuts.
            let _ = crate::settings::save_unlocked(&app, &old);
            return Err(e);
        }
    }

    if settings.floating != old.floating {
        if let Some(win) = app.get_webview_window("floating") {
            if settings.floating {
                restore_or_position_floating(&app);
                let _ = win.show();
            } else {
                let _ = win.hide();
            }
        }
    }

    if settings.mobile_mic != old.mobile_mic {
        if settings.mobile_mic {
            crate::mobile::start(&app)?;
        } else {
            crate::mobile::stop(&app);
        }
    }

    // Hotword context changed: do not carry names from the old scene into
    // the new one. Also clear when the feature is turned off.
    let hotwords_changed = settings.hotword_packs != old.hotword_packs
        || settings.custom_hotwords != old.custom_hotwords
        || settings.recent_hotwords != old.recent_hotwords;
    if hotwords_changed {
        if let Ok(mut recent) = state.recent_terms.lock() {
            recent.clear();
        }
    }
    let listen_output = settings.listen_output;
    *state
        .settings
        .lock()
        .map_err(|_| "设置状态异常".to_string())? = settings.clone();
    if listen_output != old.listen_output {
        let _ = app.emit("listen-mode", listen_output);
    }
    Ok(settings)
}

#[tauri::command]
pub fn clear_recent_hotwords(state: State<'_, AppState>) -> Result<(), String> {
    let mut recent = state
        .recent_terms
        .lock()
        .map_err(|_| "最近专名状态异常".to_string())?;
    recent.clear();
    Ok(())
}

#[tauri::command]
pub fn get_status(state: State<'_, AppState>) -> String {
    state
        .status
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| "idle".to_string())
}

#[tauri::command(async)]
pub fn list_output_devices() -> Vec<String> {
    crate::player::list_output_devices()
}

/// Name of the system default microphone (empty string when none is available).
#[tauri::command(async)]
pub fn default_input_device_name() -> String {
    crate::recorder::default_input_device_name().unwrap_or_default()
}

#[tauri::command(async)]
pub fn list_input_devices() -> Vec<String> {
    crate::recorder::list_input_devices()
}

/// Copy text to the system clipboard.
#[tauri::command(async)]
pub fn copy_to_clipboard(text: String) -> Result<(), String> {
    let mut clipboard = arboard::Clipboard::new().map_err(|e| format!("打开剪贴板失败: {e}"))?;
    clipboard
        .set_text(text)
        .map_err(|e| format!("复制到剪贴板失败: {e}"))
}

#[tauri::command(async)]
pub fn reveal_output(path: String) {
    crate::tts::reveal(&path);
}

#[tauri::command(async)]
pub fn list_voices() -> Vec<Voice> {
    crate::tts::list_voices()
}

/// Enroll a voice once: persist the reference audio + transcript for zero-shot cloning.
#[tauri::command(async)]
pub fn enroll_voice(
    app: AppHandle,
    state: State<'_, AppState>,
    audio_path: String,
    name: Option<String>,
    language: Option<String>,
    reference_text: Option<String>,
) -> Result<crate::clone::VoiceProfileSummary, String> {
    let language = language
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "zh".to_string());
    crate::clone::enroll(
        &app,
        &state,
        Path::new(&audio_path),
        name,
        &language,
        reference_text,
    )
}

/// Update a profile's reference transcript after manual correction.
#[tauri::command(async)]
pub fn update_voice_reference_text(
    app: AppHandle,
    id: String,
    reference_text: String,
) -> Result<crate::clone::VoiceProfileSummary, String> {
    crate::clone::update_reference_text(&app, &id, &reference_text)
}

#[tauri::command(async)]
pub fn list_clone_voices(app: AppHandle) -> Vec<crate::clone::VoiceProfileSummary> {
    crate::clone::list_profiles(&app)
}

#[tauri::command(async)]
pub fn delete_clone_voice(app: AppHandle, id: String) -> Result<(), String> {
    crate::clone::delete_profile(&app, &id)
}

/// Current status and URLs of the built-in phone microphone service.
#[tauri::command]
pub fn mobile_status(app: AppHandle) -> crate::mobile::MobileInfo {
    crate::mobile::info(&app)
}

/// Render a QR code SVG (without the XML prolog) for the phone mic links.
#[tauri::command]
pub fn mobile_qr(text: String) -> Result<String, String> {
    if text.is_empty() || text.len() > 1024 {
        return Err("链接过长或为空，无法生成二维码".to_string());
    }
    let code = qrcode::QrCode::new(text.as_bytes())
        .map_err(|e| format!("生成二维码失败: {e}"))?;
    let svg = code
        .render::<qrcode::render::svg::Color>()
        .min_dimensions(200, 200)
        .quiet_zone(true)
        .build();
    Ok(match svg.find("<svg") {
        Some(i) => svg[i..].to_string(),
        None => svg,
    })
}
