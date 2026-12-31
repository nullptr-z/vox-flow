//! Persistent user settings stored as JSON next to the app config directory.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

pub const DEFAULT_HOTKEY: &str = "Ctrl+Space";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Global shortcut in tauri accelerator syntax, e.g. "Ctrl+Space".
    pub hotkey: String,
    /// Input device name for recording; empty means follow the system default microphone.
    pub input_device: String,
    /// Global shortcut that synthesizes the current text and sends it to the mic device.
    /// Empty means disabled.
    pub send_hotkey: String,
    /// Recognition / TTS language: "zh" (default) or "en".
    pub language: String,
    /// Selected Whisper ggml model key (see `models::WHISPER_MODELS`).
    pub whisper_model: String,
    /// Speech-to-text engine: "sensevoice" (default, Chinese-focused),
    /// "paraformer" (Chinese-focused) or "whisper" (multilingual).
    pub stt_engine: String,
    /// Conservative Chinese homophone typo correction after Whisper transcription.
    pub zh_correct: bool,
    /// Context-aware sentence-level homophone correction using the downloaded
    /// local Chinese masked-LM model (skipped silently when not installed).
    pub zh_lm_correct: bool,
    /// Enabled hotword scenario pack ids (see `hotwords::PACKS`). Empty = off.
    pub hotword_packs: Vec<String>,
    /// User-defined hotwords: fed (within a small budget) to Whisper's prompt
    /// and, for Han terms of 4+ characters, to pinyin-constrained
    /// post-correction.
    pub custom_hotwords: Vec<String>,
    /// Remember recently seen exact proper names for the rest of the session.
    /// Only terms from enabled hotword lexicons are collected. Default off.
    pub recent_hotwords: bool,
    /// Selected output voice: a system voice name, "clone:<id>" or "piper:<id>".
    /// Empty means the default voice for `language`.
    pub voice: String,
    /// "hold" (push-to-talk) or "continuous" (always listening).
    pub mode: String,
    /// "收听": push-to-talk and continuous capture record the system output
    /// device instead of the microphone.
    pub listen_output: bool,
    pub auto_copy: bool,
    /// Type finished transcriptions into the focused application's caret.
    pub auto_type: bool,
    pub auto_play: bool,
    /// When enabled, transcription automatically sends the speech to `send_device`.
    pub auto_send: bool,
    /// Playback output device for 朗读 / auto-play; empty means follow the system default output.
    pub output_device: String,
    /// Local playback gain for 朗读 / auto-play / previews, in the 0.0–1.0 range.
    /// Does not affect audio sent to `send_device`.
    pub playback_volume: f32,
    /// Output device for the 发送 button / send hotkey (e.g. a virtual sound card or
    /// headphones); empty means follow the system default output.
    pub send_device: String,
    /// Show the floating status pill.
    pub floating: bool,
    /// Last user-placed floating pill position, stored as the horizontal center
    /// and top edge in physical pixels. `None` uses the default top-right spot.
    pub floating_center_x: Option<i32>,
    pub floating_top_y: Option<i32>,
    /// Local SOCKS5 proxy port on 127.0.0.1 used for model downloads.
    /// Empty (default) means no proxy (direct connection).
    pub proxy_port: String,
    /// ZipVoice zero-shot cloning speaking speed (smaller = slower).
    pub zipvoice_speed: f32,
    /// ZipVoice classifier-free guidance (1.0 = off, larger = closer to prompt).
    pub zipvoice_guidance: f32,
    /// Zero-shot cloning engine for "我的音色": "qwen3" (default, higher
    /// quality) or "zipvoice" (lightweight).
    pub clone_engine: String,
    /// Qwen3-TTS talker sampling temperature (higher = more varied delivery).
    pub qwen3_temperature: f32,
    /// Qwen3-TTS repetition penalty (1.0 disables; >1 can flatten prosody).
    pub qwen3_repetition_penalty: f32,
    /// Qwen3-TTS sub-talker temperature (acoustic codes: pitch/energy variation).
    pub qwen3_subtalker_temperature: f32,
    /// Qwen3-TTS ICL mode: follow the reference clip's rhythm and intonation.
    pub qwen3_icl: bool,
    /// Serve the built-in "phone as microphone" HTTPS page on the local network.
    pub mobile_mic: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            hotkey: DEFAULT_HOTKEY.to_string(),
            input_device: String::new(),
            send_hotkey: String::new(),
            language: "zh".to_string(),
            whisper_model: "medium".to_string(),
            stt_engine: "sensevoice".to_string(),
            zh_correct: true,
            // The model is an explicit opt-in: turning the switch on downloads
            // it and enables correction, so a fresh install never shows an
            // "enabled" feature whose model is silently missing.
            zh_lm_correct: false,
            hotword_packs: Vec::new(),
            custom_hotwords: Vec::new(),
            recent_hotwords: false,
            voice: String::new(),
            mode: "hold".to_string(),
            listen_output: false,
            auto_copy: true,
            auto_type: false,
            auto_play: false,
            auto_send: false,
            output_device: String::new(),
            playback_volume: 1.0,
            send_device: String::new(),
            floating: true,
            floating_center_x: None,
            floating_top_y: None,
            proxy_port: String::new(),
            zipvoice_speed: crate::zipvoice::DEFAULT_SPEED,
            zipvoice_guidance: crate::zipvoice::DEFAULT_GUIDANCE,
            clone_engine: "qwen3".to_string(),
            qwen3_temperature: crate::qwen3tts::DEFAULT_TEMPERATURE,
            qwen3_repetition_penalty: crate::qwen3tts::DEFAULT_REPETITION_PENALTY,
            qwen3_subtalker_temperature: crate::qwen3tts::DEFAULT_SUBTALKER_TEMPERATURE,
            qwen3_icl: false,
            mobile_mic: true,
        }
    }
}

impl Settings {
    pub fn normalize(&mut self) {
        self.hotkey = self.hotkey.trim().to_string();
        if self.hotkey.is_empty() {
            self.hotkey = DEFAULT_HOTKEY.to_string();
        }
        self.input_device = self.input_device.trim().to_string();
        self.send_hotkey = self.send_hotkey.trim().to_string();
        if self.language != "en" {
            self.language = "zh".to_string();
        }
        if crate::models::whisper_spec(&self.whisper_model).is_none() {
            self.whisper_model = "medium".to_string();
        }
        if !matches!(
            self.stt_engine.as_str(),
            "whisper" | "sensevoice" | "paraformer" | "qwen3_asr"
        ) {
            self.stt_engine = "sensevoice".to_string();
        }
        self.voice = self.voice.trim().to_string();
        if self.mode != "continuous" {
            self.mode = "hold".to_string();
        }
        self.output_device = self.output_device.trim().to_string();
        if !self.playback_volume.is_finite() {
            self.playback_volume = 1.0;
        }
        self.playback_volume = self.playback_volume.clamp(0.0, 1.0);
        self.send_device = self.send_device.trim().to_string();
        self.proxy_port = self.proxy_port.trim().to_string();
        let mut packs: Vec<String> = Vec::new();
        for id in &self.hotword_packs {
            if crate::hotwords::pack(id).is_some() && !packs.contains(id) {
                packs.push(id.clone());
            }
        }
        self.hotword_packs = packs;
        let mut custom: Vec<String> = Vec::new();
        for raw in &self.custom_hotwords {
            for part in raw.split(|c| matches!(c, '\n' | '\r' | ',' | '，' | '、' | ';' | '；'))
            {
                let term: String = part.trim().chars().take(64).collect();
                if !term.is_empty() && !custom.contains(&term) {
                    custom.push(term);
                    if custom.len() >= 200 {
                        break;
                    }
                }
            }
            if custom.len() >= 200 {
                break;
            }
        }
        self.custom_hotwords = custom;
        if self.clone_engine != "qwen3" && self.clone_engine != "zipvoice" {
            self.clone_engine = "qwen3".to_string();
        }
        if !self.zipvoice_speed.is_finite() {
            self.zipvoice_speed = crate::zipvoice::DEFAULT_SPEED;
        }
        self.zipvoice_speed = self
            .zipvoice_speed
            .clamp(crate::zipvoice::MIN_SPEED, crate::zipvoice::MAX_SPEED);
        if !self.zipvoice_guidance.is_finite() {
            self.zipvoice_guidance = crate::zipvoice::DEFAULT_GUIDANCE;
        }
        self.zipvoice_guidance = self
            .zipvoice_guidance
            .clamp(crate::zipvoice::MIN_GUIDANCE, crate::zipvoice::MAX_GUIDANCE);
        if !self.qwen3_temperature.is_finite() {
            self.qwen3_temperature = crate::qwen3tts::DEFAULT_TEMPERATURE;
        }
        self.qwen3_temperature = self.qwen3_temperature.clamp(
            crate::qwen3tts::MIN_TEMPERATURE,
            crate::qwen3tts::MAX_TEMPERATURE,
        );
        if !self.qwen3_repetition_penalty.is_finite() {
            self.qwen3_repetition_penalty = crate::qwen3tts::DEFAULT_REPETITION_PENALTY;
        }
        self.qwen3_repetition_penalty = self.qwen3_repetition_penalty.clamp(
            crate::qwen3tts::MIN_REPETITION_PENALTY,
            crate::qwen3tts::MAX_REPETITION_PENALTY,
        );
        if !self.qwen3_subtalker_temperature.is_finite() {
            self.qwen3_subtalker_temperature = crate::qwen3tts::DEFAULT_SUBTALKER_TEMPERATURE;
        }
        self.qwen3_subtalker_temperature = self.qwen3_subtalker_temperature.clamp(
            crate::qwen3tts::MIN_SUBTALKER_TEMPERATURE,
            crate::qwen3tts::MAX_SUBTALKER_TEMPERATURE,
        );
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.proxy_port.is_empty() {
            let port: u16 = self
                .proxy_port
                .parse()
                .map_err(|_| "代理端口需为 1–65535 的数字（留空表示不走代理）".to_string())?;
            if port == 0 {
                return Err("代理端口需为 1–65535 的数字（留空表示不走代理）".to_string());
            }
        }
        Ok(())
    }
}

/// SOCKS5 proxy URL for downloads, or `None` when the proxy port is left empty.
pub fn proxy_url(app: &AppHandle) -> Option<String> {
    use crate::state::AppState;
    let state = app.try_state::<AppState>()?;
    let port = state.settings.lock().ok()?.proxy_port.trim().to_string();
    if port.is_empty() {
        None
    } else {
        Some(format!("socks5h://127.0.0.1:{port}"))
    }
}

/// A consistent snapshot of the current settings (in-memory first, disk
/// fallback for early startup). Callers that render several model/feature
/// states should use this instead of reading individual fields.
pub fn snapshot(app: &AppHandle) -> Settings {
    use crate::state::AppState;
    if let Some(state) = app.try_state::<AppState>() {
        if let Ok(s) = state.settings.lock() {
            return s.clone();
        }
    }
    load(app)
}

/// Currently selected Whisper model key.
pub fn whisper_model(app: &AppHandle) -> String {
    use crate::state::AppState;
    if let Some(state) = app.try_state::<AppState>() {
        if let Ok(s) = state.settings.lock() {
            return s.whisper_model.clone();
        }
    }
    load(app).whisper_model
}

/// Currently selected speech-to-text engine ("whisper", "sensevoice" or
/// "paraformer").
pub fn stt_engine(app: &AppHandle) -> String {
    use crate::state::AppState;
    if let Some(state) = app.try_state::<AppState>() {
        if let Ok(s) = state.settings.lock() {
            return s.stt_engine.clone();
        }
    }
    load(app).stt_engine
}

fn settings_path(app: &AppHandle) -> Option<PathBuf> {
    app.path()
        .app_config_dir()
        .ok()
        .map(|d| d.join("settings.json"))
}

pub fn load(app: &AppHandle) -> Settings {
    let path = settings_path(app);
    let mut settings = match path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()) {
        Some(text) => match serde_json::from_str::<Settings>(&text) {
            Ok(s) => s,
            Err(e) => {
                // Do not silently drop every setting when one field is bad:
                // keep a copy of the unreadable file for recovery and log why.
                crate::diag::log(&format!(
                    "settings parse failed: {e}; falling back to defaults"
                ));
                if let Some(p) = &path {
                    let backup = p.with_extension("json.corrupt");
                    if std::fs::copy(p, &backup).is_ok() {
                        crate::diag::log(&format!("settings backup written: {}", backup.display()));
                    }
                }
                Settings::default()
            }
        },
        None => Settings::default(),
    };
    settings.normalize();
    if sanitize_devices(&mut settings) {
        let _ = save(app, &settings);
    }
    crate::diag::log(&format!(
        "settings loaded: clone_engine={} qwen3=({:.2},{:.2},{:.2},icl={}) zipvoice=({:.2},{:.2})",
        settings.clone_engine,
        settings.qwen3_temperature,
        settings.qwen3_repetition_penalty,
        settings.qwen3_subtalker_temperature,
        settings.qwen3_icl,
        settings.zipvoice_speed,
        settings.zipvoice_guidance
    ));
    settings
}

/// Clear device selections that no longer exist on this machine so they fall
/// back to the system default (and persist that reset).
fn sanitize_devices(settings: &mut Settings) -> bool {
    let mut changed = false;
    if !settings.input_device.is_empty() {
        let inputs = crate::recorder::list_input_devices();
        if !inputs.iter().any(|n| n == &settings.input_device) {
            settings.input_device.clear();
            changed = true;
        }
    }
    if !settings.output_device.is_empty() || !settings.send_device.is_empty() {
        let outputs = crate::player::list_output_devices();
        for slot in [&mut settings.output_device, &mut settings.send_device] {
            if !slot.is_empty() && !outputs.iter().any(|n| n == &*slot) {
                slot.clear();
                changed = true;
            }
        }
    }
    changed
}

pub fn save(app: &AppHandle, settings: &Settings) -> Result<(), String> {
    let _guard = lock_save();
    save_unlocked(app, settings)
}

/// Serialize settings-file replacement across foreground saves and the
/// debounced floating-window position writer.
static SAVE_LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn lock_save() -> MutexGuard<'static, ()> {
    SAVE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Write settings while the caller holds [`lock_save`]. Kept separate so a
/// caller can also update the in-memory snapshot before releasing the lock,
/// preventing a stale snapshot from overwriting a newer settings save.
pub(crate) fn save_unlocked(app: &AppHandle, settings: &Settings) -> Result<(), String> {
    let path = settings_path(app).ok_or_else(|| "无法获取配置目录".to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| {
            let msg = format!("创建配置目录失败: {e}");
            crate::diag::log(&format!("settings save failed: {msg}"));
            msg
        })?;
    }
    let json = serde_json::to_string_pretty(settings).map_err(|e| {
        let msg = format!("序列化设置失败: {e}");
        crate::diag::log(&format!("settings save failed: {msg}"));
        msg
    })?;
    // Write to a temp file and rename over settings.json (atomic replace) so a
    // crash or power loss mid-write cannot leave a truncated, unreadable file
    // that would reset every setting on the next launch.
    let tmp = path.with_extension("json.tmp");
    if let Err(e) = std::fs::write(&tmp, &json) {
        let msg = format!("写入设置失败: {e}");
        crate::diag::log(&format!("settings save failed: {msg}"));
        let _ = std::fs::remove_file(&tmp);
        return Err(msg);
    }
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let msg = format!("保存设置失败: {e}");
        crate::diag::log(&format!("settings save failed: {msg}"));
        let _ = std::fs::remove_file(&tmp);
        return Err(msg);
    }
    Ok(())
}
