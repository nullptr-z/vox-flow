//! Persistent user settings stored as JSON next to the app config directory.

use std::path::PathBuf;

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
    /// "hold" (push-to-talk) or "continuous" (always listening).
    pub mode: String,
    pub auto_copy: bool,
    pub auto_play: bool,
    /// When enabled, synthesized speech is routed to `output_device` (a virtual mic)
    /// and transcription automatically triggers synthesis.
    pub output_to_mic: bool,
    /// Output device name; empty means the system default output.
    pub output_device: String,
    /// Show the floating status pill.
    pub floating: bool,
    /// Local SOCKS5 proxy port on 127.0.0.1 used for model downloads.
    /// Empty means no proxy (direct connection). Defaults to 7890.
    pub proxy_port: String,
    /// ZipVoice zero-shot cloning speaking speed (smaller = slower).
    pub zipvoice_speed: f32,
    /// ZipVoice classifier-free guidance (1.0 = off, larger = closer to prompt).
    pub zipvoice_guidance: f32,
    /// Zero-shot cloning engine for "我的音色": "qwen3" (default) or "zipvoice".
    pub clone_engine: String,
    /// Qwen3-TTS talker sampling temperature (higher = more varied delivery).
    pub qwen3_temperature: f32,
    /// Qwen3-TTS repetition penalty (1.0 disables; >1 can flatten prosody).
    pub qwen3_repetition_penalty: f32,
    /// Qwen3-TTS sub-talker temperature (acoustic codes: pitch/energy variation).
    pub qwen3_subtalker_temperature: f32,
    /// Qwen3-TTS ICL mode: follow the reference clip's rhythm and intonation.
    pub qwen3_icl: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            hotkey: DEFAULT_HOTKEY.to_string(),
            input_device: String::new(),
            send_hotkey: String::new(),
            mode: "hold".to_string(),
            auto_copy: true,
            auto_play: false,
            output_to_mic: false,
            output_device: String::new(),
            floating: true,
            proxy_port: "7890".to_string(),
            zipvoice_speed: crate::zipvoice::DEFAULT_SPEED,
            zipvoice_guidance: crate::zipvoice::DEFAULT_GUIDANCE,
            clone_engine: "qwen3".to_string(),
            qwen3_temperature: crate::qwen3tts::DEFAULT_TEMPERATURE,
            qwen3_repetition_penalty: crate::qwen3tts::DEFAULT_REPETITION_PENALTY,
            qwen3_subtalker_temperature: crate::qwen3tts::DEFAULT_SUBTALKER_TEMPERATURE,
            qwen3_icl: false,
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
        if self.mode != "continuous" {
            self.mode = "hold".to_string();
        }
        self.output_device = self.output_device.trim().to_string();
        self.proxy_port = self.proxy_port.trim().to_string();
        if self.clone_engine != "zipvoice" {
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

/// Currently selected cloning engine ("qwen3" or "zipvoice").
pub fn clone_engine(app: &AppHandle) -> String {
    use crate::state::AppState;
    if let Some(state) = app.try_state::<AppState>() {
        if let Ok(s) = state.settings.lock() {
            return s.clone_engine.clone();
        }
    }
    load(app).clone_engine
}

fn settings_path(app: &AppHandle) -> Option<PathBuf> {
    app.path()
        .app_config_dir()
        .ok()
        .map(|d| d.join("settings.json"))
}

pub fn load(app: &AppHandle) -> Settings {
    let mut settings: Settings = settings_path(app)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    settings.normalize();
    settings
}

pub fn save(app: &AppHandle, settings: &Settings) -> Result<(), String> {
    let path = settings_path(app).ok_or_else(|| "无法获取配置目录".to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("创建配置目录失败: {e}"))?;
    }
    let json = serde_json::to_string_pretty(settings).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| format!("写入设置失败: {e}"))
}
