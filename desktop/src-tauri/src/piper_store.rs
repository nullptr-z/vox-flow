//! Piper model metadata, preset downloads and local model storage.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager};

const MODEL_FILE: &str = "model.onnx";
const CONFIG_FILE: &str = "model.onnx.json";

#[derive(Debug, Clone, Deserialize)]
pub struct AudioConfig {
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ESpeakConfig {
    pub voice: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InferenceConfig {
    pub noise_scale: f32,
    pub length_scale: f32,
    pub noise_w: f32,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct LanguageInfo {
    #[serde(default)]
    pub code: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub audio: AudioConfig,
    pub espeak: ESpeakConfig,
    pub inference: InferenceConfig,
    #[serde(default)]
    pub phoneme_type: Option<String>,
    #[serde(default)]
    pub num_speakers: u32,
    #[serde(default)]
    pub phoneme_id_map: HashMap<String, Vec<i64>>,
    #[serde(default)]
    pub language: Option<LanguageInfo>,
    #[serde(default)]
    pub dataset: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PiperModelSummary {
    pub id: String,
    pub name: String,
    pub language: String,
    pub sample_rate: u32,
    pub speakers: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PiperPresetInfo {
    pub id: String,
    pub label: String,
    pub note: String,
    pub installed: bool,
}

struct Preset {
    id: &'static str,
    label: &'static str,
    note: &'static str,
    /// Path under rhasspy/piper-voices without the `.onnx` suffix.
    path: &'static str,
    /// Expected onnx/config byte sizes, used for download progress only.
    onnx_size: u64,
    config_size: u64,
}

const PRESETS: &[Preset] = &[
    Preset {
        id: "zh-huayan-medium",
        label: "中文女声 · huayan（medium）",
        note: "约 63MB · 22.05kHz · eSpeak cmn",
        path: "zh/zh_CN/huayan/medium/zh_CN-huayan-medium",
        onnx_size: 63_201_294,
        config_size: 4_822,
    },
    Preset {
        id: "en-amy-medium",
        label: "English female · amy（medium）",
        note: "约 63MB · 22.05kHz · eSpeak en-us",
        path: "en/en_US/amy/medium/en_US-amy-medium",
        onnx_size: 63_221_984,
        config_size: 6_289,
    },
];

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn sanitize_id(id: &str) -> Option<String> {
    let cleaned: String = id
        .chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-').to_string();
    if trimmed.is_empty() || trimmed.contains("..") {
        None
    } else {
        Some(trimmed)
    }
}

pub fn models_root(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_config_dir()
        .map_err(|e| format!("无法获取配置目录: {e}"))?
        .join("piper_models");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    Ok(dir)
}

fn model_dir(app: &AppHandle, id: &str) -> Result<PathBuf, String> {
    let id = sanitize_id(id).ok_or_else(|| "模型 ID 非法".to_string())?;
    Ok(models_root(app)?.join(id))
}

fn preset_basename(p: &Preset) -> &'static str {
    p.path.rsplit('/').next().unwrap_or(p.id)
}

fn extra_model_dirs(app: &AppHandle) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models/piper-voices"));
    }
    if let Ok(dir) = app.path().app_data_dir() {
        candidates.push(dir.join("models/piper-voices"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() { candidates.push(dir.join("models/piper-voices")); }
    }
    candidates.push(crate::state::repo_root().join("models/piper-voices"));
    candidates.into_iter().filter(|d| d.is_dir()).collect()
}

fn find_extra_model(app: &AppHandle, id: &str) -> Option<(PathBuf, PathBuf)> {
    let clean = sanitize_id(id)?;
    let preset_base = PRESETS.iter().find(|p| p.id == id).map(preset_basename);
    for dir in extra_model_dirs(app) {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let onnx = entry.path();
            if !onnx.is_file() || onnx.extension().and_then(|e| e.to_str()) != Some("onnx") {
                continue;
            }
            let stem = onnx.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let matched = preset_base.map(|b| stem == b).unwrap_or(false)
                || sanitize_id(stem).as_deref() == Some(clean.as_str());
            if !matched {
                continue;
            }
            let config = onnx.with_extension("onnx.json");
            if config.is_file() {
                return Some((onnx, config));
            }
        }
    }
    None
}

pub fn model_files(app: &AppHandle, id: &str) -> Result<(PathBuf, PathBuf), String> {
    let dir = model_dir(app, id)?;
    let onnx = dir.join(MODEL_FILE);
    let config = dir.join(CONFIG_FILE);
    if onnx.is_file() && config.is_file() {
        return Ok((onnx, config));
    }
    if let Some(found) = find_extra_model(app, id) {
        return Ok(found);
    }
    Err(format!("找不到 Piper 模型「{id}」，请重新安装或导入"))
}

pub(crate) fn read_config(path: &Path) -> Result<ModelConfig, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("读取模型配置失败: {e}"))?;
    let config: ModelConfig =
        serde_json::from_str(&text).map_err(|e| format!("模型配置格式错误: {e}"))?;
    validate_config(&config)?;
    Ok(config)
}

fn validate_config(config: &ModelConfig) -> Result<(), String> {
    if let Some(pt) = &config.phoneme_type {
        if !pt.eq_ignore_ascii_case("espeak") {
            return Err(format!(
                "该 Piper 模型 phoneme_type={pt}，当前仅支持 espeak 音素模型（如 zh_CN-huayan-medium）"
            ));
        }
    }
    if config.audio.sample_rate == 0 {
        return Err("模型配置缺少有效采样率".to_string());
    }
    if config.espeak.voice.trim().is_empty() {
        return Err("模型配置缺少 espeak.voice".to_string());
    }
    if config.phoneme_id_map.is_empty() {
        return Err("模型配置缺少 phoneme_id_map".to_string());
    }
    Ok(())
}

fn summary_from_config(id: &str, config: &ModelConfig) -> PiperModelSummary {
    let name = config
        .dataset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(id)
        .to_string();
    let language = config
        .language
        .as_ref()
        .map(|l| l.code.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_default();
    PiperModelSummary {
        id: id.to_string(),
        name,
        language,
        sample_rate: config.audio.sample_rate,
        speakers: config.num_speakers.max(1),
    }
}

/// List installed Piper models: app-managed storage plus dev/bundled model dirs.
pub fn list_models(app: &AppHandle) -> Vec<PiperModelSummary> {
    let mut out: Vec<PiperModelSummary> = Vec::new();
    if let Ok(root) = models_root(app) {
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.') || !entry.path().is_dir() {
                    continue;
                }
                if out.iter().any(|m| m.id == name) {
                    continue;
                }
                if let Ok(config) = read_config(&entry.path().join(CONFIG_FILE)) {
                    out.push(summary_from_config(&name, &config));
                }
            }
        }
    }
    for dir in extra_model_dirs(app) {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let onnx = entry.path();
            if !onnx.is_file() || onnx.extension().and_then(|e| e.to_str()) != Some("onnx") {
                continue;
            }
            let stem = onnx.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let id = PRESETS
                .iter()
                .find(|p| preset_basename(p) == stem)
                .map(|p| p.id.to_string())
                .or_else(|| sanitize_id(stem))
                .unwrap_or_default();
            if id.is_empty() || out.iter().any(|m| m.id == id) {
                continue;
            }
            let config = onnx.with_extension("onnx.json");
            if let Ok(cfg) = read_config(&config) {
                out.push(summary_from_config(&id, &cfg));
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn list_presets(app: &AppHandle) -> Vec<PiperPresetInfo> {
    PRESETS
        .iter()
        .map(|p| PiperPresetInfo {
            id: p.id.to_string(),
            label: p.label.to_string(),
            note: p.note.to_string(),
            installed: model_files(app, p.id).is_ok(),
        })
        .collect()
}

fn download_with_fallback(
    app: &AppHandle,
    id: &str,
    rel_path: &str,
    dest: &Path,
    done_before: u64,
    total: u64,
    label: &str,
) -> Result<(), String> {
    let mut last_err = String::new();
    for base in [
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/",
        "https://hf-mirror.com/rhasspy/piper-voices/resolve/main/",
    ] {
        let url = format!("{base}{rel_path}");
        let _ = std::fs::remove_file(dest);
        match crate::models::curl_download(app, id, &url, dest, done_before, total, label) {
            Ok(()) => {
                let ok = dest
                    .metadata()
                    .map(|m| m.len() > 0)
                    .unwrap_or(false);
                if ok {
                    return Ok(());
                }
                last_err = format!("下载结果为空: {url}");
            }
            Err(e) => last_err = e,
        }
    }
    let _ = std::fs::remove_file(dest);
    Err(last_err)
}

/// Download one of the preset Piper voices into the app's model directory.
pub fn download_preset(app: &AppHandle, preset_id: &str) -> Result<PiperModelSummary, String> {
    let preset = PRESETS
        .iter()
        .find(|p| p.id == preset_id)
        .ok_or_else(|| format!("未知的预设模型: {preset_id}"))?;
    let root = models_root(app)?;
    let tmp = root.join(format!(".tmp-{}-{}", preset.id, now_millis()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("创建临时目录失败: {e}"))?;
    let event_id = format!("piper:{}", preset.id);
    crate::models::emit_progress(
        app,
        &event_id,
        "start",
        0,
        "正在下载 Piper 语音模型（约 63MB）…",
    );

    let result = (|| -> Result<ModelConfig, String> {
        let total = preset.onnx_size + preset.config_size;
        download_with_fallback(
            app,
            &event_id,
            &format!("{}.onnx", preset.path),
            &tmp.join(MODEL_FILE),
            0,
            total,
            "模型文件",
        )?;
        crate::models::emit_progress(app, &event_id, "progress", 99, "正在下载模型配置…");
        download_with_fallback(
            app,
            &event_id,
            &format!("{}.onnx.json", preset.path),
            &tmp.join(CONFIG_FILE),
            preset.onnx_size,
            total,
            "模型配置",
        )?;
        read_config(&tmp.join(CONFIG_FILE))
    })();

    let config = match result {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp);
            return Err(e);
        }
    };

    let target = root.join(preset.id);
    if target.exists() {
        let _ = std::fs::remove_dir_all(&target);
    }
    if let Err(e) = std::fs::rename(&tmp, &target) {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(format!("安装模型失败: {e}"));
    }
    let summary = summary_from_config(preset.id, &config);
    crate::models::emit_progress(
        app,
        &event_id,
        "done",
        100,
        &format!("已安装「{}」", summary.name),
    );
    Ok(summary)
}

/// Import a locally trained/exported Piper model (`foo.onnx` + `foo.onnx.json`).
pub fn install_model_file(app: &AppHandle, onnx_path: &Path) -> Result<PiperModelSummary, String> {
    if !onnx_path.is_file() {
        return Err(format!("找不到模型文件: {}", onnx_path.display()));
    }
    let is_onnx = onnx_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("onnx"))
        .unwrap_or(false);
    if !is_onnx {
        return Err("请选择 Piper 模型 .onnx 文件".to_string());
    }
    let config_path = onnx_path.with_extension("onnx.json");
    if !config_path.is_file() {
        return Err(format!(
            "缺少同名配置文件 {}（需要和 .onnx 放在一起）",
            config_path.display()
        ));
    }
    let config = read_config(&config_path)?;

    let stem = onnx_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let id = sanitize_id(stem).unwrap_or_else(|| format!("piper-{}", now_millis()));

    let root = models_root(app)?;
    let tmp = root.join(format!(".import-{}-{}", id, now_millis()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("创建临时目录失败: {e}"))?;
    let setup = (|| -> Result<(), String> {
        std::fs::copy(onnx_path, tmp.join(MODEL_FILE))
            .map_err(|e| format!("复制模型文件失败: {e}"))?;
        std::fs::copy(&config_path, tmp.join(CONFIG_FILE))
            .map_err(|e| format!("复制模型配置失败: {e}"))?;
        Ok(())
    })();
    if let Err(e) = setup {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }

    let target = root.join(&id);
    if target.exists() {
        let _ = std::fs::remove_dir_all(&target);
    }
    if let Err(e) = std::fs::rename(&tmp, &target) {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(format!("保存模型失败: {e}"));
    }
    Ok(summary_from_config(&id, &config))
}

pub fn delete_model(app: &AppHandle, id: &str) -> Result<(), String> {
    let dir = model_dir(app, id)?;
    if dir.exists() {
        std::fs::remove_dir_all(&dir).map_err(|e| format!("删除模型失败: {e}"))?;
    }
    if let Some((onnx, config)) = find_extra_model(app, id) {
        let _ = std::fs::remove_file(onnx);
        let _ = std::fs::remove_file(config);
    }
    Ok(())
}

/// Point eSpeak-ng at the bundled data directory (resource dir / repo models dir).
pub fn configure_espeak_data(app: &AppHandle) {
    if std::env::var("PIPER_ESPEAKNG_DATA_DIRECTORY").is_ok() {
        return;
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.to_path_buf());
        }
    }
    let root = crate::state::repo_root();
    candidates.push(root.join("models"));
    candidates.push(root.join("desktop").join("src-tauri").join("target").join("debug"));
    for dir in candidates {
        if dir.join("espeak-ng-data").join("phondata").is_file() {
            std::env::set_var("PIPER_ESPEAKNG_DATA_DIRECTORY", &dir);
            return;
        }
    }
}
