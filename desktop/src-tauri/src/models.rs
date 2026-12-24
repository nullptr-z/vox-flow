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

pub const WHISPER_FILE: &str = "ggml-medium-q5_0.bin";

const WHISPER_SIZE: u64 = 539_212_467;
const WHISPER_SHA256: &str = "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f";
const WHISPER_URLS: &[&str] = &[
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium-q5_0.bin",
    "https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-medium-q5_0.bin",
];

const OPENVOICE_CONVERTER: &str = "converter.onnx";
const OPENVOICE_ENCODER: &str = "ref_encoder.onnx";
const OPENVOICE_CONVERTER_SIZE: u64 = 64_313_099;
const OPENVOICE_ENCODER_SIZE: u64 = 1_635_922;
const OPENVOICE_TOTAL_SIZE: u64 = OPENVOICE_CONVERTER_SIZE + OPENVOICE_ENCODER_SIZE;
const OPENVOICE_CONVERTER_SHA256: &str =
    "22a79ab872d1fd3b9da5853f7725b97fddac1a6eee18f8478ea5d010973fa4c3";
const OPENVOICE_ENCODER_SHA256: &str =
    "50742432520f98aabe70148674109fbe66a33f3a73fa5cd014edd600830b6321";
const OPENVOICE_BASES: &[&str] = &[
    "https://huggingface.co/moonbox-dev/OpenVoiceV2-ONNX/resolve/main/fp16/",
    "https://hf-mirror.com/moonbox-dev/OpenVoiceV2-ONNX/resolve/main/fp16/",
];

#[derive(Debug, Clone, Serialize)]
pub struct ModelFileInfo {
    pub id: String,
    pub label: String,
    pub note: String,
    pub group: String,
    pub required: bool,
    pub installed: bool,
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

fn app_models_dir(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_data_dir().ok().map(|d| d.join("models"))
}

pub fn find_whisper(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("VOX_FLOW_WHISPER_MODEL") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("whisper-cpp").join(WHISPER_FILE));
        candidates.push(dir.join(WHISPER_FILE));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join(WHISPER_FILE));
        candidates.push(dir.join(WHISPER_FILE));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join(WHISPER_FILE));
            candidates.push(dir.join(WHISPER_FILE));
        }
    }
    let root = crate::state::repo_root();
    candidates.push(root.join("models").join("whisper-cpp").join(WHISPER_FILE));
    candidates.push(root.join("models").join(WHISPER_FILE));
    candidates.into_iter().find(|p| p.is_file())
}

fn openvoice_dir_valid(dir: &Path) -> bool {
    dir.join(OPENVOICE_CONVERTER).is_file() && dir.join(OPENVOICE_ENCODER).is_file()
}

pub fn find_openvoice(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("VOX_FLOW_OPENVOICE_DIR") {
        let dir = PathBuf::from(dir);
        if openvoice_dir_valid(&dir) {
            return Some(dir);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = app_models_dir(app) {
        candidates.push(dir.join("openvoice-v2"));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("openvoice-v2"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("openvoice-v2"));
        }
    }
    candidates.push(crate::state::repo_root().join("models").join("openvoice-v2"));
    candidates.into_iter().find(|d| openvoice_dir_valid(d))
}

pub fn list(app: &AppHandle) -> Vec<ModelFileInfo> {
    let mut out = vec![
        ModelFileInfo {
            id: "whisper".to_string(),
            label: "Whisper 语音识别模型".to_string(),
            note: "ggml-medium-q5_0 · 约 514MB · 语音转写必需".to_string(),
            group: "语音转写".to_string(),
            required: true,
            installed: find_whisper(app).is_some(),
        },
        ModelFileInfo {
            id: "openvoice".to_string(),
            label: "OpenVoice 音色克隆模型".to_string(),
            note: "converter + ref_encoder · 约 66MB · 音色克隆必需".to_string(),
            group: "音色克隆".to_string(),
            required: true,
            installed: find_openvoice(app).is_some(),
        },
    ];
    for p in crate::piper::list_presets(app) {
        out.push(ModelFileInfo {
            id: format!("piper:{}", p.id),
            label: format!("Piper 语音 · {}", p.label),
            note: format!("{} · 可选（不装则使用系统 TTS）", p.note),
            group: "可选合成语音".to_string(),
            required: false,
            installed: p.installed,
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
        let n = file.read(&mut buf).map_err(|e| format!("读取文件失败: {e}"))?;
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

fn download_from_mirrors(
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

fn verify_file(path: &Path, expected_size: u64, expected_sha: &str, label: &str) -> Result<(), String> {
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

fn download_whisper(app: &AppHandle) -> Result<(), String> {
    let dir = models_dir(app)?.join("whisper-cpp");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    let dest = dir.join(WHISPER_FILE);
    let tmp = dir.join(format!("{WHISPER_FILE}.part"));
    emit_progress(app, "whisper", "start", 0, "正在准备下载 Whisper 模型（约 514MB）…");
    let urls: Vec<String> = WHISPER_URLS.iter().map(|u| u.to_string()).collect();
    download_from_mirrors(
        app,
        "whisper",
        &urls,
        &tmp,
        0,
        WHISPER_SIZE,
        &WHISPER_FILE,
    )?;
    emit_progress(app, "whisper", "progress", 99, "正在校验模型文件…");
    verify_file(&tmp, WHISPER_SIZE, WHISPER_SHA256, "Whisper 模型")?;
    if dest.exists() {
        let _ = std::fs::remove_file(&dest);
    }
    std::fs::rename(&tmp, &dest).map_err(|e| format!("保存模型失败: {e}"))?;
    emit_progress(app, "whisper", "done", 100, "Whisper 模型已安装");
    Ok(())
}

fn download_openvoice(app: &AppHandle) -> Result<(), String> {
    let dir = models_dir(app)?.join("openvoice-v2");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    emit_progress(app, "openvoice", "start", 0, "正在下载 OpenVoice 音色克隆模型（约 66MB）…");
    let files: [(&str, u64, &str, u64); 2] = [
        (
            OPENVOICE_CONVERTER,
            OPENVOICE_CONVERTER_SIZE,
            OPENVOICE_CONVERTER_SHA256,
            0,
        ),
        (
            OPENVOICE_ENCODER,
            OPENVOICE_ENCODER_SIZE,
            OPENVOICE_ENCODER_SHA256,
            OPENVOICE_CONVERTER_SIZE,
        ),
    ];
    for (name, size, sha, done_before) in files {
        let tmp = dir.join(format!("{name}.part"));
        let urls: Vec<String> = OPENVOICE_BASES
            .iter()
            .map(|base| format!("{base}{name}"))
            .collect();
        download_from_mirrors(
            app,
            "openvoice",
            &urls,
            &tmp,
            done_before,
            OPENVOICE_TOTAL_SIZE,
            name,
        )?;
        emit_progress(app, "openvoice", "progress", 99, &format!("正在校验 {name}…"));
        verify_file(&tmp, size, sha, name)?;
        let dest = dir.join(name);
        if dest.exists() {
            let _ = std::fs::remove_file(&dest);
        }
        std::fs::rename(&tmp, &dest).map_err(|e| format!("保存模型失败: {e}"))?;
    }
    emit_progress(app, "openvoice", "done", 100, "OpenVoice 模型已安装");
    Ok(())
}

fn download_piper(app: &AppHandle, _id: &str, preset_id: &str) -> Result<(), String> {
    // piper_store emits start/progress/done events under `piper:<preset_id>`.
    crate::piper::download_preset(app, preset_id).map(|_| ())
}

/// Download one model by id. Emits `model-download` progress events.
pub fn download(app: &AppHandle, id: &str) -> Result<(), String> {
    if id == "whisper" {
        return download_whisper(app);
    }
    if id == "openvoice" {
        return download_openvoice(app);
    }
    if let Some(preset_id) = id.strip_prefix("piper:") {
        return download_piper(app, id, preset_id);
    }
    Err(format!("未知模型: {id}"))
}

/// Unused but kept for API symmetry when we later add deletion.
#[allow(dead_code)]
pub fn openvoice_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = models_dir(app)?.join("openvoice-v2");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建模型目录失败: {e}"))?;
    Ok(dir)
}
