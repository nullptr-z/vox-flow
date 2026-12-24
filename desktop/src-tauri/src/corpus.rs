//! Clip-corpus storage for cloned voices: recordings captured from the system
//! output device (e.g. WeChat voice messages played through headphones).

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tauri::{AppHandle, Manager};

#[derive(Debug, Clone, Serialize)]
pub struct CorpusFile {
    pub path: String,
    pub name: String,
    /// Unix epoch milliseconds parsed from the file name (`corpus_<ms>.wav`).
    pub created_ms: u64,
    pub duration_secs: f64,
    pub size_bytes: u64,
}

pub fn corpus_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("无法获取应用数据目录: {e}"))?
        .join("clone-corpus");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建克隆语料目录失败: {e}"))?;
    Ok(dir)
}

/// Resolve a file name inside the corpus directory (rejects path traversal).
pub fn resolve_in_dir(app: &AppHandle, path_or_name: &str) -> Result<PathBuf, String> {
    let name = Path::new(path_or_name)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| "无效的语料文件名".to_string())?;
    Ok(corpus_dir(app)?.join(name))
}

fn parse_wav_duration(path: &Path) -> Option<f64> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut header = [0u8; 12];
    file.read_exact(&mut header).ok()?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return None;
    }
    let mut rate = 0u32;
    let mut channels = 1u16;
    let mut bits = 16u16;
    loop {
        let mut chunk = [0u8; 8];
        if file.read_exact(&mut chunk).is_err() {
            return None;
        }
        let id = &chunk[0..4];
        let size = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if id == b"fmt " {
            let mut fmt = [0u8; 16];
            file.read_exact(&mut fmt).ok()?;
            channels = u16::from_le_bytes([fmt[2], fmt[3]]).max(1);
            rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            bits = u16::from_le_bytes([fmt[14], fmt[15]]).max(8);
            if size > 16 {
                file.seek(SeekFrom::Current((size - 16) as i64)).ok()?;
            }
        } else if id == b"data" {
            if rate == 0 {
                return None;
            }
            let bytes_per_frame = channels as f64 * (bits as f64 / 8.0);
            if bytes_per_frame <= 0.0 {
                return None;
            }
            return Some(size as f64 / bytes_per_frame / rate as f64);
        } else {
            file.seek(SeekFrom::Current(size as i64)).ok()?;
        }
        if size % 2 == 1 {
            file.seek(SeekFrom::Current(1)).ok()?;
        }
    }
}

fn created_from_name(name: &str) -> u64 {
    name.strip_prefix("corpus_")
        .and_then(|s| s.strip_suffix(".wav"))
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0)
}

fn info_for(path: &Path) -> Option<CorpusFile> {
    let name = path.file_name()?.to_str()?.to_string();
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    Some(CorpusFile {
        created_ms: created_from_name(&name),
        duration_secs: parse_wav_duration(path).unwrap_or(0.0),
        size_bytes: meta.len(),
        path: path.to_string_lossy().into_owned(),
        name,
    })
}

pub fn list_files(app: &AppHandle) -> Vec<CorpusFile> {
    let Ok(dir) = corpus_dir(app) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out: Vec<CorpusFile> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if path.extension().and_then(|x| x.to_str()) != Some("wav") {
                return None;
            }
            info_for(&path)
        })
        .collect();
    out.sort_by(|a, b| b.created_ms.cmp(&a.created_ms).then(b.name.cmp(&a.name)));
    out
}

pub fn save_recording(
    app: &AppHandle,
    samples: &[f32],
    rate: u32,
) -> Result<CorpusFile, String> {
    if samples.is_empty() || rate == 0 {
        return Err("没有收录到声音".to_string());
    }
    let dir = corpus_dir(app)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let mut stamp = now;
    let mut path = dir.join(format!("corpus_{stamp}.wav"));
    while path.exists() {
        stamp += 1;
        path = dir.join(format!("corpus_{stamp}.wav"));
    }
    crate::clone::write_wav(&path, samples, rate)?;
    info_for(&path).ok_or_else(|| "保存语料后无法读取文件信息".to_string())
}

pub fn delete_file(app: &AppHandle, path: &str) -> Result<(), String> {
    let target = resolve_in_dir(app, path)?;
    match std::fs::remove_file(&target) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("删除语料失败: {e}")),
    }
}
