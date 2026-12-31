//! On-demand download and discovery for the official Qwen3-ASR ONNX package.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use tauri::{AppHandle, Manager};

pub const ARCHIVE_TOP: &str = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25";
pub const ARCHIVE_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2";
pub const ARCHIVE_SIZE: u64 = 878_702_423;
pub const ARCHIVE_SHA256: &str = "393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96";

pub struct ModelFileSpec {
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// Files the sherpa-onnx Qwen3-ASR recognizer needs, relative to its model dir.
pub const MODEL_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        name: "conv_frontend.onnx",
        size: 44_148_281,
        sha256: "d22dc4423e0940e49884e903d2ea2f7e5567c14fc1aed97e4e26d6b8f208ef9e",
    },
    ModelFileSpec {
        name: "encoder.int8.onnx",
        size: 182_491_662,
        sha256: "60748d3e6744a57c9c91e1b17424a6c2990567e8adceb0783940c03ed98fa9d9",
    },
    ModelFileSpec {
        name: "decoder.int8.onnx",
        size: 755_914_231,
        sha256: "4f6885be5959ae26af3089d38ee7972c5fafbeeb1cf8d5e76eab6d8b61ca5771",
    },
    ModelFileSpec {
        name: "tokenizer/vocab.json",
        size: 2_776_833,
        sha256: "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    },
    ModelFileSpec {
        name: "tokenizer/merges.txt",
        size: 1_671_853,
        sha256: "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    },
    ModelFileSpec {
        name: "tokenizer/tokenizer_config.json",
        size: 12_487,
        sha256: "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
    },
];

pub fn dir_valid(dir: &Path) -> bool {
    MODEL_FILES.iter().all(|file| dir.join(file.name).is_file())
}

/// Locate the downloaded Qwen3-ASR ONNX directory.
pub fn find(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("VOX_FLOW_QWEN3_ASR_DIR") {
        let dir = PathBuf::from(dir);
        if dir_valid(&dir) {
            return Some(dir);
        }
    }
    let mut candidates = Vec::new();
    if let Some(dir) = crate::models::app_models_dir(app) {
        candidates.push(dir.join("qwen3-asr"));
    }
    if let Ok(dir) = app.path().resource_dir() {
        candidates.push(dir.join("models").join("qwen3-asr"));
        candidates.push(dir.join("qwen3-asr"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("qwen3-asr"));
            candidates.push(dir.join("qwen3-asr"));
        }
    }
    candidates.push(crate::state::repo_root().join("models").join("qwen3-asr"));
    candidates.into_iter().find(|dir| dir_valid(dir))
}

/// Download the official archive, verify every payload file, and install it.
pub fn download(app: &AppHandle) -> Result<(), String> {
    let dir = crate::models::models_dir(app)?.join("qwen3-asr");
    std::fs::create_dir_all(&dir).map_err(|e| format!("创建 Qwen3-ASR 模型目录失败: {e}"))?;
    let id = "qwen3_asr";
    crate::models::emit_progress(
        app,
        id,
        "start",
        0,
        "正在下载 Qwen3-ASR 模型包（约 838MB）…",
    );

    let archive = dir.join("qwen3-asr.tar.bz2.part");
    // Reserve the last 10% for checksum verification and extraction.
    let download_total = ARCHIVE_SIZE * 100 / 90;
    crate::models::download_from_mirrors(
        app,
        id,
        &[ARCHIVE_URL.to_string()],
        &archive,
        0,
        download_total,
        "Qwen3-ASR 模型包",
    )?;
    crate::models::emit_progress(app, id, "progress", 94, "正在校验 Qwen3-ASR 模型包…");
    if let Err(e) =
        crate::models::verify_file(&archive, ARCHIVE_SIZE, ARCHIVE_SHA256, "Qwen3-ASR 模型包")
    {
        let _ = std::fs::remove_file(&archive);
        return Err(e);
    }

    let extract_dir = dir.join("extract.tmp");
    let _ = std::fs::remove_dir_all(&extract_dir);
    std::fs::create_dir_all(&extract_dir).map_err(|e| format!("创建解压目录失败: {e}"))?;
    crate::models::emit_progress(app, id, "progress", 97, "正在解压 Qwen3-ASR 模型…");
    let members: Vec<String> = MODEL_FILES
        .iter()
        .map(|file| format!("{ARCHIVE_TOP}/{}", file.name))
        .collect();
    let output = crate::models::tar_command()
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
        Ok(output) => output,
        Err(e) => {
            cleanup();
            return Err(format!("启动 tar 解压 Qwen3-ASR 失败: {e}"));
        }
    };
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
        cleanup();
        return Err(if err.is_empty() {
            "解压 Qwen3-ASR 模型包失败".to_string()
        } else {
            format!("解压 Qwen3-ASR 模型包失败: {err}")
        });
    }

    let src_root = extract_dir.join(ARCHIVE_TOP);
    for file in MODEL_FILES {
        let src = src_root.join(file.name);
        if let Err(e) = crate::models::verify_file(&src, file.size, file.sha256, file.name) {
            cleanup();
            return Err(e);
        }
        let dest = dir.join(file.name);
        if let Some(parent) = dest.parent() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                cleanup();
                return Err(format!("创建模型目录失败: {e}"));
            }
        }
        if dest.exists() {
            let _ = std::fs::remove_file(&dest);
        }
        if let Err(e) = std::fs::rename(&src, &dest) {
            cleanup();
            return Err(format!("保存模型文件失败: {e}"));
        }
    }
    cleanup();
    crate::models::emit_progress(app, id, "done", 100, "Qwen3-ASR 模型已安装");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_member_paths_are_fixed() {
        assert!(MODEL_FILES
            .iter()
            .all(|file| !file.name.starts_with('/') && !file.name.contains("..")));
        assert!(ARCHIVE_URL.ends_with(&format!("{ARCHIVE_TOP}.tar.bz2")));
        assert!(ARCHIVE_SIZE > 800_000_000);
    }
}
