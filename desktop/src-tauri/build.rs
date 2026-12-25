use std::fs;
use std::path::{Path, PathBuf};

/// Copy the espeak-ng data compiled by espeak-rs-sys next to our executable
/// (for `tauri dev`) and into `models/espeak-ng-data` (bundled as a resource).
fn copy_espeak_data() {
    let Ok(out_dir) = std::env::var("OUT_DIR") else {
        return;
    };
    let out_dir = PathBuf::from(out_dir);
    // OUT_DIR = <target>/<profile>/build/<crate>-<hash>/out
    let Some(profile_dir) = out_dir
        .ancestors()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("build"))
        .and_then(|p| p.parent())
    else {
        return;
    };
    let build_root = profile_dir.join("build");
    let Ok(entries) = fs::read_dir(&build_root) else {
        return;
    };
    let mut src: Option<PathBuf> = None;
    let mut bases: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("espeak-rs-sys") {
            continue;
        }
        let base = entry.path();
        bases.push(base.clone());
        // Newer Cargo layout nests a hash dir: build/espeak-rs-sys/<hash>/out.
        if let Ok(hashes) = fs::read_dir(&base) {
            for hash in hashes.flatten() {
                if hash.path().is_dir() {
                    bases.push(hash.path());
                }
            }
        }
    }
    for base in bases {
        for candidate in [
            base.join("out/share/espeak-ng-data"),
            base.join("out/build/espeak-ng-data"),
        ] {
            if candidate.join("phondata").is_file() {
                src = Some(candidate);
                break;
            }
        }
        if src.is_some() {
            break;
        }
    }
    let Some(src) = src else {
        return;
    };

    // Next to the dev executable so espeak-rs finds it in the exe directory.
    copy_dir_all(&src, &profile_dir.join("espeak-ng-data"));

    // Repo-level dir, referenced by tauri.conf.json bundle resources.
    if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
        if let Some(repo_root) = Path::new(&manifest_dir).ancestors().nth(2) {
            let dest = repo_root.join("models").join("espeak-ng-data");
            copy_dir_all(&src, &dest);
            println!("cargo:rerun-if-changed={}", src.display());
        }
    }
}

fn copy_dir_all(src: &Path, dst: &Path) {
    if fs::create_dir_all(dst).is_err() {
        return;
    }
    let Ok(entries) = fs::read_dir(src) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let dest = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_all(&path, &dest);
        } else {
            let _ = fs::copy(&path, &dest);
        }
    }
}

/// Build qwentts.cpp (Qwen3-TTS Base, GGML) as a shared library and copy the
/// runtime libraries next to the dev executable (for `tauri dev`) and into
/// `models/qwen3tts-lib` (bundled as a Tauri resource).
fn build_qwen3tts() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest.join("third_party/qwentts");
    if !src.join("CMakeLists.txt").is_file() || !src.join("ggml/CMakeLists.txt").is_file() {
        panic!(
            "缺少 third_party/qwentts 子模块源码；请在仓库根目录运行 \
             `git submodule update --init --recursive` 后重试"
        );
    }
    for p in [
        "src",
        "ggml/src",
        "ggml/CMakeLists.txt",
        "CMakeLists.txt",
    ] {
        println!("cargo:rerun-if-changed={}", src.join(p).display());
    }

    let mut cfg = cmake::Config::new(&src);
    cfg.profile("Release");
    cfg.define("QWEN_SHARED", "ON");
    cfg.define("BUILD_SHARED_LIBS", "ON");
    if cfg!(target_os = "macos") {
        cfg.define("GGML_METAL", "ON");
        cfg.define("GGML_METAL_EMBED_LIBRARY", "ON");
        // Resolve @rpath/libggml*.dylib relative to the directory holding libqwen.dylib.
        cfg.define("CMAKE_BUILD_RPATH", "@loader_path");
        if std::env::var("VOX_FLOW_MACOS_UNIVERSAL").is_ok_and(|v| v == "1") {
            // Tauri builds universal apps by running cargo once per architecture.
            // Build the shared library as a fat binary so both runs produce the
            // same universal dylibs that get bundled into the app.
            cfg.define("CMAKE_OSX_ARCHITECTURES", "arm64;x86_64");
        }
    }
    if cfg!(target_os = "windows") {
        // Portable AVX2 baseline (same as whisper.cpp in CI).
        cfg.define("GGML_NATIVE", "OFF");
        cfg.define("GGML_AVX2", "ON");
        cfg.define("GGML_AVX512", "OFF");
        cfg.define("GGML_AVX512_VBMI", "OFF");
        cfg.define("GGML_AVX512_VNNI", "OFF");
        cfg.define("GGML_AVX512_BF16", "OFF");
        if std::env::var_os("VULKAN_SDK").is_some() {
            cfg.define("GGML_VULKAN", "ON");
        } else {
            println!(
                "cargo:warning=VULKAN_SDK not set: building Qwen3-TTS with the CPU backend only"
            );
        }
    }
    cfg.build_target("qwen");
    let dst = cfg.build();
    let build_dir = dst.join("build");

    // Locate the directory holding libqwen.dylib / qwen.dll.
    let mut lib_dir: Option<PathBuf> = None;
    let mut stack = vec![build_dir.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in &entries {
            let path = entry.path();
            if path.is_dir() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name != "CMakeFiles" && !name.starts_with('.') {
                    stack.push(path);
                }
            } else if entry.file_name() == "libqwen.dylib" || entry.file_name() == "qwen.dll" {
                lib_dir = Some(dir.clone());
            }
        }
        if lib_dir.is_some() {
            break;
        }
    }
    let Some(lib_dir) = lib_dir else {
        panic!("Qwen3-TTS 共享库构建完成但未找到 libqwen.dylib / qwen.dll ({})", build_dir.display());
    };

    let Ok(out_dir) = std::env::var("OUT_DIR") else {
        return;
    };
    let out_dir = PathBuf::from(out_dir);
    let Some(profile_dir) = out_dir
        .ancestors()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("build"))
        .and_then(|p| p.parent())
    else {
        return;
    };
    let dev_dest = profile_dir.join("qwen3tts-lib");
    let repo_dest = Path::new(&manifest)
        .ancestors()
        .nth(2)
        .map(|root| root.join("models").join("qwen3tts-lib"));

    copy_qwen_libs(&lib_dir, &dev_dest);
    if let Some(repo_dest) = repo_dest {
        copy_qwen_libs(&lib_dir, &repo_dest);
    }
}

fn copy_qwen_libs(lib_dir: &Path, dest: &Path) {
    if fs::create_dir_all(dest).is_err() {
        return;
    }
    let Ok(entries) = fs::read_dir(lib_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let wanted = if cfg!(target_os = "windows") {
            name_str == "qwen.dll" || (name_str.starts_with("ggml") && name_str.ends_with(".dll"))
        } else {
            name_str == "libqwen.dylib"
                || (name_str.starts_with("libggml") && name_str.contains(".dylib"))
        };
        if !wanted {
            continue;
        }
        let src = entry.path();
        let dst = dest.join(&name);
        let _ = fs::remove_file(&dst);
        // Dereference symlinks (libggml*.dylib -> libggml*.1.dylib -> ...) so
        // every bundled file is a regular file; Tauri resource bundling and
        // macOS codesign handle regular files reliably.
        let _ = fs::copy(&src, &dst);
    }
}

fn main() {
    copy_espeak_data();
    build_qwen3tts();
    tauri_build::build()
}
