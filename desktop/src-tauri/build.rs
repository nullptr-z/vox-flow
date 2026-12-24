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

fn main() {
    copy_espeak_data();
    tauri_build::build()
}
