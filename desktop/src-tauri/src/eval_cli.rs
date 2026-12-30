//! CLI eval hook: run the project's own ASR post-correction pipeline
//! (`correct_zh` + local RoBERTa `zh_lm`) over JSONL lines on stdin.
//!
//! All correction stages are OFF by default; enable them explicitly:
//!   --typo        词语纠错：内置固定错词表（EXACT_RULES）
//!   --zh-correct  中文纠错：correct.rs 的术语拼音模糊匹配
//!   --zh-lm       模型纠错：本地 RoBERTa 掩码语言模型（zh_lm.rs）
//!   --hotwords    热词启用：加载 models/hotwords/*.txt、*.json 与 --glossary 指定的词库
//!   --recent-lru  按输入顺序维护会话内最近专名（只收集词库精确命中）
//!
//! Other flags:
//!   --config <path>   直接读取软件设置 settings.json（zh_correct / zh_lm_correct /
//!                     hotword_packs / custom_hotwords），按当前软件配置跑；
//!                     显式阶段开关会在此基础上再打开
//!   --zh-lm-dir <dir> (default <repo>/models/zh-lm)
//!   --glossary <file> (repeatable: plain term-per-line or WoW TSV)
//!
//! Usage:
//!   vox-flow-desktop --eval-correct [--config <settings.json>]
//!                    [--typo] [--zh-correct] [--zh-lm] [--hotwords]
//!                    [--zh-lm-dir <dir>] [--glossary <file>]
//!
//! Input lines:  {"id": 1, "asr_raw": "..."}
//! Output lines: {"id": 1, "input": "...", "output": "..."}
//! With --trace, each line also contains the full correction trace, including
//! per-candidate evidence and the three-way decision.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use serde::Deserialize;

use crate::correct::{
    CandidateSource, CorrectionCandidate, Glossary, MatchKind, OracleEdit, OracleMode,
};
use crate::zh_lm::Engine;

/// Candidate hotword lexicon directories (repo checkout + app data dir).
fn hotword_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = vec![crate::state::repo_root().join("models").join("hotwords")];
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        dirs.push(
            home.join("Library")
                .join("Application Support")
                .join("com.voxflow.desktop")
                .join("models")
                .join("hotwords"),
        );
        dirs.push(
            home.join(".local")
                .join("share")
                .join("com.voxflow.desktop")
                .join("models")
                .join("hotwords"),
        );
    }
    if let Some(appdata) = std::env::var_os("APPDATA") {
        dirs.push(
            PathBuf::from(appdata)
                .join("com.voxflow.desktop")
                .join("models")
                .join("hotwords"),
        );
    }
    dirs
}

/// Find a hotword lexicon file by name (repo checkout or app data dir).
fn find_hotword_file(file_name: &str) -> Option<PathBuf> {
    hotword_dirs()
        .into_iter()
        .map(|d| d.join(file_name))
        .find(|p| p.is_file())
}

fn push_terms(text: &str, out: &mut Vec<String>) {
    for line in text.lines() {
        // Accept plain term-per-line or WoW TSV (pinyin<TAB>pos<TAB>word).
        let parts: Vec<&str> = line.split('\t').collect();
        let term = if parts.len() >= 3 { parts[2] } else { line };
        let term = term.trim();
        if !term.is_empty() {
            out.push(term.to_string());
        }
    }
}

/// Eval-only candidate description for frozen-context and oracle experiments.
#[derive(Clone, Debug, Deserialize)]
struct CandidateSpec {
    start: usize,
    end: usize,
    replacement: String,
    #[serde(default = "default_candidate_source")]
    source: String,
    #[serde(default)]
    prior_score: i32,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    exact_pinyin: Option<bool>,
    #[serde(default)]
    canonical: bool,
    #[serde(default)]
    general_vocabulary: bool,
    #[serde(default)]
    context_supported: bool,
    #[serde(default)]
    recall_rank: usize,
    #[serde(default)]
    decision_threshold: f32,
}

fn default_candidate_source() -> String {
    "model".to_string()
}

#[derive(Clone, Debug, Deserialize)]
struct OracleEditSpec {
    start: usize,
    end: usize,
    replacement: String,
}

fn parse_kind(value: Option<&str>) -> Option<MatchKind> {
    match value? {
        "strict" => Some(MatchKind::Strict),
        "common_relaxed" => Some(MatchKind::CommonRelaxed),
        "rare_relaxed" => Some(MatchKind::RareRelaxed),
        "custom" => Some(MatchKind::Custom),
        "near_phrase" => Some(MatchKind::NearPhrase),
        _ => None,
    }
}

fn build_candidate(spec: &CandidateSpec, source_text: &str) -> Option<CorrectionCandidate> {
    let chars: Vec<char> = source_text.chars().collect();
    if spec.start >= spec.end || spec.end > chars.len() {
        return None;
    }
    let original: String = chars[spec.start..spec.end].iter().collect();
    let source = match spec.source.as_str() {
        "exact_typo" => CandidateSource::ExactTypo,
        "hotword" | "glossary" => CandidateSource::Glossary,
        _ => CandidateSource::Model,
    };
    let mut candidate = CorrectionCandidate::new(
        spec.start,
        spec.end,
        &original,
        spec.replacement.clone(),
        source,
        spec.prior_score,
        parse_kind(spec.kind.as_deref()),
        false,
    );
    candidate.exact_pinyin = spec.exact_pinyin.unwrap_or_else(|| {
        matches!(
            candidate.pinyin_relation.as_str(),
            "same_pinyin_same_tone" | "same_pinyin_diff_tone"
        )
    });
    candidate.canonical = spec.canonical;
    candidate.general_vocabulary = spec.general_vocabulary;
    candidate.context_supported = spec.context_supported;
    candidate.recall_rank = spec.recall_rank;
    candidate.decision_threshold = spec.decision_threshold;
    Some(candidate)
}

pub fn run(args: &[String]) -> i32 {
    let mut use_typo = false;
    let mut use_zh_correct = false;
    let mut use_zh_lm = false;
    let mut use_hotwords = false;
    let mut zh_lm_dir: Option<PathBuf> = None;
    let mut glossary_files: Vec<PathBuf> = Vec::new();
    let mut config_path: Option<PathBuf> = None;
    let mut flag_typo = false;
    let mut flag_zh_correct = false;
    let mut flag_zh_lm = false;
    let mut flag_hotwords = false;
    let mut use_recent_lru = false;
    let mut use_trace = false;
    let mut use_diagnostics = false;
    let mut diagnostic_round = 1usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--eval-correct" => {}
            "--typo" | "--typo-fixes" => flag_typo = true,
            "--zh-correct" => flag_zh_correct = true,
            "--zh-lm" | "--model-correct" => flag_zh_lm = true,
            "--hotwords" => flag_hotwords = true,
            "--recent-lru" => use_recent_lru = true,
            "--trace" => use_trace = true,
            "--diagnostics" => {
                use_trace = true;
                use_diagnostics = true;
            }
            "--round" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(v) if v > 0 => diagnostic_round = v,
                    _ => {
                        eprintln!("--round needs a positive integer");
                        return 2;
                    }
                }
            }
            "--config" => {
                i += 1;
                match args.get(i) {
                    Some(v) => config_path = Some(PathBuf::from(v)),
                    None => {
                        eprintln!("--config needs a value");
                        return 2;
                    }
                }
            }
            "--zh-lm-dir" => {
                i += 1;
                match args.get(i) {
                    Some(v) => zh_lm_dir = Some(PathBuf::from(v)),
                    None => {
                        eprintln!("--zh-lm-dir needs a value");
                        return 2;
                    }
                }
            }
            "--glossary" => {
                i += 1;
                match args.get(i) {
                    Some(v) => glossary_files.push(PathBuf::from(v)),
                    None => {
                        eprintln!("--glossary needs a value");
                        return 2;
                    }
                }
            }
            other => {
                eprintln!("unknown eval arg: {other}");
                return 2;
            }
        }
        i += 1;
    }

    let mut pack_ids: Vec<String> = Vec::new();
    let mut custom_terms: Vec<String> = Vec::new();
    if let Some(path) = &config_path {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("failed to read config {}: {e}", path.display());
                return 2;
            }
        };
        let settings: crate::settings::Settings = match serde_json::from_str(&text) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("failed to parse config {}: {e}", path.display());
                return 2;
            }
        };
        use_typo = settings.zh_correct;
        use_zh_correct = settings.zh_correct;
        use_zh_lm = settings.zh_lm_correct;
        pack_ids = settings.hotword_packs;
        custom_terms = settings.custom_hotwords;
        use_recent_lru |= settings.recent_hotwords;
        if !pack_ids.is_empty() || !custom_terms.is_empty() {
            use_hotwords = true;
        }
    }
    use_typo |= flag_typo;
    use_zh_correct |= flag_zh_correct;
    use_zh_lm |= flag_zh_lm;
    use_hotwords |= flag_hotwords;

    let glossary = if use_hotwords {
        let mut pack_terms: Vec<String> = Vec::new();
        let mut general_terms: Vec<String> = Vec::new();
        for id in &pack_ids {
            let Some(pack) = crate::hotwords::pack(id) else {
                eprintln!("hotwords: unknown pack id {id}");
                continue;
            };
            match find_hotword_file(pack.file_name) {
                Some(p) => match std::fs::read_to_string(&p) {
                    Ok(t) => {
                        let terms = crate::hotwords::parse_pack_lexicon(pack, &t);
                        match pack.format {
                            crate::hotwords::LexiconFormat::WowTsv => pack_terms.extend(terms),
                            crate::hotwords::LexiconFormat::MemeJson => general_terms.extend(terms),
                        }
                    }
                    Err(e) => eprintln!("failed to read hotword file {}: {e}", p.display()),
                },
                None => eprintln!(
                    "hotwords: pack {id} lexicon {} not downloaded",
                    pack.file_name
                ),
            }
        }
        // `--hotwords` alone (no config packs): load every downloaded lexicon.
        if pack_ids.is_empty() {
            let mut seen_names: std::collections::HashSet<String> = Default::default();
            for dir in hotword_dirs() {
                let Ok(entries) = std::fs::read_dir(&dir) else {
                    continue;
                };
                let mut paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        matches!(p.extension().and_then(|s| s.to_str()), Some("txt" | "json"))
                    })
                    .collect();
                paths.sort();
                for p in paths {
                    let name = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                    if !seen_names.insert(name.clone()) {
                        continue;
                    }
                    match std::fs::read_to_string(&p) {
                        Ok(t) => {
                            let (format, terms) =
                                if let Some(pack) = crate::hotwords::pack_for_file(&name) {
                                    (pack.format, crate::hotwords::parse_pack_lexicon(pack, &t))
                                } else {
                                    let format =
                                        if p.extension().and_then(|s| s.to_str()) == Some("json") {
                                            crate::hotwords::LexiconFormat::MemeJson
                                        } else {
                                            crate::hotwords::LexiconFormat::WowTsv
                                        };
                                    (format, crate::hotwords::parse_lexicon_auto(&t))
                                };
                            match format {
                                crate::hotwords::LexiconFormat::WowTsv => pack_terms.extend(terms),
                                crate::hotwords::LexiconFormat::MemeJson => {
                                    general_terms.extend(terms)
                                }
                            }
                        }
                        Err(e) => eprintln!("failed to read hotword file {}: {e}", p.display()),
                    }
                }
            }
        }
        // Explicit --glossary files are lexicon data too, not user custom
        // hotwords: they must use the same conservative pack-term rules as a
        // downloaded hotword pack.
        for f in &glossary_files {
            match std::fs::read_to_string(f) {
                Ok(t) => {
                    let general = f.extension().and_then(|s| s.to_str()) == Some("json")
                        || t.trim_start().starts_with('{');
                    let target = if general {
                        &mut general_terms
                    } else {
                        &mut pack_terms
                    };
                    let parsed = crate::hotwords::parse_lexicon_auto(&t);
                    if parsed.is_empty() {
                        push_terms(&t, target);
                    } else {
                        target.extend(parsed);
                    }
                }
                Err(e) => {
                    eprintln!("failed to read glossary {}: {e}", f.display());
                    return 2;
                }
            }
        }
        if pack_terms.is_empty() && general_terms.is_empty() && custom_terms.is_empty() {
            eprintln!("--hotwords: no hotword terms found (settings packs/custom, models/hotwords/*.txt/*.json or --glossary)");
            return 2;
        }
        Some(Glossary::new_mixed_with_general(
            pack_terms,
            general_terms,
            custom_terms,
        ))
    } else {
        None
    };

    let mut engine = if use_zh_lm {
        let dir =
            zh_lm_dir.unwrap_or_else(|| crate::state::repo_root().join("models").join("zh-lm"));
        match Engine::load(&dir) {
            Ok(e) => Some(e),
            Err(e) => {
                eprintln!("failed to load zh_lm from {}: {e}", dir.display());
                return 2;
            }
        }
    } else {
        None
    };

    let mut recent_terms = crate::recent::RecentTerms::default();
    let stdin = std::io::stdin();
    let mut stdout = std::io::BufWriter::new(std::io::stdout());
    for (lineno, line) in stdin.lock().lines().enumerate() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("stdin read error: {e}");
                return 1;
            }
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("line {}: bad json: {e}", lineno + 1);
                return 1;
            }
        };
        let id = v.get("id").cloned().unwrap_or(serde_json::Value::Null);
        let input = v
            .get("asr_raw")
            .and_then(|s| s.as_str())
            .unwrap_or_default()
            .to_string();

        let started = std::time::Instant::now();
        let recent = if use_recent_lru {
            recent_terms.snapshot()
        } else {
            Vec::new()
        };
        let candidate_glossary = if use_zh_correct || use_hotwords {
            glossary.as_ref()
        } else {
            None
        };
        let round = v
            .get("round")
            .and_then(|n| n.as_u64())
            .map(|n| n as usize)
            .unwrap_or(diagnostic_round);
        let (text, trace) = if v
            .get("replay_context")
            .and_then(|value| value.as_bool())
            .unwrap_or(false)
        {
            // Eval-only cost replay: run the normal generator and selector on
            // an equal-length context so latency includes candidate generation.
            // Its output is not composed into an experiment result.
            let Some(engine) = engine.as_mut() else {
                eprintln!("replay_context requires --zh-lm or --config with model");
                return 2;
            };
            let source_text = v
                .get("source_text")
                .and_then(|s| s.as_str())
                .unwrap_or(&input);
            let context_text = v
                .get("context_text")
                .and_then(|s| s.as_str())
                .unwrap_or(source_text);
            if source_text.chars().count() != context_text.chars().count() {
                eprintln!("replay_context requires equal-length context_text");
                return 2;
            }
            let trace = match crate::correct::correct_with_model_diagnostics(
                source_text,
                context_text,
                use_typo,
                candidate_glossary,
                &recent,
                Some(engine),
                None,
                round,
            ) {
                Ok(trace) => trace,
                Err(e) => {
                    eprintln!("context replay failed on id {id}: {e}");
                    return 1;
                }
            };
            (trace.corrected_text.clone(), Some(trace))
        } else if let Some(mode_value) = v.get("oracle_mode") {
            let mode = match mode_value.as_str().unwrap_or("candidate_library") {
                "generator" | "generation" => OracleMode::Generator,
                _ => OracleMode::CandidateLibrary,
            };
            let specs: Vec<OracleEditSpec> = match v
                .get("oracle_edits")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
            {
                Ok(specs) => specs.unwrap_or_default(),
                Err(e) => {
                    eprintln!("line {}: bad oracle_edits: {e}", lineno + 1);
                    return 2;
                }
            };
            let edits: Vec<OracleEdit> = specs
                .into_iter()
                .map(|spec| OracleEdit {
                    start: spec.start,
                    end: spec.end,
                    replacement: spec.replacement,
                })
                .collect();
            let source_text = v
                .get("source_text")
                .and_then(|s| s.as_str())
                .unwrap_or(&input);
            let trace = match crate::correct::correct_with_oracle_diagnostics(
                &input,
                source_text,
                use_typo,
                candidate_glossary,
                &recent,
                engine.as_mut(),
                None,
                round,
                mode,
                &edits,
            ) {
                Ok(trace) => trace,
                Err(e) => {
                    eprintln!("oracle correction failed on id {id}: {e}");
                    return 1;
                }
            };
            (trace.corrected_text.clone(), Some(trace))
        } else if let Some(spec_values) = v.get("frozen_candidates") {
            let specs: Vec<CandidateSpec> = match serde_json::from_value(spec_values.clone()) {
                Ok(specs) => specs,
                Err(e) => {
                    eprintln!("line {}: bad frozen_candidates: {e}", lineno + 1);
                    return 2;
                }
            };
            let Some(engine) = engine.as_mut() else {
                eprintln!("frozen_candidates requires --zh-lm or --config with model");
                return 2;
            };
            let source_text = v
                .get("source_text")
                .and_then(|s| s.as_str())
                .unwrap_or(&input);
            let context_text = v
                .get("context_text")
                .and_then(|s| s.as_str())
                .unwrap_or(source_text);
            let candidates: Vec<CorrectionCandidate> = specs
                .iter()
                .filter_map(|spec| build_candidate(spec, source_text))
                .collect();
            let blocked_spans: Vec<(usize, usize)> = v
                .get("blocked_spans")
                .and_then(|value| value.as_array())
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| {
                            let pair = item.as_array()?;
                            Some((
                                pair.first()?.as_u64()? as usize,
                                pair.get(1)?.as_u64()? as usize,
                            ))
                        })
                        .collect()
                })
                .unwrap_or_default();
            let trace = match crate::correct::correct_with_frozen_candidates_diagnostics(
                &input,
                source_text,
                context_text,
                candidates,
                candidate_glossary,
                &recent,
                engine,
                None,
                round,
                &blocked_spans,
            ) {
                Ok(trace) => trace,
                Err(e) => {
                    eprintln!("frozen-context correction failed on id {id}: {e}");
                    return 1;
                }
            };
            (trace.corrected_text.clone(), Some(trace))
        } else if use_trace {
            let trace = if use_diagnostics {
                crate::correct::correct_with_model_diagnostics(
                    &input,
                    &input,
                    use_typo,
                    candidate_glossary,
                    &recent,
                    engine.as_mut(),
                    None,
                    round,
                )
            } else {
                crate::correct::correct_with_model_traced(
                    &input,
                    &input,
                    use_typo,
                    candidate_glossary,
                    &recent,
                    engine.as_mut(),
                    None,
                )
            };
            let trace = match trace {
                Ok(trace) => trace,
                Err(e) => {
                    eprintln!("correction failed on id {id}: {e}");
                    return 1;
                }
            };
            (trace.corrected_text.clone(), Some(trace))
        } else {
            let text = match crate::correct::correct_with_model(
                &input,
                use_typo,
                candidate_glossary,
                &recent,
                engine.as_mut(),
                None,
            ) {
                Ok(text) => text,
                Err(e) => {
                    eprintln!("correction failed on id {id}: {e}");
                    return 1;
                }
            };
            (text, None)
        };
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        if use_recent_lru {
            if let Some(g) = glossary.as_ref() {
                recent_terms.observe_text(g, &input);
            }
        }

        let mut out = serde_json::json!({
            "id": id,
            "input": input,
            "output": text,
            "latency_ms": latency_ms,
        });
        if let Some(trace) = trace {
            out["trace"] = serde_json::to_value(trace).unwrap_or(serde_json::Value::Null);
        }
        if let Err(e) = writeln!(stdout, "{out}") {
            eprintln!("stdout write error: {e}");
            return 1;
        }
    }
    let _ = stdout.flush();
    0
}
