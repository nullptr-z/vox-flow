#!/usr/bin/env python3
"""用项目自己的纠错管线（correct.rs + 本地 RoBERTa zh_lm.rs）评测整句级修正能力。

流程：从 eval.jsonl 取 asr_raw，经 Tauri 二进制的 `--eval-correct` 模式跑一遍
正确的中文后处理，再对比期望结果：
  - expected == A：期望输出 == corrected（该改的改对，不该改的保持）
  - expected == C：期望输出 == asr_raw（坏修正应被避免/不引入）

指标：
  A 档修正准确率 = expected A 且 output == corrected / expected A 总数
  C 档不误改率   = expected C 且 output == asr_raw / expected C 总数
  净退化数       = 上次通过、本次失败的数量（对比 --prev 结果文件）

发布门禁（--gate，完整评测使用）：
  A-fix 修正率 ≥ 95%；A-noop 保留率 ≥ 99%；C 档不误改率 ≥ 99%；
  净退化数 = 0。总体 A 准确率只作参考，不设 100% 目标。

纠错阶段默认全部关闭，按需开启（可任意组合）：
  --typo         词语纠错：内置固定错词表（因该→应该）
  --zh-correct   中文纠错：correct.rs 的术语拼音模糊匹配
  --zh-lm        模型纠错：本地 RoBERTa 掩码语言模型（zh_lm.rs）
  --hotwords     热词启用：加载 models/hotwords/*.txt 与 --glossary 指定词库
  --config [path] 直接按软件设置 settings.json 跑（省略路径时自动找当前用户配置）：
                  zh_correct→词语+中文纠错，zh_lm_correct→模型纠错，
                  hotword_packs/custom_hotwords→热词
  --glossary <file> / --zh-lm-dir <dir>  // 数据/模型路径
  --matrix       跑关键消融配置：无纠错、仅模型、无模型保守回退、模型+词语、完整候选+模型
                 不再枚举 16 个阶段组合；这些组合在新候选架构下没有独立语义

用法：
  cargo build --manifest-path desktop/src-tauri/Cargo.toml
  python3 spaces/eval/run_eval.py --config                 # 按当前设置跑完整评测
  python3 spaces/eval/run_eval.py --quick --config         # 快速迭代：新增案例 + 分层保护样本
  python3 spaces/eval/run_eval.py --config --gate          # 发版前完整门禁
  python3 spaces/eval/run_eval.py --matrix                 # 仅改候选/评分策略时跑组合矩阵
  python3 spaces/eval/run_eval.py --sample 50 --typo --zh-lm
  python3 spaces/eval/run_eval.py --ids 1,3,71

前后鼻音专项（独立评测，不进入发布分母；只收录真正的前后鼻音对比例句）：
  python3 spaces/eval/run_eval.py --eval spaces/eval/nasal_eval.jsonl --config --hotwords \
      --glossary spaces/eval/wow_extra.tsv --glossary spaces/eval/nasal_glossary.tsv

阶段 A（独立挑战集，不进入发布分母）：
  python3 spaces/eval/run_eval.py --challenge --determinism-check --config
  python3 spaces/eval/run_eval.py --challenge --oracle --config
  python3 spaces/eval/run_eval.py --challenge --context-experiment --config
  挑战集说明见 challenge.md；默认报告写入 stage_a_results.json。

相同二进制、模型、配置、词库和输入会复用缓存；缓存只加速评测，不改变结果。
不要加新词库就跑 --matrix；先跑 --quick，提交前按需跑一次完整 --gate。
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent

from eval_metrics import (
    target_for,
    trace_decisions,
    row_needs_review,
    row_auto_correct,
    candidate_texts,
    gold_candidate_recalled,
    candidate_drop_texts,
    gold_candidate_dropped,
    gold_in_lexicon,
    gold_recall_status,
    compact_trace,
    compact_result,
    compute_metrics,
    print_decision_metrics,
    print_edit_metrics,
)
REPO = HERE.parents[1]
DEFAULT_BIN = REPO / "desktop" / "src-tauri" / "target" / "debug" / "vox-flow-desktop"
STAGE_NAMES = (("typo", "词语纠错"), ("zh_correct", "中文纠错"), ("zh_lm", "模型纠错"), ("hotwords", "热词"))
STAGE_FLAGS = {"typo": "--typo", "zh_correct": "--zh-correct", "zh_lm": "--zh-lm", "hotwords": "--hotwords"}


def default_settings_path():
    env = os.environ.get("VOX_FLOW_SETTINGS")
    if env:
        return Path(env)
    app = "com.voxflow.desktop"
    cands = []
    if os.name == "nt":
        cands.append(Path(os.environ.get("APPDATA", "")) / app / "settings.json")
    else:
        cands.append(Path.home() / "Library" / "Application Support" / app / "settings.json")
        cands.append(Path.home() / ".local" / "share" / app / "settings.json")
    for c in cands:
        if c.is_file():
            return c
    return cands[0]


def hotword_dirs():
    """Directories where downloaded hotword lexicons live (repo + app data)."""
    app = "com.voxflow.desktop"
    dirs = [REPO / "models" / "hotwords"]
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            dirs.append(Path(appdata) / app / "models" / "hotwords")
    else:
        home = Path.home()
        dirs.append(home / "Library" / "Application Support" / app / "models" / "hotwords")
        dirs.append(home / ".local" / "share" / app / "models" / "hotwords")
    return dirs


def all_hotword_files():
    """Collect every downloaded hotword lexicon (*.txt and *.json)."""
    seen, out = set(), []
    for d in hotword_dirs():
        if not d.is_dir():
            continue
        for pattern in ("*.txt", "*.json"):
            for p in sorted(d.glob(pattern)):
                key = p.resolve()
                if key in seen:
                    continue
                seen.add(key)
                out.append(p)
    return out


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


PACK_FILES = {"wow": "wow.txt", "meme": "memes.json"}


def parse_lexicon_terms(path):
    """Read the same TSV/JSON term formats accepted by the eval CLI."""
    terms = set()
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return terms
    entries = []
    if text.lstrip().startswith("{"):
        try:
            doc = json.loads(text)
            entries = [entry.get("t", "") for entry in doc.get("entries", [])]
        except (ValueError, AttributeError):
            entries = []
    if not entries:
        entries = []
        for line in text.splitlines():
            parts = line.split("\t")
            entries.append(parts[2] if len(parts) >= 3 else line)
    for term in entries:
        term = str(term).strip()
        if 2 <= len(term) <= 10 and all("一" <= ch <= "鿿" for ch in term):
            terms.add(term)
    return terms


def active_lexicon_terms(enabled, glossary, config_path):
    """Terms available to the candidate generator for this exact eval run."""
    custom = []
    config_hotwords = False
    settings = {}
    if config_path:
        try:
            settings = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            settings = {}
        custom = settings.get("custom_hotwords") or []
        config_hotwords = bool(settings.get("hotword_packs") or custom)
    hotwords_active = bool(enabled.get("hotwords") or config_hotwords)
    if not hotwords_active:
        return set()

    paths = list(glossary or [])
    if enabled.get("hotwords"):
        # run_eval passes every downloaded file explicitly in this mode.
        paths.extend(all_hotword_files())
    elif config_path:
        wanted = {
            PACK_FILES[pack_id]
            for pack_id in (settings.get("hotword_packs") or [])
            if pack_id in PACK_FILES
        }
        for directory in hotword_dirs():
            for name in wanted:
                path = directory / name
                if path.is_file():
                    paths.append(path)
    seen = set()
    terms = set()
    for path in paths:
        key = str(Path(path).resolve())
        if key in seen:
            continue
        seen.add(key)
        terms.update(parse_lexicon_terms(path))
    for term in custom:
        term = str(term).strip()
        if 2 <= len(term) <= 10 and all("一" <= ch <= "鿿" for ch in term):
            terms.add(term)
    return terms


_DIGESTS = {}


def file_digest(path):
    """Stable content hash, memoized per process (binary/model files are large)."""
    key = str(Path(path).resolve())
    if key in _DIGESTS:
        return _DIGESTS[key]
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        value = h.hexdigest()
    except OSError:
        value = "missing"
    _DIGESTS[key] = value
    return value


def config_uses_hotwords(config_path):
    if not config_path:
        return False
    try:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return bool(data.get("hotword_packs")) or bool(data.get("custom_hotwords"))
    except (OSError, ValueError, AttributeError):
        return False


def cache_namespace(bin_path, enabled, config_path, glossary, zh_lm_dir, with_trace=False):
    model_dirs = [Path(zh_lm_dir)] if zh_lm_dir else [
        REPO / "models" / "zh-lm",
        Path.home() / "Library" / "Application Support" / "com.voxflow.desktop" / "models" / "zh-lm",
        Path.home() / ".local" / "share" / "com.voxflow.desktop" / "models" / "zh-lm",
    ]
    model_files = []
    for d in model_dirs:
        for name in ("model_int8.onnx", "vocab.txt"):
            p = d / name
            if p.is_file():
                model_files.append((str(p.resolve()), file_digest(p)))
    uses_hotwords = bool(enabled.get("hotwords")) or config_uses_hotwords(config_path)
    data = {
        "version": 2,
        "bin": file_digest(bin_path),
        "enabled": {k: bool(enabled.get(k)) for k in sorted(enabled)},
        "trace": bool(with_trace),
        "config": file_digest(config_path) if config_path else None,
        "glossary": sorted(
            (str(Path(g).resolve()), file_digest(g)) for g in glossary
        ) if uses_hotwords else [],
        "hotword_files": sorted(
            (str(p.resolve()), file_digest(p)) for p in all_hotword_files()
        ) if uses_hotwords else [],
        "models": sorted(model_files),
    }
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def cache_file(namespace):
    root = os.environ.get("VOX_FLOW_EVAL_CACHE_DIR")
    base = Path(root) if root else Path.home() / ".cache" / "vox-flow" / "eval"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{namespace}.json"


def load_cache(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("entries", {}) if data.get("version") == 1 else {}
    except (OSError, ValueError, AttributeError):
        return {}


def save_cache(path, entries):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(
            json.dumps({"version": 1, "entries": entries}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(path)
    except OSError:
        pass


def run_pipeline(
    bin_path,
    rows,
    enabled,
    config_path=None,
    zh_lm_dir=None,
    glossary=(),
    recent_lru=False,
    use_cache=True,
    with_trace=True,
    diagnostics=False,
    request_fields=None,
):
    """Run the built-in corrector over rows; return (results, stderr).

    A per-input cache avoids re-running the ONNX model when the binary, model,
    configuration and lexicons are unchanged. Stateful recent-name runs bypass
    the cache because their output depends on input order. Trace mode is the
    default so recall and decision metrics do not depend on a second run.
    Diagnostics and per-request experiment fields also bypass the cache: their
    output is not interchangeable with an ordinary cached trace.
    """
    cmd = [str(bin_path), "--eval-correct"]
    for key in STAGE_FLAGS:
        if enabled.get(key):
            cmd.append(STAGE_FLAGS[key])
    if config_path:
        cmd += ["--config", str(config_path)]
    if zh_lm_dir:
        cmd += ["--zh-lm-dir", str(zh_lm_dir)]
    if recent_lru:
        cmd.append("--recent-lru")
    if diagnostics:
        cmd.append("--diagnostics")
    elif with_trace:
        cmd.append("--trace")
    extra_glossary = list(all_hotword_files()) if enabled.get("hotwords") else []
    actual_glossary = []
    seen = set()
    for g in list(glossary) + extra_glossary:
        key = Path(g).resolve()
        if key in seen:
            continue
        seen.add(key)
        actual_glossary.append(g)
        cmd += ["--glossary", str(g)]

    cache_path = None
    entries = {}
    if use_cache and not recent_lru and not diagnostics and not request_fields:
        namespace = cache_namespace(
            bin_path, enabled, config_path, actual_glossary, zh_lm_dir, with_trace
        )
        cache_path = cache_file(namespace)
        entries = load_cache(cache_path)

    outputs = {}
    pending = []
    for r in rows:
        key = hashlib.sha256(r["asr_raw"].encode("utf-8")).hexdigest()
        if key in entries:
            outputs[r["id"]] = entries[key]
        else:
            pending.append((r, key))

    stderr = ""
    if pending:
        payload_lines = []
        for r, _ in pending:
            item = {"id": r["id"], "asr_raw": r["asr_raw"]}
            if request_fields:
                extra = (
                    request_fields(r)
                    if callable(request_fields)
                    else request_fields.get(r["id"], {})
                )
                if extra:
                    item.update(extra)
            payload_lines.append(
                json.dumps(item, ensure_ascii=False) + "\n"
            )
        payload = "".join(payload_lines)
        proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"corrector exited {proc.returncode}: {proc.stderr.strip()}")
        stderr = proc.stderr
        computed = {}
        for line in proc.stdout.splitlines():
            if line.strip():
                o = json.loads(line)
                if with_trace:
                    computed[o["id"]] = {
                        "output": o["output"],
                        "trace": o.get("trace"),
                        "latency_ms": o.get("latency_ms"),
                    }
                else:
                    computed[o["id"]] = o["output"]
        changed = False
        for r, key in pending:
            out = computed.get(
                r["id"],
                {"output": r["asr_raw"], "trace": None} if with_trace else r["asr_raw"],
            )
            outputs[r["id"]] = out
            entries[key] = out
            changed = True
        if cache_path and changed:
            save_cache(cache_path, entries)

    if cache_path:
        stderr = f"[eval-cache] {len(rows) - len(pending)}/{len(rows)} 命中缓存\n" + stderr

    results = []
    for r in rows:
        value = outputs.get(r["id"])
        if with_trace:
            if not isinstance(value, dict):
                value = {"output": value if value is not None else r["asr_raw"], "trace": None}
            out = value["output"]
            trace = value.get("trace")
            latency_ms = value.get("latency_ms")
        else:
            out = value if value is not None else r["asr_raw"]
            trace = None
            latency_ms = None
        results.append(
            {
                **r,
                "output": out,
                "target": target_for(r),
                "pass": out == target_for(r),
                "trace": trace,
                "latency_ms": latency_ms,
            }
        )
    return results, stderr


def matrix_score(m):
    """矩阵筛选/排序口径：净修对数减去 A/C 两档误改数。"""
    return m["a_fix_ok"] - m["a_false_edit"] - m["c_false_edit"]


# 发布门禁：错误类型可控优先于总体准确率。详见
# spaces/context/eval-standard.md。
GATE_MIN_C_RATE = 0.99
GATE_MIN_A_NOOP_RATE = 0.99
GATE_MIN_A_FIX_RATE = 0.95


def gate_checks(m, regress_count=0):
    """Return (name, actual, threshold, passed) for release gates."""
    checks = []
    if m["c_total"]:
        checks.append(
            (
                "C 档不误改率",
                m["c_rate"],
                GATE_MIN_C_RATE,
                m["c_rate"] >= GATE_MIN_C_RATE,
            )
        )
    if m["a_noop_total"]:
        noop_rate = m["a_noop_kept"] / m["a_noop_total"]
        checks.append(
            (
                "A-noop 保留率",
                noop_rate,
                GATE_MIN_A_NOOP_RATE,
                noop_rate >= GATE_MIN_A_NOOP_RATE,
            )
        )
    if m["a_fix_total"]:
        fix_rate = m["a_fix_ok"] / m["a_fix_total"]
        checks.append(
            (
                "A-fix 修正率",
                fix_rate,
                GATE_MIN_A_FIX_RATE,
                fix_rate >= GATE_MIN_A_FIX_RATE,
            )
        )
    checks.append(("净退化数", regress_count, 0, regress_count == 0))
    return checks


def print_gate(checks):
    print("\n=== 发布门禁 ===")
    for name, actual, threshold, passed in checks:
        if name == "净退化数":
            print(f"  {'通过' if passed else '失败'}  {name}: {actual} (要求 {threshold})")
        else:
            print(
                f"  {'通过' if passed else '失败'}  {name}: {actual:.1%}"
                f" (要求 ≥ {threshold:.0%})"
            )
    return all(passed for _, _, _, passed in checks)


def conclude(m, enabled):
    if not any(enabled.values()):
        return "无纠错基线"
    bad = []
    if m["a_false_edit"]:
        bad.append(f"A档误改{m['a_false_edit']}")
    if m["c_false_edit"]:
        bad.append(f"C档误改{m['c_false_edit']}")
    miss = m["a_fix_total"] - m["a_fix_ok"]
    if not bad:
        if miss == 0:
            return "零误改且全部命中，最优"
        if m["a_fix_ok"] == 0:
            return "零误改但未修任何错句，无净收益"
        return f"零误改，净修正{m['a_fix_ok']}/{m['a_fix_total']}，漏修{miss}"
    if m["a_fix_ok"] > 0 and m["a_false_edit"] + m["c_false_edit"] <= 2:
        return f"净修正{m['a_fix_ok']}但" + "/".join(bad) + "，可用但需收敛误改"
    return "/".join(bad) + f"，净修正仅{m['a_fix_ok']}，不建议单独开启"


def stratified_sample(rows, count, seed):
    if count <= 0 or len(rows) <= count:
        return list(rows)
    rng = random.Random(seed)
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    picked = []
    i = 0
    while len(picked) < min(count, len(rows)):
        bucket = by_cat[cats[i % len(cats)]]
        if bucket:
            picked.append(bucket.pop(rng.randrange(len(bucket))))
        i += 1
    return sorted(picked, key=lambda r: r["id"])


def select_quick(rows, prev_rows, per_tier, seed):
    """New/changed cases + all C + a stable A-noop/A-fix sample.

    This is for iteration only. Release gates still require the full eval.
    """
    prev = {r["id"]: r for r in (prev_rows or [])}
    changed = []
    for r in rows:
        old = prev.get(r["id"])
        if old and any(
            old.get(k) != r.get(k)
            for k in ("asr_raw", "corrected", "expected", "category")
        ):
            changed.append(r)
        elif not old and prev:
            changed.append(r)
    a_fix = [r for r in rows if r["expected"] == "A" and r["asr_raw"] != r["corrected"]]
    a_noop = [r for r in rows if r["expected"] == "A" and r["asr_raw"] == r["corrected"]]
    c_rows = [r for r in rows if r["expected"] == "C"]
    b_rows = [r for r in rows if r["expected"] == "B"]
    sampled = stratified_sample(a_fix, per_tier, seed) + stratified_sample(
        a_noop, per_tier, seed + 1
    )
    selected = {r["id"]: r for r in changed + c_rows + b_rows + sampled}
    out = sorted(selected.values(), key=lambda r: r["id"])
    print(
        f"quick: 新增/修改 {len(changed)} + B 档 {len(b_rows)} + C 档 {len(c_rows)} "
        f"+ A-fix/A-noop 各抽样至多 {per_tier}，共 {len(out)} 条"
        f"（基线 {len(prev_rows) if prev_rows else 0} 条；仅用于迭代，不能代替 --gate）"
    )
    return out


def _settings_bool(path, key):
    if path is None:
        return False
    try:
        return bool(json.loads(Path(path).read_text(encoding="utf-8")).get(key))
    except (OSError, ValueError):
        return False


@contextmanager
def snapshot_experiment_config(path):
    """Freeze the settings used by every stage-A subprocess.

    The desktop app can save settings.json while a multi-process experiment is
    running.  Reading the live file for each batch makes the determinism gate
    compare different configurations (and can also change model/hotword stages
    between the baseline and oracle runs).  Always evaluate a private snapshot
    instead, and disable recent-name state in that snapshot only.

    Returns ``(path, recent_state_disabled)``; the caller keeps the original
    path for reporting.
    """
    if path is None:
        yield None, False
        return
    source = Path(path)
    settings = json.loads(source.read_text(encoding="utf-8"))
    state_disabled = bool(settings.get("recent_hotwords"))
    if state_disabled:
        settings["recent_hotwords"] = False
    with tempfile.TemporaryDirectory(prefix="vox-flow-eval-") as tmp:
        target = Path(tmp) / "settings.json"
        target.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        yield target, state_disabled


# Backward-compatible alias for callers that only need the old name.
stateless_experiment_config = snapshot_experiment_config


def print_experiment_report(report):
    det = report.get("determinism", {})
    print("\n=== 阶段 A：确定性双跑 ===")
    print(f"  {'通过' if det.get('passed') else '失败'}  rows={det.get('rows', 0)}")
    for item in det.get("differences", [])[:10]:
        print(f"  id={item.get('id')}: {'; '.join(item.get('diff', [])[:3])}")
    if report.get("baseline_metrics"):
        print_edit_metrics(report["baseline_metrics"])
    coverage = report.get("challenge_coverage")
    if coverage:
        print("\n=== 挑战集覆盖 ===")
        for group, count in coverage.get("groups", {}).items():
            print(f"  {group}: {count}")
        if not coverage.get("complete"):
            print("  缺少分组: " + ", ".join(coverage.get("missing_groups", [])))
    lifecycle_groups = report.get("lifecycle_by_challenge_group") or {}
    if lifecycle_groups:
        print("\n=== 分组生命周期（未修复编辑） ===")
        for group, metrics in lifecycle_groups.items():
            stages = metrics.get("residual_stage_counts") or {}
            parts = [f"{name}={count}" for name, count in stages.items() if count]
            print(
                f"  {group}: rows={metrics.get('rows', 0)} "
                f"residual={metrics.get('residual_count', 0)}"
                + ("；" + "；".join(parts) if parts else "")
            )

    oracle = report.get("oracle")
    if oracle:
        print("\n=== Oracle 归因 ===")
        for name, summary in oracle.items():
            if not summary.get("rows"):
                print(f"  {name}: 无可评测金标编辑")
                continue
            construction = summary.get("construction", {})
            print(
                f"  {name}: 增益 {summary.get('gain_edits', 0)} / "
                f"退化 {summary.get('degradation_edits', 0)}；"
                f"候选库到达 {construction.get('reached_candidate_library', 0)}/"
                f"{construction.get('supported_gold_edits', 0)}；"
                f"构造后仍未修对 {summary.get('constructed_not_fixed', 0)}"
            )

    context = report.get("context")
    if context:
        rerun = context.get("rerun_gate", {})
        print("\n=== 五组上下文实验 ===")
        print(f"  第 2 组原候选重跑: {'通过' if rerun.get('passed') else '失败'}")
        for name, summary in (context.get("groups") or {}).items():
            if not summary.get("rows"):
                print(f"  {name}: 无样本")
                continue
            print(
                f"  {name}: 增益 {summary.get('gain_edits', 0)} / "
                f"退化 {summary.get('degradation_edits', 0)}；"
                f"新增自动 正确 {summary.get('new_auto_correct', 0)} "
                f"错误 {summary.get('new_auto_false', 0)}；"
                f"待确认 {summary.get('needs_review_rows', 0)}；"
                f"B 新增误改 {summary.get('b_new_false_auto', 0)}"
            )
        anchor = context.get("anchor_reliability", {})
        if anchor:
            upper = anchor.get("wilson_95_upper")
            print(
                f"  锚点: n={anchor.get('anchors', 0)} "
                f"errors={anchor.get('errors', 0)} "
                f"95%上界={upper:.1%}" if upper is not None else
                f"  锚点: n={anchor.get('anchors', 0)} errors={anchor.get('errors', 0)}"
            )
        triggered = context.get("groups", {}).get("anchor_context", {})
        if triggered.get("triggered_rows") is not None:
            print(
                f"  触发率: {triggered.get('triggered_rows', 0)}/"
                f"{context.get('groups', {}).get('original_context', {}).get('rows', 0)}"
            )
        latency = context.get("latency", {}).get("anchor_replay", {})
        if latency.get("count"):
            print(
                f"  锚点重放延迟（含候选生成）p50={latency['p50_ms']:.1f}ms "
                f"p95={latency['p95_ms']:.1f}ms"
            )
        frozen_latency = context.get("latency", {}).get("anchor_triggered", {})
        if frozen_latency.get("count"):
            print(
                f"  冻结候选重评分延迟 p50={frozen_latency['p50_ms']:.1f}ms "
                f"p95={frozen_latency['p95_ms']:.1f}ms"
            )

    reasons = report.get("stop_reasons") or []
    diagnosis = report.get("diagnosis")
    if diagnosis:
        print("\n=== 阶段 A 归因 ===")
        print(f"  {diagnosis.get('recommendation')}: {diagnosis.get('message')}")
    print("\n=== 阶段 A 停止条件 ===")
    if not reasons:
        print("  未触发停止条件；仍需人工复核挑战集对齐后再决定阶段 B。")
    for reason in reasons:
        print(f"  {reason.get('code')}: {reason.get('message')}")


def run_experiment_command(args, rows, enabled, config_path):
    from eval_experiments import run_stage_a

    use_oracle = bool(args.oracle)
    use_context = bool(args.context_experiment)
    only_determinism = bool(args.determinism_check)
    if only_determinism and not (use_oracle or use_context):
        use_oracle = False
        use_context = False
    if args.recent_lru:
        raise SystemExit("阶段 A 确定性门禁要求关闭 --recent-lru")

    with snapshot_experiment_config(config_path) as (exp_config, state_disabled):
        if (use_oracle or use_context) and not (
            enabled.get("zh_lm") or _settings_bool(exp_config, "zh_lm_correct")
        ):
            raise SystemExit(
                "oracle/上下文实验需要模型：请加 --zh-lm，或使用启用 zh_lm_correct 的 --config"
            )

        def run_batch(batch_rows, request_fields=None):
            return run_pipeline(
                args.bin,
                batch_rows,
                enabled,
                config_path=exp_config,
                zh_lm_dir=args.zh_lm_dir,
                glossary=args.glossary,
                recent_lru=False,
                use_cache=False,
                with_trace=True,
                diagnostics=True,
                request_fields=request_fields,
            )

        report = run_stage_a(
            run_batch,
            rows,
            run_oracle=use_oracle,
            run_context=use_context,
            challenge_mode=bool(args.challenge),
            coverage_required=args.challenge_source != "synthetic_tts_stt",
        )
    report["meta"] = {
        "dataset": str(args.challenge) if args.challenge else str(args.eval),
        "rows": len(rows),
        "binary": str(args.bin),
        "config": str(config_path) if config_path else None,
        "recent_state_disabled": state_disabled,
        "challenge_mode": bool(args.challenge),
        "challenge_source": args.challenge_source,
    }
    out = args.experiment_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print_experiment_report(report)
    print(f"\n阶段 A 明细已写入 {out}（不覆盖发布 results.json）")
    return 0 if report.get("determinism", {}).get("passed") else 1


def select_rows(rows, args, prev_rows=None):
    if args.quick is not None:
        rows = select_quick(rows, prev_rows, args.quick, args.seed)
    elif args.ids:
        want = {int(x) for x in args.ids.split(",") if x.strip()}
        rows = [r for r in rows if r["id"] in want]
        if not rows:
            raise SystemExit("--ids matched nothing")
    elif args.sample:
        rng = random.Random(args.seed)
        by_cat = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r)
        cats = sorted(by_cat)
        rng.shuffle(cats)
        picked, i = [], 0
        while len(picked) < min(args.sample, len(rows)):
            cat = cats[i % len(cats)]
            if by_cat[cat]:
                picked.append(by_cat[cat].pop(rng.randrange(len(by_cat[cat]))))
            i += 1
        rows = sorted(picked, key=lambda r: r["id"])
        print(f"sampled {len(rows)} rows (seed={args.seed})")
    if args.limit:
        rows = rows[: args.limit]
    return rows


def _disp_width(s):
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def _pad(s, width, right=False):
    gap = max(0, width - _disp_width(s))
    return (" " * gap + s) if right else (s + " " * gap)


def run_matrix(args, rows):
    import concurrent.futures

    keys = [k for k, _ in STAGE_NAMES]

    def evaluate(enabled):
        label = "+".join(name for k, name in STAGE_NAMES if enabled[k]) or "无"
        try:
            results, _ = run_pipeline(
                args.bin,
                rows,
                enabled,
                zh_lm_dir=args.zh_lm_dir,
                glossary=args.glossary,
                recent_lru=getattr(args, "recent_lru", False),
                use_cache=not getattr(args, "no_cache", False),
            )
        except RuntimeError as e:
            print(f"[matrix] {label}: FAILED {e}", file=sys.stderr)
            return None
        m = compute_metrics(results)
        return {
            "enabled": dict(enabled),
            "label": label,
            "metrics": m,
            "concl": conclude(m, enabled),
            "results": results,
            "score": matrix_score(m),
        }

    # 新架构里，词语/中文纠错/热词都只是候选来源，最终由模型选择；无模型时
    # 才走保守回退。只比较有独立语义的消融配置，不再枚举 16 个阶段开关。
    def stages(**on):
        return {k: bool(on.get(k)) for k in keys}

    specs = [
        ("baseline", stages()),
        ("single", stages(zh_lm=True)),
        (
            "combination",
            stages(typo=True, zh_correct=True, hotwords=True),
        ),
        (
            "combination",
            stages(typo=True, zh_lm=True),
        ),
        (
            "combination",
            stages(typo=True, zh_correct=True, zh_lm=True, hotwords=True),
        ),
    ]

    jobs = max(1, getattr(args, "jobs", 1))
    entries = [None] * len(specs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(evaluate, enabled): idx
            for idx, (_, enabled) in enumerate(specs)
        }
        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            entries[idx] = future.result()

    entries = [entry for entry in entries if entry]
    baseline_score = next(
        (entry["score"] for entry in entries if entry["enabled"] == {k: False for k in keys}),
        0,
    )
    run_count = len(entries)
    for entry in entries:
        status = (
            "baseline"
            if entry["enabled"] == {k: False for k in keys}
            else "single"
            if sum(entry["enabled"].values()) == 1
            else "combination"
        )
        gain = entry["score"] - baseline_score
        entry.update(
            gain=gain,
            status=status,
            positive=None if status == "baseline" else gain > 0,
            in_combinations=status == "combination",
            include_in_summary=True,
        )
        if status == "single":
            name = next(name for key, name in STAGE_NAMES if entry["enabled"][key])
            print(f"[单项] {name}: 得分 {entry['score']:+d}，较基线 {gain:+d}")

    headers = ["词", "中", "模", "热", "类型", "改动", "A准确", "净修正", "C不误改", "结论"]
    header_note = (
        "图例：词=词语纠错 中=中文纠错 模=模型纠错 热=热词；ON=开启  --=关闭\n"
        "综合得分=净修正-A误改-C误改；只比较有独立语义的关键消融"
    )
    status_text = {"baseline": "基线", "single": "单项", "combination": "组合"}
    data = []
    for entry in entries:
        enabled, m = entry["enabled"], entry["metrics"]
        data.append(
            [
                "ON" if enabled["typo"] else "--",
                "ON" if enabled["zh_correct"] else "--",
                "ON" if enabled["zh_lm"] else "--",
                "ON" if enabled["hotwords"] else "--",
                status_text[entry["status"]],
                str(m["changed"]),
                f"{m['a_rate']:.1%}" if m["a_rate"] is not None else "n/a",
                f"{m['a_fix_ok']}/{m['a_fix_total']}",
                f"{m['c_rate']:.1%}" if m["c_rate"] is not None else "n/a",
                entry["concl"],
            ]
        )
    widths = [max(_disp_width(h), *(_disp_width(r[i]) for r in data)) for i, h in enumerate(headers)]
    align_right = {5, 6, 7, 8}

    def fmt(row):
        return "  ".join(_pad(c, widths[i], i in align_right) for i, c in enumerate(row))

    print(f"\n=== 关键消融对比（{len(rows)} 条，管线运行 {run_count}/{len(specs)} 次）===")
    print(header_note)
    print(fmt(headers))
    print("-" * _disp_width(fmt(headers)))
    for row in data:
        print(fmt(row))

    # 相同结论归并，方便一眼看出哪些组合效果相同；PASS 单项不进入推荐。
    groups = {}
    for entry, row in zip(entries, data):
        if not entry["include_in_summary"]:
            continue
        key = (row[5], row[6], row[7], row[8], row[9])
        g = groups.setdefault(key, {"m": entry["metrics"], "concl": entry["concl"], "names": []})
        g["names"].append(
            "+".join(h for h, v in zip(headers[:4], row[:4]) if v == "ON") or "全关"
        )
    print("\n=== 效果归并 ===")
    for (changed, arate, fix, crate, concl), g in groups.items():
        names = g["names"]
        print(
            f"改动{changed:<3} A准确{arate:<6} 净修正{fix:<4} C不误改{crate:<6} {concl}  <- {len(names)} 种: {' | '.join(names)}"
        )

    # 按综合得分排序：净修对数 - 误改数（A 档误改 + C 档误改）
    ranked = []
    for g in groups.values():
        m = g["m"]
        false_edits = m["a_false_edit"] + m["c_false_edit"]
        score = matrix_score(m)
        arate = f"{m['a_rate']:.1%}" if m["a_rate"] is not None else "n/a"
        ranked.append((score, m["a_fix_ok"], false_edits, arate, m["changed"], g["names"], g["concl"]))
    ranked.sort(key=lambda x: (-x[0], -x[1], x[2]))
    print("\n=== 建议开启排序（综合得分高→低）===")
    for i, (score, fix_ok, false_edits, arate, changed, names, concl) in enumerate(ranked, 1):
        print(
            f"{i}. 得分 {score:+d}（净修 {fix_ok}，误改 {false_edits}，改动 {changed} 条，A准确 {arate}）：{concl}"
        )
        print(f"   组合：{' | '.join(names)}")

    out = HERE / "matrix_results.json"
    payload = [
        {
            "combo": entry["label"],
            "enabled": entry["enabled"],
            "status": entry["status"],
            "score": entry["score"],
            "gain_vs_baseline": entry["gain"],
            "positive": entry["positive"],
            "in_combinations": entry["in_combinations"],
            "metrics": entry["metrics"],
            "conclusion": entry["concl"],
            "fail_ids": [r["id"] for r in entry["results"] if not r["pass"]],
            "rows": [compact_result(r) for r in entry["results"]],
        }
        for entry in entries
    ]
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写入 {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=HERE / "eval.jsonl")
    ap.add_argument(
        "--challenge",
        nargs="?",
        const=str(HERE / "challenge.jsonl"),
        default=None,
        help="独立人工复核挑战集（默认 spaces/eval/challenge.jsonl）；不进入发布分母",
    )
    ap.add_argument(
        "--challenge-source",
        choices=("real_asr", "synthetic_tts_stt", "all"),
        default="real_asr",
        help="挑战集来源；默认只跑真实 ASR，避免合成样本混入真实安全结论",
    )
    ap.add_argument(
        "--determinism-check",
        action="store_true",
        help="阶段 A：独立进程双跑，比较输出、候选、评分、决策和 trace",
    )
    ap.add_argument(
        "--oracle",
        action="store_true",
        help="阶段 A：候选库 oracle 与生成侧 oracle",
    )
    ap.add_argument(
        "--context-experiment",
        action="store_true",
        help="阶段 A：上下文 oracle 与五组上下文污染实验",
    )
    ap.add_argument(
        "--experiment-out",
        type=Path,
        default=HERE / "stage_a_results.json",
        help="阶段 A 报告输出；永远不覆盖发布 results.json",
    )
    ap.add_argument("--results", type=Path, default=HERE / "results.json")
    ap.add_argument("--prev", type=Path, default=HERE / "results.prev.json")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--zh-lm-dir", help="zh_lm 模型目录（默认走仓库 models/zh-lm）")
    ap.add_argument("--glossary", action="append", default=[], help="热词表文件，可重复")
    ap.add_argument("--typo", action="store_true", help="开启词语纠错：内置固定错词表")
    ap.add_argument("--zh-correct", action="store_true", help="开启中文纠错：correct.rs 术语拼音模糊匹配")
    ap.add_argument("--zh-lm", action="store_true", help="开启模型纠错：本地 RoBERTa 掩码语言模型")
    ap.add_argument("--hotwords", action="store_true", help="开启热词：加载 models/hotwords/*.txt 与 --glossary")
    ap.add_argument(
        "--recent-lru",
        action="store_true",
        help="按输入顺序启用会话内最近专名 LRU（只收集词库精确命中，评测需保持行序）",
    )
    ap.add_argument(
        "--config",
        nargs="?",
        const="",
        default=None,
        help="读取软件 settings.json 按当前设置跑（省略路径自动定位）",
    )
    ap.add_argument(
        "--matrix",
        action="store_true",
        help="跑 5 个关键消融配置（基线、仅模型、保守回退、模型+词语、完整候选+模型）",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="矩阵并行进程数（默认 1；每个组合独立跑完整评测）",
    )
    ap.add_argument("--limit", type=int, help="只跑前 N 条")
    ap.add_argument("--ids", help="只跑指定 id，逗号分隔")
    ap.add_argument("--sample", type=int, help="按分类分层随机抽 N 条")
    ap.add_argument(
        "--quick",
        type=int,
        nargs="?",
        const=40,
        default=None,
        metavar="N",
        help="快速迭代：新增/修改案例 + 全部 C 档 + A-fix/A-noop 各抽 N 条（默认 40）；不能代替门禁",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="忽略评测缓存，强制重跑本次全部案例",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show", type=int, default=30, help="最多打印多少条失败样本")
    ap.add_argument(
        "--trace-out",
        type=Path,
        help="把本次运行的完整候选证据与三态决策写入指定 JSON 文件（默认不写）",
    )
    ap.add_argument(
        "--gate",
        action="store_true",
        help="完整评测发布门禁：A-fix≥95%%、A-noop≥99%%、C不误改≥99%%、净退化=0",
    )
    args = ap.parse_args()

    if not args.bin.exists():
        print(
            f"binary not found: {args.bin}\n"
            "先编译：cargo build --manifest-path desktop/src-tauri/Cargo.toml",
            file=sys.stderr,
        )
        sys.exit(2)

    challenge_mode = args.challenge is not None
    experiment_mode = bool(
        args.determinism_check or args.oracle or args.context_experiment
    )
    if challenge_mode:
        from eval_experiments import load_challenge

        try:
            full_rows = load_challenge(
                args.challenge, source=args.challenge_source
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
            return 2
        # The challenge set has its own denominator and baseline file.
        prev_rows = None
        if args.results == HERE / "results.json":
            args.results = HERE / (
                "challenge_results.json"
                if args.challenge_source == "real_asr"
                else f"challenge_results_{args.challenge_source}.json"
            )
        if (
            args.experiment_out == HERE / "stage_a_results.json"
            and args.challenge_source != "real_asr"
        ):
            args.experiment_out = (
                HERE / f"stage_a_results_{args.challenge_source}.json"
            )
    else:
        full_rows = load_jsonl(args.eval)
        prev_rows = None
        if args.prev.exists():
            prev_rows = json.loads(args.prev.read_text(encoding="utf-8"))
    rows = select_rows(full_rows, args, prev_rows)

    if args.matrix:
        if challenge_mode or experiment_mode:
            print("--matrix 不能与挑战集或阶段 A 实验混用", file=sys.stderr)
            return 2
        run_matrix(args, rows)
        return 0

    enabled = {"typo": args.typo, "zh_correct": args.zh_correct, "zh_lm": args.zh_lm, "hotwords": args.hotwords}
    config_path = None
    if args.config is not None:
        config_path = default_settings_path() if args.config == "" else Path(args.config).expanduser()
        if not config_path.is_file():
            print(f"settings not found: {config_path}", file=sys.stderr)
            sys.exit(2)

    if experiment_mode:
        if args.gate:
            print("阶段 A 实验不运行发布门禁，也不写发布 results.json", file=sys.stderr)
            return 2
        return run_experiment_command(args, rows, enabled, config_path)

    try:
        results, stderr = run_pipeline(
            args.bin,
            rows,
            enabled,
            config_path=config_path,
            zh_lm_dir=args.zh_lm_dir,
            glossary=args.glossary,
            recent_lru=args.recent_lru,
            use_cache=not args.no_cache,
        )
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)
    if stderr.strip():
        print(stderr.strip(), file=sys.stderr)

    # 子集跑时保留上次未覆盖的其他条目；不要拿子集结果覆盖完整基线。
    merged = sorted(results, key=lambda r: r["id"])
    if args.trace_out:
        args.trace_out.write_text(
            json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"完整候选证据已写入 {args.trace_out}")
    if len(results) == len(full_rows):
        saved = [compact_result(r) for r in merged]
        args.results.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print("子集结果未写入 results.json（避免覆盖完整基线）；需要时用 --results 指定文件")

    lexicon_terms = active_lexicon_terms(enabled, args.glossary, config_path)
    m = compute_metrics(results, lexicon_terms)
    stages = [name for k, name in STAGE_NAMES if enabled[k]]
    if config_path is not None:
        print(f"config={config_path} stages=按软件设置" + (f" + {','.join(stages)}" if stages else ""))
    else:
        print(f"rows={len(results)} bin={args.bin} stages={','.join(stages) if stages else '无(全部关闭)'}")
    print(f"A 档修正准确率: {m['a_ok']}/{m['a_total']} = {m['a_rate']:.1%}" if m["a_rate"] is not None else "A 档: n/a")
    print(f"  其中 asr_raw != corrected 的净修正: {m['a_fix_ok']}/{m['a_fix_total']}；A 档误改: {m['a_false_edit']}")
    print(f"C 档不误改率:   {m['c_ok']}/{m['c_total']} = {m['c_rate']:.1%}" if m["c_rate"] is not None else "C 档: n/a")
    print(f"发生改动的条数: {m['changed']}/{len(results)}")
    print_decision_metrics(m, show_ids=bool(args.show))

    regress = []
    if prev_rows:
        prev = {r["id"]: r for r in prev_rows}
        regress = [r["id"] for r in results if r["id"] in prev and prev[r["id"]].get("pass") and not r["pass"]]
        improved = [r["id"] for r in results if r["id"] in prev and not prev[r["id"]].get("pass") and r["pass"]]
        print(f"净退化数(上次过、本次挂): {len(regress)} {regress}")
        print(f"净改善数: {len(improved)} {improved}")

    gate_ok = True
    if args.gate:
        if args.quick is not None:
            print(
                "门禁失败：--quick 只用于迭代，不能配合 --gate",
                file=sys.stderr,
            )
            gate_ok = False
        if len(results) != len(full_rows):
            print(
                f"门禁失败：当前仅运行 {len(results)}/{len(full_rows)} 条，子集结果不能替代完整评测",
                file=sys.stderr,
            )
            gate_ok = False
        if not prev_rows:
            print(f"门禁失败：缺少比较基线 {args.prev}", file=sys.stderr)
            gate_ok = False
        gate_ok = print_gate(gate_checks(m, len(regress))) and gate_ok
        if not gate_ok:
            print("门禁未通过，不接受本次结果", file=sys.stderr)

    fails = [r for r in results if not r["pass"]]
    if fails and args.show:
        print(f"\n未命中样本（共 {len(fails)} 条，最多显示 {args.show} 条）:")
        for r in fails[: args.show]:
            print(f"  #{r['id']} [{r.get('category', '')}] exp={r.get('expected', '')}")
            print(f"    raw:    {r['asr_raw']}")
            print(f"    output: {r['output']}")
            print(f"    target: {r['target']}")
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
