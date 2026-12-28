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
  --matrix       跑全关基线、4 个单项和全部组合；组合可能产生单项没有的协同收益
                 （例如热词保护正确名词后，模型才能安全修正其他同音字）

用法：
  cargo build --manifest-path desktop/src-tauri/Cargo.toml
  python3 spaces/eval/run_eval.py --matrix
  python3 spaces/eval/run_eval.py --config
  python3 spaces/eval/run_eval.py --sample 50 --typo --zh-lm
  python3 spaces/eval/run_eval.py --ids 1,3,71
"""
import argparse
import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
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
    """Collect every downloaded hotword lexicon (*.txt) from all hotword dirs."""
    seen, out = set(), []
    for d in hotword_dirs():
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.txt")):
            key = p.resolve()
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
    return out


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def target_for(r):
    return r["corrected"] if r["expected"] == "A" else r["asr_raw"]


def run_pipeline(bin_path, rows, enabled, config_path=None, zh_lm_dir=None, glossary=(), recent_lru=False):
    """Run the built-in corrector over rows; return (results, stderr)."""
    cmd = [str(bin_path), "--eval-correct"]
    for key in STAGE_FLAGS:
        if enabled.get(key):
            cmd.append(STAGE_FLAGS[key])
    if config_path:
        cmd += ["--config", str(config_path)]
    if zh_lm_dir:
        cmd += ["--zh-lm-dir", zh_lm_dir]
    if recent_lru:
        cmd.append("--recent-lru")
    # 开启热词后由脚本加载全部热词库（所有候选目录下的 *.txt）并显式传给程序
    extra_glossary = list(all_hotword_files()) if enabled.get("hotwords") else []
    seen = set()
    for g in list(glossary) + extra_glossary:
        key = Path(g).resolve()
        if key in seen:
            continue
        seen.add(key)
        cmd += ["--glossary", str(g)]

    payload = "".join(
        json.dumps({"id": r["id"], "asr_raw": r["asr_raw"]}, ensure_ascii=False) + "\n" for r in rows
    )
    proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"corrector exited {proc.returncode}: {proc.stderr.strip()}")

    outputs = {}
    for line in proc.stdout.splitlines():
        if line.strip():
            o = json.loads(line)
            outputs[o["id"]] = o["output"]

    results = []
    for r in rows:
        out = outputs.get(r["id"], r["asr_raw"])
        results.append({**r, "output": out, "target": target_for(r), "pass": out == target_for(r)})
    return results, proc.stderr


def compute_metrics(rows):
    exp_a = [r for r in rows if r["expected"] == "A"]
    exp_c = [r for r in rows if r["expected"] == "C"]
    a_ok = sum(1 for r in exp_a if r["output"] == r["corrected"])
    c_ok = sum(1 for r in exp_c if r["output"] == r["asr_raw"])
    a_fixed = [r for r in exp_a if r["asr_raw"] != r["corrected"]]
    a_fix_ok = sum(1 for r in a_fixed if r["output"] == r["corrected"])
    a_noop = [r for r in exp_a if r["asr_raw"] == r["corrected"]]
    a_false_edit = sum(1 for r in a_noop if r["output"] != r["corrected"])
    c_false_edit = len(exp_c) - c_ok
    return {
        "a_ok": a_ok,
        "a_total": len(exp_a),
        "a_rate": a_ok / len(exp_a) if exp_a else None,
        "a_fix_ok": a_fix_ok,
        "a_fix_total": len(a_fixed),
        "a_false_edit": a_false_edit,
        "a_noop_total": len(a_noop),
        "a_noop_kept": len(a_noop) - a_false_edit,
        "c_ok": c_ok,
        "c_total": len(exp_c),
        "c_rate": c_ok / len(exp_c) if exp_c else None,
        "c_false_edit": c_false_edit,
        "changed": sum(1 for r in rows if r["output"] != r["asr_raw"]),
    }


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


def select_rows(rows, args):
    if args.ids:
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

    # 单项得分只作参考，不拿它筛掉组合：热词单独可能没有净收益，模型单独
    # 甚至可能误改，但“热词保护 + 模型”可能是最优组合。四种开关全部枚举。
    specs = [("baseline", {k: False for k in keys})]
    specs += [("single", {k: k == key for k in keys}) for key, _ in STAGE_NAMES]
    for size in range(2, len(keys) + 1):
        for subset in itertools.combinations(keys, size):
            specs.append(("combination", {k: k in subset for k in keys}))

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
        "综合得分=净修正-A误改-C误改；全部组合均参与评估，避免漏掉组合协同"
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

    total = 1 << len(keys)
    print(f"\n=== 全组合对比（{len(rows)} 条，管线运行 {run_count}/{total} 次）===")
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
            "rows": entry["results"],
        }
        for entry in entries
    ]
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写入 {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=HERE / "eval.jsonl")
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
        help="跑全关基线、4 个单项和全部组合，检查组合协同",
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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show", type=int, default=30, help="最多打印多少条失败样本")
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

    full_rows = load_jsonl(args.eval)
    rows = select_rows(full_rows, args)

    if args.matrix:
        run_matrix(args, rows)
        return 0

    enabled = {"typo": args.typo, "zh_correct": args.zh_correct, "zh_lm": args.zh_lm, "hotwords": args.hotwords}
    config_path = None
    if args.config is not None:
        config_path = default_settings_path() if args.config == "" else Path(args.config).expanduser()
        if not config_path.is_file():
            print(f"settings not found: {config_path}", file=sys.stderr)
            sys.exit(2)

    try:
        results, stderr = run_pipeline(
            args.bin,
            rows,
            enabled,
            config_path=config_path,
            zh_lm_dir=args.zh_lm_dir,
            glossary=args.glossary,
            recent_lru=args.recent_lru,
        )
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)
    if stderr.strip():
        print(stderr.strip(), file=sys.stderr)

    prev_rows = None
    if args.prev.exists():
        prev_rows = json.loads(args.prev.read_text(encoding="utf-8"))

    # 子集跑时保留上次未覆盖的其他条目
    if args.results.exists():
        old = {r["id"]: r for r in json.loads(args.results.read_text(encoding="utf-8"))}
    else:
        old = {}
    ran = {r["id"] for r in results}
    merged = results + [r for i, r in old.items() if i not in ran]
    merged.sort(key=lambda r: r["id"])
    args.results.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    m = compute_metrics(results)
    stages = [name for k, name in STAGE_NAMES if enabled[k]]
    if config_path is not None:
        print(f"config={config_path} stages=按软件设置" + (f" + {','.join(stages)}" if stages else ""))
    else:
        print(f"rows={len(results)} bin={args.bin} stages={','.join(stages) if stages else '无(全部关闭)'}")
    print(f"A 档修正准确率: {m['a_ok']}/{m['a_total']} = {m['a_rate']:.1%}" if m["a_rate"] is not None else "A 档: n/a")
    print(f"  其中 asr_raw != corrected 的净修正: {m['a_fix_ok']}/{m['a_fix_total']}；A 档误改: {m['a_false_edit']}")
    print(f"C 档不误改率:   {m['c_ok']}/{m['c_total']} = {m['c_rate']:.1%}" if m["c_rate"] is not None else "C 档: n/a")
    print(f"发生改动的条数: {m['changed']}/{len(results)}")

    regress = []
    if prev_rows:
        prev = {r["id"]: r for r in prev_rows}
        regress = [r["id"] for r in results if r["id"] in prev and prev[r["id"]].get("pass") and not r["pass"]]
        improved = [r["id"] for r in results if r["id"] in prev and not prev[r["id"]].get("pass") and r["pass"]]
        print(f"净退化数(上次过、本次挂): {len(regress)} {regress}")
        print(f"净改善数: {len(improved)} {improved}")

    gate_ok = True
    if args.gate:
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
            print(f"  #{r['id']} [{r['category']}] exp={r['expected']}")
            print(f"    raw:    {r['asr_raw']}")
            print(f"    output: {r['output']}")
            print(f"    target: {r['target']}")
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
