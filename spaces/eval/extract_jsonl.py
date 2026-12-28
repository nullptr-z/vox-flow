#!/usr/bin/env python3
"""从 spaces/整句级.md 提取评测表格 → eval.jsonl

只处理 `## N. 分类名` 下形如 `| # | 原始转写 | 修正后 | 期望 |` 的表格行，
忽略说明文字、字段示例和 LLM prompt 模板。
"""
import argparse
import json
import re
from pathlib import Path

HEADER_RE = re.compile(r"^##\s+\d+\.\s*(.+?)(?:（.*）)?\s*$")
SEP_RE = re.compile(r"^\|[\s\-:|]+\|$")


def parse(md_path: Path):
    category = None
    items = []
    for raw in md_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        m = HEADER_RE.match(line)
        if m:
            category = m.group(1).strip()
            continue
        if line.startswith("## "):
            category = None  # 非编号小节（如字段说明/LLM 模板）不看
            continue
        if category and line.startswith("|") and not SEP_RE.match(line):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) != 4 or not cells[0].isdigit():
                continue  # 表头行或非数据行
            items.append(
                {
                    "id": int(cells[0]),
                    "category": category,
                    "asr_raw": cells[1],
                    "corrected": cells[2],
                    "expected": cells[3],
                }
            )
    return items


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path, default=here.parent / "整句级.md")
    ap.add_argument("--out", type=Path, default=here / "eval.jsonl")
    args = ap.parse_args()

    items = parse(args.md)
    with args.out.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    by_expected = {}
    by_cat = {}
    for it in items:
        by_expected[it["expected"]] = by_expected.get(it["expected"], 0) + 1
        by_cat[it["category"]] = by_cat.get(it["category"], 0) + 1
    ids = [it["id"] for it in items]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    print(f"wrote {len(items)} rows -> {args.out}")
    print(f"expected: {by_expected}")
    print(f"categories: {by_cat}")
    if dup:
        print(f"WARNING duplicate ids: {dup}")


if __name__ == "__main__":
    main()
