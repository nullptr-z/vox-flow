#!/usr/bin/env python3
"""Collect real correction logs into a review worksheet, then promote them.

The log's ``after`` value is only the first-round automatic output.  It is
stored as ``first_round_output`` and is never copied into the gold ``corrected``
field.  A human must fill the review fields before ``promote`` will write the
independent challenge set.
"""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from edit_alignment import align_texts
from eval_experiments import CHALLENGE_GROUPS, validate_challenge_rows


LOG_PATTERN = re.compile(
    r"^(?P<ts>\d+(?:\.\d+)?)\s+"
    r"(?P<kind>zh correction|zh-lm correction|correction)"
    r"(?:\s+\([^)]*\))?:\s+(?P<before>.*?)\s+->\s+(?P<after>.*)$"
)


def _iso_timestamp(raw):
    try:
        return datetime.fromtimestamp(float(raw), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def collect_log_pairs(path):
    """Return unique real before/after pairs, preserving all source lines."""
    path = Path(path)
    grouped = {}
    order = []
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        match = LOG_PATTERN.match(line)
        if not match:
            continue
        before = match.group("before")
        after = match.group("after")
        if not before or before == after:
            continue
        key = (before, after)
        if key not in grouped:
            grouped[key] = {
                "id": f"log-{line_no}",
                "asr_raw": before,
                "first_round_output": after,
                "review_status": "pending",
                "expected": None,
                "corrected": None,
                "challenge_group": None,
                "reviewed_by": None,
                "reviewed_at": None,
                "ambiguity_note": None,
                "before_after_note": "",
                "source": {
                    "kind": "voxflow.log",
                    "occurrences": [],
                },
                "hints": {},
            }
            order.append(key)
        item = grouped[key]
        item["source"]["occurrences"].append(
            {
                "line": line_no,
                "timestamp": _iso_timestamp(match.group("ts")),
                "correction_kind": match.group("kind"),
            }
        )
        alignment = align_texts(before, after)
        item["hints"] = {
            "character_count": len(before),
            "first_round_edit_count": len(alignment.edits),
            "first_round_alignment_ambiguous": alignment.ambiguous,
        }
    return [grouped[key] for key in order]


def write_review_worksheet(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def promote_reviewed(review_path, output_path):
    """Write only reviewed rows; reject drafts and incomplete gold fields."""
    review_path = Path(review_path)
    rows = [
        json.loads(line)
        for line in review_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reviewed = [row for row in rows if row.get("review_status") == "reviewed"]
    problems = validate_challenge_rows(reviewed)
    if problems:
        raise ValueError("挑战集校验失败：\n" + "\n".join(problems[:30]))
    if not reviewed:
        raise ValueError("没有 review_status=reviewed 的样本，未写入挑战集。")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in reviewed:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
    return {
        "reviewed": len(reviewed),
        "pending": len(rows) - len(reviewed),
        "output": str(output_path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="从真实日志生成待复核工作表")
    collect.add_argument("--log", type=Path, required=True)
    collect.add_argument("--out", type=Path, required=True)

    promote = sub.add_parser("promote", help="只把人工复核通过的样本写入挑战集")
    promote.add_argument("--review", type=Path, required=True)
    promote.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "collect":
            rows = collect_log_pairs(args.log)
            write_review_worksheet(rows, args.out)
            print(
                f"已提取 {len(rows)} 条真实 before/after 到 {args.out}；"
                "全部为待人工复核，未写入 challenge.jsonl。"
            )
            print("可复核分组: " + ", ".join(CHALLENGE_GROUPS))
        else:
            result = promote_reviewed(args.review, args.out)
            print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())