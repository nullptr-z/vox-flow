#!/usr/bin/env python3
"""Validation and coverage for the independent human-reviewed challenge set."""

import json
from pathlib import Path

from experiment_errors import ExperimentError


CHALLENGE_GROUPS = {
    "multi_error_long": "多错误、长距离上下文互相干扰",
    "few_error_fixed": "错误较少且第一轮已经修对",
    "clean_long": "完全正确的长句",
    "proper_hotword_ambiguous": "专名、热词或 B 档歧义",
}


def validate_challenge_rows(rows):
    """Validate human-reviewed rows; return all problems instead of raising."""
    ids = set()
    problems = []
    for index, row in enumerate(rows, 1):
        row_id = row.get("id")
        if row_id in ids:
            problems.append(f"line {index}: duplicate id {row_id!r}")
        ids.add(row_id)
        if not isinstance(row.get("asr_raw"), str) or not row.get("asr_raw"):
            problems.append(f"line {index}: asr_raw is required")
        if row.get("expected") not in {"A", "B", "C"}:
            problems.append(f"line {index}: expected must be A/B/C")
        if row.get("review_status") != "reviewed":
            problems.append(f"line {index}: review_status must be 'reviewed'")
        if not row.get("reviewed_by"):
            problems.append(f"line {index}: reviewed_by is required")
        if not row.get("reviewed_at"):
            problems.append(f"line {index}: reviewed_at is required")
        if row.get("challenge_group") not in CHALLENGE_GROUPS:
            problems.append(
                f"line {index}: challenge_group must be one of "
                + "/".join(CHALLENGE_GROUPS)
            )
        if row.get("expected") == "A" and not isinstance(row.get("corrected"), str):
            problems.append(f"line {index}: A-tier corrected gold is required")
        if row.get("expected") == "B" and not row.get("ambiguity_note"):
            problems.append(f"line {index}: B-tier ambiguity_note is required")
        if row.get("expected") == "C" and row.get("challenge_group") == "clean_long":
            corrected = row.get("corrected")
            if corrected is None:
                corrected = row.get("asr_raw", "")
                row["corrected"] = corrected
            if corrected != row.get("asr_raw"):
                problems.append(
                    f"line {index}: clean_long corrected gold must equal asr_raw"
                )
        row.setdefault("corrected", row.get("asr_raw", ""))
    return problems


def challenge_coverage(rows):
    counts = {group: 0 for group in CHALLENGE_GROUPS}
    for row in rows:
        group = row.get("challenge_group")
        if group in counts:
            counts[group] += 1
    missing = [group for group, count in counts.items() if count == 0]
    return {
        "rows": len(rows),
        "groups": counts,
        "missing_groups": missing,
        "complete": not missing,
    }


def load_challenge(path):
    """Load the independent, human-reviewed challenge set.

    Unreviewed drafts are rejected as a group rather than silently mixed into a
    metric denominator.  The file may be empty while real before/after records
    are still being collected.
    """
    path = Path(path)
    if not path.is_file():
        raise ExperimentError(f"challenge set not found: {path}")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ExperimentError(
            f"挑战集为空：{path}。请先录入并人工复核真实 before/after 样本。"
        )
    problems = validate_challenge_rows(rows)
    if problems:
        raise ExperimentError("挑战集校验失败：\n" + "\n".join(problems[:30]))
    return rows