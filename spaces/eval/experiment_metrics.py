#!/usr/bin/env python3
"""Metrics for stage-A second-round correction experiments.

All transfer, anchor, and false-edit measurements are span-based.  They are
kept separate from the 806-row release gate and from the legacy whole-sentence
recall metric.
"""

import json
import math
from collections import Counter

from edit_alignment import align_texts, apply_edit_dicts
from edit_metrics import (
    attribute_row,
    gold_alignment,
    observed_edits,
)
from eval_metrics import compute_metrics


ANCHOR_KINDS = {"strict", "custom"}
SCORING_STAGES = {
    "score_rejected",
    "overlap_lost",
    "selected_demoted_review",
    "auto_correct",
}


def _key(edit):
    if hasattr(edit, "key"):
        return edit.key()
    return (
        int(edit["source_start"]),
        int(edit["source_end"]),
        edit.get("gold_text", ""),
        edit.get("type", ""),
    )


def _edit_dict(edit):
    return edit.to_dict() if hasattr(edit, "to_dict") else dict(edit)


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _trace_fingerprint(row, rerun=False):
    trace = row.get("trace") or {}
    view = {
        key: value
        for key, value in trace.items()
        if key not in {"context_text", "latency_ms"}
    }
    if rerun:
        # Frozen-candidate reruns intentionally skip generation.  Compare the
        # candidate library and all post-generation decisions, not generation
        # events that cannot exist on that path.
        view.pop("recall_drops", None)
        view["lifecycle"] = [
            event
            for event in view.get("lifecycle", [])
            if event.get("stage") in SCORING_STAGES
        ]
    return {"output": row.get("output"), "trace": view}


def _first_diff(left, right, path="", out=None):
    out = [] if out is None else out
    if len(out) >= 20:
        return out
    if type(left) is not type(right):
        out.append(f"{path}: type {type(left).__name__} != {type(right).__name__}")
        return out
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                out.append(f"{path}.{key}: missing on one side")
            else:
                _first_diff(left[key], right[key], f"{path}.{key}", out)
            if len(out) >= 20:
                break
    elif isinstance(left, list):
        if len(left) != len(right):
            out.append(f"{path}: length {len(left)} != {len(right)}")
        for index, (a_item, b_item) in enumerate(zip(left, right)):
            _first_diff(a_item, b_item, f"{path}[{index}]", out)
            if len(out) >= 20:
                break
    elif left != right:
        out.append(f"{path}: {left!r} != {right!r}")
    return out


def compare_runs(first, second, *, rerun=False):
    """Compare independent runs, including candidate order and trace."""
    first_by_id = {row.get("id"): row for row in first}
    second_by_id = {row.get("id"): row for row in second}
    differences = []
    if [row.get("id") for row in first] != [row.get("id") for row in second]:
        differences.append({"id": None, "diff": ["row ids or order differ"]})
    for row_id in sorted(set(first_by_id) | set(second_by_id), key=str):
        left, right = first_by_id.get(row_id), second_by_id.get(row_id)
        if left is None or right is None:
            differences.append({"id": row_id, "diff": ["row missing on one side"]})
            continue
        a_fp = _trace_fingerprint(left, rerun=rerun)
        b_fp = _trace_fingerprint(right, rerun=rerun)
        if canonical(a_fp) != canonical(b_fp):
            differences.append(
                {"id": row_id, "diff": _first_diff(a_fp, b_fp) or ["trace differs"]}
            )
    return {
        "passed": not differences,
        "rows": len(first),
        "differences": differences[:50],
    }


def _apply_inside(source, start, end, edits):
    """Apply edits fully inside a source span; reject boundary-crossing edits."""
    local = []
    for edit in edits:
        s, e = int(edit.source_start), int(edit.source_end)
        inside = s >= start and e <= end and not (s == e == end)
        overlaps = (s < end and e > start) or (s == e and start < s < end)
        if inside:
            item = _edit_dict(edit)
            item["source_start"] = s - start
            item["source_end"] = e - start
            local.append(item)
        elif overlaps:
            return None
    try:
        return apply_edit_dicts(source[start:end], local)
    except ValueError:
        return None


def expected_local_text(row, start, end):
    """Gold text for a source span, or None when the alignment is ambiguous."""
    source = (row.get("trace") or {}).get("source_text")
    if source is None:
        source = row.get("asr_raw", "")
    if not (0 <= start <= end <= len(source)):
        return None
    if row.get("expected") != "A":
        # B has no unique gold and C requires the input to remain unchanged.
        return source[start:end]
    alignment = gold_alignment(row)
    if alignment is None:
        return None
    return _apply_inside(
        source, start, end, [edit for edit in alignment.edits if edit.in_scope]
    )


def observed_local_text(row, start, end):
    source = (row.get("trace") or {}).get("source_text")
    if source is None:
        source = row.get("asr_raw", "")
    if not (0 <= start <= end <= len(source)):
        return None
    alignment = align_texts(source, row.get("output", ""))
    return _apply_inside(
        source, start, end, [edit for edit in alignment.edits if edit.in_scope]
    )


def span_correct(row, start, end):
    expected = expected_local_text(row, start, end)
    if expected is None:
        return None
    return observed_local_text(row, start, end) == expected


def _selected_candidate(group):
    selected = group.get("selected")
    if selected is None:
        return None
    for candidate in group.get("candidates") or []:
        if candidate.get("selected") or candidate.get("text") == selected:
            return candidate
    return None


def auto_records(row):
    out = []
    for group in (row.get("trace") or {}).get("groups") or []:
        if group.get("decision") != "auto_correct":
            continue
        candidate = _selected_candidate(group)
        if not candidate:
            continue
        out.append(
            {
                "start": group.get("start"),
                "end": group.get("end"),
                "replacement": group.get("selected"),
                "candidate": candidate,
            }
        )
    return out


def anchor_records(row):
    """Conservative first-round anchors; never inferred from model quality."""
    trace = row.get("trace") or {}
    source = trace.get("source_text", "")
    review_spans = [
        (item.get("start"), item.get("end"))
        for item in trace.get("decisions") or []
        if item.get("decision") == "needs_review"
    ]
    anchors = []
    for record in auto_records(row):
        start, end = record["start"], record["end"]
        candidate = record["candidate"]
        replacement = record["replacement"]
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if not (0 <= start < end <= len(source)):
            continue
        if len(replacement) != end - start:
            continue
        source_name = candidate.get("source", "")
        kind = candidate.get("kind")
        allowed = source_name == "exact_typo" or (
            source_name in {"hotword", "glossary"}
            and candidate.get("exact_pinyin") is True
            and kind in ANCHOR_KINDS
            and not candidate.get("general_vocabulary", False)
        )
        if not allowed:
            continue
        if any(
            isinstance(rs, int)
            and isinstance(re, int)
            and start < re
            and end > rs
            for rs, re in review_spans
        ):
            continue
        correct = span_correct(row, start, end)
        anchors.append(
            {
                **record,
                "source": source_name,
                "kind": kind,
                "original": source[start:end],
                "correct": correct,
                "reason": "exact_typo" if source_name == "exact_typo" else "lexicon_exact_homophone",
            }
        )
    return anchors


def residual_records(row):
    """Needs-review spans plus keep-original spans that still have candidates."""
    residual = []
    for group in (row.get("trace") or {}).get("groups") or []:
        decision = group.get("decision")
        candidates = group.get("candidates") or []
        if decision == "needs_review":
            reason = "needs_review"
        elif decision == "keep_original" and candidates:
            reason = "keep_original_with_candidates"
        else:
            continue
        residual.append(
            {
                "start": group.get("start"),
                "end": group.get("end"),
                "reason": reason,
            }
        )
    return residual


def _row_edit_state(row):
    attribution = attribute_row(row)
    gold = {
        _key(item["edit"]): item
        for item in attribution["gold_edits"]
        if item.get("in_scope", True) and not item.get("alignment_review")
    }
    observed = {
        _key(item): item
        for item in observed_edits(row)
        if item.in_scope
    }
    gold_keys = set(gold)
    fixed = {
        _key(item["edit"])
        for item in attribution["gold_edits"]
        if item.get("in_scope", True)
        and not item.get("alignment_review")
        and item.get("fixed")
    }
    return {
        "attribution": attribution,
        "gold": gold,
        "observed": observed,
        "fixed": fixed,
        "false": set(observed) - gold_keys,
        "review": any(
            item.get("decision") == "needs_review"
            for item in (row.get("trace") or {}).get("decisions") or []
        ),
    }


def _row_by_id(rows):
    return {row.get("id"): row for row in rows}


def compare_outcomes(baseline, experiment, label):
    """Cross-round gains, false automatic edits, review burden, and sentences."""
    base_rows, exp_rows = _row_by_id(baseline), _row_by_id(experiment)
    gains, degradations, new_auto = [], [], []
    auto_total = auto_correct = 0
    b_false_auto = b_new_false_auto = 0
    review_rows = 0
    base_review_rows = 0
    sentence_correct = sentence_total = 0
    for row_id, exp in exp_rows.items():
        base = base_rows.get(row_id)
        if base is None:
            continue
        exp_state = _row_edit_state(exp)
        base_state = _row_edit_state(base)
        for key in sorted(exp_state["fixed"] - base_state["fixed"], key=str):
            gains.append({"id": row_id, "edit": exp_state["gold"][key]["edit"]})
        for key in sorted(base_state["fixed"] - exp_state["fixed"], key=str):
            degradations.append({"id": row_id, "edit": base_state["gold"][key]["edit"]})
        for key in sorted(set(exp_state["observed"]) - set(base_state["observed"]), key=str):
            new_auto.append(
                {
                    "id": row_id,
                    "edit": _edit_dict(exp_state["observed"][key]),
                    "correct": key in exp_state["gold"],
                }
            )
        auto_total += len(exp_state["observed"])
        auto_correct += len(exp_state["observed"]) - len(exp_state["false"])
        review_rows += int(exp_state["review"])
        base_review_rows += int(base_state["review"])
        if exp.get("expected") == "A":
            sentence_total += 1
            sentence_correct += int(exp.get("output") == exp.get("corrected"))
        if exp.get("expected") == "B":
            exp_false = exp.get("output") != exp.get("asr_raw")
            base_false = base.get("output") != base.get("asr_raw")
            b_false_auto += int(exp_false)
            b_new_false_auto += int(exp_false and not base_false)
    new_correct = sum(1 for item in new_auto if item["correct"])
    new_false = len(new_auto) - new_correct
    metrics = compute_metrics(list(exp_rows.values()))
    return {
        "label": label,
        "rows": len(exp_rows),
        "gain_edits": len(gains),
        "degradation_edits": len(degradations),
        "net_edit_gain": len(gains) - len(degradations),
        "gains": gains[:100],
        "degradations": degradations[:100],
        "new_auto_edits": len(new_auto),
        "new_auto_correct": new_correct,
        "new_auto_false": new_false,
        "new_auto_precision": new_correct / len(new_auto) if new_auto else None,
        "new_auto_details": new_auto[:100],
        "new_false_auto_details": [
            item for item in new_auto if not item["correct"]
        ][:100],
        "auto_edit_total": auto_total,
        "auto_edit_correct": auto_correct,
        "auto_edit_precision": auto_correct / auto_total if auto_total else None,
        "sentence_correct": sentence_correct,
        "sentence_total": sentence_total,
        "sentence_exact_rate": sentence_correct / sentence_total if sentence_total else None,
        "needs_review_rows": review_rows,
        "needs_review_rate": review_rows / len(exp_rows) if exp_rows else None,
        "b_false_auto": b_false_auto,
        "b_new_false_auto": b_new_false_auto,
        "review_only_gain": len(gains) == 0
        and new_correct == 0
        and review_rows > base_review_rows,
        "metrics": metrics,
        "edit_metrics": metrics.get("edit_metrics", {}),
    }


def transition_summary(baseline, experiment, span_builder):
    exp_rows = _row_by_id(experiment)
    counts = Counter()
    details = []
    for base in baseline:
        exp = exp_rows.get(base.get("id"))
        if exp is None:
            continue
        for span in span_builder(base):
            before = span_correct(base, span["start"], span["end"])
            after = span_correct(exp, span["start"], span["end"])
            if before is None or after is None:
                label = "unverified"
            elif before and after:
                label = "correct_to_correct"
            elif not before and after:
                label = "wrong_to_correct"
            elif before and not after:
                label = "correct_to_wrong"
            else:
                label = "wrong_to_wrong"
            counts[label] += 1
            if label in {"correct_to_wrong", "unverified"}:
                details.append(
                    {
                        "id": base.get("id"),
                        "start": span["start"],
                        "end": span["end"],
                        "transition": label,
                    }
                )
    return {"counts": dict(counts), "problems": details[:100]}


def wilson_upper(errors, total, z=1.96):
    if total <= 0:
        return None
    p = errors / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre + margin) / denominator


def anchor_reliability(rows):
    anchors = [anchor for row in rows for anchor in anchor_records(row)]
    errors = sum(1 for anchor in anchors if anchor.get("correct") is not True)
    total = len(anchors)
    return {
        "anchors": total,
        "errors": errors,
        "error_rate": errors / total if total else None,
        "wilson_95_upper": wilson_upper(errors, total),
        "sample_sufficient": total >= 30,
        "claim": (
            "样本不足，不能据此宣布锚点可靠"
            if total < 30
            else "仅表示该样本上观察到的事实；置信上界仍需纳入生产门禁"
        ),
        "details": anchors,
    }


def latency_summary(rows, selected_ids=None):
    values = [
        float(row["latency_ms"])
        for row in rows
        if isinstance(row.get("latency_ms"), (int, float))
        and (selected_ids is None or row.get("id") in selected_ids)
    ]
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None}
    values.sort()

    def percentile(p):
        index = max(0, math.ceil(p * len(values)) - 1)
        return values[index]

    return {
        "count": len(values),
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "mean_ms": sum(values) / len(values),
    }


def anchor_strata(baseline, experiment):
    base_rows = _row_by_id(baseline)
    buckets = {"1": [], "2": [], "3+": []}
    for row in experiment:
        base = base_rows.get(row.get("id"))
        if base is None:
            continue
        count = len(anchor_records(base))
        if count == 0:
            continue
        bucket = "1" if count == 1 else "2" if count == 2 else "3+"
        buckets[bucket].append(row)
    result = {}
    for bucket, exp_rows in buckets.items():
        ids = {row.get("id") for row in exp_rows}
        base_rows_for_bucket = [base_rows[row_id] for row_id in sorted(ids, key=str)]
        comparison = compare_outcomes(base_rows_for_bucket, exp_rows, f"anchors_{bucket}")
        result[bucket] = {
            "rows": len(exp_rows),
            "gain_edits": comparison["gain_edits"],
            "degradation_edits": comparison["degradation_edits"],
            "new_auto_correct": comparison["new_auto_correct"],
            "new_auto_false": comparison["new_auto_false"],
            "latency": latency_summary(exp_rows),
        }
    return result


def stop_reasons(determinism, oracle=None, context=None, coverage=None):
    reasons = []
    if not determinism.get("passed"):
        reasons.append({"code": "nondeterministic", "message": "确定性双跑失败，停止阶段 A。"})
    if coverage and not coverage.get("complete"):
        missing = ", ".join(coverage.get("missing_groups") or [])
        reasons.append(
            {
                "code": "challenge_coverage_incomplete",
                "message": f"挑战集缺少覆盖分组：{missing}，不能据此推广第二轮结论。",
            }
        )
    if oracle:
        failures = oracle.get("candidate_library", {}).get(
            "constructed_not_fixed", 0
        )
        if failures:
            reasons.append(
                {
                    "code": "oracle_scoring_or_selection",
                    "message": f"候选库 oracle 有 {failures} 个已构造金标编辑仍未修对，先修评分/选择，不能用第二轮掩盖。",
                }
            )
    if context:
        oracle_context = context.get("context_oracle", {})
        all_gold = oracle_context.get("all_gold", {})
        if all_gold and all_gold.get("net_edit_gain", 0) <= 0:
            reasons.append(
                {"code": "context_oracle_no_gain", "message": "等长金标清理上下文没有净收益。"}
            )
        group3 = context.get("groups", {}).get("first_round_output", {})
        group4 = context.get("groups", {}).get("anchor_context", {})
        anchor_reliability_report = context.get("anchor_reliability", {})
        if anchor_reliability_report.get("errors", 0):
            reasons.append(
                {
                    "code": "anchor_unreliable",
                    "message": (
                        f"锚点错误 {anchor_reliability_report['errors']}/"
                        f"{anchor_reliability_report.get('anchors', 0)}，不能作为确定上下文。"
                    ),
                }
            )
        anchor_transfer = context.get("anchor_transfer", {}).get("counts", {})
        if anchor_transfer.get("correct_to_wrong", 0):
            reasons.append(
                {
                    "code": "anchor_degraded",
                    "message": "锚点区间出现对→错转移，冻结机制未生效。",
                }
            )
        if group4:
            if group4.get("net_edit_gain", 0) <= 0:
                reasons.append(
                    {"code": "anchor_not_better", "message": "锚点上下文不优于第一轮基线。"}
                )
            if group4.get("review_only_gain"):
                reasons.append(
                    {"code": "review_only", "message": "锚点上下文收益只增加待确认，没有正确自动修改。"}
                )
            if group4.get("b_new_false_auto", 0):
                reasons.append(
                    {"code": "b_false_auto", "message": "B 档出现新增错误自动修改。"}
                )
            if group3:
                safer = group4.get("safer_comparison")
                if safer:
                    no_worse = safer["no_worse"]
                    strictly_safer = safer["strictly_safer"]
                else:
                    no_worse = (
                        group4.get("degradation_edits", 0)
                        <= group3.get("degradation_edits", 0)
                        and group4.get("new_auto_false", 0) <= group3.get("new_auto_false", 0)
                        and group4.get("b_false_auto", 0) <= group3.get("b_false_auto", 0)
                    )
                    strictly_safer = (
                        group4.get("degradation_edits", 0)
                        < group3.get("degradation_edits", 0)
                        or group4.get("new_auto_false", 0) < group3.get("new_auto_false", 0)
                        or group4.get("b_false_auto", 0) < group3.get("b_false_auto", 0)
                    )
                if not no_worse or not strictly_safer:
                    reasons.append(
                        {
                            "code": "anchor_not_safer",
                            "message": "锚点上下文没有证明比第一轮完整输出更安全。",
                        }
                    )
    return reasons