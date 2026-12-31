#!/usr/bin/env python3
"""Edit-level gold attribution for correction evaluation.

The legacy whole-sentence recall metric remains in eval_metrics.py.  This
module adds a separate edit-level view so multi-error sentences are not marked
as recall failures merely because no single candidate reproduces the entire
gold sentence.  Unsupported edit shapes stay in the residual report but out of
the supported-candidate recall denominator.
"""

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from edit_alignment import (
    Edit,
    align_texts,
    alignment_from_gold_edits,
    candidate_edit_dicts,
    find_window_occurrences,
)


STAGE_RANK = {
    "not_generated": 0,
    "admission_rejected": 1,
    "top_k_truncated": 2,
    "score_rejected": 3,
    "overlap_lost": 4,
    "selected_demoted_review": 5,
    "auto_correct": 6,
}
LIFECYCLE_STAGES = tuple(STAGE_RANK)
SUPPORTED_EDIT_TYPE = "replace"
OUT_OF_SCOPE_PUNCTUATION = "out_of_scope_punctuation"
ALIGNMENT_REVIEW = "alignment_review"
CAPABILITY_UNSUPPORTED = "edit_capability_unsupported"


def trace_source(row) -> Optional[str]:
    trace = row.get("trace") or {}
    return trace.get("source_text")


def gold_alignment(row):
    """Return source -> gold alignment, or None for a non-unique gold tier.

    Human-reviewed ``gold_edits`` take precedence over LCS.  They are validated
    against ``asr_raw`` and must rebuild ``corrected`` exactly.  LCS remains the
    fallback for rows without that optional field.
    """
    if row.get("expected") != "A":
        return None
    source = trace_source(row)
    if source is None:
        source = row.get("asr_raw", "")
    if "gold_edits" in row:
        raw = row.get("asr_raw", "")
        try:
            alignment = alignment_from_gold_edits(
                raw, row.get("corrected", ""), row["gold_edits"]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"row {row.get('id')}: invalid gold_edits: {exc}"
            ) from exc
        if source != raw:
            raise ValueError(
                f"row {row.get('id')}: gold_edits use asr_raw offsets but "
                "trace.source_text differs"
            )
        return alignment
    return align_texts(source, row.get("corrected", ""))


def normalization_edits(row) -> List[Dict]:
    """Normalization-only source changes, kept out of candidate attribution."""
    source = trace_source(row)
    if source is None:
        return []
    asr = row.get("asr_raw", "")
    if asr == source:
        return []
    return [edit.to_dict() for edit in align_texts(asr, source).edits]


def observed_edits(row) -> List[Edit]:
    source = trace_source(row)
    if source is None:
        source = row.get("asr_raw", "")
    return align_texts(source, row.get("output", "")).edits


def _trace_candidates(row) -> List[Dict]:
    """Full candidate records from groups plus decisions, deduplicated."""
    trace = row.get("trace") or {}
    seen = set()
    out = []
    for group in trace.get("groups") or []:
        start, end = group.get("start"), group.get("end")
        for cand in group.get("candidates") or []:
            key = (start, end, cand.get("text", ""), cand.get("source", ""))
            if key in seen:
                continue
            seen.add(key)
            out.append({"start": start, "end": end, **cand})
    for decision in trace.get("decisions") or []:
        start, end = decision.get("start"), decision.get("end")
        for cand in decision.get("candidates") or []:
            key = (start, end, cand.get("text", ""), cand.get("source", ""))
            if key in seen:
                continue
            seen.add(key)
            out.append({"start": start, "end": end, **cand})
    return out


def _candidate_edit_keys(source: str, start: int, end: int, replacement: str):
    if start is None or end is None:
        return []
    if not (0 <= start < end <= len(source)):
        return []
    return [
        _edit_key(item)
        for item in candidate_edit_dicts(source, start, end, replacement)
    ]


def _edit_key(edit) -> Tuple[int, int, str, str]:
    if isinstance(edit, Edit):
        return edit.key()
    return (
        int(edit["source_start"]),
        int(edit["source_end"]),
        edit["gold_text"],
        edit["type"],
    )


def _candidate_library_edits(row) -> Dict[Tuple[int, int, str, str], List[Dict]]:
    source = trace_source(row)
    if source is None:
        return {}
    out = defaultdict(list)
    for cand in _trace_candidates(row):
        for key in _candidate_edit_keys(
            source, cand.get("start"), cand.get("end"), cand.get("text", "")
        ):
            out[key].append(cand)
    return out


def _drop_edit_keys(row) -> Dict[Tuple[int, int, str, str], List[Dict]]:
    source = trace_source(row)
    if source is None:
        return {}
    out = defaultdict(list)
    for drop in (row.get("trace") or {}).get("recall_drops") or []:
        start, end = drop.get("start"), drop.get("end")
        window = drop.get("window", "")
        spans = []
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(source)
            and source[start:end] == window
        ):
            spans = [(start, end)]
        elif window:
            spans = [
                (pos, pos + len(window))
                for pos in find_window_occurrences(source, window)
            ]
        for s, e in spans:
            for key in _candidate_edit_keys(source, s, e, drop.get("text", "")):
                out[key].append(drop)
    return out


def _lifecycle_edits(row) -> Dict[Tuple[int, int, str, str], List[Dict]]:
    source = trace_source(row)
    if source is None:
        return {}
    out = defaultdict(list)
    for event in (row.get("trace") or {}).get("lifecycle") or []:
        start, end = event.get("start"), event.get("end")
        replacement = event.get("replacement", "")
        if not replacement:
            continue
        for key in _candidate_edit_keys(source, start, end, replacement):
            out[key].append(event)
    return out


def _group_for_candidate(row, cand):
    for group in (row.get("trace") or {}).get("groups") or []:
        if (
            group.get("start") == cand.get("start")
            and group.get("end") == cand.get("end")
        ):
            return group
    return {}


def _fallback_candidate_stage(row, cand) -> str:
    group = _group_for_candidate(row, cand)
    decision = group.get("decision")
    if decision == "needs_review":
        return "selected_demoted_review"
    if decision == "auto_correct" and cand.get("selected"):
        return "auto_correct"
    if decision == "auto_correct":
        return "overlap_lost"
    return "score_rejected"


def _best_lifecycle_stage(events: Sequence[Dict]) -> Optional[str]:
    stages = [event.get("stage") for event in events if event.get("stage")]
    if not stages:
        return None
    return max(stages, key=lambda stage: STAGE_RANK.get(stage, -1))


def attribute_gold_edit(
    row,
    edit: Edit,
    candidate_edits: Dict[Tuple[int, int, str, str], List[Dict]],
    drop_edits: Dict[Tuple[int, int, str, str], List[Dict]],
    lifecycle_edits: Dict[Tuple[int, int, str, str], List[Dict]],
    observed_keys: Optional[set] = None,
) -> Dict:
    key = edit.key()
    in_scope = edit.in_scope
    supported = in_scope and edit.type == SUPPORTED_EDIT_TYPE
    if observed_keys is None:
        observed_keys = {_edit_key(item) for item in observed_edits(row)}
    fixed = key in observed_keys

    if not in_scope:
        stage = OUT_OF_SCOPE_PUNCTUATION
        recalled = False
    elif not supported:
        stage = (
            ALIGNMENT_REVIEW
            if edit.alignment_ambiguous
            else CAPABILITY_UNSUPPORTED
        )
        recalled = False
    else:
        lifecycle_stage = _best_lifecycle_stage(lifecycle_edits.get(key, []))
        if lifecycle_stage:
            stage = lifecycle_stage
        elif key in candidate_edits:
            stage = _fallback_candidate_stage(row, candidate_edits[key][0])
        elif key in drop_edits:
            stage = "top_k_truncated"
        else:
            stage = "not_generated"
        recalled = stage not in {
            "not_generated",
            "admission_rejected",
            "top_k_truncated",
            CAPABILITY_UNSUPPORTED,
            ALIGNMENT_REVIEW,
            OUT_OF_SCOPE_PUNCTUATION,
        }

    return {
        "edit": edit.to_dict(),
        "supported": supported,
        "in_scope": in_scope,
        "punctuation_only": edit.punctuation_only,
        "alignment_review": stage == ALIGNMENT_REVIEW,
        "recalled": recalled,
        "fixed": fixed,
        "stage": stage,
        "candidate_sources": sorted(
            {
                cand.get("source", "")
                for cand in candidate_edits.get(key, [])
                if cand.get("source")
            }
        ),
        "drop_sources": sorted(
            {
                drop.get("source", "")
                for drop in drop_edits.get(key, [])
                if drop.get("source")
            }
        ),
    }


def attribute_row(row) -> Dict:
    alignment = gold_alignment(row)
    if alignment is None:
        return {
            "id": row.get("id"),
            "gold_applicable": False,
            "reason": "no_unique_gold" if row.get("expected") == "B" else "not_a_tier",
            "normalization_edits": normalization_edits(row),
            "gold_edits": [],
            "observed_edits": [],
            "false_edits": [],
            "gold_count": 0,
            "actionable_count": 0,
            "supported_count": 0,
            "unsupported_count": 0,
            "capability_unsupported_count": 0,
            "alignment_review_count": 0,
            "out_of_scope_count": 0,
            "recalled_count": 0,
            "fixed_count": 0,
            "residual_count": 0,
            "false_edit_count": 0,
            "ambiguous": False,
            "gold_alignment_source": None,
        }

    candidate_edits = _candidate_library_edits(row)
    drop_edits = _drop_edit_keys(row)
    lifecycle_edits = _lifecycle_edits(row)
    observed = observed_edits(row)
    observed_keys = {_edit_key(item) for item in observed}
    gold_items = [
        attribute_gold_edit(
            row, edit, candidate_edits, drop_edits, lifecycle_edits, observed_keys
        )
        for edit in alignment.edits
    ]
    gold_keys = {_edit_key(edit) for edit in alignment.edits}
    observed_in_scope = [edit for edit in observed if edit.in_scope]
    false_edits = [
        edit.to_dict()
        for edit in observed_in_scope
        if _edit_key(edit) not in gold_keys
    ]
    actionable = [
        item for item in gold_items
        if item["in_scope"] and not item["alignment_review"]
    ]
    supported = [item for item in actionable if item["supported"]]
    unsupported = [
        item for item in gold_items
        if item["in_scope"] and not item["supported"]
    ]
    alignment_review = [
        item for item in gold_items if item["alignment_review"]
    ]
    out_of_scope = [item for item in gold_items if not item["in_scope"]]
    residual = [item for item in actionable if not item["fixed"]]
    return {
        "id": row.get("id"),
        "gold_applicable": True,
        "reason": None,
        "normalization_edits": normalization_edits(row),
        "gold_edits": gold_items,
        "observed_edits": [edit.to_dict() for edit in observed],
        "false_edits": false_edits,
        "gold_count": len(gold_items),
        "actionable_count": len(actionable),
        "supported_count": len(supported),
        "unsupported_count": len(unsupported),
        "capability_unsupported_count": sum(
            1 for item in actionable if not item["supported"]
        ),
        "alignment_review_count": len(alignment_review),
        "out_of_scope_count": len(out_of_scope),
        "recalled_count": sum(1 for item in supported if item["recalled"]),
        "fixed_count": sum(1 for item in actionable if item["fixed"]),
        "residual_count": len(residual),
        "false_edit_count": len(false_edits),
        "ambiguous": alignment.ambiguous,
        "gold_alignment_source": "gold_edits" if alignment.manual else "lcs",
    }


def summarize(rows: Iterable[Dict]) -> Dict:
    attributions = [attribute_row(row) for row in rows]
    applicable = [item for item in attributions if item["gold_applicable"]]
    gold_edits = [edit for item in applicable for edit in item["gold_edits"]]
    actionable = [
        edit for edit in gold_edits
        if edit["in_scope"] and not edit["alignment_review"]
    ]
    supported = [edit for edit in actionable if edit["supported"]]
    unsupported = [
        edit for edit in gold_edits
        if edit["in_scope"] and not edit["supported"]
    ]
    capability_unsupported = [
        edit for edit in actionable if not edit["supported"]
    ]
    alignment_review = [
        edit for edit in gold_edits if edit["alignment_review"]
    ]
    out_of_scope = [edit for edit in gold_edits if not edit["in_scope"]]
    stage_counts = Counter(edit["stage"] for edit in gold_edits)
    residual_stage_counts = Counter(
        edit["stage"] for edit in actionable if not edit["fixed"]
    )
    normalization_count = sum(
        len(item["normalization_edits"]) for item in attributions
    )
    recalled = sum(1 for edit in supported if edit["recalled"])
    fixed = sum(1 for edit in actionable if edit["fixed"])
    residual = sum(item["residual_count"] for item in applicable)
    false_edits = sum(item["false_edit_count"] for item in applicable)
    lifecycle_counts = {
        stage: stage_counts.get(stage, 0) for stage in LIFECYCLE_STAGES
    }
    for stage in (OUT_OF_SCOPE_PUNCTUATION, ALIGNMENT_REVIEW,
                  CAPABILITY_UNSUPPORTED):
        lifecycle_counts[stage] = stage_counts.get(stage, 0)
    residual_lifecycle_counts = {
        stage: residual_stage_counts.get(stage, 0) for stage in LIFECYCLE_STAGES
    }
    residual_lifecycle_counts[CAPABILITY_UNSUPPORTED] = (
        residual_stage_counts.get(CAPABILITY_UNSUPPORTED, 0)
    )
    alignment_sources = Counter(
        item.get("gold_alignment_source")
        for item in applicable
        if item.get("gold_alignment_source")
    )
    return {
        "rows": len(attributions),
        "gold_applicable_rows": len(applicable),
        "gold_ambiguous_rows": sum(1 for item in applicable if item["ambiguous"]),
        "normalization_edit_count": normalization_count,
        "gold_edit_total": len(gold_edits),
        "actionable_edit_total": len(actionable),
        "supported_edit_total": len(supported),
        "unsupported_edit_total": len(unsupported),
        "capability_unsupported_edit_total": len(capability_unsupported),
        "alignment_review_count": len(alignment_review),
        "out_of_scope_edit_total": len(out_of_scope),
        "out_of_scope_punctuation": stage_counts.get(
            OUT_OF_SCOPE_PUNCTUATION, 0
        ),
        "recalled_count": recalled,
        "recall_rate": recalled / len(supported) if supported else None,
        "fixed_count": fixed,
        "fix_rate": fixed / len(actionable) if actionable else None,
        "residual_count": residual,
        "false_edit_count": false_edits,
        "gold_alignment_sources": dict(sorted(alignment_sources.items())),
        "stage_counts": lifecycle_counts,
        "residual_stage_counts": residual_lifecycle_counts,
        "rows_detail": attributions,
    }


def print_edit_metrics(summary: Dict) -> None:
    supported = summary["supported_edit_total"]
    if supported:
        print(
            "编辑级候选召回(仅支持形状): "
            f"{summary['recalled_count']}/{supported} = "
            f"{summary['recall_rate']:.1%}"
        )
    print(
        "编辑级金标修复: "
        f"{summary['fixed_count']}/{summary['actionable_edit_total']}；"
        f"残差 {summary['residual_count']}；"
        f"不支持形状 {summary['capability_unsupported_edit_total']}；"
        f"非金标编辑 {summary['false_edit_count']}"
    )
    if summary["normalization_edit_count"]:
        print(f"规范化单列编辑: {summary['normalization_edit_count']}")
    if summary["out_of_scope_edit_total"]:
        print(
            "范围外标点编辑: "
            f"{summary['out_of_scope_punctuation']}（不计入纠错残差）"
        )
    if summary["alignment_review_count"]:
        print(
            f"对齐待复核编辑: {summary['alignment_review_count']}"
            "（不计入纠错残差）"
        )
    if summary["gold_ambiguous_rows"]:
        print(f"LCS 对齐待复核样本: {summary['gold_ambiguous_rows']}")
    stages = summary["stage_counts"]
    if stages:
        ordered = list(LIFECYCLE_STAGES) + [
            ALIGNMENT_REVIEW,
            CAPABILITY_UNSUPPORTED,
            OUT_OF_SCOPE_PUNCTUATION,
        ]
        parts = [f"{name}={stages[name]}" for name in ordered if stages.get(name)]
        if parts:
            print("编辑级生命周期: " + "；".join(parts))
        residual_stages = summary.get("residual_stage_counts") or {}
        residual_parts = [
            f"{name}={residual_stages[name]}"
            for name in ordered
            if residual_stages.get(name)
        ]
        if residual_parts:
            print("未修复编辑生命周期: " + "；".join(residual_parts))