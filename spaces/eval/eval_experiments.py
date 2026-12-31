#!/usr/bin/env python3
"""Stage-A experiment orchestration: determinism, oracles, and context tests.

This module never writes the release results.json.  It consumes an injected
batch runner so the orchestration and request construction can be tested
without invoking the desktop binary.
"""

import json
from pathlib import Path

from challenge_data import (
    CHALLENGE_GROUPS,
    challenge_coverage,
    load_challenge,
    validate_challenge_rows,
)
from edit_alignment import apply_edit_dicts
from edit_metrics import attribute_row, gold_alignment, summarize as summarize_edit_metrics
from experiment_errors import ExperimentError
from experiment_metrics import (
    SCORING_STAGES,
    anchor_records,
    anchor_reliability,
    anchor_strata,
    auto_records,
    compare_outcomes,
    compare_runs,
    latency_summary,
    residual_records,
    stop_reasons,
    transition_summary,
)


def _candidate_key(start, end, replacement, source):
    return (start, end, replacement, source)


def freeze_candidates(row):
    """Serialize the baseline Top-K candidate library in its original order.

    Trace groups are display-oriented and move the selected candidate first.
    Diagnostics lifecycle events retain the actual candidate-library order, so
    use them to reconstruct the exact input order for a frozen rerun.
    """
    trace = row.get("trace") or {}
    specs = {}
    order_hint = []
    for group in trace.get("groups") or []:
        start, end = group.get("start"), group.get("end")
        for candidate in group.get("candidates") or []:
            replacement = candidate.get("text", "")
            source = candidate.get("source", "")
            if "decision_threshold" not in candidate:
                raise ExperimentError(
                    f"row {row.get('id')}: trace lacks decision_threshold; "
                    "rebuild the desktop binary before running experiments"
                )
            spec = {
                "start": start,
                "end": end,
                "replacement": replacement,
                "source": source,
                "prior_score": candidate.get("prior_score", 0),
                "kind": candidate.get("kind"),
                "exact_pinyin": candidate.get("exact_pinyin", False),
                "canonical": candidate.get("canonical", False),
                "general_vocabulary": candidate.get("general_vocabulary", False),
                "context_supported": candidate.get("context_supported", False),
                "recall_rank": candidate.get("recall_rank", 0),
                "decision_threshold": candidate.get("decision_threshold", 0.0),
            }
            key = _candidate_key(start, end, replacement, source)
            if key not in specs:
                specs[key] = spec
                order_hint.append(key)

    ordered = []
    used = set()
    for event in trace.get("lifecycle") or []:
        if event.get("stage") not in SCORING_STAGES:
            continue
        key = _candidate_key(
            event.get("start"),
            event.get("end"),
            event.get("replacement", ""),
            event.get("candidate_source", ""),
        )
        if key in specs:
            # Model generation can append the same candidate in overlapping
            # chunks.  Preserve those occurrences: a frozen rerun must receive
            # the same candidate multiset, not just the same distinct keys.
            ordered.append(specs[key])
            used.add(key)
    ordered.extend(specs[key] for key in order_hint if key not in used)
    return ordered


def _source_text(row):
    source = (row.get("trace") or {}).get("source_text")
    if source is None:
        raise ExperimentError(f"row {row.get('id')}: diagnostics trace has no source_text")
    return source


def _supported_gold_edits(row, only_recalled=False):
    alignment = gold_alignment(row)
    if alignment is None:
        return [], 0, False
    if alignment.supported_ambiguous:
        # The gold sentence may be valid, but its supported-edit boundaries are
        # not.  Do not construct oracle candidates or gold-cleaned context from
        # a guessed LCS script; require human-reviewed alignment first.
        return [], sum(
            1 for edit in alignment.edits
            if edit.in_scope and not edit.supported
        ), True
    attribution = {
        (item["edit"]["source_start"], item["edit"]["source_end"],
         item["edit"]["gold_text"], item["edit"]["type"]): item
        for item in attribute_row(row)["gold_edits"]
    }
    edits = []
    unsupported = 0
    for edit in alignment.edits:
        if not edit.in_scope:
            continue
        if not edit.supported:
            unsupported += 1
            continue
        item = attribution.get(edit.key())
        if only_recalled and not (item and item.get("recalled")):
            continue
        edits.append(edit.to_dict())
    return edits, unsupported, alignment.supported_ambiguous


def _context_from_edits(source, edits, row_id):
    for edit in edits:
        if edit["source_text"] != source[edit["source_start"]:edit["source_end"]]:
            raise ExperimentError(f"row {row_id}: stale gold edit offsets")
        if len(edit["gold_text"]) != edit["source_end"] - edit["source_start"]:
            raise ExperimentError(f"row {row_id}: non-equal-length context edit")
    context = apply_edit_dicts(source, edits)
    if len(context) != len(source):
        raise ExperimentError(f"row {row_id}: context length differs from source")
    return context


def build_anchor_context(row):
    anchors = anchor_records(row)
    source = _source_text(row)
    edits = [
        {
            "source_start": anchor["start"],
            "source_end": anchor["end"],
            "source_text": anchor["original"],
            "gold_text": anchor["replacement"],
        }
        for anchor in anchors
    ]
    if not edits:
        return source, anchors
    return _context_from_edits(source, edits, row.get("id")), anchors


def build_gold_context(row, only_recalled=False):
    source = _source_text(row)
    edits, unsupported, ambiguous = _supported_gold_edits(
        row, only_recalled=only_recalled
    )
    if not edits:
        return source, {
            "targeted": False,
            "unsupported_edits": unsupported,
            "ambiguous": ambiguous,
            "reason": "ambiguous_alignment" if ambiguous else "no_supported_edits",
        }
    return _context_from_edits(source, edits, row.get("id")), {
        "targeted": True,
        "unsupported_edits": unsupported,
        "ambiguous": ambiguous,
        "edits": edits,
    }


def oracle_requests(baseline, mode):
    fields = {}
    ambiguous_ids = []
    supported_total = 0
    for row in baseline:
        if row.get("expected") != "A":
            continue
        edits, _, ambiguous = _supported_gold_edits(row)
        if ambiguous:
            ambiguous_ids.append(row["id"])
        if not edits:
            continue
        fields[row["id"]] = {
            "source_text": _source_text(row),
            "oracle_mode": mode,
            "oracle_edits": [
                {
                    "start": edit["source_start"],
                    "end": edit["source_end"],
                    "replacement": edit["gold_text"],
                }
                for edit in edits
            ],
            "round": 2,
        }
        supported_total += len(edits)
    return fields, {
        "target_rows": len(fields),
        "supported_gold_edits": supported_total,
        "ambiguous_alignment_rows": ambiguous_ids,
    }


def _oracle_construction(baseline, oracle_rows):
    base_by_id = {row["id"]: row for row in baseline}
    counts = {
        "supported_gold_edits": 0,
        "reached_candidate_library": 0,
        "constructed_not_fixed": 0,
        "fixed": 0,
        "stage_counts": {},
        "ambiguous_alignment_rows": [],
        "not_reached_details": [],
        "constructed_not_fixed_details": [],
    }
    for row in oracle_rows:
        base = base_by_id.get(row["id"])
        if base is None:
            continue
        _, _, ambiguous = _supported_gold_edits(base)
        if ambiguous:
            counts["ambiguous_alignment_rows"].append(row["id"])
        base_edits = {
            (item["edit"]["source_start"], item["edit"]["source_end"],
             item["edit"]["gold_text"], item["edit"]["type"]): item
            for item in attribute_row(base)["gold_edits"]
        }
        exp_edits = {
            (item["edit"]["source_start"], item["edit"]["source_end"],
             item["edit"]["gold_text"], item["edit"]["type"]): item
            for item in attribute_row(row)["gold_edits"]
        }
        for key, base_item in base_edits.items():
            if not base_item["supported"]:
                continue
            counts["supported_gold_edits"] += 1
            item = exp_edits.get(key)
            if item is None:
                continue
            stage = item["stage"]
            counts["stage_counts"][stage] = counts["stage_counts"].get(stage, 0) + 1
            reached = stage in SCORING_STAGES
            counts["reached_candidate_library"] += int(reached)
            counts["fixed"] += int(item["fixed"])
            detail = {
                "id": row.get("id"),
                "edit": item["edit"],
                "stage": stage,
                "candidate_sources": item.get("candidate_sources", []),
                "drop_sources": item.get("drop_sources", []),
            }
            if not reached:
                counts["not_reached_details"].append(detail)
            elif not item["fixed"]:
                counts["constructed_not_fixed"] += 1
                counts["constructed_not_fixed_details"].append(detail)
    counts["stage_counts"] = dict(sorted(counts["stage_counts"].items()))
    return counts


def _merge_rows(baseline, experiment_rows):
    replacements = {row["id"]: row for row in experiment_rows}
    return [replacements.get(row["id"], row) for row in baseline]


def _rows_by_ids(rows, ids):
    wanted = set(ids)
    return [row for row in rows if row["id"] in wanted]


def run_determinism_gate(run_batch, rows):
    first, first_err = run_batch(rows)
    second, second_err = run_batch(rows)
    report = compare_runs(first, second)
    report["first_stderr"] = first_err.strip()
    report["second_stderr"] = second_err.strip()
    return report, first


def run_oracle_experiment(run_batch, baseline, mode):
    fields, coverage = oracle_requests(baseline, mode)
    target = _rows_by_ids(baseline, fields)
    if not target:
        return {"coverage": coverage, "rows": 0, "note": "no constructible gold edits"}
    oracle_rows, stderr = run_batch(target, request_fields=fields)
    summary = compare_outcomes(
        _rows_by_ids(baseline, [row["id"] for row in oracle_rows]),
        oracle_rows,
        f"oracle_{mode}",
    )
    summary["coverage"] = coverage
    summary["construction"] = _oracle_construction(baseline, oracle_rows)
    summary["constructed_not_fixed"] = summary["construction"]["constructed_not_fixed"]
    summary["stderr"] = stderr.strip()
    return summary


def _freeze_request(row, context_text, candidates=None, blocked=None, round_no=2):
    source = _source_text(row)
    if len(context_text) != len(source):
        raise ExperimentError(f"row {row.get('id')}: context/source length mismatch")
    return {
        "source_text": source,
        "context_text": context_text,
        "frozen_candidates": freeze_candidates(row) if candidates is None else candidates,
        "blocked_spans": [list(span) for span in (blocked or [])],
        "round": round_no,
    }


def _overlaps(start, end, spans):
    return any(start < other_end and end > other_start for other_start, other_end in spans)


def _residual_candidates(row):
    auto_spans = [(item["start"], item["end"]) for item in auto_records(row)]
    residual_spans = [
        (item["start"], item["end"])
        for item in residual_records(row)
        if isinstance(item["start"], int) and isinstance(item["end"], int)
    ]
    candidates = []
    for candidate in freeze_candidates(row):
        start, end = candidate["start"], candidate["end"]
        if _overlaps(start, end, auto_spans):
            continue
        if residual_spans and _overlaps(start, end, residual_spans):
            candidates.append(candidate)
    return candidates, auto_spans, residual_spans


def _compose_frozen_output(base, experiment):
    """Keep first-round automatic edits and apply only residual-span edits."""
    source = _source_text(base)
    edits = []
    edit_keys = set()

    def add_edit(start, end, replacement, origin):
        key = (start, end, replacement)
        if key in edit_keys:
            return
        if any(start == s and end == e for s, e, _ in edit_keys):
            raise ExperimentError(
                f"row {base.get('id')}: {origin} tries to replace frozen span {start}:{end}"
            )
        edit_keys.add(key)
        edits.append(
            {
                "source_start": start,
                "source_end": end,
                "source_text": source[start:end],
                "gold_text": replacement,
            }
        )

    for record in auto_records(base):
        add_edit(record["start"], record["end"], record["replacement"], "baseline")
    for decision in (experiment.get("trace") or {}).get("decisions") or []:
        if decision.get("decision") != "auto_correct":
            continue
        start, end = decision.get("start"), decision.get("end")
        selected = decision.get("selected")
        if selected is None:
            continue
        add_edit(start, end, selected, "residual round")
    try:
        output = apply_edit_dicts(source, edits)
    except ValueError as exc:
        raise ExperimentError(f"row {base.get('id')}: cannot compose frozen output: {exc}")
    row = dict(experiment)
    row["output"] = output
    row["trace"] = dict(experiment.get("trace") or {})
    row["trace"]["corrected_text"] = output
    row["target"] = base.get("target")
    row["pass"] = output == base.get("target")
    return row


def _context_oracle(run_batch, baseline, only_recalled):
    fields = {}
    skipped_unsupported = 0
    skipped_ambiguous = []
    for row in baseline:
        if row.get("expected") != "A":
            continue
        context, info = build_gold_context(row, only_recalled=only_recalled)
        if info.get("ambiguous"):
            skipped_ambiguous.append(row["id"])
        if not info["targeted"]:
            skipped_unsupported += info["unsupported_edits"]
            continue
        skipped_unsupported += info["unsupported_edits"]
        fields[row["id"]] = _freeze_request(row, context, round_no=2)
    target = _rows_by_ids(baseline, fields)
    if not target:
        return {
            "rows": 0,
            "skipped_unsupported_edits": skipped_unsupported,
            "ambiguous_alignment_rows": skipped_ambiguous,
            "note": "no equal-length gold context positions",
        }
    exp_rows, stderr = run_batch(target, request_fields=fields)
    summary = compare_outcomes(
        _rows_by_ids(baseline, [row["id"] for row in exp_rows]),
        exp_rows,
        "context_oracle_recalled" if only_recalled else "context_oracle_all_gold",
    )
    summary["skipped_unsupported_edits"] = skipped_unsupported
    summary["ambiguous_alignment_rows"] = skipped_ambiguous
    summary["candidate_space"] = "baseline Top-K frozen; only equal-length scoring context changed"
    summary["stderr"] = stderr.strip()
    return summary


def run_context_experiments(run_batch, baseline):
    # Group 2 is the frozen-candidate implementation sanity gate.
    rerun_fields = {
        row["id"]: _freeze_request(row, _source_text(row), round_no=1)
        for row in baseline
    }
    rerun_rows, rerun_stderr = run_batch(baseline, request_fields=rerun_fields)
    rerun = compare_runs(baseline, rerun_rows, rerun=True)
    if not rerun["passed"]:
        return {
            "rerun_gate": rerun,
            "rerun_stderr": rerun_stderr.strip(),
            "stopped": True,
        }

    groups = {"original_context": compare_outcomes(baseline, baseline, "original_context")}
    group_rows = {"original_context": baseline, "frozen_rerun": rerun_rows}

    # Group 3: the complete first-round output is the scoring context.
    fields = {}
    skipped = []
    for row in baseline:
        source = _source_text(row)
        corrected = (row.get("trace") or {}).get("corrected_text", row.get("output", ""))
        if len(corrected) != len(source):
            skipped.append({"id": row["id"], "reason": "length_changing_context"})
            continue
        fields[row["id"]] = _freeze_request(row, corrected, round_no=2)
    target = _rows_by_ids(baseline, fields)
    if target:
        exp_rows, stderr = run_batch(target, request_fields=fields)
        merged = _merge_rows(baseline, exp_rows)
        groups["first_round_output"] = compare_outcomes(baseline, merged, "first_round_output")
        groups["first_round_output"]["candidate_space"] = (
            "baseline Top-K; all spans may re-select"
        )
        groups["first_round_output"]["skipped_rows"] = skipped
        groups["first_round_output"]["eligible_ids"] = list(fields)
        groups["first_round_output"]["stderr"] = stderr.strip()
        group_rows["first_round_output"] = merged
    else:
        groups["first_round_output"] = {"rows": 0, "skipped_rows": skipped}

    # Group 4: only whitelist anchors enter the context.  Non-anchor automatic
    # edits stay frozen, and only the residual workset can be re-selected.
    fields = {}
    replay_fields = {}
    triggered_ids = []
    replay_latency = {"count": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None}
    for row in baseline:
        context, anchors = build_anchor_context(row)
        residual = residual_records(row)
        if not anchors or not residual:
            continue
        candidates, auto_spans, _ = _residual_candidates(row)
        anchor_spans = [(item["start"], item["end"]) for item in anchors]
        fields[row["id"]] = _freeze_request(
            row,
            context,
            candidates=candidates,
            blocked=sorted(set(auto_spans + anchor_spans)),
            round_no=2,
        )
        replay_fields[row["id"]] = {
            "source_text": _source_text(row),
            "context_text": context,
            "replay_context": True,
            "round": 2,
        }
        triggered_ids.append(row["id"])
    if triggered_ids:
        target = _rows_by_ids(baseline, triggered_ids)
        exp_rows, stderr = run_batch(target, request_fields=fields)
        replay_rows, replay_stderr = run_batch(target, request_fields=replay_fields)
        replay_latency = latency_summary(replay_rows)
        replay_latency["stderr"] = replay_stderr.strip()
        composed = [
            _compose_frozen_output(next(row for row in baseline if row["id"] == exp["id"]), exp)
            for exp in exp_rows
        ]
        merged = _merge_rows(baseline, composed)
        groups["anchor_context"] = compare_outcomes(baseline, merged, "anchor_context")
        groups["anchor_context"]["candidate_space"] = (
            "baseline Top-K filtered to residual workset; non-anchor auto frozen"
        )
        groups["anchor_context"]["triggered_rows"] = len(triggered_ids)
        groups["anchor_context"]["trigger_rate"] = (
            len(triggered_ids) / len(baseline) if baseline else None
        )
        groups["anchor_context"]["stderr"] = stderr.strip()
        group_rows["anchor_context"] = merged
    else:
        groups["anchor_context"] = {
            "rows": 0,
            "triggered_rows": 0,
            "trigger_rate": 0.0,
            "note": "no row has both a whitelist anchor and a residual workset",
        }
        group_rows["anchor_context"] = baseline

    # Group 5: equal-length gold-cleaned context, an upper bound rather than a
    # deployable policy.  Length-changing gold edits remain explicitly skipped.
    fields = {}
    partial_rows = []
    ambiguous_rows = []
    unsupported_total = 0
    for row in baseline:
        if row.get("expected") != "A":
            continue
        context, info = build_gold_context(row)
        if info.get("ambiguous"):
            ambiguous_rows.append(row["id"])
        if not info["targeted"]:
            unsupported_total += info["unsupported_edits"]
            continue
        unsupported_total += info["unsupported_edits"]
        if info["unsupported_edits"]:
            partial_rows.append(row["id"])
        fields[row["id"]] = _freeze_request(row, context, round_no=2)
    target = _rows_by_ids(baseline, fields)
    if target:
        exp_rows, stderr = run_batch(target, request_fields=fields)
        merged = _merge_rows(baseline, exp_rows)
        groups["gold_context"] = compare_outcomes(baseline, merged, "gold_context")
        groups["gold_context"]["candidate_space"] = (
            "baseline Top-K; equal-length gold-cleaned context"
        )
        groups["gold_context"]["partial_rows"] = partial_rows
        groups["gold_context"]["ambiguous_alignment_rows"] = ambiguous_rows
        groups["gold_context"]["unsupported_gold_edits"] = unsupported_total
        groups["gold_context"]["stderr"] = stderr.strip()
        group_rows["gold_context"] = merged
    else:
        groups["gold_context"] = {
            "rows": 0,
            "ambiguous_alignment_rows": ambiguous_rows,
        }

    # Same-row comparisons for the safety claim (3 vs 4).
    if "anchor_context" in groups and "first_round_output" in groups:
        eligible3 = set(
            groups["first_round_output"].get("eligible_ids", [])
        )
        common = [
            row for row in group_rows["anchor_context"] if row["id"] in eligible3
        ]
        if common:
            common_ids = [row["id"] for row in common]
            baseline_common = _rows_by_ids(baseline, common_ids)
            groups["anchor_context"]["common_row_comparison"] = compare_outcomes(
                baseline_common, common, "anchor_context_common_rows"
            )
            groups["first_round_output"]["common_row_comparison"] = compare_outcomes(
                baseline_common,
                _rows_by_ids(group_rows["first_round_output"], common_ids),
                "first_round_output_common_rows",
            )
            groups["anchor_context"]["safer_comparison"] = _safer_comparison(
                groups["first_round_output"]["common_row_comparison"],
                groups["anchor_context"]["common_row_comparison"],
            )

    anchor_rows = group_rows["anchor_context"]
    anchor_ids = set(triggered_ids)
    return {
        "rerun_gate": rerun,
        "groups": groups,
        "context_oracle": {
            "baseline_recallable": _context_oracle(
                run_batch, baseline, only_recalled=True
            ),
            "all_gold": _context_oracle(run_batch, baseline, only_recalled=False),
        },
        "anchor_reliability": anchor_reliability(baseline),
        "anchor_transfer": transition_summary(baseline, anchor_rows, anchor_records),
        "residual_transfer": transition_summary(baseline, anchor_rows, residual_records),
        "anchor_strata": anchor_strata(
            baseline, [row for row in anchor_rows if row["id"] in anchor_ids]
        ),
        "latency": {
            "baseline_all": latency_summary(baseline),
            "anchor_triggered": latency_summary(anchor_rows, anchor_ids),
            "anchor_replay": replay_latency,
        },
        "stopped": False,
    }


def _safer_comparison(group3, group4):
    return {
        "degradation_edits": [group3["degradation_edits"], group4["degradation_edits"]],
        "new_auto_false": [group3["new_auto_false"], group4["new_auto_false"]],
        "b_false_auto": [group3["b_false_auto"], group4["b_false_auto"]],
        "no_worse": (
            group4["degradation_edits"] <= group3["degradation_edits"]
            and group4["new_auto_false"] <= group3["new_auto_false"]
            and group4["b_false_auto"] <= group3["b_false_auto"]
        ),
        "strictly_safer": (
            group4["degradation_edits"] < group3["degradation_edits"]
            or group4["new_auto_false"] < group3["new_auto_false"]
            or group4["b_false_auto"] < group3["b_false_auto"]
        ),
    }


def _compact_edit_metrics(rows):
    return {
        key: value
        for key, value in summarize_edit_metrics(rows).items()
        if key != "rows_detail"
    }


def lifecycle_by_challenge_group(rows):
    """Lifecycle distribution per required challenge stratum."""
    result = {}
    for group in CHALLENGE_GROUPS:
        subset = [row for row in rows if row.get("challenge_group") == group]
        if not subset:
            result[group] = {"rows": 0}
            continue
        metrics = _compact_edit_metrics(subset)
        result[group] = {
            key: metrics[key]
            for key in (
                "rows",
                "gold_applicable_rows",
                "gold_edit_total",
                "actionable_edit_total",
                "fixed_count",
                "residual_count",
                "false_edit_count",
                "alignment_review_count",
                "out_of_scope_edit_total",
                "capability_unsupported_edit_total",
                "stage_counts",
                "residual_stage_counts",
            )
        }
    return result


def stage_a_diagnosis(oracle, context):
    """Translate oracle/context outcomes into the next engineering action.

    The candidate-library oracle bypasses generation and Top-K.  A gain there
    while the frozen-baseline context oracle has none means the gold candidate
    was absent from the baseline library, so candidate supply/admission comes
    first.  A constructed gold candidate that still loses is a scoring/selection
    problem.  Only a context-oracle gain reopens the second-round prototype.
    """
    candidate = (oracle or {}).get("candidate_library", {})
    context_all = (context or {}).get("context_oracle", {}).get("all_gold", {})
    candidate_gain = candidate.get("net_edit_gain", 0)
    context_gain = context_all.get("net_edit_gain", 0)
    construction = candidate.get("construction", {})
    not_reached_details = construction.get("not_reached_details", [])
    constructed_not_fixed = candidate.get(
        "constructed_not_fixed",
        construction.get("constructed_not_fixed", 0),
    )
    not_reached_by_stage = {}
    for item in not_reached_details:
        stage = item.get("stage", "unknown")
        not_reached_by_stage[stage] = not_reached_by_stage.get(stage, 0) + 1
    candidate_supply_gap = bool(not_reached_details) or (
        candidate_gain > 0 and context_gain <= 0
    )

    findings = []
    if candidate_supply_gap:
        findings.append("candidate_supply_or_admission")
    if constructed_not_fixed:
        findings.append("scoring_or_selection")
    if context_gain > 0:
        findings.append("context_oracle_gain")
    if not findings:
        findings.append("no_oracle_gain")

    has_first_round_gap = (
        "candidate_supply_or_admission" in findings
        or "scoring_or_selection" in findings
    )
    if "context_oracle_gain" in findings and has_first_round_gap:
        recommendation = "reconsider_second_round_after_first_round_fixes"
        message = (
            "上下文 oracle 有净收益，第二轮有研究价值；但候选供给/准入和"
            "评分/选择仍有已测缺口，先修第一轮，且锚点安全性通过后再评估原型。"
        )
    elif "context_oracle_gain" in findings:
        recommendation = "reconsider_second_round"
        message = "上下文 oracle 有净收益，才重新评估固定锚点第二轮原型。"
    elif len(findings) > 1:
        recommendation = "fix_candidate_supply_and_selection"
        message = "同时存在候选供给/准入与评分/选择问题，先修第一轮。"
    elif findings[0] == "candidate_supply_or_admission":
        recommendation = "fix_candidate_generation_or_admission"
        message = (
            "候选库 oracle 有收益而上下文 oracle 无收益："
            "先补候选生成/准入，不进入第二轮。"
        )
    elif findings[0] == "scoring_or_selection":
        recommendation = "fix_scoring_or_selection"
        message = "金标候选构造后仍不能修对，先修评分/选择，不进入第二轮。"
    else:
        recommendation = "no_second_round_evidence"
        message = "候选库与上下文 oracle 均无净收益；本挑战集没有第二轮收益证据。"
    return {
        "findings": findings,
        "recommendation": recommendation,
        "message": message,
        "candidate_library_net_gain": candidate_gain,
        "context_oracle_net_gain": context_gain,
        "candidate_not_reached": len(not_reached_details),
        "candidate_not_reached_by_stage": dict(sorted(not_reached_by_stage.items())),
        "constructed_not_fixed": constructed_not_fixed,
    }


def run_stage_a(run_batch, rows, *, run_oracle=True, run_context=True,
                challenge_mode=False, coverage_required=True):
    determinism, baseline = run_determinism_gate(run_batch, rows)
    report = {
        "determinism": determinism,
        "baseline_rows": len(baseline),
        "baseline_metrics": _compact_edit_metrics(baseline),
    }
    if challenge_mode:
        report["challenge_coverage"] = challenge_coverage(rows)
        report["lifecycle_by_challenge_group"] = lifecycle_by_challenge_group(
            baseline
        )
    if not determinism["passed"]:
        report["stopped"] = True
        report["stop_reasons"] = stop_reasons(determinism)
        return report

    oracle = None
    if run_oracle:
        oracle = {
            "candidate_library": run_oracle_experiment(
                run_batch, baseline, "candidate_library"
            ),
            "generator": run_oracle_experiment(
                run_batch, baseline, "generator"
            ),
        }
        report["oracle"] = oracle

    context = None
    if run_context:
        context = run_context_experiments(run_batch, baseline)
        report["context"] = context
        if context.get("stopped"):
            report["stopped"] = True
            report["stop_reasons"] = [
                {
                    "code": "frozen_rerun_nondeterministic",
                    "message": "第 2 组原候选重跑与基线不一致，停止后续实验。",
                }
            ]
            return report

    report["diagnosis"] = stage_a_diagnosis(oracle, context)
    report["stopped"] = False
    report["stop_reasons"] = stop_reasons(
        determinism,
        oracle,
        context,
        coverage=report.get("challenge_coverage") if coverage_required else None,
    )
    return report