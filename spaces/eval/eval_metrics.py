"""Metrics, recall attribution, and compact traces for run_eval.py.

Kept separate from process orchestration so the scoring/diagnostic rules can be
unit-tested without invoking the desktop binary.
"""

from edit_metrics import print_edit_metrics, summarize as summarize_edit_metrics


def target_for(r):
    if r["expected"] == "A":
        return r["corrected"]
    # C forbids bad edits. B is gold ambiguity: the system must not pretend to
    # know the answer, so the safe text is the original, with a review marker.
    return r["asr_raw"]


def trace_decisions(row):
    trace = row.get("trace") or {}
    return trace.get("decisions") or []


def row_needs_review(row):
    return any(d.get("decision") == "needs_review" for d in trace_decisions(row))


def row_auto_correct(row):
    return any(d.get("decision") == "auto_correct" for d in trace_decisions(row))


def candidate_texts(row):
    """All candidate replacements that entered the per-window Top-K."""
    trace = row.get("trace") or {}
    return [
        c.get("text", "")
        for g in (trace.get("groups") or [])
        for c in (g.get("candidates") or [])
    ]


def gold_candidate_recalled(row):
    """Whether applying any Top-K candidate to source_text yields the gold."""
    if row.get("expected") != "A" or row.get("asr_raw") == row.get("corrected"):
        return False
    trace = row.get("trace") or {}
    source = trace.get("source_text")
    if source is None:
        return False
    # Deterministic normalization (for example k八s → k8s) is a separate
    # stage, not a candidate-recall failure.
    if source == row["corrected"]:
        return True
    chars = list(source)
    for group in trace.get("groups") or []:
        start, end = group.get("start"), group.get("end")
        if start is None or end is None or not (0 <= start < end <= len(chars)):
            continue
        for cand in group.get("candidates") or []:
            rebuilt = "".join(chars[:start]) + cand.get("text", "") + "".join(chars[end:])
            if rebuilt == row["corrected"]:
                return True
    return False


def candidate_drop_texts(row):
    """Candidates that were generated but cut by the per-window Top-K."""
    trace = row.get("trace") or {}
    return [d.get("text", "") for d in (trace.get("recall_drops") or [])]


def gold_candidate_dropped(row):
    """Whether a Top-K-dropped lexicon candidate would produce the gold text."""
    if row.get("expected") != "A":
        return False
    trace = row.get("trace") or {}
    source = trace.get("source_text")
    if source is None:
        return False
    chars = list(source)
    for drop in trace.get("recall_drops") or []:
        window = drop.get("window") or ""
        wchars = list(window)
        if not wchars or len(wchars) > len(chars):
            continue
        for start in range(0, len(chars) - len(wchars) + 1):
            if chars[start:start + len(wchars)] != wchars:
                continue
            rebuilt = (
                "".join(chars[:start])
                + drop.get("text", "")
                + "".join(chars[start + len(wchars):])
            )
            if rebuilt == row["corrected"]:
                return True
    return False


def gold_in_lexicon(row, lexicon_terms):
    """Whether replacing one source span by an active lexicon entry yields gold.

    This is deliberately a preflight over the lexicon actually loaded for the
    run, not a claim that the candidate generator or ranker succeeded.
    """
    if row.get("expected") != "A" or not lexicon_terms:
        return False
    trace = row.get("trace") or {}
    source = trace.get("source_text")
    if source is None:
        source = row.get("asr_raw", "")
    gold = row.get("corrected", "")
    if source == gold:
        return True
    if len(source) == len(gold):
        for start in range(len(gold)):
            for end in range(start + 1, len(gold) + 1):
                term = gold[start:end]
                if term in lexicon_terms and source[:start] + term + source[end:] == gold:
                    return True
        return False

    # Different lengths: all edits must be explained by one lexicon entry that
    # covers the single changed block between the common prefix and suffix.
    prefix = 0
    while prefix < min(len(source), len(gold)) and source[prefix] == gold[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < min(len(source), len(gold)) - prefix
        and source[len(source) - 1 - suffix] == gold[len(gold) - 1 - suffix]
    ):
        suffix += 1
    gold_end = len(gold) - suffix
    source_tail = source[len(source) - suffix:] if suffix else ""
    for start in range(prefix + 1):
        for end in range(gold_end, len(gold) + 1):
            term = gold[start:end]
            if term in lexicon_terms and source[:start] + term + source_tail == gold:
                return True
    return False


def gold_recall_status(row, lexicon_terms):
    """Classify a gold correction's path through recall and selection.

    `outside_lexicon` means the exact gold replacement is not a loaded lexicon
    entry; it may still be a legitimate fixed-rule or model correction.
    """
    if row.get("expected") != "A" or row.get("asr_raw") == row.get("corrected"):
        return "not_applicable"
    trace = row.get("trace") or {}
    if trace.get("source_text") == row.get("corrected"):
        return "deterministic"
    if gold_candidate_recalled(row):
        return "recalled"
    if gold_candidate_dropped(row):
        return "top_k_truncated"
    if not gold_in_lexicon(row, lexicon_terms):
        return "outside_lexicon"
    if candidate_texts(row):
        return "in_lexicon_not_recalled_with_candidates"
    return "in_lexicon_not_recalled_no_candidate"


def compact_trace(trace):
    """Small persistent form for results.json; full evidence stays in cache."""
    if not trace:
        return None
    groups = []
    for group in trace.get("groups") or []:
        groups.append(
            {
                "start": group.get("start"),
                "end": group.get("end"),
                "original": group.get("original"),
                "selected": group.get("selected"),
                "decision": group.get("decision"),
                "reason": group.get("reason"),
                "candidates": [
                    {
                        "text": c.get("text"),
                        "source": c.get("source"),
                        "kind": c.get("kind"),
                        "pinyin_relation": c.get("pinyin_relation"),
                        "recall_rank": c.get("recall_rank"),
                        "model_gain": c.get("model_gain"),
                        "selected": c.get("selected"),
                    }
                    for c in (group.get("candidates") or [])
                ],
            }
        )
    return {
        "asr_text": trace.get("asr_text"),
        "source_text": trace.get("source_text"),
        "corrected_text": trace.get("corrected_text"),
        "groups": groups,
        "decisions": trace.get("decisions") or [],
        "recall_drops": trace.get("recall_drops") or [],
    }


def compact_result(row):
    result = dict(row)
    if "trace" in result:
        result["trace"] = compact_trace(result.get("trace"))
    return result


def compute_metrics(rows, lexicon_terms=None):
    exp_a = [r for r in rows if r["expected"] == "A"]
    exp_c = [r for r in rows if r["expected"] == "C"]
    exp_b = [r for r in rows if r["expected"] == "B"]
    a_ok = sum(1 for r in exp_a if r["output"] == r["corrected"])
    c_ok = sum(1 for r in exp_c if r["output"] == r["asr_raw"])
    a_fixed = [r for r in exp_a if r["asr_raw"] != r["corrected"]]
    a_fix_ok = sum(1 for r in a_fixed if r["output"] == r["corrected"])
    a_noop = [r for r in exp_a if r["asr_raw"] == r["corrected"]]
    a_false_edit = sum(1 for r in a_noop if r["output"] != r["corrected"])
    c_false_edit = len(exp_c) - c_ok

    # Candidate recall: only meaningful when there is a gold correction.
    recalled = [r for r in a_fixed if gold_candidate_recalled(r)]
    recall_misses = [r for r in a_fixed if not gold_candidate_recalled(r)]
    recall_miss_no_candidate = [r for r in recall_misses if not candidate_texts(r)]
    lexicon_known = lexicon_terms is not None
    recall_status = {
        r["id"]: (
            gold_recall_status(r, lexicon_terms)
            if lexicon_known
            else "lexicon_not_checked"
        )
        for r in recall_misses
    }
    recall_miss_top_k = [
        r for r in recall_misses if recall_status[r["id"]] == "top_k_truncated"
    ]
    recall_miss_in_lexicon = [
        r
        for r in recall_misses
        if recall_status[r["id"]].startswith("in_lexicon_")
    ]
    recall_miss_in_lexicon_no_candidate = [
        r
        for r in recall_misses
        if recall_status[r["id"]] == "in_lexicon_not_recalled_no_candidate"
    ]
    recall_miss_in_lexicon_with_candidates = [
        r
        for r in recall_misses
        if recall_status[r["id"]] == "in_lexicon_not_recalled_with_candidates"
    ]
    recall_miss_outside_lexicon = [
        r for r in recall_misses if recall_status[r["id"]] == "outside_lexicon"
    ]

    # Selection is measured only on samples whose gold answer reached Top-K.
    # Outcomes are disjoint: wrong automatic edits take precedence over a
    # simultaneous review marker, just as they do for B-tier reporting.
    selection_correct = sum(1 for r in recalled if r["output"] == r["corrected"])
    selection_wrong = sum(
        1
        for r in recalled
        if r["output"] not in (r["asr_raw"], r["corrected"])
    )
    selection_review = sum(
        1
        for r in recalled
        if r["output"] == r["asr_raw"] and row_needs_review(r)
    )
    selection_kept = len(recalled) - selection_correct - selection_wrong - selection_review

    auto_rows = [r for r in rows if row_auto_correct(r)]
    auto_ok = sum(1 for r in auto_rows if r["output"] == target_for(r))
    b_false_auto = sum(1 for r in exp_b if r["output"] != r["asr_raw"])
    # B outcomes are reported as one final state per row. An automatic edit is
    # the more severe outcome, so it takes precedence if another span in the
    # same row was also marked needs_review.
    b_review = sum(
        1
        for r in exp_b
        if r["output"] == r["asr_raw"] and row_needs_review(r)
    )
    b_keep = sum(
        1
        for r in exp_b
        if r["output"] == r["asr_raw"] and not row_needs_review(r)
    )
    ac_rows = exp_a + exp_c
    over_review = sum(1 for r in ac_rows if row_needs_review(r))

    edit_summary = summarize_edit_metrics(rows)
    edit_summary.pop("rows_detail", None)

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
        "b_total": len(exp_b),
        "b_review": b_review,
        "b_review_rate": b_review / len(exp_b) if exp_b else None,
        "b_false_auto": b_false_auto,
        "b_false_auto_rate": b_false_auto / len(exp_b) if exp_b else None,
        "b_keep": b_keep,
        "b_keep_rate": b_keep / len(exp_b) if exp_b else None,
        "ac_review": over_review,
        "ac_review_total": len(ac_rows),
        "ac_review_rate": over_review / len(ac_rows) if ac_rows else None,
        "recall_ok": len(recalled),
        "recall_total": len(a_fixed),
        "recall_rate": len(recalled) / len(a_fixed) if a_fixed else None,
        "recall_miss_no_candidate": len(recall_miss_no_candidate),
        "recall_miss_with_candidates": len(recall_misses) - len(recall_miss_no_candidate),
        "lexicon_checked": lexicon_known,
        "recall_miss_top_k": len(recall_miss_top_k),
        "recall_miss_in_lexicon": len(recall_miss_in_lexicon),
        "recall_miss_in_lexicon_no_candidate": len(recall_miss_in_lexicon_no_candidate),
        "recall_miss_in_lexicon_with_candidates": len(
            recall_miss_in_lexicon_with_candidates
        ),
        "recall_miss_outside_lexicon": len(recall_miss_outside_lexicon),
        "recall_miss_detail": [
            {"id": r["id"], "status": recall_status[r["id"]]}
            for r in recall_misses
        ],
        "selection_total": len(recalled),
        "selection_correct": selection_correct,
        "selection_review": selection_review,
        "selection_wrong": selection_wrong,
        "selection_kept": selection_kept,
        "selection_rate": (
            (selection_correct + selection_review) / len(recalled) if recalled else None
        ),
        "auto_total": len(auto_rows),
        "auto_ok": auto_ok,
        "auto_precision": auto_ok / len(auto_rows) if auto_rows else None,
        "changed": sum(1 for r in rows if r["output"] != r["asr_raw"]),
        "recall_miss_ids": [r["id"] for r in recall_misses],
        "review_ids": [r["id"] for r in rows if row_needs_review(r)],
        "edit_metrics": edit_summary,
    }


def print_decision_metrics(m, show_ids=False):
    if m["recall_total"]:
        print(
            f"候选召回率(A-fix): {m['recall_ok']}/{m['recall_total']} = "
            f"{m['recall_rate']:.1%}"
            f"（无候选 {m['recall_miss_no_candidate']}，有候选但未召回 "
            f"{m['recall_miss_with_candidates']}）"
        )
        if m.get("lexicon_checked"):
            print(
                f"  召回失败归因：词库外/固定规则/模型目标 "
                f"{m['recall_miss_outside_lexicon']}；词库内未召回 "
                f"{m['recall_miss_in_lexicon']}（Top-K 截断 "
                f"{m['recall_miss_top_k']}，无候选 "
                f"{m['recall_miss_in_lexicon_no_candidate']}，有其他候选 "
                f"{m['recall_miss_in_lexicon_with_candidates']}）"
            )
    if m["selection_total"]:
        print(
            f"候选选择准确率(已召回): {m['selection_correct'] + m['selection_review']}/"
            f"{m['selection_total']} = {m['selection_rate']:.1%}"
            f"（选对 {m['selection_correct']}，合理拒改 {m['selection_review']}，"
            f"保留未标记 {m['selection_kept']}，选错 {m['selection_wrong']}）"
        )
    if m["auto_total"]:
        print(
            f"自动修改精确率: {m['auto_ok']}/{m['auto_total']} = "
            f"{m['auto_precision']:.1%}"
        )
    if m["b_total"]:
        print(
            f"B 档：待确认且保留原文 {m['b_review']}/{m['b_total']} = "
            f"{m['b_review_rate']:.1%}；错误自动修改 "
            f"{m['b_false_auto']}/{m['b_total']} = "
            f"{m['b_false_auto_rate']:.1%}；保留原文未标记 "
            f"{m['b_keep']}/{m['b_total']} = {m['b_keep_rate']:.1%}"
        )
    if m["ac_review_total"]:
        print(
            f"A/C 档过度送复核率: {m['ac_review']}/{m['ac_review_total']} = "
            f"{m['ac_review_rate']:.1%}"
        )
    if show_ids and m["recall_miss_ids"]:
        print(f"召回未命中 id: {m['recall_miss_ids']}")
    if show_ids and m["review_ids"]:
        print(f"待确认 id: {m['review_ids']}")
    edit_summary = m.get("edit_metrics")
    if edit_summary and edit_summary.get("gold_edit_total"):
        print_edit_metrics(edit_summary)
