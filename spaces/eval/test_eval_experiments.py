#!/usr/bin/env python3
"""Unit tests for stage-A alignment, attribution, and experiment construction."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edit_alignment import (
    align_texts,
    alignment_from_gold_edits,
    apply_edit_dicts,
)  # noqa: E402
from edit_metrics import (
    ALIGNMENT_REVIEW,
    CAPABILITY_UNSUPPORTED,
    LIFECYCLE_STAGES,
    OUT_OF_SCOPE_PUNCTUATION,
    attribute_row,
    gold_alignment,
    summarize,
)  # noqa: E402
from eval_experiments import (  # noqa: E402
    CHALLENGE_GROUPS,
    ExperimentError,
    _compose_frozen_output,
    _oracle_construction,
    _residual_candidates,
    _supported_gold_edits,
    build_anchor_context,
    challenge_coverage,
    freeze_candidates,
    lifecycle_by_challenge_group,
    load_challenge,
    oracle_requests,
    stage_a_diagnosis,
)
from experiment_metrics import (  # noqa: E402
    anchor_records,
    compare_outcomes,
    compare_runs,
    residual_records,
    stop_reasons,
)
from collect_challenge import (  # noqa: E402
    collect_log_pairs,
    promote_reviewed,
    write_review_worksheet,
)


def base_row(**overrides):
    row = {
        "id": 1,
        "expected": "A",
        "asr_raw": "我问弱水山千。",
        "corrected": "我问弱水三千。",
        "output": "我问弱水三千。",
        "target": "我问弱水三千。",
        "trace": {
            "source_text": "我问弱水山千。",
            "corrected_text": "我问弱水三千。",
            "groups": [],
            "decisions": [],
            "recall_drops": [],
            "lifecycle": [],
        },
    }
    row.update(overrides)
    return row


def candidate(**overrides):
    value = {
        "text": "弱水三千",
        "source": "hotword",
        "kind": "strict",
        "exact_pinyin": True,
        "pinyin_relation": "same_pinyin_same_tone",
        "tone_diff_count": 0,
        "near_count": 0,
        "changed_count": 1,
        "canonical": True,
        "general_vocabulary": False,
        "prior_score": 100,
        "model_gain": 3.0,
        "context_supported": False,
        "recall_rank": 1,
        "decision_threshold": 0.0,
        "evidence": {"total": 5.0},
        "selected": True,
    }
    value.update(overrides)
    return value


def auto_group(**overrides):
    group = {
        "start": 2,
        "end": 6,
        "original": "弱水山千",
        "selected": "弱水三千",
        "decision": "auto_correct",
        "reason": "best_candidate_clearly_beats_original",
        "candidates": [candidate()],
    }
    group.update(overrides)
    return group


class AlignmentTests(unittest.TestCase):
    def test_multiple_equal_length_edits_are_separate(self):
        source = "我问弱水山千，因该去哪。"
        gold = "我问弱水三千，应该去哪。"
        alignment = align_texts(source, gold)
        self.assertEqual(
            [(e.source_start, e.source_end, e.source_text, e.gold_text, e.type)
             for e in alignment.edits],
            [(4, 5, "山", "三", "replace"), (7, 8, "因", "应", "replace")],
        )
        self.assertEqual(
            apply_edit_dicts(source, [e.to_dict() for e in alignment.edits]), gold
        )

    def test_insert_and_length_change_are_not_supported(self):
        inserted = align_texts("甲乙", "甲X乙")
        self.assertEqual([(e.type, e.source_start, e.gold_text) for e in inserted.edits],
                         [("insert", 1, "X")])
        self.assertFalse(inserted.edits[0].supported)

        changed = align_texts("甲乙", "甲丙丁")
        self.assertEqual([e.type for e in changed.edits], ["replace_length_change"])
        self.assertFalse(changed.edits[0].supported)

    def test_unsupported_edit_ambiguity_does_not_block_supported_oracle(self):
        row = base_row(
            asr_raw="弱水山千，用板条箱换期内必活诀",
            corrected="弱水三千，用板条箱换取青睐币换取",
            output="弱水山千，用板条箱换期内必活诀",
            trace={"source_text": "弱水山千，用板条箱换期内必活诀", "groups": [],
                   "decisions": [], "recall_drops": [], "lifecycle": []},
        )
        alignment = gold_alignment(row)
        self.assertTrue(alignment.ambiguous)
        self.assertFalse(alignment.supported_ambiguous)
        self.assertEqual(
            [(e.source_text, e.gold_text) for e in alignment.supported_edits],
            [("山", "三")],
        )
        edits, unsupported, ambiguous = _supported_gold_edits(row)
        self.assertFalse(ambiguous)
        self.assertEqual([(e["source_text"], e["gold_text"]) for e in edits],
                         [("山", "三")])
        self.assertGreaterEqual(unsupported, 1)

    def test_repeated_character_lcs_is_marked_ambiguous(self):
        alignment = align_texts("ab", "ba")
        self.assertTrue(alignment.ambiguous)
        self.assertTrue(all(e.alignment_ambiguous for e in alignment.edits))

    def test_manual_gold_edits_override_lcs_and_rebuild_gold(self):
        source = "猿踏克"
        gold = "幻视、美国"
        manual = [
            {"source_start": 1, "source_end": 3,
             "source_text": "踏克", "gold_text": "美国"},
            {"source_start": 0, "source_end": 1,
             "source_text": "猿", "gold_text": "幻视"},
            {"source_start": 1, "source_end": 1, "gold_text": "、"},
        ]
        alignment = alignment_from_gold_edits(source, gold, manual)
        self.assertTrue(alignment.manual)
        self.assertFalse(alignment.ambiguous)
        self.assertEqual(
            [
                (e.source_start, e.source_end, e.source_text,
                 e.gold_start, e.gold_end, e.gold_text, e.type)
                for e in alignment.edits
            ],
            [
                (0, 1, "猿", 0, 2, "幻视", "replace_length_change"),
                (1, 1, "", 2, 3, "、", "insert"),
                (1, 3, "踏克", 3, 5, "美国", "replace"),
            ],
        )
        self.assertEqual(
            apply_edit_dicts(source, [e.to_dict() for e in alignment.edits]),
            gold,
        )

        row = base_row(
            asr_raw=source,
            corrected=gold,
            output=source,
            gold_edits=manual,
            trace={"source_text": source, "groups": [], "decisions": [],
                   "recall_drops": [], "lifecycle": []},
        )
        from_gold = gold_alignment(row)
        self.assertTrue(from_gold.manual)
        self.assertEqual(
            [(e.source_text, e.gold_text) for e in from_gold.edits],
            [("猿", "幻视"), ("", "、"), ("踏克", "美国")],
        )

    def test_manual_gold_edits_reject_stale_or_non_rebuilding_spans(self):
        with self.assertRaises(ValueError):
            alignment_from_gold_edits(
                "abc", "axc",
                [{"source_start": 0, "source_end": 1,
                  "source_text": "a", "gold_text": "x"}],
            )
        with self.assertRaises(ValueError):
            alignment_from_gold_edits(
                "abc", "axc",
                [{"source_start": 0, "source_end": 1,
                  "source_text": "b", "gold_text": "x"}],
            )
        with self.assertRaises(ValueError):
            alignment_from_gold_edits(
                "abc", "axc",
                [{"source_start": 0, "source_end": 2,
                  "source_text": "ab", "gold_text": "x"}],
            )
        with self.assertRaises(ValueError):
            alignment_from_gold_edits(
                "abc", "abc",
                [{"source_start": 0, "source_end": 1,
                  "source_text": "a", "gold_text": "a"}],
            )

        inferred = alignment_from_gold_edits(
            "abc", "axc",
            [{"source_start": 1, "source_end": 2, "gold_text": "x"}],
        )
        self.assertEqual(inferred.edits[0].source_text, "b")


class EditAttributionTests(unittest.TestCase):
    def test_lifecycle_distinguishes_top_k_from_candidate_scoring(self):
        row = base_row(output="我问弱水山千。")
        row["trace"]["lifecycle"] = [
            {
                "round": 1,
                "start": 4,
                "end": 5,
                "replacement": "三",
                "candidate_source": "hotword",
                "stage": "top_k_truncated",
                "accepted": False,
                "reason": "top_k",
            }
        ]
        item = attribute_row(row)["gold_edits"][0]
        self.assertEqual(item["stage"], "top_k_truncated")
        self.assertFalse(item["recalled"])
        self.assertFalse(item["fixed"])

        row["trace"]["lifecycle"][0]["stage"] = "score_rejected"
        item = attribute_row(row)["gold_edits"][0]
        self.assertEqual(item["stage"], "score_rejected")
        self.assertTrue(item["recalled"])

    def test_multiple_candidates_cover_multiple_gold_edits(self):
        row = base_row(
            asr_raw="弱水山千因该",
            corrected="弱水三千应该",
            output="弱水山千因该",
            trace={
                "source_text": "弱水山千因该",
                "groups": [
                    {
                        "start": 0,
                        "end": 4,
                        "candidates": [{"text": "弱水三千", "source": "hotword"}],
                    },
                    {
                        "start": 4,
                        "end": 6,
                        "candidates": [{"text": "应该", "source": "exact_typo"}],
                    },
                ],
                "decisions": [],
                "recall_drops": [],
            },
        )
        attribution = attribute_row(row)
        self.assertEqual(attribution["supported_count"], 2)
        self.assertEqual(attribution["recalled_count"], 2)
        self.assertEqual(attribution["residual_count"], 2)

    def test_punctuation_edits_are_listed_outside_correction_residual(self):
        inserted = base_row(
            asr_raw="你好世界",
            corrected="你好，世界。",
            output="你好世界",
            gold_edits=[
                {"source_start": 2, "source_end": 2,
                 "source_text": "", "gold_text": "，"},
                {"source_start": 4, "source_end": 4,
                 "source_text": "", "gold_text": "。"},
            ],
            trace={"source_text": "你好世界", "groups": [], "decisions": [],
                   "recall_drops": [], "lifecycle": []},
        )
        replaced = base_row(
            asr_raw="甲，乙",
            corrected="甲。乙",
            output="甲，乙",
            gold_edits=[
                {"source_start": 1, "source_end": 2,
                 "source_text": "，", "gold_text": "。"},
            ],
            trace={"source_text": "甲，乙", "groups": [], "decisions": [],
                   "recall_drops": [], "lifecycle": []},
        )
        for row in (inserted, replaced):
            attribution = attribute_row(row)
            self.assertTrue(
                all(not item["in_scope"] for item in attribution["gold_edits"])
            )
            self.assertTrue(
                all(
                    item["stage"] == OUT_OF_SCOPE_PUNCTUATION
                    for item in attribution["gold_edits"]
                )
            )
            self.assertEqual(attribution["residual_count"], 0)
            edits, unsupported, ambiguous = _supported_gold_edits(row)
            self.assertEqual(edits, [])
            self.assertEqual(unsupported, 0)
            self.assertFalse(ambiguous)

        summary = summarize([inserted, replaced])
        self.assertEqual(summary["gold_edit_total"], 3)
        self.assertEqual(summary["actionable_edit_total"], 0)
        self.assertEqual(summary["out_of_scope_punctuation"], 3)
        self.assertEqual(summary["unsupported_edit_total"], 0)
        self.assertEqual(summary["residual_count"], 0)
        self.assertEqual(summary["stage_counts"][OUT_OF_SCOPE_PUNCTUATION], 3)
        self.assertNotIn(
            OUT_OF_SCOPE_PUNCTUATION, summary["residual_stage_counts"]
        )

    def test_unsupported_splits_alignment_review_from_real_capability_gap(self):
        ambiguous = base_row(
            asr_raw="ab",
            corrected="ba",
            output="ab",
            trace={"source_text": "ab", "groups": [], "decisions": [],
                   "recall_drops": [], "lifecycle": []},
        )
        ambiguous_attr = attribute_row(ambiguous)
        self.assertTrue(ambiguous_attr["gold_edits"])
        self.assertTrue(
            all(
                item["stage"] == ALIGNMENT_REVIEW
                for item in ambiguous_attr["gold_edits"]
            )
        )
        self.assertEqual(ambiguous_attr["alignment_review_count"], 2)
        self.assertEqual(ambiguous_attr["capability_unsupported_count"], 0)
        self.assertEqual(ambiguous_attr["residual_count"], 0)

        capability = base_row(
            asr_raw="甲乙",
            corrected="甲丙丁",
            output="甲乙",
            trace={"source_text": "甲乙", "groups": [], "decisions": [],
                   "recall_drops": [], "lifecycle": []},
        )
        capability_attr = attribute_row(capability)
        self.assertEqual(
            [item["stage"] for item in capability_attr["gold_edits"]],
            [CAPABILITY_UNSUPPORTED],
        )
        self.assertEqual(capability_attr["capability_unsupported_count"], 1)
        self.assertEqual(capability_attr["residual_count"], 1)

        summary = summarize([ambiguous, capability])
        self.assertEqual(summary["alignment_review_count"], 2)
        self.assertEqual(summary["capability_unsupported_edit_total"], 1)
        self.assertEqual(summary["residual_count"], 1)
        self.assertEqual(
            summary["stage_counts"][ALIGNMENT_REVIEW], 2
        )
        self.assertNotIn(
            ALIGNMENT_REVIEW, summary["residual_stage_counts"]
        )


class AnchorAndResidualTests(unittest.TestCase):
    def test_only_fixed_rule_or_full_lexicon_exact_homophone_is_anchor(self):
        row = base_row()
        row["trace"]["groups"] = [auto_group()]
        row["trace"]["decisions"] = [
            {"decision": "auto_correct", "start": 2, "end": 6, "selected": "弱水三千"}
        ]
        anchors = anchor_records(row)
        self.assertEqual(len(anchors), 1)
        self.assertTrue(anchors[0]["correct"])
        self.assertEqual(anchors[0]["reason"], "lexicon_exact_homophone")

        row["trace"]["groups"][0]["candidates"] = [
            candidate(kind="near_phrase", exact_pinyin=False)
        ]
        self.assertEqual(anchor_records(row), [])

        row["trace"]["groups"][0]["candidates"] = [
            candidate(source="model", kind=None)
        ]
        self.assertEqual(anchor_records(row), [])

        row["trace"]["groups"][0]["candidates"] = [
            candidate(source="exact_typo", kind=None, exact_pinyin=False)
        ]
        self.assertEqual(len(anchor_records(row)), 1)

    def test_b_tier_anchor_is_an_error_even_without_unique_gold(self):
        row = base_row(
            expected="B",
            asr_raw="弱水山千。",
            corrected="弱水山千。",
            output="弱水三千。",
            ambiguity_note="歧义",
        )
        row["trace"]["groups"] = [auto_group()]
        row["trace"]["decisions"] = [
            {"decision": "auto_correct", "start": 2, "end": 6, "selected": "弱水三千"}
        ]
        anchors = anchor_records(row)
        self.assertEqual(len(anchors), 1)
        self.assertFalse(anchors[0]["correct"])

    def test_residual_excludes_auto_and_empty_keep_original(self):
        row = base_row()
        row["trace"]["groups"] = [
            auto_group(),
            {
                "start": 7,
                "end": 9,
                "decision": "needs_review",
                "candidates": [candidate(text="应该")],
            },
            {
                "start": 10,
                "end": 12,
                "decision": "keep_original",
                "candidates": [candidate(text="甲")],
            },
            {
                "start": 13,
                "end": 15,
                "decision": "keep_original",
                "candidates": [],
            },
        ]
        self.assertEqual(
            [(r["start"], r["reason"]) for r in residual_records(row)],
            [(7, "needs_review"), (10, "keep_original_with_candidates")],
        )


class DeterminismTests(unittest.TestCase):
    def test_same_trace_passes_and_candidate_order_change_fails(self):
        first = base_row()
        first["trace"]["groups"] = [auto_group()]
        second = json.loads(json.dumps(first))
        self.assertTrue(compare_runs([first], [second])["passed"])

        second["trace"]["groups"][0]["candidates"] = [
            candidate(text="弱水三千"), candidate(text="弱水山前")
        ]
        report = compare_runs([first], [second])
        self.assertFalse(report["passed"])
        self.assertIn("candidates", report["differences"][0]["diff"][0])

    def test_rerun_ignores_generation_only_events_but_not_scoring(self):
        first = base_row()
        first["trace"]["context_text"] = "我问弱水山千。"
        first["trace"]["lifecycle"] = [
            {"stage": "not_generated", "start": 4, "end": 5, "replacement": "三"}
        ]
        second = json.loads(json.dumps(first))
        second["trace"]["lifecycle"] = []
        self.assertFalse(compare_runs([first], [second])["passed"])
        self.assertTrue(compare_runs([first], [second], rerun=True)["passed"])


class FrozenRequestTests(unittest.TestCase):
    def test_freeze_uses_lifecycle_candidate_order_and_threshold(self):
        row = base_row()
        row["trace"]["groups"] = [
            auto_group(
                candidates=[
                    candidate(text="弱水三千", decision_threshold=1.5),
                    candidate(text="弱水山前", selected=False, decision_threshold=2.5),
                ]
            )
        ]
        row["trace"]["lifecycle"] = [
            {"stage": "score_rejected", "start": 2, "end": 6,
             "replacement": "弱水山前", "candidate_source": "hotword"},
            {"stage": "auto_correct", "start": 2, "end": 6,
             "replacement": "弱水三千", "candidate_source": "hotword"},
        ]
        frozen = freeze_candidates(row)
        self.assertEqual([c["replacement"] for c in frozen], ["弱水山前", "弱水三千"])
        self.assertEqual([c["decision_threshold"] for c in frozen], [2.5, 1.5])

    def test_freeze_preserves_duplicate_candidate_occurrences(self):
        row = base_row()
        row["trace"]["groups"] = [
            auto_group(
                candidates=[candidate(text="应该", source="model", selected=False)]
            )
        ]
        row["trace"]["lifecycle"] = [
            {"stage": "score_rejected", "start": 2, "end": 6,
             "replacement": "应该", "candidate_source": "model"},
            {"stage": "score_rejected", "start": 2, "end": 6,
             "replacement": "应该", "candidate_source": "model"},
        ]
        frozen = freeze_candidates(row)
        self.assertEqual(len(frozen), 2)
        self.assertEqual([c["replacement"] for c in frozen], ["应该", "应该"])

    def test_anchor_context_restores_non_anchor_auto_output(self):
        row = base_row(
            asr_raw="弱水山千因该。",
            corrected="弱水三千应该。",
            output="弱水三千应该。",
        )
        row["trace"] = {
            "source_text": "弱水山千因该。",
            "corrected_text": "弱水三千应该。",
            "groups": [
                auto_group(start=0, end=4, original="弱水山千", selected="弱水三千"),
                auto_group(
                    start=4,
                    end=6,
                    original="因该",
                    selected="应该",
                    candidates=[candidate(text="应该", source="model", kind=None)],
                ),
            ],
            "decisions": [
                {"decision": "auto_correct", "start": 0, "end": 4},
                {"decision": "auto_correct", "start": 4, "end": 6},
            ],
        }
        context, anchors = build_anchor_context(row)
        self.assertEqual(context, "弱水三千因该。")
        self.assertEqual(len(anchors), 1)

    def test_residual_candidates_exclude_frozen_auto_spans(self):
        row = base_row()
        row["trace"]["groups"] = [
            auto_group(),
            {
                "start": 7,
                "end": 9,
                "decision": "needs_review",
                "candidates": [candidate(text="应该", source="model")],
            },
        ]
        row["trace"]["lifecycle"] = [
            {"stage": "auto_correct", "start": 2, "end": 6,
             "replacement": "弱水三千", "candidate_source": "hotword"},
            {"stage": "selected_demoted_review", "start": 7, "end": 9,
             "replacement": "应该", "candidate_source": "model"},
        ]
        candidates, auto_spans, residual = _residual_candidates(row)
        self.assertEqual(auto_spans, [(2, 6)])
        self.assertEqual(residual, [(7, 9)])
        self.assertEqual([c["replacement"] for c in candidates], ["应该"])

    def test_compose_keeps_non_anchor_auto_and_applies_residual(self):
        base = base_row(
            asr_raw="弱水山千因该。",
            corrected="弱水三千应该。",
            output="弱水三千应该。",
            target="弱水三千应该。",
        )
        base["trace"] = {
            "source_text": "弱水山千因该。",
            "corrected_text": "弱水三千应该。",
            "groups": [
                auto_group(start=0, end=4, original="弱水山千", selected="弱水三千"),
                auto_group(
                    start=4,
                    end=6,
                    original="因该",
                    selected="应该",
                    candidates=[candidate(text="应该", source="model")],
                ),
            ],
            "decisions": [],
        }
        experiment = {
            "id": 1,
            "output": "弱水山千应该。",
            "trace": {
                "source_text": "弱水山千因该。",
                "corrected_text": "弱水山千应该。",
                "decisions": [
                    {"decision": "auto_correct", "start": 4, "end": 6,
                     "selected": "应该"}
                ],
            },
        }
        composed = _compose_frozen_output(base, experiment)
        self.assertEqual(composed["output"], "弱水三千应该。")
        self.assertTrue(composed["pass"])

    def test_oracle_requests_only_supported_gold_edits(self):
        row = base_row(
            asr_raw="甲乙",
            corrected="甲X乙",
            output="甲乙",
            trace={"source_text": "甲乙", "groups": [], "decisions": []},
        )
        fields, coverage = oracle_requests([row], "candidate_library")
        self.assertEqual(fields, {})
        self.assertEqual(coverage["target_rows"], 0)


class OutcomeTests(unittest.TestCase):
    def test_gain_degradation_and_new_auto_precision(self):
        baseline = base_row(id=1, output="我问弱水山千。")
        baseline["trace"]["corrected_text"] = baseline["output"]
        fixed = base_row(id=1, output="我问弱水三千。")
        summary = compare_outcomes([baseline], [fixed], "test")
        self.assertEqual(summary["gain_edits"], 1)
        self.assertEqual(summary["degradation_edits"], 0)
        self.assertEqual(summary["new_auto_correct"], 1)
        self.assertEqual(summary["new_auto_false"], 0)
        self.assertEqual(summary["new_auto_precision"], 1.0)
        self.assertEqual(len(summary["new_auto_details"]), 1)
        self.assertEqual(summary["new_false_auto_details"], [])

        back = compare_outcomes([fixed], [baseline], "back")
        self.assertEqual(back["degradation_edits"], 1)
        self.assertEqual(back["new_auto_false"], 0)


class OracleConstructionTests(unittest.TestCase):
    def test_constructed_counter_matches_failure_details(self):
        base_not_reached = base_row(
            id=1,
            asr_raw="甲乙",
            corrected="甲X",
            output="甲乙",
            trace={
                "source_text": "甲乙",
                "corrected_text": "甲乙",
                "groups": [],
                "decisions": [],
                "recall_drops": [],
                "lifecycle": [],
            },
        )
        oracle_not_reached = dict(base_not_reached)
        base_score_rejected = base_row(
            id=2,
            asr_raw="丙丁",
            corrected="丙Y",
            output="丙丁",
            trace={
                "source_text": "丙丁",
                "corrected_text": "丙丁",
                "groups": [],
                "decisions": [],
                "recall_drops": [],
                "lifecycle": [],
            },
        )
        oracle_score_rejected = base_row(
            id=2,
            asr_raw="丙丁",
            corrected="丙Y",
            output="丙丁",
            trace={
                "source_text": "丙丁",
                "corrected_text": "丙丁",
                "groups": [],
                "decisions": [],
                "recall_drops": [],
                "lifecycle": [
                    {
                        "start": 1,
                        "end": 2,
                        "replacement": "Y",
                        "stage": "score_rejected",
                        "source": "model",
                    }
                ],
            },
        )

        counts = _oracle_construction(
            [base_not_reached, base_score_rejected],
            [oracle_not_reached, oracle_score_rejected],
        )

        self.assertEqual(counts["supported_gold_edits"], 2)
        self.assertEqual(counts["reached_candidate_library"], 1)
        self.assertEqual(counts["constructed_not_fixed"], 1)
        self.assertEqual(len(counts["not_reached_details"]), 1)
        self.assertEqual(len(counts["constructed_not_fixed_details"]), 1)
        self.assertEqual(
            counts["constructed_not_fixed_details"][0]["stage"],
            "score_rejected",
        )


class ChallengeTests(unittest.TestCase):
    def test_empty_and_unreviewed_challenge_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "challenge.jsonl"
            path.write_text("", encoding="utf-8")
            with self.assertRaises(ExperimentError):
                load_challenge(path)
            path.write_text(
                json.dumps({"id": 1, "asr_raw": "甲", "expected": "A",
                            "corrected": "甲", "review_status": "draft"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ExperimentError):
                load_challenge(path)

    def test_reviewed_b_tier_requires_ambiguity_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "challenge.jsonl"
            row = {"id": 1, "asr_raw": "甲", "expected": "B",
                   "corrected": "甲", "review_status": "reviewed",
                   "reviewed_by": "tester", "reviewed_at": "2026-12-30",
                   "challenge_group": "proper_hotword_ambiguous"}
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ExperimentError):
                load_challenge(path)
            row["ambiguity_note"] = "两种专名都可能"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual(len(load_challenge(path)), 1)

    def test_source_types_are_validated_and_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "challenge.jsonl"
            real = {
                "id": "real-1", "asr_raw": "甲", "corrected": "甲",
                "expected": "C", "review_status": "reviewed",
                "reviewed_by": "tester", "reviewed_at": "2026-12-30",
                "challenge_group": "clean_long",
            }
            synthetic = dict(real, id="synth-1", source_type="synthetic_tts_stt")
            path.write_text(
                json.dumps(real) + "\n" + json.dumps(synthetic) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(len(load_challenge(path)), 2)
            self.assertEqual(
                [row["id"] for row in load_challenge(path, source="real_asr")],
                ["real-1"],
            )
            self.assertEqual(
                [
                    row["id"]
                    for row in load_challenge(path, source="synthetic_tts_stt")
                ],
                ["synth-1"],
            )
            self.assertEqual(len(load_challenge(path, source="all")), 2)
            coverage = challenge_coverage(load_challenge(path))
            self.assertEqual(coverage["by_source"]["real_asr"]["rows"], 1)
            self.assertEqual(
                coverage["by_source"]["synthetic_tts_stt"]["rows"], 1
            )

            synthetic["source_type"] = "unknown"
            path.write_text(json.dumps(synthetic) + "\n", encoding="utf-8")
            with self.assertRaises(ExperimentError):
                load_challenge(path)

    def test_manual_gold_edits_are_validated_on_load(self):
        row = {
            "id": "real-gold",
            "asr_raw": "猿踏克",
            "corrected": "幻视、美国",
            "expected": "A",
            "review_status": "reviewed",
            "reviewed_by": "tester",
            "reviewed_at": "2026-12-30",
            "challenge_group": "multi_error_long",
            "gold_edits": [
                {"source_start": 0, "source_end": 1,
                 "source_text": "猿", "gold_text": "幻视"},
                {"source_start": 1, "source_end": 1,
                 "source_text": "", "gold_text": "、"},
                {"source_start": 1, "source_end": 3,
                 "source_text": "踏克", "gold_text": "美国"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "challenge.jsonl"
            path.write_text(
                json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            self.assertEqual(len(load_challenge(path)), 1)

            bad = dict(
                row,
                gold_edits=[
                    {"source_start": 0, "source_end": 1,
                     "source_text": "猿", "gold_text": "猫"},
                ],
            )
            path.write_text(
                json.dumps(bad, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ExperimentError):
                load_challenge(path)

            mismatch = dict(row, source_text="猿踏克！")
            path.write_text(
                json.dumps(mismatch, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ExperimentError):
                load_challenge(path)

            non_a = dict(row, expected="B", ambiguity_note="两种都可能")
            path.write_text(
                json.dumps(non_a, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ExperimentError):
                load_challenge(path)


class LifecycleAndChallengeCoverageTests(unittest.TestCase):
    def test_lifecycle_counts_include_all_seven_stages(self):
        row = base_row(output="我问弱水三千。")
        summary = summarize([row])
        self.assertTrue(set(LIFECYCLE_STAGES).issubset(summary["stage_counts"]))
        self.assertTrue(
            set(LIFECYCLE_STAGES).issubset(summary["residual_stage_counts"])
        )
        self.assertEqual(summary["stage_counts"]["not_generated"], 1)

    def test_challenge_coverage_and_group_lifecycle(self):
        rows = [
            base_row(id=1, challenge_group="multi_error_long"),
            base_row(id=2, challenge_group="few_error_fixed"),
            base_row(id=3, challenge_group="proper_hotword_ambiguous"),
        ]
        coverage = challenge_coverage(rows)
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["missing_groups"], ["clean_long"])
        grouped = lifecycle_by_challenge_group(rows)
        self.assertEqual(grouped["multi_error_long"]["rows"], 1)
        self.assertEqual(grouped["clean_long"], {"rows": 0})
        self.assertTrue(
            set(LIFECYCLE_STAGES).issubset(
                grouped["multi_error_long"]["stage_counts"]
            )
        )

    def test_stage_a_diagnosis_separates_candidate_context_and_selection(self):
        candidate_gain = {
            "candidate_library": {
                "net_edit_gain": 2,
                "constructed_not_fixed": 0,
            }
        }
        diagnosis = stage_a_diagnosis(candidate_gain, {})
        self.assertEqual(
            diagnosis["recommendation"], "fix_candidate_generation_or_admission"
        )

        context_gain = {
            "context_oracle": {"all_gold": {"net_edit_gain": 1}}
        }
        diagnosis = stage_a_diagnosis({}, context_gain)
        self.assertEqual(diagnosis["recommendation"], "reconsider_second_round")

        selection = {
            "candidate_library": {
                "net_edit_gain": 0,
                "constructed_not_fixed": 1,
            }
        }
        diagnosis = stage_a_diagnosis(selection, {})
        self.assertEqual(diagnosis["recommendation"], "fix_scoring_or_selection")

        diagnosis = stage_a_diagnosis({}, {})
        self.assertEqual(diagnosis["recommendation"], "no_second_round_evidence")

        mixed = {
            "candidate_library": {
                "net_edit_gain": 6,
                "constructed_not_fixed": 6,
                "construction": {
                    "not_reached_details": [
                        {"stage": "not_generated"},
                        {"stage": "admission_rejected"},
                        {"stage": "not_generated"},
                    ]
                },
            }
        }
        context = {"context_oracle": {"all_gold": {"net_edit_gain": 21}}}
        diagnosis = stage_a_diagnosis(mixed, context)
        self.assertEqual(
            diagnosis["findings"],
            [
                "candidate_supply_or_admission",
                "scoring_or_selection",
                "context_oracle_gain",
            ],
        )
        self.assertEqual(diagnosis["candidate_not_reached"], 3)
        self.assertEqual(
            diagnosis["candidate_not_reached_by_stage"],
            {"admission_rejected": 1, "not_generated": 2},
        )
        self.assertEqual(
            diagnosis["recommendation"],
            "reconsider_second_round_after_first_round_fixes",
        )

    def test_incomplete_coverage_is_a_stop_reason(self):
        reasons = stop_reasons(
            {"passed": True},
            coverage={
                "complete": False,
                "missing_groups": ["clean_long"],
            },
        )
        self.assertEqual(reasons[0]["code"], "challenge_coverage_incomplete")


class ChallengeCollectionTests(unittest.TestCase):
    def test_collect_dedupes_real_pairs_and_promote_requires_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "voxflow.log"
            log.write_text(
                "1798600000.000 zh correction: 什幺 -> 什么\n"
                "1798600001.000 zh correction: 什幺 -> 什么\n"
                "1798600002.000 correction (0.1s): 弱水山千 -> 弱水山前\n",
                encoding="utf-8",
            )
            rows = collect_log_pairs(log)
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(rows[0]["source"]["occurrences"]), 2)
            self.assertTrue(all(r["review_status"] == "pending" for r in rows))
            self.assertIsNone(rows[0]["corrected"])
            self.assertEqual(rows[0]["first_round_output"], "什么")

            review = tmp / "review.jsonl"
            write_review_worksheet(rows, review)
            with self.assertRaises(ValueError):
                promote_reviewed(review, tmp / "challenge.jsonl")

            reviewed = dict(rows[0])
            reviewed.update(
                review_status="reviewed",
                reviewed_by="tester",
                reviewed_at="2026-12-30",
                expected="A",
                corrected="什么",
                challenge_group="few_error_fixed",
            )
            reviewed["id"] = "real-1"
            review.write_text(
                json.dumps(reviewed, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            result = promote_reviewed(review, tmp / "challenge.jsonl")
            self.assertEqual(result["reviewed"], 1)
            self.assertEqual(len(load_challenge(tmp / "challenge.jsonl")), 1)


if __name__ == "__main__":
    unittest.main()