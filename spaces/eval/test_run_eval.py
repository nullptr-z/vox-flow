#!/usr/bin/env python3
"""Unit tests for eval-side recall/selection attribution helpers."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_eval  # noqa: E402


def a_row(**overrides):
    row = {
        "id": 1,
        "expected": "A",
        "asr_raw": "我问弱水山千。",
        "corrected": "我问弱水三千。",
        "output": "我问弱水三千。",
        "trace": {
            "source_text": "我问弱水山千。",
            "groups": [],
            "decisions": [],
            "recall_drops": [],
        },
    }
    row.update(overrides)
    return row


class LexiconPreflightTests(unittest.TestCase):
    def test_parse_tsv_and_json_lexicons(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tsv = root / "wow.txt"
            tsv.write_text(
                "ruoshui\t1\t弱水三千\nnot-chinese\tx\tabc\n",
                encoding="utf-8",
            )
            meme = root / "memes.json"
            meme.write_text(
                json.dumps({"entries": [{"t": "显眼包"}, {"t": "x"}]}),
                encoding="utf-8",
            )
            self.assertEqual(run_eval.parse_lexicon_terms(tsv), {"弱水三千"})
            self.assertEqual(run_eval.parse_lexicon_terms(meme), {"显眼包"})

    def test_gold_in_lexicon_same_length_replacement(self):
        row = a_row()
        self.assertTrue(run_eval.gold_in_lexicon(row, {"弱水三千"}))
        self.assertFalse(run_eval.gold_in_lexicon(row, {"弱水山前"}))

    def test_gold_in_lexicon_length_changing_replacement(self):
        row = a_row(
            asr_raw="我喜欢吃苹果派",
            corrected="我喜欢吃苹果",
            output="我喜欢吃苹果派",
        )
        row["trace"]["source_text"] = row["asr_raw"]
        self.assertTrue(run_eval.gold_in_lexicon(row, {"苹果"}))

    def test_gold_candidate_dropped_reconstructs_gold(self):
        row = a_row(output="我问弱水山千。")
        row["trace"]["recall_drops"] = [
            {
                "window": "弱水山千",
                "text": "弱水三千",
                "source": "hotword",
                "kind": "near_phrase",
                "prior_score": 42,
                "recall_rank": 9,
                "reason": "top_k",
            }
        ]
        self.assertTrue(run_eval.gold_candidate_dropped(row))
        self.assertEqual(
            run_eval.gold_recall_status(row, {"弱水三千"}), "top_k_truncated"
        )
        self.assertEqual(run_eval.candidate_drop_texts(row), ["弱水三千"])

    def test_lexicon_miss_is_not_reported_as_ranking_failure(self):
        row = a_row(output="我问弱水山千。")
        self.assertEqual(
            run_eval.gold_recall_status(row, set()), "outside_lexicon"
        )
        self.assertEqual(
            run_eval.gold_recall_status(row, {"弱水三千"}),
            "in_lexicon_not_recalled_no_candidate",
        )


class DecisionMetricTests(unittest.TestCase):
    def test_b_tier_has_three_disjoint_outcomes(self):
        rows = [
            {
                "id": 1,
                "expected": "B",
                "asr_raw": "甲",
                "corrected": "甲",
                "output": "甲",
                "trace": {"decisions": [{"decision": "needs_review"}]},
            },
            {
                "id": 2,
                "expected": "B",
                "asr_raw": "乙",
                "corrected": "乙",
                "output": "丙",
                "trace": {"decisions": [{"decision": "auto_correct"}]},
            },
            {
                "id": 3,
                "expected": "B",
                "asr_raw": "丁",
                "corrected": "丁",
                "output": "丁",
                "trace": {"decisions": [{"decision": "keep_original"}]},
            },
            {
                # Automatic editing is the severe outcome and takes precedence
                # even if another span in the same row asked for review.
                "id": 4,
                "expected": "B",
                "asr_raw": "戊",
                "corrected": "戊",
                "output": "己",
                "trace": {
                    "decisions": [
                        {"decision": "needs_review"},
                        {"decision": "auto_correct"},
                    ]
                },
            },
        ]
        metrics = run_eval.compute_metrics(rows)
        self.assertEqual(metrics["b_review"], 1)
        self.assertEqual(metrics["b_false_auto"], 2)
        self.assertEqual(metrics["b_keep"], 1)
        self.assertEqual(
            metrics["b_review"] + metrics["b_false_auto"] + metrics["b_keep"],
            metrics["b_total"],
        )

    def test_selection_outcomes_are_disjoint_with_review_marker(self):
        def recalled(**overrides):
            row = a_row(**overrides)
            row["trace"]["groups"] = [
                {
                    "start": 2,
                    "end": 6,
                    "original": "弱水山千",
                    "candidates": [{"text": "弱水三千"}],
                }
            ]
            return row

        wrong_and_review = recalled(
            id=1,
            output="完全无关",
            trace={
                "source_text": "我问弱水山千。",
                "groups": [
                    {
                        "start": 2,
                        "end": 6,
                        "original": "弱水山千",
                        "candidates": [{"text": "弱水三千"}],
                    }
                ],
                "decisions": [
                    {"decision": "needs_review"},
                    {"decision": "auto_correct"},
                ],
            },
        )
        raw_review = recalled(id=2, output="我问弱水山千。")
        raw_review["trace"]["decisions"] = [{"decision": "needs_review"}]
        raw_keep = recalled(id=3, output="我问弱水山千。")
        correct = recalled(id=4)
        metrics = run_eval.compute_metrics(
            [wrong_and_review, raw_review, raw_keep, correct]
        )
        self.assertEqual(metrics["selection_correct"], 1)
        self.assertEqual(metrics["selection_review"], 1)
        self.assertEqual(metrics["selection_wrong"], 1)
        self.assertEqual(metrics["selection_kept"], 1)
        self.assertEqual(
            metrics["selection_correct"]
            + metrics["selection_review"]
            + metrics["selection_wrong"]
            + metrics["selection_kept"],
            metrics["selection_total"],
        )

    def test_recall_attribution_counts(self):
        missing = a_row(id=1, output="我问弱水山千。")
        truncated = a_row(id=2, output="我问弱水山千。")
        truncated["trace"]["recall_drops"] = [
            {"window": "弱水山千", "text": "弱水三千"}
        ]
        outside = a_row(
            id=3,
            asr_raw="丙",
            corrected="丁",
            output="丙",
            trace={"source_text": "丙", "groups": [], "decisions": []},
        )
        metrics = run_eval.compute_metrics(
            [missing, truncated, outside], {"弱水三千"}
        )
        self.assertTrue(metrics["lexicon_checked"])
        self.assertEqual(metrics["recall_miss_top_k"], 1)
        self.assertEqual(metrics["recall_miss_in_lexicon_no_candidate"], 1)
        self.assertEqual(metrics["recall_miss_outside_lexicon"], 1)
        self.assertEqual(
            {d["id"]: d["status"] for d in metrics["recall_miss_detail"]},
            {
                1: "in_lexicon_not_recalled_no_candidate",
                2: "top_k_truncated",
                3: "outside_lexicon",
            },
        )


if __name__ == "__main__":
    unittest.main()
