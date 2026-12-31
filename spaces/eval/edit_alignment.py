#!/usr/bin/env python3
"""Deterministic multi-edit alignment for correction evaluation.

The aligner produces a reviewable draft, not a claim of linguistic truth.  It
uses character-level LCS so a sentence with several gold edits does not get
misclassified merely because no single candidate can produce the whole gold
sentence.  Ambiguous LCS paths are surfaced for human review.
"""

from dataclasses import dataclass, replace
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple


EDIT_TYPES = ("replace", "insert", "delete", "replace_length_change")


def is_punctuation_text(text: str) -> bool:
    """Whether every character is punctuation (Unicode category P*)."""
    return bool(text) and all(
        unicodedata.category(char).startswith("P") for char in text
    )


def is_punctuation_only_change(source_text: str, gold_text: str) -> bool:
    """A punctuation insertion, deletion, or punctuation-to-punctuation edit."""
    if not source_text and not gold_text:
        return False
    if source_text and gold_text:
        return is_punctuation_text(source_text) and is_punctuation_text(gold_text)
    return is_punctuation_text(source_text or gold_text)


@dataclass(frozen=True)
class Edit:
    source_start: int
    source_end: int
    source_text: str
    gold_start: int
    gold_end: int
    gold_text: str
    type: str
    alignment_ambiguous: bool = False

    @property
    def supported(self) -> bool:
        """Whether the current candidate library can express this edit shape."""
        return self.type == "replace"

    @property
    def punctuation_only(self) -> bool:
        """Whether this edit only inserts, deletes, or replaces punctuation."""
        return is_punctuation_only_change(self.source_text, self.gold_text)

    @property
    def in_scope(self) -> bool:
        """Whether this edit belongs to the correction-residual metric."""
        return not self.punctuation_only

    def key(self) -> Tuple[int, int, str, str]:
        return (
            self.source_start,
            self.source_end,
            self.gold_text,
            self.type,
        )

    def to_dict(self) -> Dict:
        return {
            "source_start": self.source_start,
            "source_end": self.source_end,
            "source_text": self.source_text,
            "gold_start": self.gold_start,
            "gold_end": self.gold_end,
            "gold_text": self.gold_text,
            "type": self.type,
            "supported": self.supported,
            "alignment_ambiguous": self.alignment_ambiguous,
        }


@dataclass
class Alignment:
    source: str
    gold: str
    edits: List[Edit]
    ambiguous: bool
    supported_ambiguous: bool = False
    manual: bool = False

    @property
    def supported_edits(self) -> List[Edit]:
        return [edit for edit in self.in_scope_edits if edit.supported]

    @property
    def unsupported_edits(self) -> List[Edit]:
        return [edit for edit in self.in_scope_edits if not edit.supported]

    @property
    def in_scope_edits(self) -> List[Edit]:
        return [edit for edit in self.edits if edit.in_scope]

    @property
    def out_of_scope_edits(self) -> List[Edit]:
        return [edit for edit in self.edits if not edit.in_scope]

    def to_dict(self) -> Dict:
        return {
            "source": self.source,
            "gold": self.gold,
            "ambiguous": self.ambiguous,
            "supported_ambiguous": self.supported_ambiguous,
            "manual": self.manual,
            "edits": [edit.to_dict() for edit in self.edits],
            "supported_count": len(self.supported_edits),
            "unsupported_count": len(self.unsupported_edits),
            "in_scope_count": len(self.in_scope_edits),
            "out_of_scope_count": len(self.out_of_scope_edits),
        }


def _trim_affixes(source: str, gold: str, s0: int, s1: int, g0: int, g1: int):
    """Trim common affixes inside one differing block, preserving offsets."""
    while s0 < s1 and g0 < g1 and source[s0] == gold[g0]:
        s0 += 1
        g0 += 1
    while s1 > s0 and g1 > g0 and source[s1 - 1] == gold[g1 - 1]:
        s1 -= 1
        g1 -= 1
    return s0, s1, g0, g1


def _edit_type(source_len: int, gold_len: int) -> str:
    if source_len == 0:
        return "insert"
    if gold_len == 0:
        return "delete"
    if source_len == gold_len:
        return "replace"
    return "replace_length_change"


def align_texts(source: str, gold: str) -> Alignment:
    """Align source to gold with deterministic LCS and explicit edit shapes.

    Ties always take the deletion branch.  Any equally short alternative is
    recorded as ambiguous instead of being silently treated as unique.
    """
    if source == gold:
        return Alignment(source, gold, [], False)

    prefix = 0
    while (
        prefix < len(source)
        and prefix < len(gold)
        and source[prefix] == gold[prefix]
    ):
        prefix += 1
    suffix = 0
    while (
        suffix < len(source) - prefix
        and suffix < len(gold) - prefix
        and source[len(source) - 1 - suffix] == gold[len(gold) - 1 - suffix]
    ):
        suffix += 1

    s_mid_end = len(source) - suffix
    g_mid_end = len(gold) - suffix
    s_mid = source[prefix:s_mid_end]
    g_mid = gold[prefix:g_mid_end]
    n, m = len(s_mid), len(g_mid)

    # dp[i][j] is the LCS length of s_mid[i:] and g_mid[j:].
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if s_mid[i] == g_mid[j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])

    def trace_matches(prefer: str) -> List[Tuple[int, int]]:
        """One deterministic optimal LCS path.

        ``delete`` and ``insert`` choose opposite sides on ties.  Comparing the
        edits produced by both extremes exposes alignment choices that change
        edit boundaries without flagging the trivial fact that a substitution
        could also be written as a delete plus an insert.
        """
        matches: List[Tuple[int, int]] = []
        i = j = 0
        while i < n and j < m:
            if s_mid[i] == g_mid[j]:
                if prefer == "delete" and dp[i + 1][j] == dp[i][j]:
                    i += 1
                    continue
                if prefer == "insert" and dp[i][j + 1] == dp[i][j]:
                    j += 1
                    continue
                matches.append((i, j))
                i += 1
                j += 1
                continue
            down = dp[i + 1][j]
            right = dp[i][j + 1]
            if down > right:
                i += 1
            elif right > down:
                j += 1
            elif prefer == "delete":
                i += 1
            else:
                j += 1
        return matches

    def edits_for(matches: Sequence[Tuple[int, int]]) -> List[Edit]:
        edits: List[Edit] = []
        prev_s = prev_g = 0

        def add_block(s0: int, s1: int, g0: int, g1: int) -> None:
            s0, s1, g0, g1 = _trim_affixes(s_mid, g_mid, s0, s1, g0, g1)
            if s0 == s1 and g0 == g1:
                return
            source_text = s_mid[s0:s1]
            gold_text = g_mid[g0:g1]
            edits.append(
                Edit(
                    source_start=prefix + s0,
                    source_end=prefix + s1,
                    source_text=source_text,
                    gold_start=prefix + g0,
                    gold_end=prefix + g1,
                    gold_text=gold_text,
                    type=_edit_type(len(source_text), len(gold_text)),
                )
            )

        for mi, gj in matches:
            if mi > prev_s or gj > prev_g:
                add_block(prev_s, mi, prev_g, gj)
            prev_s, prev_g = mi + 1, gj + 1
        if prev_s < n or prev_g < m:
            add_block(prev_s, n, prev_g, m)
        return edits

    edits = edits_for(trace_matches("delete"))
    alternate = edits_for(trace_matches("insert"))

    def supported_signature(items: Sequence[Edit]):
        # Gold offsets can shift when an unsupported insertion/deletion sits
        # elsewhere in the sentence.  The candidate-facing boundary is the
        # source span and replacement, not the gold coordinate.
        return [
            (
                item.source_start,
                item.source_end,
                item.source_text,
                item.gold_text,
                item.type,
            )
            for item in items
            if item.supported
        ]

    def full_signature(items: Sequence[Edit]):
        return [
            (
                item.source_start,
                item.source_end,
                item.source_text,
                item.gold_start,
                item.gold_end,
                item.gold_text,
                item.type,
            )
            for item in items
        ]

    supported_a = supported_signature(edits)
    supported_b = supported_signature(alternate)
    supported_ambiguous = supported_a != supported_b

    unsupported_a = [item for item in full_signature(edits)
                     if item[-1] != "replace"]
    unsupported_b = [item for item in full_signature(alternate)
                     if item[-1] != "replace"]
    unsupported_ambiguous = unsupported_a != unsupported_b

    supported_diff = set(supported_a) ^ set(supported_b)
    unsupported_diff = set(unsupported_a) ^ set(unsupported_b)

    def is_ambiguous(edit: Edit) -> bool:
        if edit.supported:
            return supported_ambiguous and supported_signature([edit])[0] in supported_diff
        return (
            unsupported_ambiguous
            and full_signature([edit])[0] in unsupported_diff
        )

    if supported_ambiguous or unsupported_ambiguous:
        edits = [
            replace(edit, alignment_ambiguous=True) if is_ambiguous(edit) else edit
            for edit in edits
        ]
    ambiguous = any(edit.alignment_ambiguous for edit in edits)
    return Alignment(source, gold, edits, ambiguous, supported_ambiguous)


def apply_edit_dicts(
    source: str,
    edits: Sequence[Dict],
    *,
    start_key: str = "source_start",
    end_key: str = "source_end",
    text_key: str = "gold_text",
) -> str:
    """Apply non-overlapping edit dictionaries to source.

    Raises ValueError for stale offsets, overlap, or an edit that does not
    match the source text it claims to replace.
    """
    chars = list(source)
    normalized = []
    for edit in edits:
        start = int(edit[start_key])
        end = int(edit[end_key])
        if start < 0 or end < start or end > len(chars):
            raise ValueError(f"edit out of bounds: {edit}")
        if "source_text" in edit and edit["source_text"] != source[start:end]:
            raise ValueError(f"stale source span: {edit}")
        normalized.append((start, end, str(edit[text_key])))
    normalized.sort(key=lambda item: (item[0], item[1]))

    out: List[str] = []
    cursor = 0
    for start, end, replacement in normalized:
        if start < cursor:
            raise ValueError(f"overlapping edits: {normalized}")
        out.append(source[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(source[cursor:])
    return "".join(out)


def alignment_from_gold_edits(
    source: str,
    gold: str,
    edit_dicts: Sequence[Dict],
) -> Alignment:
    """Build a trusted alignment from human-reviewed source spans.

    The input is deliberately small: each edit needs ``source_start``,
    ``source_end`` and ``gold_text``.  ``source_text`` is optional but, when
    present, must match the source span.  Derived gold offsets and edit types
    are recomputed, so stale LCS metadata cannot leak into the gold standard.
    """
    if not isinstance(source, str) or not isinstance(gold, str):
        raise ValueError("gold_edits source and corrected must be strings")
    if not isinstance(edit_dicts, (list, tuple)):
        raise ValueError("gold_edits must be a list")

    normalized = []
    for index, edit in enumerate(edit_dicts):
        if not isinstance(edit, dict):
            raise ValueError(f"gold_edits[{index}] must be an object")
        missing = [
            key for key in ("source_start", "source_end", "gold_text")
            if key not in edit
        ]
        if missing:
            raise ValueError(
                f"gold_edits[{index}] missing {', '.join(missing)}"
            )
        start, end = edit["source_start"], edit["source_end"]
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
        ):
            raise ValueError(f"gold_edits[{index}] offsets must be integers")
        if start < 0 or end < start or end > len(source):
            raise ValueError(f"gold_edits[{index}] span out of bounds: {edit}")
        gold_text = edit["gold_text"]
        if not isinstance(gold_text, str):
            raise ValueError(f"gold_edits[{index}] gold_text must be a string")
        source_text = edit.get("source_text", source[start:end])
        if not isinstance(source_text, str):
            raise ValueError(f"gold_edits[{index}] source_text must be a string")
        if source[start:end] != source_text:
            raise ValueError(
                f"gold_edits[{index}] stale source span: {edit}"
            )
        if source_text == gold_text:
            raise ValueError(f"gold_edits[{index}] is a no-op edit: {edit}")
        normalized.append(
            {
                "source_start": start,
                "source_end": end,
                "source_text": source_text,
                "gold_text": gold_text,
                "_index": index,
            }
        )

    normalized.sort(
        key=lambda edit: (
            edit["source_start"],
            edit["source_end"],
            edit["_index"],
        )
    )
    cursor = 0
    for edit in normalized:
        if edit["source_start"] < cursor:
            raise ValueError(f"gold_edits overlap: {normalized}")
        cursor = edit["source_end"]

    try:
        rebuilt = apply_edit_dicts(source, normalized)
    except ValueError as exc:
        raise ValueError(f"gold_edits cannot be applied: {exc}") from exc
    if rebuilt != gold:
        raise ValueError(
            "gold_edits do not transform asr_raw into corrected: "
            f"{rebuilt!r} != {gold!r}"
        )

    edits: List[Edit] = []
    source_cursor = 0
    gold_cursor = 0
    for edit in normalized:
        start, end = edit["source_start"], edit["source_end"]
        source_text = edit["source_text"]
        gold_text = edit["gold_text"]
        unchanged = source[source_cursor:start]
        if gold[gold_cursor:gold_cursor + len(unchanged)] != unchanged:
            raise ValueError(
                f"gold_edits leave an inconsistent unchanged span: {edit}"
            )
        gold_start = gold_cursor + len(unchanged)
        gold_end = gold_start + len(gold_text)
        edits.append(
            Edit(
                source_start=start,
                source_end=end,
                source_text=source_text,
                gold_start=gold_start,
                gold_end=gold_end,
                gold_text=gold_text,
                type=_edit_type(len(source_text), len(gold_text)),
            )
        )
        source_cursor = end
        gold_cursor = gold_end
    if gold[gold_cursor:] != source[source_cursor:]:
        raise ValueError("gold_edits leave an inconsistent source suffix")
    return Alignment(source, gold, edits, False, manual=True)


def edit_dicts_between(source: str, target: str) -> List[Dict]:
    """Context edits that transform source into target."""
    return [edit.to_dict() for edit in align_texts(source, target).edits]


def edit_present(
    edit: Edit,
    observed_source: str,
    observed_text: str,
) -> bool:
    """Whether an equivalent gold edit appears in source -> observed_text."""
    observed = align_texts(observed_source, observed_text)
    wanted = edit.key()
    return any(candidate.key() == wanted for candidate in observed.edits)


def edit_supported_by_candidate(
    edit: Edit,
    candidate_edits: Sequence[Dict],
) -> bool:
    """Whether candidate-generated edits contain this exact gold edit."""
    wanted = edit.key()
    for candidate in candidate_edits:
        key = (
            int(candidate["source_start"]),
            int(candidate["source_end"]),
            candidate["gold_text"],
            candidate["type"],
        )
        if key == wanted:
            return True
    return False


def candidate_edit_dicts(
    source: str,
    candidate_start: int,
    candidate_end: int,
    replacement: str,
) -> List[Dict]:
    """Derive the edits made by one candidate span.

    A candidate may cover several gold edits.  Aligning its own source span to
    its replacement keeps edit-level recall from requiring one candidate to
    reproduce the entire multi-edit gold sentence.
    """
    span = source[candidate_start:candidate_end]
    aligned = align_texts(span, replacement)
    out = []
    for edit in aligned.edits:
        item = edit.to_dict()
        item["source_start"] += candidate_start
        item["source_end"] += candidate_start
        item["gold_start"] += candidate_start
        item["gold_end"] += candidate_start
        out.append(item)
    return out


def find_window_occurrences(source: str, window: str) -> List[int]:
    if not window or len(window) > len(source):
        return []
    return [
        start
        for start in range(0, len(source) - len(window) + 1)
        if source[start : start + len(window)] == window
    ]


def summarize_alignment(alignment: Alignment) -> Dict:
    by_type = {name: 0 for name in EDIT_TYPES}
    for edit in alignment.edits:
        by_type[edit.type] += 1
    return {
        "edit_count": len(alignment.edits),
        "supported_count": len(alignment.supported_edits),
        "unsupported_count": len(alignment.unsupported_edits),
        "ambiguous": alignment.ambiguous,
        "by_type": by_type,
    }