/* ---------- hotword pack download ---------- */

async function ensureHotwordPack(packId) {
  const id = `hotword:${packId}`;
  let f = state.modelFiles.find((x) => x.id === id);
  if (!f && typeof loadModelFiles === "function") {
    await loadModelFiles();
    f = state.modelFiles.find((x) => x.id === id);
  }
  if (!f) {
    setStatus("找不到热词包信息，请稍后重试", "error");
    return false;
  }
  if (f.installed) return true;
  if (state.modelBusy) {
    setStatus("有模型正在下载，请稍后再开启热词", "busy");
    return false;
  }
  state.modelBusy = true;
  state.modelProgress = {};
  setStatus(`正在下载${f.label}…`, "busy");
  if (typeof renderModelFiles === "function") renderModelFiles();
  if (typeof renderHotwordPacks === "function") renderHotwordPacks();
  try {
    await invoke("download_model_files", { ids: [id] });
    setStatus(`${f.label}已下载并开启`, "ok");
    return true;
  } catch (e) {
    setStatus(String(e), "error");
    return false;
  } finally {
    state.modelBusy = false;
    if (typeof loadModelFiles === "function") await loadModelFiles();
  }
}

/* ---------- push-to-talk recording ---------- */

async function startRecording() {
  if (!openModelSetupIfNeeded()) return;
  if (state.busy || state.recording || state.starting) return;
  if (state.listening) return;
  if (state.settings.mode === "continuous") return;
  state.starting = (async () => {
    try {
      setStatus("正在启动录音…", "busy");
      await invoke("stop_audio");
      $("stopBtn").hidden = true;
      await invoke("start_recording");
      state.recording = true;
      startRecTimer();
      setDot("rec");
      setStatus(
        state.settings.listen_output
          ? "正在录制电脑声音… 松开完成转写"
          : "正在录音… 松开完成转写",
        "rec"
      );
    } catch (e) {
      state.recording = false;
      stopRecTimer();
      setDot("");
      setStatus(String(e), "error");
    }
    renderRecordButton();
  })();
  const p = state.starting;
  await p;
  if (state.starting === p) state.starting = null;
}

async function stopRecording() {
  if (state.starting) await state.starting;
  if (!state.recording) return;
  state.recording = false;
  stopRecTimer();
  state.busy = true;
  renderRecordButton();
  setDot("busy");
  setStatus("正在转写…", "busy");
  try {
    const res = await invoke("stop_recording", {
      language: $("language").value,
    });
    await handleTranscription(res);
  } catch (e) {
    const msg = String(e);
    if (msg.includes("已取消转写")) setStatus("已取消转写");
    else setStatus(msg, "error");
  } finally {
    state.busy = false;
    renderRecordButton();
    if (state.listening) setDot("listening");
    else setDot($("text").value.trim() ? "ok" : "");
  }
}

async function cancelTranscription() {
  if (!state.busy) return;
  try {
    await invoke("cancel_transcription");
    setStatus("正在取消转写…", "busy");
  } catch (e) {
    setStatus(String(e), "error");
  }
}

function toggleRecording() {
  if (state.settings.mode === "continuous") {
    toggleContinuous();
    return;
  }
  if (state.busy) {
    cancelTranscription();
    return;
  }
  if (state.recording) stopRecording();
  else startRecording();
}

/* ---------- continuous listening ---------- */

async function startContinuous() {
  if (!openModelSetupIfNeeded()) return;
  if (state.busy || state.listening) return;
  try {
    setStatus("正在启动连续转写…", "busy");
    await invoke("stop_audio");
    $("stopBtn").hidden = true;
    await invoke("start_continuous", { language: $("language").value });
    state.listening = true;
    startRecTimer();
    setDot("listening");
    setStatus(
      state.settings.listen_output
        ? "连续转写中… 正在收录电脑播放的声音"
        : "连续转写中… 停顿后自动转写",
      "ok"
    );
  } catch (e) {
    state.listening = false;
    setStatus(String(e), "error");
  }
  renderRecordButton();
}

async function stopContinuous() {
  if (!state.listening) return;
  state.listening = false;
  stopRecTimer();
  try {
    await invoke("stop_continuous");
  } catch (e) {
    setStatus(String(e), "error");
  }
  setDot("");
  setStatus("已停止连续转写");
  renderRecordButton();
}

function toggleContinuous() {
  if (state.listening) stopContinuous();
  else startContinuous();
}

/* ---------- hotkey events ---------- */

function onHotkeyDown() {
  if (state.capturingHotkey) return;
  if (state.held) return;
  state.held = true;
  if (state.busy) {
    cancelTranscription();
    return;
  }
  if (state.settings.mode === "continuous") {
    toggleContinuous();
    return;
  }
  state.pttHotkey = true;
  startRecording();
}

function onHotkeyUp() {
  if (!state.held) return;
  state.held = false;
  if (state.settings.mode === "continuous") return;
  if (state.pttHotkey) {
    state.pttHotkey = false;
    stopRecording();
  }
}

/* ---------- transcription result handling ---------- */

let reviewSeq = 0;

// Rust reports character (Unicode scalar) offsets. JavaScript strings use
// UTF-16 code units, so convert before slicing the textarea.
function textCharLength(text) {
  return Array.from(text).length;
}

function sliceChars(text, start, end) {
  return Array.from(text).slice(start, end).join("");
}

function charToCodeUnit(text, charIndex) {
  if (charIndex <= 0) return 0;
  let chars = 0;
  for (let i = 0; i < text.length; ) {
    if (chars === charIndex) return i;
    const cp = text.codePointAt(i);
    i += cp > 0xffff ? 2 : 1;
    chars += 1;
  }
  return text.length;
}

function mapReviewRange(trace, inserted, decision) {
  const canonical = (trace && trace.corrected_text) || "";
  const start = Number(decision.display_start);
  const end = Number(decision.display_end);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end < start) {
    return null;
  }

  let range = null;
  if (canonical === inserted) {
    range = { start, end };
  } else if (canonical.trim() === inserted) {
    const canonicalChars = Array.from(canonical);
    const leading = canonicalChars.length - Array.from(canonical.trimStart()).length;
    const max = textCharLength(inserted);
    range = {
      start: Math.max(0, Math.min(max, start - leading)),
      end: Math.max(0, Math.min(max, end - leading)),
    };
  }

  if (range && sliceChars(inserted, range.start, range.end) === decision.original) {
    return range;
  }

  // Defensive fallback for a trimmed/normalized display string. Never guess
  // a range that does not contain the exact original text.
  const fallbackAt = inserted.indexOf(decision.original);
  if (fallbackAt >= 0) {
    const fallbackStart = textCharLength(inserted.slice(0, fallbackAt));
    return {
      start: fallbackStart,
      end: fallbackStart + textCharLength(decision.original),
    };
  }
  return null;
}

function reviewsForTranscription(res, baseChar, inserted) {
  const trace = res && res.correction;
  if (!trace || !Array.isArray(trace.decisions)) return [];
  const reviews = [];
  for (const decision of trace.decisions) {
    if (decision.decision !== "needs_review") continue;
    const range = mapReviewRange(trace, inserted, decision);
    if (!range) {
      console.warn("无法定位待确认区间", decision);
      continue;
    }
    reviews.push({
      id: `review-${Date.now()}-${reviewSeq++}`,
      start: baseChar + range.start,
      end: baseChar + range.end,
      original: String(decision.original || ""),
      candidates: Array.isArray(decision.candidates) ? decision.candidates : [],
      sourceStart: decision.start,
      sourceEnd: decision.end,
      trace,
    });
  }
  return reviews;
}

function renderReviewUi() {
  const bar = $("reviewBar");
  if (!bar) return;
  const count = state.pendingReviews.length;
  bar.hidden = count === 0;
  const open = $("reviewOpen");
  if (open) open.textContent = count > 1 ? `待确认 ${count}` : "待确认";
  updateTraceButton();
}

// Arbitrary manual edits invalidate the stored review ranges. Programmatic
// appends and candidate replacement do not fire the textarea `input` event.
function clearPendingReviewsForManualEdit() {
  if (!state.pendingReviews.length) return;
  state.pendingReviews = [];
  renderReviewUi();
  if ($("traceModal") && !$("traceModal").hidden) renderCorrectionTrace();
}

async function handleTranscription(res, opts = {}) {
  const rawText = (res && res.text) || "";
  const text = rawText.trim();
  const area = $("text");
  const sourceLabel = opts.source === "mobile" ? "手机" : "";
  state.lastCorrection = (res && res.correction) || null;

  if (opts.append) {
    const existing = area.value.trimEnd();
    const baseChar = textCharLength(existing) + (existing ? 1 : 0);
    area.value = existing ? `${existing}\n${text}` : text;
    state.lastCorrectionBaseChar = baseChar;
    state.lastCorrectionInserted = text;
    const added = reviewsForTranscription(res, baseChar, text);
    state.pendingReviews.push(...added);
    area.scrollTop = area.scrollHeight;
  } else {
    area.value = rawText;
    state.lastCorrectionBaseChar = 0;
    state.lastCorrectionInserted = rawText;
    state.pendingReviews = reviewsForTranscription(res, 0, rawText);
  }

  renderReviewUi();
  if ($("traceModal") && !$("traceModal").hidden) renderCorrectionTrace();
  const segments = res.segments ? res.segments.length : 0;
  $("sttMeta").textContent = `${res.language} · ${res.duration.toFixed(1)}s · ${segments} 段`;
  updateCharCount();

  if (!text) {
    setStatus(sourceLabel ? `${sourceLabel}未识别到有效语音` : "未识别到有效语音");
    return;
  }

  const doneLabel = sourceLabel ? `${sourceLabel}转写已同步到电脑` : "转写完成";
  const steps = sourceLabel ? [doneLabel] : [];
  if (state.settings.auto_copy) {
    try {
      await invoke("copy_to_clipboard", { text });
      steps.push("已复制到剪贴板");
    } catch (e) {
      steps.push("复制失败");
    }
  }
  if (state.settings.auto_type) {
    try {
      await invoke("type_text_at_cursor", { text });
      steps.push("已写入光标");
    } catch (e) {
      console.error("写入光标失败", e);
      steps.push("写入光标失败");
    }
  }
  // 自动发送 sends to the configured send device; otherwise 自动播放 plays
  // through the normal output device. 自动发送 takes precedence when both are on.
  const autoSend = state.settings.auto_send;
  const shouldSpeak = autoSend || state.settings.auto_play;
  if (shouldSpeak) {
    setStatus([...steps, autoSend ? "正在发送…" : "正在合成…"].join(" · "), "busy");
    const ok = await doSynthesize(text, autoSend ? { toMic: true } : {});
    if (ok) {
      steps.push(autoSend ? "已发送" : "正在播放");
      setDot("ok");
      setStatus(steps.join(" · "), "ok");
    }
  } else {
    if (!steps.length) steps.push(doneLabel);
    setDot("ok");
    setStatus(steps.join(" · "), "ok");
  }
}

/* ---------- correction trace ---------- */

const TRACE_SOURCE_LABELS = {
  exact_typo: "固定错字",
  hotword: "热词",
  model: "模型纠错",
};

const TRACE_KIND_LABELS = {
  strict: "严格匹配",
  common_relaxed: "常用词",
  rare_relaxed: "稀有词",
  custom: "自定义热词",
};

const TRACE_REASON_LABELS = {
  best_candidate_clearly_beats_original: "最佳候选明显优于保留原文，已自动采用",
  original_and_candidate_both_have_evidence: "原文和候选都有依据，暂保留原文待你确认",
  no_candidate_cleared_decision_threshold: "候选证据不足，保留原文",
  user_confirmed_candidate: "已由你手动确认采用",
};

function traceElement(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function updateTraceButton() {
  const btn = $("traceBtn");
  if (btn) btn.disabled = !state.lastCorrection && state.pendingReviews.length === 0;
}

function traceCandidateMeta(candidate) {
  const parts = [];
  if (candidate.source === "hotword") {
    parts.push(TRACE_KIND_LABELS[candidate.kind] || "热词候选");
    if (candidate.general_vocabulary) parts.push("普通词包");
    if (candidate.canonical) parts.push("词表首选");
    if (candidate.exact_pinyin) parts.push("同音");
    parts.push(`先验 ${candidate.prior_score}`);
  } else if (candidate.source === "model") {
    if (candidate.exact_pinyin) parts.push("同音");
    if (candidate.context_supported) parts.push("上下文支持");
  } else {
    parts.push("固定规则");
  }
  if (candidate.source !== "exact_typo" && Number(candidate.model_gain)) {
    const gain = Number(candidate.model_gain);
    parts.push(`模型增益 ${gain >= 0 ? "+" : ""}${gain.toFixed(2)}`);
  }
  const total = Number(candidate.evidence && candidate.evidence.total);
  if (Number.isFinite(total) && total !== 0) {
    parts.push(`综合评分 ${total >= 0 ? "+" : ""}${total.toFixed(2)}`);
  }
  return parts.join(" · ");
}

function traceDecisionForGroup(trace, group) {
  if (!trace || !Array.isArray(trace.decisions)) return null;
  return (
    trace.decisions.find(
      (decision) => decision.start === group.start && decision.end === group.end
    ) || null
  );
}

function tracePositionLabel(start, end) {
  const from = Number(start);
  const to = Number(end);
  if (!Number.isFinite(from) || !Number.isFinite(to) || from < 0 || to <= from) return "";
  return from + 1 === to ? `第 ${from + 1} 字` : `第 ${from + 1}–${to} 字`;
}

function traceExpectedText(decision) {
  if (!decision) return "";
  return decision.decision === "auto_correct"
    ? String(decision.selected || "")
    : String(decision.original || "");
}

function traceDisplayRangeValid(trace, decision) {
  if (!trace || !decision) return false;
  const chars = Array.from(trace.corrected_text || "");
  const start = Number(decision.display_start);
  const end = Number(decision.display_end);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end > chars.length) {
    return false;
  }
  const expected = traceExpectedText(decision);
  return Boolean(expected) && chars.slice(start, end).join("") === expected;
}

// Map a decision's range in `corrected_text` back into the exact string that
// was inserted into the textarea (trimmed appends and untrimmed replacements
// differ only by surrounding whitespace).
function mapDisplayRangeToInserted(trace, inserted, decision) {
  const canonical = (trace && trace.corrected_text) || "";
  const start = Number(decision.display_start);
  const end = Number(decision.display_end);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end < start) {
    return null;
  }
  const expected = traceExpectedText(decision);
  let range = null;
  if (canonical === inserted) {
    range = { start, end };
  } else {
    const canonicalChars = Array.from(canonical);
    const insertedChars = Array.from(inserted);
    if (canonical.trim() === inserted.trim()) {
      const canonicalLeading = canonicalChars.length - Array.from(canonical.trimStart()).length;
      const insertedLeading = insertedChars.length - Array.from(inserted.trimStart()).length;
      range = {
        start: start - canonicalLeading + insertedLeading,
        end: end - canonicalLeading + insertedLeading,
      };
    }
  }
  if (
    range &&
    range.start >= 0 &&
    range.end >= range.start &&
    sliceChars(inserted, range.start, range.end) === expected
  ) {
    return range;
  }
  const at = expected ? inserted.indexOf(expected) : -1;
  if (at >= 0) {
    const fallbackStart = textCharLength(inserted.slice(0, at));
    return { start: fallbackStart, end: fallbackStart + textCharLength(expected) };
  }
  return null;
}

async function locateTraceDecision(trace, decision) {
  if (trace !== state.lastCorrection) {
    setStatus("只能定位最近一次转写", "error");
    return;
  }
  const inserted = state.lastCorrectionInserted || "";
  const local = mapDisplayRangeToInserted(trace, inserted, decision);
  const expected = traceExpectedText(decision);
  if (!traceDisplayRangeValid(trace, decision) || !local || !expected) {
    setStatus("该候选与已采用修改重叠，修正后正文里没有独立区间", "error");
    return;
  }
  const start = state.lastCorrectionBaseChar + local.start;
  const end = state.lastCorrectionBaseChar + local.end;
  const area = $("text");
  if (sliceChars(area.value, start, end) !== expected) {
    setStatus("正文已修改，原来的位置可能已经变化", "error");
    return;
  }
  await closeTrace();
  const startUnit = charToCodeUnit(area.value, start);
  const endUnit = charToCodeUnit(area.value, end);
  area.focus();
  area.setSelectionRange(startUnit, endUnit);
  const lineHeight = parseFloat(window.getComputedStyle(area).lineHeight) || 24;
  const line = area.value.slice(0, startUnit).split("\n").length - 1;
  area.scrollTop = Math.max(0, (line - 2) * lineHeight);
  setStatus(`已定位：${expected}`, "ok");
}

function revealTraceGroup(key) {
  const container = $("traceGroups");
  if (!container) return;
  const target = Array.from(container.children).find(
    (el) => el.dataset && el.dataset.traceKey === key
  );
  if (!target) return;
  target.open = true;
  target.scrollIntoView({ behavior: "smooth", block: "center" });
  target.classList.remove("trace-group-flash");
  // Force the animation to restart when the same highlight is clicked twice.
  void target.offsetWidth;
  target.classList.add("trace-group-flash");
  setTimeout(() => target.classList.remove("trace-group-flash"), 1400);
}

function renderTraceHighlightedText(el, trace) {
  const text = (trace && trace.corrected_text) || "";
  const chars = Array.from(text);
  el.textContent = "";
  if (!trace || !Array.isArray(trace.decisions)) {
    el.textContent = text;
    return;
  }
  const highlights = [];
  for (const decision of trace.decisions) {
    if (decision.decision !== "auto_correct" && decision.decision !== "needs_review") {
      continue;
    }
    const start = Number(decision.display_start);
    const end = Number(decision.display_end);
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end > chars.length) {
      continue;
    }
    const expected = traceExpectedText(decision);
    if (!expected || chars.slice(start, end).join("") !== expected) continue;
    highlights.push({
      start,
      end,
      key: `${decision.start}:${decision.end}`,
      kind: decision.decision,
      decision,
    });
  }
  highlights.sort((a, b) => a.start - b.start || a.end - b.end);

  let cursor = 0;
  for (const highlight of highlights) {
    if (highlight.start < cursor) continue;
    el.appendChild(document.createTextNode(chars.slice(cursor, highlight.start).join("")));
    const mark = traceElement(
      "span",
      `trace-inline-hit ${highlight.kind === "auto_correct" ? "auto" : "review"}`,
      chars.slice(highlight.start, highlight.end).join("")
    );
    mark.tabIndex = 0;
    mark.setAttribute("role", "button");
    mark.title =
      highlight.kind === "auto_correct"
        ? `${highlight.decision.original} → ${highlight.decision.selected}，点击查看候选`
        : `${highlight.decision.original}：待确认，点击查看候选`;
    const reveal = () => revealTraceGroup(highlight.key);
    mark.addEventListener("click", reveal);
    mark.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        reveal();
      }
    });
    el.appendChild(mark);
    cursor = highlight.end;
  }
  el.appendChild(document.createTextNode(chars.slice(cursor).join("")));
}

function traceContextElement(trace, decision) {
  if (!decision) return null;
  const text = (trace && trace.corrected_text) || "";
  const chars = Array.from(text);
  const start = Number(decision.display_start);
  const end = Number(decision.display_end);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end > chars.length) {
    return null;
  }
  const expected = traceExpectedText(decision);
  if (!expected || chars.slice(start, end).join("") !== expected) return null;
  const radius = 16;
  const from = Math.max(0, start - radius);
  const to = Math.min(chars.length, end + radius);
  const context = traceElement("div", "trace-context");
  if (from > 0) context.appendChild(document.createTextNode("…"));
  context.appendChild(document.createTextNode(chars.slice(from, start).join("")));
  context.appendChild(traceElement("span", "trace-context-hit", chars.slice(start, end).join("")));
  context.appendChild(document.createTextNode(chars.slice(end, to).join("")));
  if (to < chars.length) context.appendChild(document.createTextNode("…"));
  return context;
}

function renderPendingReviews() {
  const container = $("traceReviews");
  if (!container) return;
  container.textContent = "";
  const area = $("text");
  for (const review of state.pendingReviews) {
    const card = traceElement("div", "trace-review");
    const head = traceElement("div", "trace-review-head");
    head.appendChild(traceElement("span", "trace-review-original", review.original));
    const current = sliceChars(area.value, review.start, review.end);
    if (current !== review.original) {
      head.appendChild(
        traceElement("span", "trace-review-note", "位置已变化，无法自动替换")
      );
    } else {
      head.appendChild(
        traceElement("span", "trace-review-note", "原文已保留，点选后才替换")
      );
    }
    card.appendChild(head);

    const list = traceElement("div", "trace-review-candidates");
    const seen = new Set();
    for (const candidate of review.candidates) {
      if (!candidate || !candidate.text || seen.has(candidate.text)) continue;
      seen.add(candidate.text);
      const button = traceElement("button", "trace-review-candidate", candidate.text);
      button.type = "button";
      button.disabled = current !== review.original;
      const source = TRACE_SOURCE_LABELS[candidate.source] || candidate.source || "候选";
      button.title = `${source} · 点击后替换当前原文`;
      button.addEventListener("click", () => {
        applyReviewCandidate(review.id, candidate.text);
      });
      list.appendChild(button);
    }
    if (!seen.size) {
      list.appendChild(traceElement("span", "trace-meta", "暂无可用候选"));
    }
    card.appendChild(list);
    container.appendChild(card);
  }
}

function remapTraceDisplayRanges(trace) {
  if (!trace || !Array.isArray(trace.groups) || !Array.isArray(trace.decisions)) return;
  const mapOffset = (offset) => {
    let mapped = offset;
    for (const edit of trace.groups) {
      if (edit.decision !== "auto_correct" || edit.end > offset || !edit.selected) {
        continue;
      }
      const oldLen = Math.max(0, edit.end - edit.start);
      const newLen = textCharLength(edit.selected);
      mapped += newLen - oldLen;
    }
    return Math.max(0, mapped);
  };
  for (const decision of trace.decisions) {
    decision.display_start = mapOffset(decision.start);
    decision.display_end = mapOffset(decision.end);
  }
}

function applyReviewCandidate(reviewId, candidateText) {
  const index = state.pendingReviews.findIndex((review) => review.id === reviewId);
  if (index < 0) return;
  const review = state.pendingReviews[index];
  const area = $("text");
  const current = sliceChars(area.value, review.start, review.end);
  if (current !== review.original) {
    setStatus("待确认区间对应的原文已变化，请手动确认", "error");
    renderPendingReviews();
    return;
  }

  const startUnit = charToCodeUnit(area.value, review.start);
  const endUnit = charToCodeUnit(area.value, review.end);
  area.value =
    area.value.slice(0, startUnit) + candidateText + area.value.slice(endUnit);
  const delta = textCharLength(candidateText) - (review.end - review.start);
  state.pendingReviews.splice(index, 1);
  for (const other of state.pendingReviews) {
    if (other.start >= review.end) {
      other.start += delta;
      other.end += delta;
    }
  }

  const trace = review.trace;
  if (trace && Array.isArray(trace.groups)) {
    const group = trace.groups.find(
      (item) => item.start === review.sourceStart && item.end === review.sourceEnd
    );
    const decision = Array.isArray(trace.decisions)
      ? trace.decisions.find(
          (item) => item.start === review.sourceStart && item.end === review.sourceEnd
        )
      : null;
    if (decision) {
      const corrected = trace.corrected_text || "";
      if (
        sliceChars(corrected, decision.display_start, decision.display_end) ===
        review.original
      ) {
        trace.corrected_text =
          sliceChars(corrected, 0, decision.display_start) +
          candidateText +
          sliceChars(corrected, decision.display_end, textCharLength(corrected));
      }
      decision.decision = "auto_correct";
      decision.selected = candidateText;
      decision.reason = "user_confirmed_candidate";
    }
    if (group) {
      group.decision = "auto_correct";
      group.selected = candidateText;
      group.reason = "user_confirmed_candidate";
      for (const candidate of group.candidates || []) {
        candidate.selected = candidate.text === candidateText;
      }
    }
    remapTraceDisplayRanges(trace);
  }

  updateCharCount();
  renderReviewUi();
  if ($("traceModal") && !$("traceModal").hidden) renderCorrectionTrace();
  setStatus(`已确认替换：${review.original} → ${candidateText}`, "ok");
}

function renderCorrectionTrace() {
  const trace = state.lastCorrection;
  const asr = $("traceAsr");
  const corrected = $("traceCorrected");
  const stats = $("traceStats");
  const container = $("traceGroups");
  if (!asr || !corrected || !stats || !container) return;

  renderPendingReviews();
  asr.textContent = trace ? trace.asr_text || "" : "";
  renderTraceHighlightedText(corrected, trace);
  container.textContent = "";

  const groups = trace && Array.isArray(trace.groups) ? trace.groups : [];
  if (!trace) {
    stats.textContent = state.pendingReviews.length
      ? `最近一次转写没有可展示的流水；仍有 ${state.pendingReviews.length} 处待确认`
      : "";
    container.appendChild(traceElement("div", "trace-empty", "暂无纠错记录"));
    return;
  }
  if (!groups.length) {
    stats.textContent = "未产生替换候选";
    container.appendChild(
      traceElement(
        "div",
        "trace-empty",
        trace.asr_text !== trace.corrected_text
          ? "本次仅做了繁简或字符规范化，没有候选替换。"
          : "本次转写无需纠错，原文与修正后一致。"
      )
    );
    return;
  }

  const selectedCount = groups.filter((g) => g.selected).length;
  const hotwordCount = groups.filter((g) =>
    (g.candidates || []).some((c) => c.source === "hotword")
  ).length;
  const modelCount = groups.filter((g) =>
    (g.candidates || []).some((c) => c.source === "model")
  ).length;
  stats.textContent = `${groups.length} 组候选 · 采用 ${selectedCount} 处修改 · 热词 ${hotwordCount} 组 · 模型纠错 ${modelCount} 组 · 点击“修正后”的高亮可查看对应位置`;

  for (const group of groups) {
    const needsReview = group.decision === "needs_review";
    const decision = traceDecisionForGroup(trace, group);
    const key = `${group.start}:${group.end}`;
    const details = traceElement(
      "details",
      "trace-group" + (needsReview ? " needs-review" : "")
    );
    details.dataset.traceKey = key;
    details.open = Boolean(group.selected) || needsReview;
    const summary = traceElement("summary");
    summary.appendChild(
      traceElement("span", "trace-group-original", group.original || "")
    );
    summary.appendChild(traceElement("span", "", "→"));
    summary.appendChild(
      traceElement(
        "span",
        group.selected ? "trace-group-selected" : "trace-meta",
        group.selected || (needsReview ? "待确认" : "未采用")
      )
    );
    if (needsReview) {
      summary.appendChild(traceElement("span", "trace-badge", "待确认"));
    }
    const position = decision && traceDisplayRangeValid(trace, decision)
      ? tracePositionLabel(decision.display_start, decision.display_end)
      : tracePositionLabel(group.start, group.end);
    if (position) {
      summary.appendChild(traceElement("span", "trace-group-position", position));
    }
    summary.appendChild(
      traceElement(
        "span",
        "trace-group-count",
        `${(group.candidates || []).length} 个候选`
      )
    );
    details.appendChild(summary);

    const body = traceElement("div", "trace-group-body");
    const location = traceElement("div", "trace-location");
    const sourcePosition = tracePositionLabel(group.start, group.end);
    const displayPosition = decision
      ? tracePositionLabel(decision.display_start, decision.display_end)
      : "";
    const locationParts = [];
    if (sourcePosition) locationParts.push(`音转文原文${sourcePosition}`);
    const displayValid = decision && traceDisplayRangeValid(trace, decision);
    if (displayValid && displayPosition) {
      locationParts.push(`修正后${displayPosition}`);
    } else if (decision) {
      locationParts.push("与已采用修改重叠，修正后无独立区间");
    }
    location.appendChild(document.createTextNode(locationParts.join(" · ")));
    if (displayValid) {
      const locateButton = traceElement("button", "trace-link-btn", "定位到正文");
      locateButton.type = "button";
      locateButton.addEventListener("click", () => locateTraceDecision(trace, decision));
      location.appendChild(locateButton);
    }
    body.appendChild(location);

    const context = traceContextElement(trace, decision);
    if (context) body.appendChild(context);

    const reason = TRACE_REASON_LABELS[group.reason];
    if (reason) body.appendChild(traceElement("div", "trace-reason", reason));

    const candidateCount = (group.candidates || []).length;
    body.appendChild(
      traceElement(
        "div",
        "trace-candidates-title",
        `候选明细（${candidateCount} 个${group.selected ? `，最终采用“${group.selected}”` : ""}）`
      )
    );
    for (const candidate of group.candidates || []) {
      const row = traceElement(
        "div",
        "trace-candidate" + (candidate.selected ? " selected" : "")
      );
      row.appendChild(
        traceElement(
          "span",
          "trace-candidate-text" + (candidate.selected ? " selected" : ""),
          candidate.text
        )
      );
      const source = traceElement(
        "span",
        "trace-badge" + (candidate.selected ? " selected" : ""),
        TRACE_SOURCE_LABELS[candidate.source] || candidate.source
      );
      row.appendChild(source);
      if (candidate.selected) {
        row.appendChild(traceElement("span", "trace-badge selected", "已选中"));
      }
      row.appendChild(traceElement("span", "trace-meta", traceCandidateMeta(candidate)));
      body.appendChild(row);
    }
    details.appendChild(body);
    container.appendChild(details);
  }
}

function setTraceWindow(open) {
  if (!invoke) return Promise.resolve();
  return invoke("set_correction_window", { open }).catch((e) => {
    console.error("调整纠错窗口失败", e);
  });
}

async function openTrace() {
  if (!state.lastCorrection && state.pendingReviews.length === 0) return;
  if ($("settingsModal") && !$("settingsModal").hidden) {
    await closeSettings();
  }
  renderCorrectionTrace();
  $("traceModal").hidden = false;
  await setTraceWindow(true);
}

async function closeTrace() {
  const modal = $("traceModal");
  if (!modal) return;
  modal.hidden = true;
  await setTraceWindow(false);
}

async function doSynthesize(textOverride, opts = {}) {
  const text = (textOverride || $("text").value).trim();
  if (!text || state.synthesizing) return false;
  const voice = $("voice").value || "";
  if (voice.startsWith("clone:") && !openCloneModelSetupIfNeeded()) return false;
  state.synthesizing = true;
  state.sending = Boolean(opts.toMic);
  $("synthBtn").disabled = true;
  if ($("sendBtn")) $("sendBtn").disabled = true;
  $("synthBtn").textContent = "合成中…";
  $("stopBtn").hidden = true;
  try {
    const args = {
      text,
      voice: $("voice").value || null,
      language: $("language").value,
    };
    if (opts.toMic) args.toMic = true;
    const res = await invoke("synthesize", args);
    state.outputPath = res.outputPath || null;
    // Empty outputPath means playback was stopped before synthesis finished.
    return Boolean(res.outputPath);
  } catch (e) {
    setStatus(String(e), "error");
    return false;
  } finally {
    state.synthesizing = false;
    state.sending = false;
    $("synthBtn").textContent = "朗读";
    $("synthBtn").disabled = !$("text").value.trim();
    if ($("sendBtn")) $("sendBtn").disabled = !$("text").value.trim();
  }
}

// Global send key: synthesize the current text and route it to the mic device.
async function sendToMic() {
  if (state.capturingHotkey) return;
  if (state.busy || state.recording || state.synthesizing) return;
  const text = $("text").value.trim();
  if (!text) {
    setStatus("没有可发送的文本", "error");
    return;
  }
  setDot("busy");
  setStatus("正在发送…", "busy");
  const ok = await doSynthesize(text, { toMic: true });
  if (ok) {
    setDot("ok");
    setStatus("已发送", "ok");
  } else {
    setDot($("text").value.trim() ? "ok" : "");
  }
}

async function doStop() {
  try {
    await invoke("stop_audio");
    $("stopBtn").hidden = true;
    setStatus("已停止播放");
  } catch (e) {
    setStatus(String(e), "error");
  }
}

/* ---------- file import ---------- */

async function transcribePath(path) {
  if (!openModelSetupIfNeeded()) return;
  if (state.busy || state.recording || state.listening) return;
  const ext = (path.split(".").pop() || "").toLowerCase();
  if (!AUDIO_EXTS.includes(ext)) {
    setStatus(`不支持的文件类型: .${ext}`, "error");
    return;
  }
  state.busy = true;
  renderRecordButton();
  setDot("busy");
  setStatus(`正在转写 ${path.split("/").pop()}…`, "busy");
  try {
    const res = await invoke("transcribe", {
      audioPath: path,
      language: $("language").value,
    });
    await handleTranscription(res);
  } catch (e) {
    const msg = String(e);
    if (msg.includes("已取消转写")) setStatus("已取消转写");
    else setStatus(msg, "error");
  } finally {
    state.busy = false;
    renderRecordButton();
    if (state.listening) setDot("listening");
    else setDot($("text").value.trim() ? "ok" : "");
  }
}

async function pickAndTranscribe() {
  if (state.busy || state.recording || state.listening) return;
  try {
    const path = await invoke("pick_audio");
    if (path) await transcribePath(path);
  } catch (e) {
    setStatus(String(e), "error");
  }
}


/* ---------- events / init ---------- */

async function initEvents() {
  await tauri.event.listen("hotkey-down", () => onHotkeyDown());
  await tauri.event.listen("hotkey-up", () => onHotkeyUp());
  await tauri.event.listen("send-hotkey", () => sendToMic());
  await tauri.event.listen("toggle-recording", () => toggleRecording());
  await tauri.event.listen("model-download", (event) => onModelProgress(event.payload));
  await tauri.event.listen("synth-streaming", () => {
    if (!state.synthesizing) return;
    $("synthBtn").textContent = state.sending ? "发送中…" : "播放中…";
    setDot("ok");
    setStatus(state.sending ? "正在发送…" : "正在播放…", "ok");
  });
  await tauri.event.listen("continuous-result", (event) => {
    handleTranscription(event.payload, { append: true });
  });
  await tauri.event.listen("mobile-transcription", (event) => {
    handleTranscription(event.payload, { append: true, source: "mobile" });
  });
  await tauri.event.listen("continuous-error", (event) => {
    setStatus(String(event.payload), "error");
  });
  await tauri.event.listen("app-state", (event) => {
    const st = event.payload && event.payload.state;
    // Show the stop button only while playback is actually active.
    $("stopBtn").hidden = st !== "speaking";
    if (!state.listening) {
      // Playback finished (or was stopped): settle the playback status text so
      // "正在播放…" / "正在发送…" does not hang around forever.
      if (st === "idle") {
        const cur = $("status").textContent || "";
        if (cur.includes("正在播放") || cur.includes("正在发送")) {
          const done = cur
            .replace("正在播放…", "播放完成")
            .replace("正在播放", "播放完成")
            .replace("正在发送…", "已发送")
            .replace("正在发送", "已发送");
          setStatus(done, "ok");
        }
      }
      return;
    }
    if (st === "recording") {
      setDot("rec");
      setStatus("检测到语音…", "rec");
    } else if (st === "transcribing") {
      setDot("busy");
      setStatus("正在转写…", "busy");
    } else if (st === "speaking") {
      setDot("ok");
      setStatus("正在播放…", "ok");
    } else if (st === "idle") {
      if (!state.busy) {
        setDot("listening");
        setStatus(
          state.settings.listen_output
            ? "连续转写中… 正在收录电脑播放的声音"
            : "连续转写中… 停顿后自动转写",
          "ok"
        );
      }
    }
  });

  const zone = document.body;
  zone.addEventListener("dragover", (e) => e.preventDefault());
  zone.addEventListener("drop", (e) => e.preventDefault());
  await tauri.event.listen("tauri://drag-over", () => {
    document.body.classList.add("dragging");
  });
  await tauri.event.listen("tauri://drag-leave", () => {
    document.body.classList.remove("dragging");
  });
  await tauri.event.listen("tauri://drag-drop", (event) => {
    document.body.classList.remove("dragging");
    const paths = event.payload && event.payload.paths;
    if (paths && paths.length) transcribePath(paths[0]);
  });
}

function initRecordButton() {
  const btn = $("recordBtn");
  btn.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    if (state.busy) {
      e.preventDefault();
      cancelTranscription();
      return;
    }
    if (state.settings.mode === "continuous") return;
    e.preventDefault();
    state.pointerRecording = true;
    try {
      btn.setPointerCapture(e.pointerId);
    } catch (_) {}
    startRecording();
  });
  const end = () => {
    if (!state.pointerRecording) return;
    state.pointerRecording = false;
    if (state.settings.mode === "hold") stopRecording();
  };
  btn.addEventListener("pointerup", end);
  btn.addEventListener("pointercancel", end);
  btn.addEventListener("click", () => {
    if (state.settings.mode === "continuous") toggleContinuous();
  });
  btn.addEventListener("contextmenu", (e) => e.preventDefault());
}

async function setMode(mode) {
  if (state.settings.mode === mode) return;
  if (state.listening) await stopContinuous();
  if (state.recording) return;
  const ok = await patchSettings({ mode });
  if (ok) {
    setStatus(
      mode === "continuous"
        ? "连续转写模式：按快捷键开始 / 停止转写"
        : "按住说话模式：按住快捷键录音，松开完成转写"
    );
  }
}

async function init() {
  if (!tauri) {
    setStatus("请通过 Tauri 运行此页面", "error");
    return;
  }

  initRecordButton();
  $("fileBtn").addEventListener("click", pickAndTranscribe);
  $("enrollBtn").addEventListener("click", enrollVoice);
  $("settingsBtn").addEventListener("click", () => openSettings());
  if ($("traceBtn")) $("traceBtn").addEventListener("click", () => openTrace());
  if ($("traceClose")) $("traceClose").addEventListener("click", () => closeTrace());
  if ($("reviewOpen")) $("reviewOpen").addEventListener("click", () => openTrace());
  if ($("setupDownloadBtn")) {
    $("setupDownloadBtn").addEventListener("click", () => openSettings("models"));
  }
  if ($("cloneModelAction")) {
    $("cloneModelAction").addEventListener("click", () => switchSettingsTab("models"));
  }
  $("settingsClose").addEventListener("click", closeSettings);
  $("settingsModal").addEventListener("click", (e) => {
    if (e.target === $("settingsModal")) closeSettings();
  });
  document.querySelectorAll(".settings-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchSettingsTab(btn.dataset.tab));
  });
  window.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if ($("traceModal") && !$("traceModal").hidden) {
      closeTrace();
      return;
    }
    if (!$("settingsModal").hidden && !state.capturingHotkey) closeSettings();
  });
  if ($("downloadRecommendedBtn")) {
    $("downloadRecommendedBtn").addEventListener("click", downloadSelectedModels);
  }
  $("corpusRecordBtn").addEventListener("click", toggleCorpusRecording);
  $("corpusEnrollBtn").addEventListener("click", enrollFromCorpus);
  $("corpusOpenBtn").addEventListener("click", async () => {
    try {
      await invoke("open_corpus_dir");
    } catch (e) {
      setCorpusStatus(String(e), "error");
    }
  });
  $("voicesOpenBtn").addEventListener("click", async () => {
    try {
      await invoke("open_voices_dir");
    } catch (e) {
      setVoiceProfileStatus(String(e), "error");
    }
  });
  $("sendBtn").addEventListener("click", () => sendToMic());
  $("synthBtn").addEventListener("click", async () => {
    setStatus("正在合成…", "busy");
    const ok = await doSynthesize();
    if (ok) {
      setDot("ok");
      setStatus("正在播放", "ok");
    }
  });
  $("stopBtn").addEventListener("click", doStop);
  $("text").addEventListener("input", () => {
    updateCharCount();
    clearPendingReviewsForManualEdit();
  });
  $("language").addEventListener("change", async (e) => {
    const ok = await patchSettings({ language: e.target.value });
    if (!ok) return;
    applyLanguageVoice();
    await patchSettings({ voice: $("voice").value });
  });
  $("voice").addEventListener("change", (e) =>
    patchSettings({ voice: e.target.value })
  );

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });
  $("hotkeyEdit").addEventListener("click", () => {
    if (state.capturingHotkey === "hotkey") stopHotkeyCapture();
    else startHotkeyCapture("hotkey");
  });
  $("hotkeyReset").addEventListener("click", async () => {
    const ok = await patchSettings({ hotkey: DEFAULT_HOTKEY });
    if (ok) setStatus(`说话快捷键已恢复为 ${prettyHotkey(DEFAULT_HOTKEY)}`, "ok");
  });
  $("sendHotkeyEdit").addEventListener("click", () => {
    if (state.capturingHotkey === "send_hotkey") stopHotkeyCapture();
    else startHotkeyCapture("send_hotkey");
  });
  $("sendHotkeyReset").addEventListener("click", async () => {
    const ok = await patchSettings({ send_hotkey: "" });
    if (ok) setStatus("已清除发送语音键", "ok");
  });

  $("autoCopy").addEventListener("change", (e) =>
    patchSettings({ auto_copy: e.target.checked })
  );
  if ($("autoType")) {
    $("autoType").addEventListener("change", async (e) => {
      const enabled = e.target.checked;
      const ok = await patchSettings({ auto_type: enabled });
      if (!ok || !enabled) return;
      try {
        await invoke("prepare_text_input");
        setStatus("已开启写入光标：转写完成后会自动输入到当前光标位置", "ok");
      } catch (err) {
        setStatus(String(err), "error");
      }
    });
  }
  if ($("zhCorrect")) {
    $("zhCorrect").addEventListener("change", (e) =>
      patchSettings({ zh_correct: e.target.checked })
    );
  }
  if ($("zhLmCorrect")) {
    $("zhLmCorrect").addEventListener("change", async (e) => {
      const enabled = e.target.checked;
      if (!enabled) {
        await patchSettings({ zh_lm_correct: false });
        return;
      }
      const model = state.modelFiles.find((f) => f.id === "zh_lm");
      if (!model || !model.installed) {
        e.target.checked = false;
        setStatus("正在下载整句纠错模型…", "busy");
        const ok = await downloadModelIds(["zh_lm"]);
        if (!ok) {
          setStatus("整句纠错模型下载失败，开关保持关闭", "error");
          return;
        }
      }
      await patchSettings({ zh_lm_correct: true });
      setStatus("已开启整句纠错", "ok");
    });
  }
  if ($("recentHotwords")) {
    $("recentHotwords").addEventListener("change", (e) =>
      patchSettings({ recent_hotwords: e.target.checked })
    );
  }
  if ($("clearRecentHotwords")) {
    $("clearRecentHotwords").addEventListener("click", async () => {
      try {
        await invoke("clear_recent_hotwords");
        setStatus("已清空最近专名", "ok");
      } catch (e) {
        setStatus(`清空失败: ${e}`, "error");
      }
    });
  }
  if ($("listenOutput")) {
    $("listenOutput").addEventListener("change", async (e) => {
      const wasListening = state.listening;
      if (wasListening) await stopContinuous();
      const ok = await patchSettings({ listen_output: e.target.checked });
      if (ok && wasListening) await startContinuous();
    });
  }
  if ($("hotwordPackList")) {
    $("hotwordPackList").addEventListener("change", async (e) => {
      const cb = e.target.closest("input[data-hotword-pack]");
      if (!cb) return;
      const packId = cb.dataset.hotwordPack;
      const checked = cb.checked;
      if (checked) {
        const ok = await ensureHotwordPack(packId);
        if (!ok) {
          cb.checked = false;
          return;
        }
      }
      const packs = new Set(state.settings.hotword_packs || []);
      if (checked) packs.add(packId);
      else packs.delete(packId);
      const ok = await patchSettings({ hotword_packs: [...packs] });
      if (!ok) cb.checked = !checked;
      if (typeof renderHotwordPacks === "function") renderHotwordPacks();
    });
  }
  if ($("customHotwords")) {
    let hotwordTimer = null;
    $("customHotwords").addEventListener("input", (e) => {
      const value = e.target.value;
      if (hotwordTimer) clearTimeout(hotwordTimer);
      hotwordTimer = setTimeout(() => {
        hotwordTimer = null;
        patchSettings({ custom_hotwords: parseCustomHotwords(value) });
      }, 500);
    });
    $("customHotwords").addEventListener("change", (e) => {
      if (hotwordTimer) {
        clearTimeout(hotwordTimer);
        hotwordTimer = null;
      }
      patchSettings({ custom_hotwords: parseCustomHotwords(e.target.value) });
    });
  }
  $("autoPlay").addEventListener("change", (e) =>
    patchSettings({ auto_play: e.target.checked })
  );
  if ($("autoSend")) {
    $("autoSend").addEventListener("change", (e) =>
      patchSettings({ auto_send: e.target.checked })
    );
  }
  $("floatingToggle").addEventListener("change", (e) =>
    patchSettings({ floating: e.target.checked })
  );
  if ($("mobileMic")) {
    $("mobileMic").addEventListener("change", (e) => {
      saveMobileMic(e.target.checked);
    });
  }
  if ($("mobileQrBtn")) {
    $("mobileQrBtn").addEventListener("click", async (e) => {
      e.stopPropagation();
      const pop = $("mobileQrPop");
      if (!pop) return;
      const opening = pop.hidden;
      pop.hidden = !opening;
      if (opening) await refreshMobileServer();
    });
    $("mobileQrClose").addEventListener("click", () => {
      $("mobileQrPop").hidden = true;
    });
    document.addEventListener("click", (e) => {
      const pop = $("mobileQrPop");
      if (!pop || pop.hidden) return;
      if (pop.contains(e.target) || $("mobileQrBtn").contains(e.target)) return;
      pop.hidden = true;
    });
    document.addEventListener("keydown", (e) => {
      const pop = $("mobileQrPop");
      if (e.key === "Escape" && pop && !pop.hidden) pop.hidden = true;
    });
  }
  const wireMobileCopy = (btnId, textId, label) => {
    const btn = $(btnId);
    if (!btn) return;
    btn.addEventListener("click", async () => {
      const text = ($(textId) && $(textId).textContent) || "";
      if (!text) return;
      try {
        await invoke("copy_to_clipboard", { text });
        setMobileStatus(`已复制${label}`, "ok");
      } catch (e) {
        setMobileStatus(String(e), "error");
      }
    });
  };
  wireMobileCopy("mobileCopyUrl", "mobileUrl", "收音链接");
  wireMobileCopy("mobileCopyCa", "mobileCaUrl", "证书地址");
  $("outputDevice").addEventListener("change", (e) =>
    patchSettings({ output_device: e.target.value })
  );
  if ($("sendDevice")) {
    $("sendDevice").addEventListener("change", (e) =>
      patchSettings({ send_device: e.target.value })
    );
  }
  $("inputDevice").addEventListener("change", (e) =>
    patchSettings({ input_device: e.target.value })
  );
  $("proxyPort").addEventListener("change", (e) => saveProxyPort(e.target.value));
  // Range sliders: update the value label while dragging, save immediately on
  // release (`change`) and also save on a short debounce while dragging so a
  // tuning change is persisted even if `change` is never delivered.
  const wireSlider = (id, valueId, field, formatValue) => {
    const el = $(id);
    if (!el) return;
    let timer = null;
    const show = (v) => {
      if ($(valueId)) $(valueId).textContent = formatValue(v);
    };
    el.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      show(v);
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => {
        timer = null;
        patchSettings({ [field]: v });
      }, 300);
    });
    el.addEventListener("change", (e) => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      const v = Number(e.target.value);
      show(v);
      patchSettings({ [field]: v });
    });
  };
  wireSlider(
    "playbackVolume",
    "playbackVolumeValue",
    "playback_volume",
    (v) => `${Math.round(v * 100)}%`
  );
  wireSlider(
    "zipvoiceSpeed",
    "zipvoiceSpeedValue",
    "zipvoice_speed",
    (v) => `${v.toFixed(2)}×`
  );
  wireSlider("zipvoiceGuidance", "zipvoiceGuidanceValue", "zipvoice_guidance", (v) =>
    v.toFixed(2)
  );
  wireSlider(
    "qwen3Subtalker",
    "qwen3SubtalkerValue",
    "qwen3_subtalker_temperature",
    (v) => v.toFixed(2)
  );
  wireSlider(
    "qwen3Temperature",
    "qwen3TemperatureValue",
    "qwen3_temperature",
    (v) => v.toFixed(2)
  );
  wireSlider(
    "qwen3RepPenalty",
    "qwen3RepPenaltyValue",
    "qwen3_repetition_penalty",
    (v) => v.toFixed(2)
  );
  if ($("qwen3Icl")) {
    $("qwen3Icl").addEventListener("change", (e) =>
      patchSettings({ qwen3_icl: e.target.checked })
    );
  }

  await loadSettings();
  await refreshMobileServer();
  wireRefTextModal();
  // If the webview reloaded while the settings view was open, shrink back.
  invoke("set_settings_window", { open: false }).catch(() => {});
  invoke("set_correction_window", { open: false }).catch(() => {});
  await loadOutputDevices();
  renderSettings();
  updateCharCount();
  updateTraceButton();
  loadVoices();
  await initEvents();
  await loadModelFiles();
  if (state.modelFiles.some((f) => f.required && !f.installed)) {
    setStatus("请先在设置中下载模型文件", "error");
  }
}

init();
