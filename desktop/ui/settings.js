/* ---------- model download proxy ---------- */

function setProxyStatus(message, kind = "") {
  const el = $("proxyStatus");
  if (!el) return;
  el.textContent = message;
  el.className = "status" + (kind ? " " + kind : "");
}

async function saveProxyPort(rawValue) {
  const port = rawValue.trim();
  if (port && (!/^\d{1,5}$/.test(port) || Number(port) < 1 || Number(port) > 65535)) {
    setProxyStatus("端口需为 1–65535 的数字，留空表示不走代理", "error");
    $("proxyPort").value = state.settings.proxy_port || "";
    return;
  }
  const ok = await patchSettings({ proxy_port: port });
  if (!ok) {
    setProxyStatus("保存代理设置失败", "error");
    $("proxyPort").value = state.settings.proxy_port || "";
    return;
  }
  setProxyStatus(
    port ? `已启用本地 SOCKS5 代理 127.0.0.1:${port}` : "已关闭代理，下载将直接连接",
    "ok"
  );
}

/* ---------- model file downloads ---------- */

function setModelFileStatus(message, kind = "") {
  const el = $("modelFileStatus");
  el.textContent = message;
  el.className = "status" + (kind ? " " + kind : "");
}

function makeModelRow(title, note) {
  const row = document.createElement("div");
  row.className = "model-row";
  const info = document.createElement("div");
  info.className = "model-info";
  const name = document.createElement("div");
  name.className = "model-name";
  name.textContent = title;
  name.title = title;
  const desc = document.createElement("div");
  desc.className = "model-note";
  desc.textContent = note;
  desc.title = note;
  info.appendChild(name);
  info.appendChild(desc);
  row.appendChild(info);
  return row;
}

function makeRowButton(label, onClick, disabled = false) {
  const btn = document.createElement("button");
  btn.className = "link-btn";
  btn.textContent = label;
  btn.disabled = disabled;
  btn.addEventListener("click", onClick);
  return btn;
}

function renderModelDependencies() {
  const el = $("zhLmModelStatus");
  if (el) {
    const f = modelById("zh_lm");
    if (!f) {
      el.textContent = "";
      el.className = "model-state";
    } else if (!f.installed) {
      el.textContent = state.modelBusy ? "下载中…" : "需下载";
      el.className = "model-state" + (state.modelBusy ? " active" : "");
    } else if (state.settings.zh_lm_correct) {
      el.textContent = "使用中";
      el.className = "model-state active";
    } else {
      el.textContent = "已下载";
      el.className = "model-state";
    }
  }

  const badge = $("cloneModelBadge");
  const desc = $("cloneModelDesc");
  const status = $("cloneModelStatus");
  const action = $("cloneModelAction");
  if (!badge || !desc || !status || !action) return;
  const cloneId = state.settings.clone_engine === "zipvoice" ? "zipvoice" : "qwen3tts";
  const cloneName = cloneId === "zipvoice" ? "ZipVoice" : "Qwen3-TTS";
  const model = modelById(cloneId);
  const installed = Boolean(model && model.installed);
  badge.className = "model-badge" + (installed ? " ok" : "");
  badge.textContent = installed ? "已就绪" : "待下载";
  desc.textContent = `当前使用 ${cloneName}。${installed ? "已就绪" : "首次创建音色前需要先下载这个模型。"}也可以在「模型与语音」里切换或重新下载。`;
  status.textContent = installed ? "使用中" : "未下载";
  status.className = "status" + (installed ? " ok" : "");
  action.textContent = installed ? "管理模型" : "去下载";
}

function openCloneModelSetupIfNeeded() {
  const cloneId = state.settings.clone_engine === "zipvoice" ? "zipvoice" : "qwen3tts";
  const model = modelById(cloneId);
  if (!model || model.installed) return true;
  const cloneName = cloneId === "zipvoice" ? "ZipVoice" : "Qwen3-TTS";
  openSettings("models");
  setStatus(`请先下载${cloneName}声音克隆模型，再创建或使用音色`, "error");
  return false;
}

function renderHotwordPacks() {
  const list = $("hotwordPackList");
  if (!list) return;
  const packs = (state.modelFiles || []).filter((f) => (f.id || "").startsWith("hotword:"));
  list.innerHTML = "";
  for (const f of packs) {
    const packId = f.id.slice("hotword:".length);
    const enabled = (state.settings.hotword_packs || []).includes(packId);
    const progress = state.modelProgress[`hotword:${packId}`];
    const downloading = Boolean(state.modelBusy && progress);
    const row = document.createElement("div");
    row.className = "setting-row";
    const info = document.createElement("div");
    info.className = "setting-info";
    const labelRow = document.createElement("span");
    labelRow.className = "hotword-pack-label";
    const dot = document.createElement("span");
    dot.className = "dot" + (f.installed && enabled ? " ok" : "");
    dot.title = f.installed
      ? enabled
        ? "使用中"
        : "已下载，未开启"
      : enabled
      ? "已开启，等待下载"
      : "未下载（开启时自动下载）";
    const label = document.createElement("span");
    label.className = "setting-label";
    label.textContent = f.label;
    labelRow.appendChild(dot);
    labelRow.appendChild(label);
    const note = document.createElement("span");
    note.className = "setting-note";
    note.textContent = downloading
      ? `${f.note} · 下载中…`
      : f.installed
      ? `${f.note} · ${enabled ? "使用中" : "已下载，未开启"}`
      : `${f.note} · ${enabled ? "已开启，待下载" : "未下载"}`;
    info.appendChild(labelRow);
    info.appendChild(note);
    const sw = document.createElement("label");
    sw.className = "switch";
    sw.title = `开启${f.label}`;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.dataset.hotwordPack = packId;
    input.checked = enabled;
    input.disabled = state.modelBusy;
    const slider = document.createElement("span");
    slider.className = "slider";
    sw.appendChild(input);
    sw.appendChild(slider);
    row.appendChild(info);
    row.appendChild(sw);
    list.appendChild(row);
  }
}

const MODEL_GROUP_META = {
  语音转写: {
    title: "语音转写（说话 → 文字）",
    desc: "SenseVoice 适合中文通用转写；Paraformer-zh 速度快、支持方言；Whisper 支持自定义热词引导，专名场景可优先试用。点「使用」直接切换，未下载的模型可点「下载并使用」。",
  },
  音色克隆: {
    title: "音色克隆（文字 → 我的声音）",
    desc: "Qwen3-TTS 音质更像本人；ZipVoice 更轻、速度更快。点「使用」直接切换，未下载的模型可点「下载并使用」。",
  },
  转写纠错: {
    title: "转写纠错",
    desc: "配合「整句纠错」开关使用；也可以在这里直接下载并开启。",
  },
};

const MODEL_GROUP_ORDER = ["语音转写", "音色克隆", "转写纠错"];

function modelById(id) {
  return state.modelFiles.find((f) => f.id === id);
}

function updateDownloadBtn() {
  const btn = $("downloadRecommendedBtn");
  if (!btn) return;
  const pending = state.modelFiles.filter(
    (f) => (f.default_download || f.required) && !f.installed
  );
  btn.disabled = state.modelBusy || pending.length === 0;
  btn.textContent = state.modelBusy
    ? "下载中…"
    : pending.length
    ? `下载推荐模型（${pending.length} 个）`
    : "推荐模型已就绪";
  const status = $("modelSetupStatus");
  if (status) {
    if (state.modelBusy) {
      status.textContent = "正在下载，请保持网络连接";
      status.className = "status busy";
    } else if (pending.length) {
      status.textContent = "首次使用请下载；之后可在这里切换模型";
      status.className = "status";
    } else {
      status.textContent = "已就绪，可以开始使用";
      status.className = "status ok";
    }
  }
  const badge = $("modelSetupBadge");
  if (badge) {
    badge.className = "model-badge" + (!pending.length ? " ok" : "");
    badge.textContent = !pending.length ? "已就绪" : "待下载";
  }
}

function hasMissingRequiredModel() {
  return state.modelFiles.some((f) => f.required && !f.installed);
}

function openModelSetupIfNeeded() {
  if (!hasMissingRequiredModel()) return true;
  openSettings("models");
  setStatus("请先下载当前需要的模型，再开始使用", "error");
  return false;
}

function updateModelBadge() {
  const missingRequired = hasMissingRequiredModel();
  $("settingsBtn").classList.toggle("warn", missingRequired);
  $("settingsBtn").title = missingRequired ? "设置（缺少必要模型）" : "设置";
  const banner = $("setupBanner");
  if (banner) {
    // Only block the main flow for required models. The recommended bundle
    // can still be completed later from the models page.
    banner.hidden = !missingRequired;
    const text = $("setupBannerText");
    if (text) text.textContent = "首次使用需要下载语音模型";
  }
}

function modelActionKind(f) {
  if ((f.id || "").startsWith("whisper:") || f.id === "sensevoice" || f.id === "paraformer" || f.id === "qwen3_asr") return "stt";
  if (f.id === "qwen3tts" || f.id === "zipvoice") return "clone";
  if (f.id === "zh_lm") return "zh_lm";
  return "other";
}

async function activateModel(f) {
  const kind = modelActionKind(f);
  let patch = null;
  let label = f.label;
  if (kind === "stt") {
    if (f.id === "sensevoice") {
      patch = { stt_engine: "sensevoice" };
      label = "SenseVoice 中文转写";
    } else if (f.id === "paraformer") {
      patch = { stt_engine: "paraformer" };
      label = "Paraformer-zh 中文转写";
    } else if (f.id === "qwen3_asr") {
      patch = { stt_engine: "qwen3_asr" };
      label = "Qwen3-ASR 多语言转写";
    } else {
      patch = {
        stt_engine: "whisper",
        whisper_model: f.id.slice("whisper:".length),
      };
      label = f.label;
    }
  } else if (kind === "clone") {
    patch = { clone_engine: f.id === "zipvoice" ? "zipvoice" : "qwen3" };
    label = f.id === "zipvoice" ? "ZipVoice" : "Qwen3-TTS";
  } else if (kind === "zh_lm") {
    patch = { zh_lm_correct: true };
    label = "整句纠错";
  } else {
    return true;
  }
  const ok = await patchSettings(patch);
  if (!ok) return false;
  await Promise.all([loadModelFiles(), loadVoices()]);
  setStatus(`已切换为${label}`, "ok");
  return true;
}

async function useModel(f) {
  if (state.modelBusy) return;
  if (!f.installed) {
    const ok = await downloadModelIds([f.id]);
    if (!ok) return;
  }
  await activateModel(f);
}

function renderModelFiles() {
  const list = $("modelFileList");
  if (!list) return;
  list.innerHTML = "";
  const groups = MODEL_GROUP_ORDER.map((key) => ({
    key,
    items: state.modelFiles.filter(
      (f) => f.group === key && !f.id.startsWith("hotword:") && !f.id.startsWith("piper:")
    ),
  })).filter((g) => g.items.length);
  for (const { key, items } of groups) {
    const meta = MODEL_GROUP_META[key] || { title: key, desc: "" };
    const head = document.createElement("div");
    head.className = "model-group-head";
    const title = document.createElement("div");
    title.className = "model-group";
    title.textContent = meta.title;
    const desc = document.createElement("div");
    desc.className = "model-group-desc";
    desc.textContent = meta.desc;
    head.appendChild(title);
    head.appendChild(desc);
    list.appendChild(head);

    for (const f of items) {
      const row = makeModelRow(
        f.label + (f.default_download ? "（推荐）" : ""),
        f.note
      );
      const kind = modelActionKind(f);
      const stateText = document.createElement("span");
      stateText.className = "model-state";
      if (f.active && f.installed) {
        stateText.textContent = "使用中";
        stateText.classList.add("active");
      } else if (f.installed) {
        stateText.textContent = "已下载";
      } else {
        stateText.textContent = "未下载";
      }
      row.appendChild(stateText);

      if (f.active && f.installed) {
        // The state text is the whole status: no action needed.
      } else if (f.installed) {
        row.appendChild(
          makeRowButton(kind === "zh_lm" ? "开启" : "使用", () => useModel(f))
        );
      } else {
        const label = f.active
          ? "下载"
          : kind === "zh_lm"
          ? "下载并开启"
          : kind === "other"
          ? "下载"
          : "下载并使用";
        const btn = makeRowButton(label, () => useModel(f), state.modelBusy);
        row.appendChild(btn);
      }

      const prog = state.modelProgress[f.id];
      if (prog && !f.installed) {
        const wrap = document.createElement("div");
        wrap.className = "model-progress";
        const bar = document.createElement("div");
        bar.className = "model-progress-bar";
        const fill = document.createElement("div");
        fill.className = "model-progress-fill" + (prog.phase === "error" ? " error" : "");
        fill.style.width = `${Math.max(2, prog.percent || 0)}%`;
        bar.appendChild(fill);
        wrap.appendChild(bar);
        const text = document.createElement("div");
        text.className = "model-progress-text";
        const speed = prog.phase === "progress" ? fmtSpeed(prog.speed_bps) : "";
        const baseMsg = prog.message || `${prog.percent || 0}%`;
        text.textContent = speed ? `${baseMsg} · ${speed}` : baseMsg;
        wrap.appendChild(text);
        row.querySelector(".model-info").appendChild(wrap);
      }
      list.appendChild(row);
    }
  }
  updateDownloadBtn();
  updateModelBadge();
  renderModelDependencies();
}

async function loadModelFiles() {
  let files = [];
  try {
    files = await invoke("list_model_files");
  } catch (e) {
    setModelFileStatus(String(e), "error");
    return;
  }
  state.modelFiles = files || [];
  for (const f of state.modelFiles) {
    if (f.installed) delete state.modelProgress[f.id];
  }
  updateModelBadge();
  renderModelFiles();
  renderHotwordPacks();
  renderModelDependencies();
  if (typeof renderPiperSection === "function") renderPiperSection();
}

function onModelProgress(payload) {
  if (!payload || !payload.id) return;
  state.modelProgress[payload.id] = payload;
  const kind = payload.phase === "error" ? "error" : payload.phase === "done" ? "ok" : "busy";
  setModelFileStatus(payload.message || "", kind);
  renderModelFiles();
  renderHotwordPacks();
}

async function downloadModelIds(ids) {
  if (state.modelBusy) return false;
  const pending = [...new Set(ids)].filter((id) => {
    const f = modelById(id);
    return f && !f.installed;
  });
  if (!pending.length) return true;
  state.modelBusy = true;
  state.modelProgress = {};
  setModelFileStatus("准备下载…", "busy");
  renderModelFiles();
  try {
    await invoke("download_model_files", { ids: pending });
    setModelFileStatus("模型已下载完成", "ok");
    return true;
  } catch (e) {
    setModelFileStatus(String(e), "error");
    return false;
  } finally {
    state.modelBusy = false;
    await loadModelFiles();
    await loadVoices();
    if (!state.modelFiles.some((f) => f.required && !f.installed)) {
      setStatus("模型已就绪，可以开始使用", "ok");
    }
  }
}

async function downloadSelectedModels() {
  const ids = state.modelFiles
    .filter((f) => (f.default_download || f.required) && !f.installed)
    .map((f) => f.id);
  if (!ids.length) {
    setModelFileStatus("推荐模型都已下载", "ok");
    return;
  }
  await downloadModelIds(ids);
}

/* ---------- optional Piper TTS models ---------- */

function setModelStatus(message, kind = "") {
  const el = $("modelStatus");
  el.textContent = message;
  el.className = "status" + (kind ? " " + kind : "");
}

async function renderPiperSection() {
  let models = [];
  try {
    models = await invoke("list_piper_models");
  } catch (e) {
    setModelStatus(String(e), "error");
    return;
  }
  const installedById = new Map((models || []).map((m) => [`piper:${m.id}`, m]));
  const presets = (state.modelFiles || []).filter((f) => f.id.startsWith("piper:"));
  const installedCount = (models || []).length;
  $("piperSummary").textContent = installedCount
    ? `${installedCount} 个已下载`
    : "未下载（使用系统语音）";

  const installed = $("installedList");
  installed.innerHTML = "";
  const seen = new Set();
  const addRow = (title, note, model, fileId) => {
    const row = makeModelRow(title, note);
    const active = model
      ? state.settings.voice === `piper:${model.id}`
      : false;
    const stateText = document.createElement("span");
    stateText.className = "model-state" + (active ? " active" : "");
    stateText.textContent = active ? "使用中" : model ? "已下载" : "未下载";
    row.appendChild(stateText);
    if (model) {
      seen.add(`piper:${model.id}`);
      if (!active) {
        row.appendChild(
          makeRowButton("使用", async () => {
            await loadVoices();
            await selectVoice(`piper:${model.id}`);
            closeSettings();
            setStatus(`已选择语音模型「${model.name}」`, "ok");
          })
        );
      }
      row.appendChild(makeRowButton("删除", () => removeModel(model.id)));
    } else {
      row.appendChild(
        makeRowButton("下载", async () => {
          const ok = await downloadModelIds([fileId]);
          if (ok) setModelStatus("下载完成，可在顶部声音列表中选择", "ok");
        })
      );
    }
    installed.appendChild(row);
  };

  for (const f of presets) {
    const model = installedById.get(f.id);
    addRow(f.label, f.note, model, f.id);
  }
  for (const m of models || []) {
    if (seen.has(`piper:${m.id}`)) continue;
    const note = `${m.language || "未知语言"} · ${m.sample_rate}Hz · ${m.speakers} 说话人`;
    addRow(m.name, note, m, `piper:${m.id}`);
  }
  if (!installed.children.length) {
    const empty = document.createElement("div");
    empty.className = "model-note";
    empty.textContent = "暂无 Piper 模型。默认使用系统语音，需要时可在上方下载。";
    installed.appendChild(empty);
  }
}

async function removeModel(id) {
  if (state.modelBusy) return;
  state.modelBusy = true;
  setModelStatus("正在删除模型…", "busy");
  try {
    await invoke("delete_piper_model", { id });
    const wasSelected = $("voice").value === `piper:${id}`;
    await loadVoices();
    if (wasSelected) await selectVoice("");
    setStatus("已删除模型，系统 TTS 仍可用", "ok");
    setModelStatus("已删除模型", "ok");
  } catch (e) {
    setModelStatus(String(e), "error");
  } finally {
    state.modelBusy = false;
    await renderPiperSection();
    await loadModelFiles();
  }
}

/* ---------- clone corpus capture ---------- */

function setCorpusStatus(message, kind = "") {
  const el = $("corpusStatus");
  el.textContent = message;
  el.className = "status" + (kind ? " " + kind : "");
}

function fmtTime(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function fmtSize(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)}MB`;
  return `${Math.max(1, Math.round(bytes / 1024))}KB`;
}

function fmtSpeed(bps) {
  if (!bps || bps <= 0) return "";
  if (bps >= 1024 * 1024) return `${(bps / 1024 / 1024).toFixed(1)} MB/s`;
  if (bps >= 1024) return `${Math.round(bps / 1024)} KB/s`;
  return `${Math.round(bps)} B/s`;
}

function fmtDate(ms) {
  const d = new Date(ms);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function updateCorpusButton() {
  const btn = $("corpusRecordBtn");
  btn.textContent = state.corpusRecording ? "停止并保存" : "开始录制";
  btn.classList.toggle("recording", state.corpusRecording);
}

function stopCorpusTimer() {
  if (state.corpusTimer) clearInterval(state.corpusTimer);
  state.corpusTimer = null;
  $("corpusTimer").textContent = "";
}

function startCorpusTimer(baseMs = 0) {
  stopCorpusTimer();
  state.corpusStartedAt = Date.now() - baseMs;
  const tick = () => {
    $("corpusTimer").textContent = fmtTime(Date.now() - state.corpusStartedAt);
  };
  tick();
  state.corpusTimer = setInterval(tick, 250);
}

function updateCorpusEnrollBtn() {
  $("corpusEnrollBtn").disabled = state.corpusSelected.size === 0;
}

function renderCorpusFiles() {
  const list = $("corpusList");
  list.innerHTML = "";
  if (!state.corpusFiles.length) {
    const empty = document.createElement("div");
    empty.className = "model-note";
    empty.textContent = "还没有录音。播放想保存的语音时，点「开始录制」。";
    list.appendChild(empty);
    updateCorpusEnrollBtn();
    return;
  }
  for (const f of state.corpusFiles) {
    const title = f.created_ms ? `录音 ${fmtDate(f.created_ms)}` : f.name;
    const dur = f.duration_secs ? `${f.duration_secs.toFixed(1)}s` : "未知时长";
    const note = `${dur} · ${fmtSize(f.size_bytes)} · ${f.name}`;
    const row = makeModelRow(title, note);
    const check = document.createElement("input");
    check.type = "checkbox";
    check.className = "model-check";
    check.checked = state.corpusSelected.has(f.path);
    check.addEventListener("change", () => {
      if (check.checked) state.corpusSelected.add(f.path);
      else state.corpusSelected.delete(f.path);
      updateCorpusEnrollBtn();
    });
    row.insertBefore(check, row.firstChild);
    row.appendChild(
      makeRowButton("试听", async () => {
        try {
          await invoke("play_audio", { path: f.path });
          setCorpusStatus("正在试听…", "ok");
        } catch (e) {
          setCorpusStatus(String(e), "error");
        }
      })
    );
    row.appendChild(makeRowButton("删除", () => removeCorpusFile(f.path)));
    list.appendChild(row);
  }
  updateCorpusEnrollBtn();
}

async function loadCorpusFiles() {
  let files = [];
  try {
    files = await invoke("list_corpus_files");
  } catch (e) {
    setCorpusStatus(String(e), "error");
  }
  state.corpusFiles = files || [];
  const valid = new Set(state.corpusFiles.map((f) => f.path));
  for (const p of [...state.corpusSelected]) {
    if (!valid.has(p)) state.corpusSelected.delete(p);
  }
  renderCorpusFiles();
}

async function loadCorpusStatus() {
  try {
    const st = await invoke("get_corpus_status");
    state.corpusRecording = !!(st && st.recording);
    if (state.corpusRecording) startCorpusTimer((st && st.elapsed_ms) || 0);
    else stopCorpusTimer();
  } catch (e) {
    state.corpusRecording = false;
    stopCorpusTimer();
  }
  updateCorpusButton();
  await loadCorpusFiles();
  try {
    const available = await invoke("system_capture_available");
    const onWindows = /Windows/i.test(navigator.userAgent || "");
    $("corpusNote").textContent = available
      ? onWindows
        ? "录制电脑正在播放的声音，比如微信语音。点「开始录制」后播放要保存的语音，再点「停止并保存」。勾选多段录音可以合并创建成一个音色，总长建议 3–10 秒（最长 15 秒），对应的文字会自动识别。"
        : "录制电脑正在播放的声音，比如微信语音。点「开始录制」后播放要保存的语音，再点「停止并保存」。勾选多段录音可以合并创建成一个音色，总长建议 3–10 秒（最长 15 秒），对应的文字会自动识别。首次使用请允许「录制系统音频」权限（macOS 14.2 及以上）。"
      : "当前系统不能直接录制电脑里播放的声音（仅 macOS 14.2 及以上和 Windows 支持）；可以先装一个虚拟声卡，再用录音的方式创建音色。";
  } catch (_) {}
}

async function toggleCorpusRecording() {
  if (state.corpusRecording) {
    setCorpusStatus("正在保存录音…", "busy");
    try {
      const f = await invoke("stop_corpus_recording");
      state.corpusRecording = false;
      stopCorpusTimer();
      updateCorpusButton();
      const dur = f.duration_secs ? `（${f.duration_secs.toFixed(1)}s）` : "";
      setCorpusStatus(`已保存${dur}`, "ok");
      await loadCorpusFiles();
    } catch (e) {
      state.corpusRecording = false;
      stopCorpusTimer();
      updateCorpusButton();
      setCorpusStatus(String(e), "error");
    }
  } else {
    if (!openModelSetupIfNeeded()) return;
    if (!openCloneModelSetupIfNeeded()) return;
    setCorpusStatus("正在准备录制…", "busy");
    try {
      await invoke("start_corpus_recording");
      state.corpusRecording = true;
      startCorpusTimer(0);
      updateCorpusButton();
      setCorpusStatus("正在录制电脑播放的声音…请播放要保存的语音", "rec");
    } catch (e) {
      state.corpusRecording = false;
      updateCorpusButton();
      setCorpusStatus(String(e), "error");
    }
  }
}

async function removeCorpusFile(path) {
  try {
    await invoke("delete_corpus_file", { path });
    state.corpusSelected.delete(path);
    setCorpusStatus("已删除录音文件", "ok");
    await loadCorpusFiles();
  } catch (e) {
    setCorpusStatus(String(e), "error");
  }
}

async function enrollFromCorpus() {
  if (!state.corpusSelected.size) return;
  if (!openModelSetupIfNeeded()) return;
  if (!openCloneModelSetupIfNeeded()) return;
  $("corpusEnrollBtn").disabled = true;
  const paths = [...state.corpusSelected];
  const language = $("language").value;
  try {
    const name = $("corpusVoiceName").value.trim() || null;
    setCorpusStatus("正在识别录音里的文字…", "busy");
    const text = await invoke("preview_reference_text", { paths, language });
    const edited = await openRefTextModal({
      title: "核对录音对应的文字",
      text,
      confirmLabel: "确认并创建",
    });
    if (edited === null) {
      setCorpusStatus("已取消创建");
      return;
    }
    setCorpusStatus("正在创建音色…", "busy");
    const profile = await invoke("enroll_voice_from_corpus", {
      paths,
      name,
      language,
      referenceText: edited,
    });
    await loadVoices();
    await selectVoice(`clone:${profile.id}`);
    setStatus(`已用所选录音创建音色「${profile.name}」`, "ok");
    setCorpusStatus(`已创建音色「${profile.name}」`, "ok");
    await renderVoiceProfiles();
  } catch (e) {
    setCorpusStatus(String(e), "error");
  } finally {
    updateCorpusEnrollBtn();
  }
}

/* ---------- enrolled voice profiles ---------- */

function setVoiceProfileStatus(message, kind = "") {
  const el = $("voiceProfileStatus");
  if (!el) return;
  el.textContent = message;
  el.className = "status" + (kind ? " " + kind : "");
}

async function renderVoiceProfiles() {
  const list = $("voiceProfileList");
  if (!list) return;
  let profiles = [];
  try {
    profiles = await invoke("list_clone_voices");
  } catch (e) {
    setVoiceProfileStatus(String(e), "error");
    return;
  }
  list.innerHTML = "";
  if (!profiles || !profiles.length) {
    const empty = document.createElement("div");
    empty.className = "model-note";
    empty.textContent = "还没有创建音色（可以在上方录制并创建，或点击主界面右上角的「录入我的声音」）";
    list.appendChild(empty);
    return;
  }
  for (const p of profiles) {
    const refText = (p.reference_text || "").replace(/\s+/g, " ").trim();
    const created = p.created_at ? fmtDate(p.created_at) : "";
    const note = p.legacy
      ? `旧版音色（需要重新录入才能使用）${created ? ` · ${created}` : ""}`
      : `${
          refText ? `${cloneEngineLabel()} 声音克隆 · 录音文字：${refText.slice(0, 60)}` : `${cloneEngineLabel()} 声音克隆`
        }${created ? ` · ${created}` : ""}`;
    const row = makeModelRow(p.name, note);
    if (!p.legacy) {
      row.appendChild(
        makeRowButton("使用", async () => {
          await loadVoices();
          await selectVoice(`clone:${p.id}`);
          setStatus(`已选择音色「${p.name}」`, "ok");
          closeSettings();
        })
      );
    }
    if (!p.legacy) {
      row.appendChild(
        makeRowButton("音转文校正", async () => {
          const edited = await openRefTextModal({
            title: `音转文校正 · ${p.name}`,
            desc: "这是这段参考录音自动转写出来的文字。它要和录音实际说的话一致，会影响克隆合成效果；修正识别错误。保存后立即生效。",
            text: p.reference_text || "",
            confirmLabel: "保存",
          });
          if (edited === null) return;
          try {
            await invoke("update_voice_reference_text", {
              id: p.id,
              referenceText: edited,
            });
            setVoiceProfileStatus(`已更新音色「${p.name}」的文字`, "ok");
            await loadVoices();
          } catch (e) {
            setVoiceProfileStatus(String(e), "error");
          }
          await renderVoiceProfiles();
        })
      );
    }
    row.appendChild(makeRowButton("删除", () => removeVoiceProfile(p)));
    list.appendChild(row);
  }
}

async function removeVoiceProfile(p) {
  setVoiceProfileStatus("正在删除音色…", "busy");
  try {
    await invoke("delete_clone_voice", { id: p.id });
    const wasSelected = $("voice").value === `clone:${p.id}`;
    await loadVoices();
    if (wasSelected) await selectVoice("");
    setVoiceProfileStatus(`已删除音色「${p.name}」`, "ok");
    setStatus(`已删除音色「${p.name}」`, "ok");
  } catch (e) {
    setVoiceProfileStatus(String(e), "error");
  }
  await renderVoiceProfiles();
}

/* ---------- phone microphone service ---------- */

function setMobileStatus(message, kind = "") {
  const el = $("mobileServerStatus");
  if (!el) return;
  el.textContent = message;
  el.className = "status" + (kind ? " " + kind : "");
}

function renderMobileServer(info) {
  const running = Boolean(info && info.running);
  const box = $("mobileBox");
  if (box) box.hidden = !running;
  const qrBtn = $("mobileQrBtn");
  if (qrBtn) qrBtn.hidden = !running;
  if (!running) {
    const pop = $("mobileQrPop");
    if (pop) pop.hidden = true;
  }
  if (!running) return;
  if ($("mobileUrl")) $("mobileUrl").textContent = info.url || "";
  if ($("mobileCaUrl")) $("mobileCaUrl").textContent = info.ca_url || "";
}

async function renderMobileQr(info) {
  const pairs = [["mobileQrUrl", info.url]];
  for (const [elId, text] of pairs) {
    const el = $(elId);
    if (!el) continue;
    if (!text || typeof invoke !== "function") {
      el.innerHTML = "";
      continue;
    }
    try {
      const svg = await invoke("mobile_qr", { text });
      el.innerHTML = svg || "";
    } catch (e) {
      console.error("生成二维码失败", e);
      el.innerHTML = "";
    }
  }
}

async function refreshMobileServer() {
  if (!invoke) return;
  try {
    const info = await invoke("mobile_status");
    renderMobileServer(info);
    if (info && info.running) await renderMobileQr(info);
  } catch (e) {
    setMobileStatus(String(e), "error");
  }
}

async function saveMobileMic(enabled) {
  const prev = { ...state.settings };
  state.settings = { ...state.settings, mobile_mic: enabled };
  renderSettings();
  try {
    const saved = await invoke("save_settings", { settings: state.settings });
    if (saved) state.settings = { ...state.settings, ...saved };
    renderSettings();
    await refreshMobileServer();
    setMobileStatus(
      enabled ? "已开启：点主界面顶部二维码打开收音页" : "",
      enabled ? "ok" : ""
    );
    return true;
  } catch (e) {
    state.settings = prev;
    renderSettings();
    await refreshMobileServer();
    setMobileStatus(String(e), "error");
    return false;
  }
}

/* ---------- settings modal ---------- */

const SETTINGS_TABS = {
  general: { title: "通用", subtitle: "快捷键、悬浮窗与声音" },
  models: { title: "模型与语音", subtitle: "下载模型、选择转写和克隆方式" },
  clone: { title: "我的音色", subtitle: "录制声音，创建和管理我的音色" },
};

function switchSettingsTab(tab) {
  if (!SETTINGS_TABS[tab]) tab = "general";
  if (state.capturingHotkey) stopHotkeyCapture();
  state.settingsTab = tab;
  const meta = SETTINGS_TABS[tab];
  $("settingsTitle").textContent = meta.title;
  $("settingsSubtitle").textContent = meta.subtitle;
  document.querySelectorAll(".settings-tab").forEach((btn) => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".settings-panel").forEach((panel) => {
    panel.hidden = panel.dataset.panel !== tab;
  });
  const body = document.querySelector(".settings-body");
  if (body) body.scrollTop = 0;
}

// Resize the main window for the settings view (handled in Rust so the saved
// geometry lives outside the webview and survives page reloads).
function setSettingsWindow(open) {
  if (!invoke) return Promise.resolve();
  return invoke("set_settings_window", { open }).catch((e) => {
    console.error("调整设置窗口失败", e);
  });
}

async function openSettings(tab) {
  if (typeof closeTrace === "function" && $("traceModal") && !$("traceModal").hidden) {
    await closeTrace();
  }
  $("settingsModal").hidden = false;
  switchSettingsTab(tab || state.settingsTab || "general");
  setModelStatus("");
  setModelFileStatus("");
  setCorpusStatus("");
  setVoiceProfileStatus("");
  setProxyStatus("");
  setMobileStatus("");
  setSettingsWindow(true);
  await loadOutputDevices();
  await loadInputDevices();
  renderSettings();
  await Promise.all([
    loadModelFiles(),
    renderPiperSection(),
    loadCorpusStatus(),
    renderVoiceProfiles(),
    refreshMobileServer(),
  ]);
}

function closeSettings() {
  if (state.capturingHotkey) stopHotkeyCapture();
  stopCorpusTimer();
  $("settingsModal").hidden = true;
  return setSettingsWindow(false);
}

