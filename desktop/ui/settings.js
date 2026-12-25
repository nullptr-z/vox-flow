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

function updateDownloadBtn() {
  const pending = [...state.modelSelected].filter((id) => {
    const f = state.modelFiles.find((x) => x.id === id);
    return f && !f.installed;
  });
  const btn = $("downloadModelsBtn");
  btn.disabled = state.modelBusy || pending.length === 0;
  btn.textContent = !state.modelBusy && pending.length ? `下载所选（${pending.length}）` : "下载所选";
}

function updateModelBadge() {
  const missing = state.modelFiles.some((f) => f.required && !f.installed);
  $("settingsBtn").classList.toggle("warn", missing);
  $("settingsBtn").title = missing ? "设置（缺少必要模型）" : "设置";
}

function renderModelFiles() {
  const list = $("modelFileList");
  list.innerHTML = "";
  let lastGroup = null;
  for (const f of state.modelFiles) {
    if (f.group !== lastGroup) {
      lastGroup = f.group;
      const g = document.createElement("div");
      g.className = "model-group";
      g.textContent = f.group;
      list.appendChild(g);
    }
    const row = makeModelRow(f.label, f.note);
    const check = document.createElement("input");
    check.type = "checkbox";
    check.className = "model-check";
    check.checked = f.installed || state.modelSelected.has(f.id);
    check.disabled = f.installed || state.modelBusy;
    check.addEventListener("change", () => {
      if (check.checked) state.modelSelected.add(f.id);
      else state.modelSelected.delete(f.id);
      updateDownloadBtn();
    });
    row.insertBefore(check, row.firstChild);

    if (f.installed) {
      const badge = document.createElement("span");
      badge.className = "model-badge ok";
      badge.textContent = "已安装";
      row.appendChild(badge);
    } else {
      const prog = state.modelProgress[f.id];
      if (prog) {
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
    }
    list.appendChild(row);
  }
  updateDownloadBtn();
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
  if (!state.modelSelectionInitialized) {
    state.modelSelectionInitialized = true;
    for (const f of state.modelFiles) {
      // Required models are checked by default; Piper TTS stays optional.
      if (f.required && !f.installed) state.modelSelected.add(f.id);
    }
  }
  for (const f of state.modelFiles) {
    if (f.installed) {
      state.modelSelected.delete(f.id);
      delete state.modelProgress[f.id];
    }
  }
  updateModelBadge();
  renderModelFiles();
}

function onModelProgress(payload) {
  if (!payload || !payload.id) return;
  state.modelProgress[payload.id] = payload;
  const kind = payload.phase === "error" ? "error" : payload.phase === "done" ? "ok" : "busy";
  setModelFileStatus(payload.message || "", kind);
  renderModelFiles();
}

async function downloadSelectedModels() {
  if (state.modelBusy) return;
  const ids = [...state.modelSelected].filter((id) => {
    const f = state.modelFiles.find((x) => x.id === id);
    return f && !f.installed;
  });
  if (!ids.length) {
    setModelFileStatus("请先勾选要下载的模型", "error");
    return;
  }
  state.modelBusy = true;
  state.modelProgress = {};
  setModelFileStatus("准备下载…", "busy");
  renderModelFiles();
  try {
    await invoke("download_model_files", { ids });
    setModelFileStatus("所选模型已下载完成", "ok");
  } catch (e) {
    setModelFileStatus(String(e), "error");
  } finally {
    state.modelBusy = false;
    await loadModelFiles();
    await loadVoices();
    if (!state.modelFiles.some((f) => f.required && !f.installed)) {
      setStatus("模型已就绪，可以开始使用", "ok");
    }
  }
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
  $("piperSummary").textContent = models.length
    ? `系统语音 + ${models.length} 个 Piper 模型`
    : "系统语音（macOS say / Windows SAPI）";
  const installed = $("installedList");
  installed.innerHTML = "";
  if (!models.length) {
    const empty = document.createElement("div");
    empty.className = "model-note";
    empty.textContent = "暂无（默认使用系统 TTS）";
    installed.appendChild(empty);
    return;
  }
  for (const m of models) {
    const note = `${m.language || "未知语言"} · ${m.sample_rate}Hz · ${m.speakers} 说话人`;
    const row = makeModelRow(m.name, note);
    row.appendChild(
      makeRowButton("使用", async () => {
        await loadVoices();
        $("voice").value = `piper:${m.id}`;
        closeSettings();
        setStatus(`已选择语音模型「${m.name}」`, "ok");
      })
    );
    row.appendChild(makeRowButton("删除", () => removeModel(m.id)));
    installed.appendChild(row);
  }
}

async function importModel() {
  if (state.modelBusy) return;
  try {
    const path = await invoke("pick_piper_model");
    if (!path) return;
    state.modelBusy = true;
    setModelStatus("正在导入模型…", "busy");
    try {
      const m = await invoke("install_piper_model", { path });
      await loadVoices();
      $("voice").value = `piper:${m.id}`;
      setStatus(`已导入语音模型「${m.name}」并选中`, "ok");
      setModelStatus(`已导入「${m.name}」`, "ok");
    } catch (e) {
      setModelStatus(String(e), "error");
    } finally {
      state.modelBusy = false;
      await renderPiperSection();
      await loadModelFiles();
    }
  } catch (e) {
    setModelStatus(String(e), "error");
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
    if (wasSelected) {
      $("voice").value = "";
      applyLanguageVoice();
    }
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
  btn.textContent = state.corpusRecording ? "停止并保存" : "开始收录";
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
    empty.textContent = "暂无收录（播放要保存的语音时点「开始收录」）";
    list.appendChild(empty);
    updateCorpusEnrollBtn();
    return;
  }
  for (const f of state.corpusFiles) {
    const title = f.created_ms ? `收录 ${fmtDate(f.created_ms)}` : f.name;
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
        ? "从当前默认输出设备（包括耳机）收录系统正在播放的声音；适合把微信语音等无法导出的语音保存为音色克隆语料。"
        : "从当前输出设备（包括耳机）收录系统正在播放的声音；适合把微信语音等无法导出的语音保存为音色克隆语料。首次使用请允许「录制系统音频」权限（macOS 14.2+）。"
      : "当前系统暂不支持直接收录输出设备音频（仅 macOS 14.2+ 与 Windows 支持）；可安装虚拟声卡后通过录音设备使用。";
  } catch (_) {}
}

async function toggleCorpusRecording() {
  if (state.corpusRecording) {
    setCorpusStatus("正在保存收录…", "busy");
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
    setCorpusStatus("正在启动收录…", "busy");
    try {
      await invoke("start_corpus_recording");
      state.corpusRecording = true;
      startCorpusTimer(0);
      updateCorpusButton();
      setCorpusStatus("正在收录系统输出…播放要保存的语音", "rec");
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
    setCorpusStatus("已删除收录文件", "ok");
    await loadCorpusFiles();
  } catch (e) {
    setCorpusStatus(String(e), "error");
  }
}

async function enrollFromCorpus() {
  if (!state.corpusSelected.size) return;
  $("corpusEnrollBtn").disabled = true;
  setCorpusStatus("正在识别参考文本并录入音色…", "busy");
  try {
    const name = $("corpusVoiceName").value.trim() || null;
    const profile = await invoke("enroll_voice_from_corpus", {
      paths: [...state.corpusSelected],
      name,
      language: $("language").value,
    });
    await loadVoices();
    $("voice").value = `clone:${profile.id}`;
    setStatus(`已用所选收录录入音色「${profile.name}」`, "ok");
    setCorpusStatus(`已录入音色「${profile.name}」`, "ok");
  } catch (e) {
    setCorpusStatus(String(e), "error");
  } finally {
    updateCorpusEnrollBtn();
  }
}

/* ---------- settings modal ---------- */

const SETTINGS_TABS = {
  general: { title: "通用", subtitle: "快捷键、悬浮窗与音频输出" },
  models: { title: "模型与语音", subtitle: "转写、音色克隆与可选合成语音模型" },
  clone: { title: "克隆音源", subtitle: "收录系统正在播放的声音，用于提取音色" },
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
  if (!invoke) return;
  invoke("set_settings_window", { open }).catch((e) => {
    console.error("调整设置窗口失败", e);
  });
}

async function openSettings() {
  $("settingsModal").hidden = false;
  switchSettingsTab(state.settingsTab || "general");
  setModelStatus("");
  setModelFileStatus("");
  setCorpusStatus("");
  setProxyStatus("");
  setSettingsWindow(true);
  await loadOutputDevices();
  renderSettings();
  await Promise.all([loadModelFiles(), renderPiperSection(), loadCorpusStatus()]);
}

function closeSettings() {
  if (state.capturingHotkey) stopHotkeyCapture();
  stopCorpusTimer();
  $("settingsModal").hidden = true;
  setSettingsWindow(false);
}

