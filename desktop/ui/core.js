const $ = (id) => document.getElementById(id);

const tauri = window.__TAURI__;
const invoke = tauri ? tauri.core.invoke : null;
const isMac = /Mac/i.test(navigator.platform || navigator.userAgent);

const AUDIO_EXTS = ["wav", "mp3", "m4a", "aiff", "aif", "flac", "ogg", "mp4", "aac"];
const DEFAULT_HOTKEY = "Ctrl+Space";

const state = {
  settings: {
    hotkey: DEFAULT_HOTKEY,
    send_hotkey: "",
    language: "zh",
    whisper_model: "medium",
    stt_engine: "sensevoice",
    zh_correct: true,
    zh_lm_correct: false,
    hotword_packs: [],
    custom_hotwords: [],
    recent_hotwords: false,
    voice: "",
    input_device: "",
    mode: "hold",
    listen_output: false,
    auto_copy: true,
    auto_type: false,
    auto_play: false,
    auto_send: false,
    output_device: "",
    playback_volume: 1,
    send_device: "",
    floating: true,
    proxy_port: "",
    clone_engine: "qwen3",
    qwen3_temperature: 0.9,
    qwen3_repetition_penalty: 1.05,
    qwen3_subtalker_temperature: 0.9,
    qwen3_icl: false,
    mobile_mic: true,
  },
  recording: false,
  starting: null,
  busy: false,
  synthesizing: false,
  listening: false,
  outputPath: null,
  lastCorrection: null,
  // Character range occupied by the latest transcription in the textarea.
  lastCorrectionBaseChar: 0,
  lastCorrectionInserted: "",
  // Character offsets into the textarea. Kept across continuous appends.
  pendingReviews: [],
  recTimer: null,
  recStart: 0,
  held: false,
  pttHotkey: false,
  pointerRecording: false,
  capturingHotkey: false,
  settingsTab: "general",
  modelBusy: false,
  modelFiles: [],
  modelProgress: {},
  corpusRecording: false,
  corpusStartedAt: 0,
  corpusTimer: null,
  corpusFiles: [],
  corpusSelected: new Set(),
  captureHandler: null,
};

function setStatus(message, kind = "") {
  const el = $("status");
  el.textContent = message;
  el.className = "status" + (kind ? " " + kind : "");
}

function setDot(kind) {
  $("dot").className = "dot" + (kind ? " " + kind : "");
}

function updateCharCount() {
  const len = $("text").value.length;
  $("charCount").textContent = `${len} 字`;
  $("synthBtn").disabled = len === 0 || state.synthesizing;
  if ($("sendBtn")) $("sendBtn").disabled = len === 0 || state.synthesizing;
}

function parseCustomHotwords(raw) {
  return String(raw || "")
    .split(/[\n\r,，、;；]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function updateOutputInfo() {
  const el = $("outputInfo");
  if (!el) return;
  const s = state.settings;
  const out = (s.output_device || "").trim() || "系统默认输出";
  const send = (s.send_device || "").trim() || "系统默认输出";
  el.textContent = `朗读：${out} · 发送：${send}`;
}

/* ---------- hotkey formatting ---------- */

function keyLabel(code) {
  const map = {
    Space: "Space",
    Enter: "Enter",
    Tab: "Tab",
    Backspace: "⌫",
    Delete: "Del",
    Escape: "Esc",
    ArrowUp: "↑",
    ArrowDown: "↓",
    ArrowLeft: "←",
    ArrowRight: "→",
    Minus: "-",
    Equal: "=",
    BracketLeft: "[",
    BracketRight: "]",
    Backslash: "\\",
    Semicolon: ";",
    Quote: "'",
    Comma: ",",
    Period: ".",
    Slash: "/",
    Backquote: "`",
  };
  if (map[code]) return map[code];
  if (/^Key[A-Z]$/.test(code)) return code.slice(3);
  if (/^Digit[0-9]$/.test(code)) return code.slice(5);
  if (/^Numpad/.test(code)) return code.replace(/^Numpad/, "Num");
  return code;
}

function prettyHotkey(shortcut) {
  if (!shortcut) return "";
  const parts = shortcut.split("+").map((p) => p.trim()).filter(Boolean);
  const out = parts.map((p) => {
    const u = p.toUpperCase();
    if (u === "CTRL" || u === "CONTROL") return isMac ? "⌃" : "Ctrl";
    if (u === "ALT" || u === "OPTION") return isMac ? "⌥" : "Alt";
    if (u === "SHIFT") return isMac ? "⇧" : "Shift";
    if (["COMMAND", "CMD", "SUPER", "META"].includes(u)) return isMac ? "⌘" : "Win";
    if (["COMMANDORCONTROL", "COMMANDORCTRL", "CMDORCTRL", "CMDORCONTROL"].includes(u)) {
      return isMac ? "⌘" : "Ctrl";
    }
    return keyLabel(p);
  });
  return isMac ? out.join("") : out.join("+");
}

/* ---------- settings ---------- */

function renderSettings() {
  const s = state.settings;
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === s.mode);
  });
  $("language").value = s.language === "en" ? "en" : "zh";
  $("autoCopy").checked = s.auto_copy;
  if ($("autoType")) $("autoType").checked = s.auto_type;
  if ($("zhCorrect")) $("zhCorrect").checked = s.zh_correct !== false;
  if ($("zhLmCorrect")) $("zhLmCorrect").checked = s.zh_lm_correct !== false;
  if ($("recentHotwords")) $("recentHotwords").checked = s.recent_hotwords === true;
  if (typeof renderModelDependencies === "function") renderModelDependencies();
  document.querySelectorAll("input[data-hotword-pack]").forEach((cb) => {
    cb.checked = (s.hotword_packs || []).includes(cb.dataset.hotwordPack);
  });
  if ($("customHotwords") && document.activeElement !== $("customHotwords")) {
    $("customHotwords").value = (s.custom_hotwords || []).join("\n");
  }
  $("autoPlay").checked = s.auto_play;
  if ($("autoSend")) $("autoSend").checked = s.auto_send;
  const rawVolume = Number(s.playback_volume);
  const playbackVolume = Number.isFinite(rawVolume)
    ? Math.min(1, Math.max(0, rawVolume))
    : 1;
  if ($("playbackVolume")) $("playbackVolume").value = playbackVolume.toFixed(2);
  if ($("playbackVolumeValue")) {
    $("playbackVolumeValue").textContent = `${Math.round(playbackVolume * 100)}%`;
  }
  updateOutputInfo();
  $("floatingToggle").checked = s.floating;
  if ($("mobileMic")) $("mobileMic").checked = Boolean(s.mobile_mic);
  if ($("proxyPort")) $("proxyPort").value = s.proxy_port || "";
  const speed = Number(s.zipvoice_speed) || 0.92;
  if ($("zipvoiceSpeed")) $("zipvoiceSpeed").value = speed.toFixed(2);
  if ($("zipvoiceSpeedValue")) $("zipvoiceSpeedValue").textContent = `${speed.toFixed(2)}×`;
  const guidance = Number(s.zipvoice_guidance) || 1;
  if ($("zipvoiceGuidance")) $("zipvoiceGuidance").value = guidance.toFixed(2);
  if ($("zipvoiceGuidanceValue")) $("zipvoiceGuidanceValue").textContent = guidance.toFixed(2);
  const qTemp = Number(s.qwen3_temperature) || 0.9;
  if ($("qwen3Temperature")) $("qwen3Temperature").value = qTemp.toFixed(2);
  if ($("qwen3TemperatureValue")) $("qwen3TemperatureValue").textContent = qTemp.toFixed(2);
  const qRep = Number(s.qwen3_repetition_penalty) || 1.05;
  if ($("qwen3RepPenalty")) $("qwen3RepPenalty").value = qRep.toFixed(2);
  if ($("qwen3RepPenaltyValue")) $("qwen3RepPenaltyValue").textContent = qRep.toFixed(2);
  const qSub = Number(s.qwen3_subtalker_temperature) || 0.9;
  if ($("qwen3Subtalker")) $("qwen3Subtalker").value = qSub.toFixed(2);
  if ($("qwen3SubtalkerValue")) $("qwen3SubtalkerValue").textContent = qSub.toFixed(2);
  if ($("qwen3Icl")) $("qwen3Icl").checked = Boolean(s.qwen3_icl);
  const engine = s.clone_engine === "zipvoice" ? "zipvoice" : "qwen3";
  document.querySelectorAll("[data-engine-group]").forEach((el) => {
    el.hidden = el.dataset.engineGroup !== engine;
  });

  const devSel = $("outputDevice");
  devSel.value = s.output_device || "";
  const sendSel = $("sendDevice");
  if (sendSel) sendSel.value = s.send_device || "";
  const inputSel = $("inputDevice");
  if (inputSel) {
    const current = (s.input_device || "").trim();
    inputSel.value = current;
    if (inputSel.value !== current) inputSel.value = "";
  }

  const pretty = prettyHotkey(s.hotkey);
  const prettySend = prettyHotkey(s.send_hotkey);
  if (!state.capturingHotkey) {
    $("hotkey").textContent = pretty;
    $("hotkeyHintKbd").textContent = pretty;
    $("sendHotkey").textContent = prettySend || "未设置";
    $("sendHotkey").classList.toggle("unset", !prettySend);
  }
  $("hotkeyHint").textContent =
    s.mode === "continuous"
      ? "开始 / 停止连续转写"
      : s.listen_output
      ? "按住录电脑声音 · 松开转写"
      : "按住录音 · 松开转写";
  if ($("listenOutput")) $("listenOutput").checked = Boolean(s.listen_output);
  if ($("listenToggle")) {
    $("listenToggle").title = s.mode === "continuous"
      ? "开启后，连续转写会收录电脑正在播放的声音，而不是麦克风（需要系统音频录制权限，macOS 14.2+ / Windows）"
      : "开启后，按住说话会录制电脑正在播放的声音，而不是麦克风（需要系统音频录制权限，macOS 14.2+ / Windows）";
    if ($("listenToggleText")) {
      $("listenToggleText").textContent = s.mode === "continuous" ? "收听" : "录电脑声";
    }
  }
  renderRecordButton();
}

function renderRecordButton() {
  const btn = $("recordBtn");
  const label = $("recordLabel");
  const continuous = state.settings.mode === "continuous";
  btn.classList.toggle("recording", continuous ? state.listening : state.recording);
  btn.disabled = false;
  if (state.busy) {
    label.textContent = "转写中… 点击取消";
  } else if (continuous) {
    label.textContent = state.listening ? "停止转写" : "开始转写";
  } else {
    label.textContent = state.recording
      ? "松开转写"
      : state.settings.listen_output
      ? "录电脑声"
      : "按住说话";
  }
}

async function loadSettings() {
  if (!invoke) return;
  try {
    const s = await invoke("get_settings");
    if (s) state.settings = { ...state.settings, ...s };
  } catch (e) {
    console.error("加载设置失败", e);
  }
}

let settingsSaveQueue = Promise.resolve();
let settingsRevision = 0;

function renderSettingsSafe() {
  try {
    renderSettings();
  } catch (e) {
    console.error("渲染设置失败", e);
  }
}

async function patchSettings(patch) {
  const rev = ++settingsRevision;
  const prev = { ...state.settings };
  state.settings = { ...state.settings, ...patch };
  renderSettingsSafe();
  // Send one full snapshot at a time. Concurrent invokes run on a thread pool
  // and could otherwise finish out of order, letting an older snapshot
  // overwrite a newer one on disk (e.g. slider drag + another toggle).
  const snapshot = { ...state.settings };
  const save = settingsSaveQueue.then(() =>
    invoke("save_settings", { settings: snapshot })
  );
  settingsSaveQueue = save.catch(() => {});
  try {
    const saved = await save;
    if (saved && rev === settingsRevision) {
      state.settings = { ...state.settings, ...saved };
    }
    renderSettingsSafe();
    return true;
  } catch (e) {
    if (rev === settingsRevision) state.settings = prev;
    renderSettingsSafe();
    setStatus(String(e), "error");
    return false;
  }
}

async function loadOutputDevices() {
  let devices = [];
  try {
    devices = await invoke("list_output_devices");
  } catch (e) {
    console.error("枚举输出设备失败", e);
  }
  const fill = (sel, current) => {
    if (!sel) return;
    sel.innerHTML = "";
    const def = document.createElement("option");
    def.value = "";
    def.textContent = "跟随系统默认";
    sel.appendChild(def);
    for (const name of devices || []) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      sel.appendChild(opt);
    }
    sel.value = current || "";
    if (sel.value !== (current || "")) sel.value = "";
  };
  fill($("outputDevice"), state.settings.output_device);
  fill($("sendDevice"), state.settings.send_device);
}

async function loadInputDevices() {
  const sel = $("inputDevice");
  if (!sel) return;
  let devices = [];
  try {
    devices = (await invoke("list_input_devices")) || [];
  } catch (e) {
    console.error("枚举输入设备失败", e);
  }
  let defaultName = "";
  try {
    defaultName = (await invoke("default_input_device_name")) || "";
  } catch (e) {
    console.error("读取默认麦克风失败", e);
  }
  sel.innerHTML = "";
  const def = document.createElement("option");
  def.value = "";
  def.textContent = defaultName ? `跟随系统默认（${defaultName}）` : "跟随系统默认";
  sel.appendChild(def);
  for (const name of devices || []) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    sel.appendChild(opt);
  }
  const current = (state.settings.input_device || "").trim();
  if (current && !(devices || []).includes(current)) {
    const missing = document.createElement("option");
    missing.value = current;
    missing.textContent = `${current}（当前不可用）`;
    sel.appendChild(missing);
  }
  sel.value = current;
  if (sel.value !== current) sel.value = "";
  const note = $("inputDeviceNote");
  if (note && defaultName) {
    note.textContent = `录音会使用这里选的麦克风；选「跟随系统默认」时使用电脑当前的默认麦克风（${defaultName}）。想用手机当麦克风，先安装好接收软件并开始推流，再在这里选择它`;
  }
}

/* ---------- recorder timer ---------- */

function startRecTimer() {
  stopRecTimer();
  state.recStart = Date.now();
  $("recTime").textContent = "00:00";
  state.recTimer = setInterval(() => {
    const s = Math.floor((Date.now() - state.recStart) / 1000);
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    $("recTime").textContent = `${mm}:${ss}`;
  }, 200);
}

function stopRecTimer() {
  if (state.recTimer) clearInterval(state.recTimer);
  state.recTimer = null;
  $("recTime").textContent = "";
}


/* ---------- hotkey capture ---------- */

// Fields that can be bound to a global shortcut; the two must not collide.
const HOTKEY_FIELDS = ["hotkey", "send_hotkey"];
const HOTKEY_LABELS = { hotkey: "录制键", send_hotkey: "发送键" };

function hotkeyKbd(field) {
  return $(field === "hotkey" ? "hotkey" : "sendHotkey");
}

function hotkeyEditBtn(field) {
  return $(field === "hotkey" ? "hotkeyEdit" : "sendHotkeyEdit");
}

// Canonical form for comparing accelerators, so "Ctrl+KeyA" and "Control+A" match.
function normalizeShortcut(shortcut) {
  if (!shortcut) return "";
  return shortcut
    .split("+")
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => {
      const u = p.toUpperCase();
      if (u === "CTRL" || u === "CONTROL") return "CTRL";
      if (u === "ALT" || u === "OPTION") return "ALT";
      if (u === "SHIFT") return "SHIFT";
      if (["COMMAND", "CMD", "SUPER", "META"].includes(u)) return "SUPER";
      if (["COMMANDORCONTROL", "COMMANDORCTRL", "CMDORCTRL", "CMDORCONTROL"].includes(u)) {
        return isMac ? "SUPER" : "CTRL";
      }
      if (/^KEY[A-Z]$/.test(u)) return u.slice(3);
      if (/^DIGIT[0-9]$/.test(u)) return u.slice(5);
      return u;
    })
    .join("+");
}

function suppressCapture(e) {
  if (!state.capturingHotkey) return;
  e.preventDefault();
  e.stopPropagation();
}

function stopHotkeyCapture() {
  if (!state.capturingHotkey) return;
  const field = state.capturingHotkey;
  state.capturingHotkey = false;
  if (state.captureHandler) {
    window.removeEventListener("keydown", state.captureHandler, true);
    state.captureHandler = null;
  }
  window.removeEventListener("keyup", suppressCapture, true);
  hotkeyKbd(field).classList.remove("capturing");
  hotkeyEditBtn(field).textContent = "更改";
  renderSettings();
}

function startHotkeyCapture(field) {
  if (state.capturingHotkey) stopHotkeyCapture();
  state.capturingHotkey = field;
  const kbd = hotkeyKbd(field);
  kbd.classList.remove("unset");
  kbd.classList.add("capturing");
  kbd.textContent = "请按快捷键…";
  hotkeyEditBtn(field).textContent = "取消";

  const otherField = HOTKEY_FIELDS.find((f) => f !== field);
  const onKey = async (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (
      e.key === "Escape" &&
      !e.ctrlKey &&
      !e.altKey &&
      !e.shiftKey &&
      !e.metaKey
    ) {
      stopHotkeyCapture();
      return;
    }
    const modifierKeys = [
      "Control",
      "Shift",
      "Alt",
      "Meta",
      "AltGraph",
      "CapsLock",
      "OS",
    ];
    if (modifierKeys.includes(e.key)) return;
    if (!e.code) return;

    const mods = [];
    if (e.ctrlKey) mods.push("Ctrl");
    if (e.altKey) mods.push("Alt");
    if (e.shiftKey) mods.push("Shift");
    if (e.metaKey) mods.push(isMac ? "Command" : "Super");

    // Single keys without modifiers are allowed.
    const shortcut = [...mods, e.code].join("+");

    // Record and send keys are mutually exclusive.
    if (
      normalizeShortcut(shortcut) ===
      normalizeShortcut(state.settings[otherField])
    ) {
      const msg = `${HOTKEY_LABELS[field]}和${HOTKEY_LABELS[otherField]}不能相同`;
      kbd.textContent = "与另一快捷键冲突，请重按";
      setStatus(msg, "error");
      return;
    }

    stopHotkeyCapture();
    const ok = await patchSettings({ [field]: shortcut });
    if (ok) {
      setStatus(
        `${HOTKEY_LABELS[field]}已设置为 ${prettyHotkey(shortcut)}`,
        "ok"
      );
    }
  };

  state.captureHandler = onKey;
  window.addEventListener("keydown", onKey, true);
  window.addEventListener("keyup", suppressCapture, true);
}

/* ---------- voices / language ---------- */

function cloneEngineLabel() {
  return state.settings.clone_engine === "zipvoice" ? "ZipVoice" : "Qwen3-TTS";
}

/** Programmatically select a voice (default when `value` is empty/missing) and persist it. */
async function selectVoice(value) {
  const select = $("voice");
  select.value = value || "";
  if (!value || select.value !== value) {
    applyLanguageVoice();
  }
  await patchSettings({ voice: select.value });
}

function applyLanguageVoice() {
  const lang = $("language").value;
  const select = $("voice");
  // Enrolled personal voices / installed TTS models are explicit user choices.
  if ((select.value || "").startsWith("clone:")) return;
  if ((select.value || "").startsWith("piper:")) return;
  const prefix = lang.startsWith("zh") ? "zh" : "en";
  const preferred = lang.startsWith("zh") ? "Tingting" : "Samantha";
  for (const opt of select.options) {
    if (opt.value === preferred) {
      select.value = preferred;
      return;
    }
  }
  for (const opt of select.options) {
    if ((opt.dataset.locale || "").startsWith(prefix)) {
      select.value = opt.value;
      return;
    }
  }
  if (select.options.length) select.selectedIndex = 0;
}

async function loadVoices() {
  const select = $("voice");
  const prev = select.value;
  let voices = [];
  let profiles = [];
  let piperModels = [];
  try {
    if (invoke) {
      voices = await invoke("list_voices");
      profiles = await invoke("list_clone_voices");
      piperModels = await invoke("list_piper_models");
    }
  } catch (e) {
    console.error(e);
  }
  $("piperSummary").textContent = piperModels.length
    ? `${piperModels.length} 个已下载`
    : "未下载（系统 TTS 兜底）";
  select.innerHTML = "";
  if (!voices.length) {
    for (const [name, locale] of [
      ["Tingting", "zh_CN"],
      ["Samantha", "en_US"],
    ]) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      opt.dataset.locale = locale;
      select.appendChild(opt);
    }
  } else {
    for (const [prefix, label] of [
      ["zh", "中文"],
      ["en", "English"],
    ]) {
      const list = voices.filter((v) => v.locale.startsWith(prefix));
      if (!list.length) continue;
      const group = document.createElement("optgroup");
      group.label = label;
      for (const v of list) {
        const opt = document.createElement("option");
        opt.value = v.name;
        opt.textContent = v.name;
        opt.title = `${v.name} (${v.locale})`;
        opt.dataset.locale = v.locale;
        group.appendChild(opt);
      }
      select.appendChild(group);
    }
  }
  if (profiles.length) {
    const group = document.createElement("optgroup");
    group.label = "我的音色";
    for (const p of profiles) {
      const opt = document.createElement("option");
      opt.value = `clone:${p.id}`;
      opt.textContent = p.legacy ? `${p.name}（旧版·需重新录入）` : p.name;
      const refText = (p.reference_text || "").replace(/\s+/g, " ").trim();
      opt.title = p.legacy
        ? `旧版音色：${p.name}（请重新录入才能使用）`
        : `我的音色：${p.name}（${cloneEngineLabel()} 声音克隆）${
            refText ? `\n录音文字：${refText.slice(0, 80)}` : ""
          }`;
      opt.dataset.kind = "clone";
      group.appendChild(opt);
    }
    select.appendChild(group);
  }
  if (piperModels.length) {
    const group = document.createElement("optgroup");
    group.label = "TTS 模型（Piper）";
    for (const m of piperModels) {
      const opt = document.createElement("option");
      opt.value = `piper:${m.id}`;
      opt.textContent = m.language ? `${m.name} · ${m.language}` : m.name;
      opt.title = `Piper 模型：${m.name}（${m.sample_rate}Hz，${m.speakers} 说话人）`;
      opt.dataset.kind = "piper";
      group.appendChild(opt);
    }
    select.appendChild(group);
  }
  const desired = prev || state.settings.voice || "";
  const hasDesired = desired && [...select.options].some((o) => o.value === desired);
  if (hasDesired) {
    select.value = desired;
  } else {
    applyLanguageVoice();
    // The saved voice no longer exists (deleted profile, uninstalled model or
    // missing system voice): fall back to the default and persist it.
    if ((state.settings.voice || "") !== select.value) {
      patchSettings({ voice: select.value });
    }
  }
}

let refTextResolver = null;

/** Show the reference text editor; resolves to the edited text or null on cancel. */
function openRefTextModal({ title, desc, text, confirmLabel }) {
  return new Promise((resolve) => {
    const modal = $("refTextModal");
    if (!modal) {
      resolve(text || "");
      return;
    }
    const field = $("refTextField");
    if ($("refTextTitle") && title) $("refTextTitle").textContent = title;
    if ($("refTextDesc") && desc) $("refTextDesc").textContent = desc;
    if ($("refTextConfirm")) $("refTextConfirm").textContent = confirmLabel || "确认";
    field.value = text || "";
    modal.hidden = false;
    field.focus();
    field.select();
    refTextResolver = (value) => {
      modal.hidden = true;
      refTextResolver = null;
      resolve(value);
    };
  });
}

function wireRefTextModal() {
  const modal = $("refTextModal");
  if (!modal) return;
  const finish = (value) => {
    if (refTextResolver) refTextResolver(value);
  };
  $("refTextCancel").addEventListener("click", () => finish(null));
  $("refTextConfirm").addEventListener("click", () => {
    const value = $("refTextField").value.trim();
    if (!value) {
      $("refTextField").focus();
      return;
    }
    finish(value);
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal) finish(null);
  });
  $("refTextField").addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      e.stopPropagation();
      finish(null);
    }
  });
}

async function enrollVoice() {
  if (state.busy || state.recording || state.listening || state.synthesizing) return;
  if (!openCloneModelSetupIfNeeded()) return;
  try {
    const path = await invoke("pick_audio");
    if (!path) return;
    const fileName = (path.split(/[\\/]/).pop() || "我的音色").replace(/\.[^.]+$/, "");
    const language = $("language").value;
    setStatus("正在识别录音里的文字…", "busy");
    const text = await invoke("preview_reference_text", {
      audioPath: path,
      language,
    });
    const edited = await openRefTextModal({
      title: "核对录音对应的文字",
      text,
      confirmLabel: "确认并创建",
    });
    if (edited === null) {
      setStatus("已取消创建");
      return;
    }
    setStatus("正在创建音色…", "busy");
    const profile = await invoke("enroll_voice", {
      audioPath: path,
      name: fileName,
      language,
      referenceText: edited,
    });
    await loadVoices();
    await selectVoice(`clone:${profile.id}`);
    setStatus(`已创建音色「${profile.name}」：之后点「朗读」就会用这个声音`, "ok");
  } catch (e) {
    setStatus(String(e), "error");
  }
}

