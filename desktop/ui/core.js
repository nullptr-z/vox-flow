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
    mode: "hold",
    auto_copy: true,
    auto_play: false,
    output_to_mic: false,
    output_device: "",
    floating: true,
    proxy_port: "7890",
  },
  recording: false,
  starting: null,
  busy: false,
  synthesizing: false,
  listening: false,
  outputPath: null,
  recTimer: null,
  recStart: 0,
  held: false,
  pttHotkey: false,
  pointerRecording: false,
  capturingHotkey: false,
  settingsTab: "general",
  modelBusy: false,
  modelFiles: [],
  modelSelected: new Set(),
  modelSelectionInitialized: false,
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

function updateOutputInfo() {
  const el = $("outputInfo");
  if (!el) return;
  const s = state.settings;
  const dev = (s.output_device || "").trim();
  if (dev) {
    el.textContent = s.output_to_mic
      ? `输出麦克风：${dev}`
      : `输出设备：${dev}（朗读仍走系统默认输出）`;
  } else if (s.output_to_mic) {
    el.textContent = "输出到麦克风：未选择输出设备";
  } else {
    el.textContent = "输出：系统默认输出";
  }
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
  $("autoCopy").checked = s.auto_copy;
  $("autoPlay").checked = s.auto_play;
  $("outputToMic").checked = s.output_to_mic;
  updateOutputInfo();
  $("floatingToggle").checked = s.floating;
  if ($("proxyPort")) $("proxyPort").value = s.proxy_port || "";

  const devSel = $("outputDevice");
  devSel.value = s.output_device || "";

  const pretty = prettyHotkey(s.hotkey);
  const prettySend = prettyHotkey(s.send_hotkey);
  if (!state.capturingHotkey) {
    $("hotkey").textContent = pretty;
    $("hotkeyHintKbd").textContent = pretty;
    $("sendHotkey").textContent = prettySend || "未设置";
    $("sendHotkey").classList.toggle("unset", !prettySend);
  }
  $("hotkeyHint").textContent =
    s.mode === "continuous" ? "开始 / 停止监听" : "按住录音 · 松开转写";
  renderRecordButton();
}

function renderRecordButton() {
  const btn = $("recordBtn");
  const label = $("recordLabel");
  const continuous = state.settings.mode === "continuous";
  btn.classList.toggle("recording", continuous ? state.listening : state.recording);
  btn.disabled = state.busy;
  if (state.busy) {
    label.textContent = "转写中…";
  } else if (continuous) {
    label.textContent = state.listening ? "停止监听" : "开始监听";
  } else {
    label.textContent = state.recording ? "松开转写" : "按住说话";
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

async function patchSettings(patch) {
  const prev = { ...state.settings };
  state.settings = { ...state.settings, ...patch };
  renderSettings();
  try {
    const saved = await invoke("save_settings", { settings: state.settings });
    if (saved) state.settings = { ...state.settings, ...saved };
    renderSettings();
    return true;
  } catch (e) {
    state.settings = prev;
    renderSettings();
    setStatus(String(e), "error");
    return false;
  }
}

async function loadOutputDevices() {
  const sel = $("outputDevice");
  let devices = [];
  try {
    devices = await invoke("list_output_devices");
  } catch (e) {
    console.error("枚举输出设备失败", e);
  }
  sel.innerHTML = "";
  const def = document.createElement("option");
  def.value = "";
  def.textContent = "系统默认输出";
  sel.appendChild(def);
  for (const name of devices || []) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    sel.appendChild(opt);
  }
  sel.value = state.settings.output_device || "";
  if (sel.value !== (state.settings.output_device || "")) sel.value = "";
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
    ? `${piperModels.length} 个已安装`
    : "未安装（系统 TTS 兜底）";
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
        ? `旧版音色档案：${p.name}（请重新录入以使用 ZipVoice 零样本克隆）`
        : `我的音色：${p.name}（ZipVoice 零样本克隆）${
            refText ? `\n参考文本：${refText.slice(0, 80)}` : ""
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
  const hasPrev = prev && [...select.options].some((o) => o.value === prev);
  if (hasPrev) select.value = prev;
  else applyLanguageVoice();
}

async function enrollVoice() {
  if (state.busy || state.recording || state.listening || state.synthesizing) return;
  try {
    const path = await invoke("pick_audio");
    if (!path) return;
    const fileName = (path.split(/[\\/]/).pop() || "我的音色").replace(/\.[^.]+$/, "");
    setStatus("正在识别参考文本并录入音色…", "busy");
    const profile = await invoke("enroll_voice", {
      audioPath: path,
      name: fileName,
      language: $("language").value,
    });
    await loadVoices();
    $("voice").value = `clone:${profile.id}`;
    setStatus(`已录好音色「${profile.name}」：参考文本已自动识别，之后直接合成即可`, "ok");
  } catch (e) {
    setStatus(String(e), "error");
  }
}

