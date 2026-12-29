const tauri = window.__TAURI__;
const invoke = tauri ? tauri.core.invoke : null;
const currentWindow =
  tauri && tauri.window && tauri.window.getCurrentWindow
    ? tauri.window.getCurrentWindow()
    : null;

const pill = document.getElementById("pill");
const label = document.getElementById("label");
const timer = document.getElementById("timer");
const micIcon = document.getElementById("micIcon");
const headphoneIcon = document.getElementById("headphoneIcon");
const marquee = document.getElementById("marquee");
const marqueeTrack = document.getElementById("marqueeTrack");
const marqueeText = document.getElementById("marqueeText");
const marqueeClone = document.getElementById("marqueeClone");

const LABELS = {
  idle: "",
  recording: "录音中",
  transcribing: "转写中",
  speaking: "播放中",
};

let timerHandle = null;
let timerStart = 0;
let currentMarqueeText = "";

function startTimer() {
  if (timerHandle) return;
  timerStart = Date.now();
  timer.textContent = "00:00";
  timerHandle = setInterval(() => {
    const s = Math.floor((Date.now() - timerStart) / 1000);
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    timer.textContent = `${mm}:${ss}`;
  }, 250);
}

function stopTimer() {
  if (timerHandle) clearInterval(timerHandle);
  timerHandle = null;
  timer.textContent = "";
}

function applyListenMode(enabled) {
  const on = Boolean(enabled);
  pill.classList.toggle("listen-mode", on);
  if (micIcon) micIcon.classList.toggle("active", !on);
  if (headphoneIcon) headphoneIcon.classList.toggle("active", on);
}

function layoutMarquee() {
  const text = currentMarqueeText;
  if (!text || marquee.hidden) return;
  marqueeTrack.style.animation = "none";
  marqueeTrack.style.removeProperty("--marquee-distance");
  marquee.classList.remove("scrolling", "fit");
  void marqueeTrack.offsetWidth;

  const viewport = marquee.clientWidth;
  const content = marqueeText.getBoundingClientRect().width;
  if (content > viewport + 1) {
    const gap = 36;
    const distance = content + gap;
    const duration = Math.max(3, distance / 52);
    marqueeTrack.style.setProperty("--marquee-distance", `${distance}px`);
    marquee.classList.add("scrolling");
    marqueeTrack.style.animation = `marquee-scroll ${duration}s linear infinite`;
  } else {
    marquee.classList.add("fit");
  }
}

function showMarquee(text) {
  if (currentMarqueeText !== text) {
    currentMarqueeText = text;
    marqueeText.textContent = text;
    marqueeClone.textContent = text;
  }
  marquee.hidden = false;
  layoutMarquee();
}

function hideMarquee() {
  currentMarqueeText = "";
  marquee.hidden = true;
  marquee.classList.remove("scrolling", "fit");
  marqueeTrack.style.animation = "none";
  marqueeTrack.style.removeProperty("--marquee-distance");
  marqueeText.textContent = "";
  marqueeClone.textContent = "";
}

function applyState(value, text) {
  const st = LABELS[value] !== undefined ? value : "idle";
  pill.dataset.state = st;
  if (st === "recording") startTimer();
  else stopTimer();

  const shown =
    st === "speaking" && text ? String(text).replace(/\s+/g, " ").trim() : "";
  if (shown) {
    label.hidden = true;
    label.textContent = "";
    showMarquee(shown);
  } else {
    hideMarquee();
    label.textContent = LABELS[st];
    label.hidden = !LABELS[st];
  }
}

async function init() {
  if (!tauri) return;
  document.getElementById("openBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    invoke && invoke("show_main_window");
  });

  // Click the pill to start / stop recording; drag it to move the window.
  let drag = null;
  pill.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    if (e.target.closest && e.target.closest("#openBtn")) return;
    drag = { x: e.screenX, y: e.screenY, pointerId: e.pointerId, moved: false };
    try {
      pill.setPointerCapture(e.pointerId);
    } catch (_) {}
  });
  pill.addEventListener("pointermove", (e) => {
    if (!drag || drag.pointerId !== e.pointerId || drag.moved) return;
    if (Math.hypot(e.screenX - drag.x, e.screenY - drag.y) > 4) {
      drag.moved = true;
      try {
        currentWindow && currentWindow.startDragging();
      } catch (_) {}
    }
  });
  const endDrag = (e) => {
    if (!drag || drag.pointerId !== e.pointerId) return;
    const clicked = !drag.moved;
    const moved = drag.moved;
    drag = null;
    if (moved && invoke) invoke("save_floating_position").catch(() => {});
    if (clicked && invoke) invoke("toggle_recording");
  };
  pill.addEventListener("pointerup", endDrag);
  pill.addEventListener("pointercancel", () => {
    drag = null;
  });

  if (window.ResizeObserver) {
    new ResizeObserver(() => {
      if (!marquee.hidden) layoutMarquee();
    }).observe(marquee);
  }

  await tauri.event.listen("app-state", (event) => {
    const payload = event.payload || {};
    applyState(payload.state, payload.text);
  });
  await tauri.event.listen("listen-mode", (event) => {
    applyListenMode(event.payload);
  });
  try {
    const current = await invoke("get_status");
    applyState(current);
  } catch (e) {
    applyState("idle");
  }
  try {
    const s = await invoke("get_settings");
    applyListenMode(s && s.listen_output);
  } catch (_) {
    applyListenMode(false);
  }
}

init();
