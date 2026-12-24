const tauri = window.__TAURI__;
const invoke = tauri ? tauri.core.invoke : null;
const currentWindow =
  tauri && tauri.window && tauri.window.getCurrentWindow
    ? tauri.window.getCurrentWindow()
    : null;

const pill = document.getElementById("pill");
const label = document.getElementById("label");
const timer = document.getElementById("timer");

const LABELS = {
  idle: "静默",
  recording: "录音中",
  transcribing: "转写中",
  speaking: "播放中",
};

let timerHandle = null;
let timerStart = 0;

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

function applyState(value) {
  const st = LABELS[value] ? value : "idle";
  pill.dataset.state = st;
  label.textContent = LABELS[st];
  if (st === "recording") startTimer();
  else stopTimer();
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
    drag = null;
    if (clicked && invoke) invoke("toggle_recording");
  };
  pill.addEventListener("pointerup", endDrag);
  pill.addEventListener("pointercancel", () => {
    drag = null;
  });
  await tauri.event.listen("app-state", (event) => {
    applyState(event.payload && event.payload.state);
  });
  try {
    const current = await invoke("get_status");
    applyState(current);
  } catch (e) {
    applyState("idle");
  }
}

init();
