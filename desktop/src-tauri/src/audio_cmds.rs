//! Recording, continuous listening, transcription and playback commands.

use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_global_shortcut::Shortcut;

use crate::settings::Settings;
use crate::state::{
    emit_status, emit_status_with_text, ensure_stt_model, output_dir, settle_status,
    transcribe_audio_file, transcribe_cached, with_piper_engine, with_zipvoice_engine,
    ActiveRecording, AppState, ContinuousSession, Synthesis,
};
use crate::stt::Transcription;

/// Start capturing microphone audio (push-to-talk / toggle recording).
#[tauri::command(async)]
pub fn start_recording(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let mut guard = state
        .recording
        .lock()
        .map_err(|_| "录音状态异常".to_string())?;
    if guard.is_some() {
        return Err("已经在录音中".to_string());
    }
    let listening = state
        .continuous
        .lock()
        .map_err(|_| "监听状态异常".to_string())?
        .is_some();
    if listening {
        return Err("请先停止连续转写".to_string());
    }
    stop_player(&state);
    let (input_device, listen_output) = state
        .settings
        .lock()
        .map(|s| (s.input_device.clone(), s.listen_output))
        .unwrap_or_default();
    state.transcribe_cancel.store(false, Ordering::Relaxed);
    let recording = if listen_output {
        if !crate::capture::available() {
            return Err(
                "当前系统暂不支持收录电脑播放的声音（仅 macOS 14.2+ / Windows 支持）".to_string(),
            );
        }
        ActiveRecording::Output(crate::capture::start()?)
    } else {
        ActiveRecording::Mic(crate::recorder::start(Some(input_device.as_str()))?)
    };
    *guard = Some(recording);
    drop(guard);
    emit_status(&app, &state, "recording");
    Ok(())
}

/// Stop microphone capture and transcribe the recorded audio.
#[tauri::command(async)]
pub fn stop_recording(
    app: AppHandle,
    state: State<'_, AppState>,
    language: String,
) -> Result<Transcription, String> {
    let recording = {
        let mut guard = state
            .recording
            .lock()
            .map_err(|_| "录音状态异常".to_string())?;
        guard.take()
    };
    let recording = recording.ok_or("当前没有在录音")?;
    let is_output = recording.is_output();
    emit_status(&app, &state, "transcribing");
    let result = (|| -> Result<Transcription, String> {
        let (samples, rate) = recording.stop()?;
        let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
        if is_output && peak < 1e-4 {
            crate::diag::log(&format!(
                "listen capture silent: samples={} rate={rate} peak={peak:.5}",
                samples.len()
            ));
            #[cfg(target_os = "macos")]
            {
                return Err(if crate::capture::is_bundled_app() {
                    "没有收录到电脑声音：请确认电脑正在播放声音；若首次使用，请在「系统设置 → 隐私与安全性 → 录屏与系统声音」中允许 Vox Flow".to_string()
                } else {
                    "没有收录到电脑声音：请确认电脑正在播放声音；开发模式下权限归属终端/编辑器，请在「系统设置 → 隐私与安全性 → 录屏与系统声音」中允许终端/编辑器".to_string()
                });
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Err("没有收录到电脑声音：请先让电脑播放声音后重试".to_string());
            }
        }
        if samples.is_empty() {
            return Err("没有录到声音".to_string());
        }
        let duration = samples.len() as f64 / rate as f64;
        if duration < 0.3 {
            return Err("录音太短".to_string());
        }
        transcribe_cached(&app, &state, &samples, rate, &language, duration)
    })();
    settle_status(&app, "transcribing");
    result
}

/// Cancel an in-flight transcription (Whisper's abort callback polls the flag).
#[tauri::command]
pub fn cancel_transcription(state: State<'_, AppState>) {
    state.transcribe_cancel.store(true, Ordering::Relaxed);
}

/// Start continuous listening: VAD splits speech into chunks, transcribed in the background.
#[tauri::command(async)]
pub fn start_continuous(
    app: AppHandle,
    state: State<'_, AppState>,
    language: String,
) -> Result<(), String> {
    if state
        .recording
        .lock()
        .map_err(|_| "录音状态异常".to_string())?
        .is_some()
    {
        return Err("请先停止当前录音".to_string());
    }
    let mut guard = state
        .continuous
        .lock()
        .map_err(|_| "监听状态异常".to_string())?;
    if guard.is_some() {
        return Err("已在连续转写中".to_string());
    }
    stop_player(&state);
    ensure_stt_model(&app)?;

    let (chunk_tx, chunk_rx) = mpsc::channel::<(Vec<f32>, u32)>();
    let alive = Arc::new(AtomicBool::new(true));
    let worker_alive = alive.clone();
    let app_worker = app.clone();
    let language_worker = language.clone();

    std::thread::spawn(move || {
        while let Ok((samples, rate)) = chunk_rx.recv() {
            if !worker_alive.load(Ordering::Relaxed) {
                break;
            }
            let duration = samples.len() as f64 / rate as f64;
            let st = app_worker.state::<AppState>();
            st.transcribe_cancel.store(false, Ordering::Relaxed);
            if !st.speech_active.load(Ordering::Relaxed) {
                emit_status(&app_worker, &st, "transcribing");
            }
            let res =
                transcribe_cached(&app_worker, &st, &samples, rate, &language_worker, duration);
            if !worker_alive.load(Ordering::Relaxed) {
                break;
            }
            match res {
                Ok(transcription) => {
                    if !transcription.text.trim().is_empty() {
                        let _ = app_worker.emit("continuous-result", &transcription);
                    }
                    settle_status(&app_worker, "transcribing");
                }
                Err(e) => {
                    let _ = app_worker.emit("continuous-error", e);
                    settle_status(&app_worker, "transcribing");
                }
            }
        }
    });

    let app_speech = app.clone();
    let alive_chunk = alive.clone();
    let alive_speech = alive.clone();
    let (input_device, listen_output) = state
        .settings
        .lock()
        .map(|s| (s.input_device.clone(), s.listen_output))
        .unwrap_or_default();
    let continuous = crate::continuous::start(
        move |samples, rate| {
            if alive_chunk.load(Ordering::Relaxed) {
                let _ = chunk_tx.send((samples, rate));
            }
        },
        move |active| {
            if !alive_speech.load(Ordering::Relaxed) {
                return;
            }
            let st = app_speech.state::<AppState>();
            st.speech_active.store(active, Ordering::Relaxed);
            if active {
                emit_status(&app_speech, &st, "recording");
            } else {
                let current = st.status.lock().map(|s| s.clone()).unwrap_or_default();
                if current == "recording" {
                    emit_status(&app_speech, &st, "idle");
                }
            }
        },
        Some(input_device),
        listen_output,
    )?;

    state.speech_active.store(false, Ordering::Relaxed);
    *guard = Some(ContinuousSession { continuous, alive });
    drop(guard);
    emit_status(&app, &state, "idle");
    Ok(())
}

#[tauri::command(async)]
pub fn stop_continuous(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let session = state
        .continuous
        .lock()
        .map_err(|_| "监听状态异常".to_string())?
        .take();
    state.speech_active.store(false, Ordering::Relaxed);
    if let Some(session) = session {
        session.alive.store(false, Ordering::Relaxed);
        session.continuous.stop();
    }
    stop_player(&state);
    settle_status(&app, "speaking");
    emit_status(&app, &state, "idle");
    Ok(())
}

/// Local speech-to-text from an audio file with the selected STT engine.
#[tauri::command(async)]
pub fn transcribe(
    app: AppHandle,
    state: State<'_, AppState>,
    audio_path: String,
    language: String,
) -> Result<Transcription, String> {
    transcribe_audio_file(&app, &state, Path::new(&audio_path), &language)
}

/// Synthesize speech with the selected voice, save as wav, then play it.
#[tauri::command(async)]
pub fn synthesize(
    app: AppHandle,
    state: State<'_, AppState>,
    text: String,
    voice: Option<String>,
    language: String,
    to_mic: Option<bool>,
) -> Result<Synthesis, String> {
    let text = text.trim().to_string();
    if text.is_empty() {
        return Err("待合成的文本为空".to_string());
    }
    let force_mic = to_mic.unwrap_or(false);
    let voice = voice.filter(|v| !v.trim().is_empty());

    let (zipvoice_speed, zipvoice_guidance, clone_engine, qwen3_sampling, qwen3_icl) = state
        .settings
        .lock()
        .map(|s| {
            (
                s.zipvoice_speed,
                s.zipvoice_guidance,
                s.clone_engine.clone(),
                crate::qwen3tts::Sampling {
                    temperature: s.qwen3_temperature,
                    repetition_penalty: s.qwen3_repetition_penalty,
                    subtalker_temperature: s.qwen3_subtalker_temperature,
                    ..crate::qwen3tts::Sampling::default()
                },
                s.qwen3_icl,
            )
        })
        .unwrap_or_else(|_| {
            (
                crate::zipvoice::DEFAULT_SPEED,
                crate::zipvoice::DEFAULT_GUIDANCE,
                "qwen3".to_string(),
                crate::qwen3tts::Sampling::default(),
                false,
            )
        });
    // Reuse the last synthesis for identical text / voice / language / settings instead of
    // regenerating the wav on every "朗读" or send-key press.
    let cache_key = format!(
        "{}\u{1f}{}\u{1f}{}\u{1f}{:.2}\u{1f}{:.2}\u{1f}{}\u{1f}{:.2}\u{1f}{:.2}\u{1f}{:.2}\u{1f}{}",
        language,
        voice.as_deref().unwrap_or(""),
        text,
        zipvoice_speed,
        zipvoice_guidance,
        clone_engine,
        qwen3_sampling.temperature,
        qwen3_sampling.repetition_penalty,
        qwen3_sampling.subtalker_temperature,
        qwen3_icl
    );
    let cached = state.synth_cache.lock().ok().and_then(|cache| {
        cache
            .get(&cache_key)
            .filter(|p| Path::new(p.as_str()).is_file())
            .cloned()
    });
    if let Some(existing) = cached {
        play_audio_inner(&app, &state, &existing, force_mic, Some(&text))?;
        return Ok(Synthesis {
            output_path: existing,
        });
    }

    let out_dir = output_dir(&app);
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("创建输出目录失败: {e}"))?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let out_path = out_dir.join(format!("voxflow_{stamp}.wav"));

    let mut streamed = false;
    if let Some(id) = voice.as_deref().and_then(|v| v.strip_prefix("piper:")) {
        let (samples, rate) =
            with_piper_engine(&app, &state, id, |engine| engine.synthesize(&text))?;
        crate::clone::write_wav(&out_path, &samples, rate)?;
    } else if let Some(id) = voice.as_deref().and_then(|v| v.strip_prefix("clone:")) {
        let profile = crate::clone::load_profile(&app, id)?;
        if clone_engine == "zipvoice" {
            // Zero-shot cloning with ZipVoice: synthesize directly from the saved
            // reference audio + transcript, streaming each sentence as it is
            // generated.
            let voices_dir = app
                .path()
                .app_config_dir()
                .map_err(|e| format!("无法获取配置目录: {e}"))?
                .join("voices");
            let ref_path = voices_dir.join(&profile.reference_audio);
            let (mono, rate) = crate::stt::decode_mono(&ref_path)?;
            let pcm = if rate == crate::zipvoice::SR {
                mono
            } else {
                crate::resample::resample_sinc(&mono, rate, crate::zipvoice::SR)
            };
            let (wav, completed) = run_stream(
                &app,
                &state,
                crate::zipvoice::SR,
                force_mic,
                Some(&text),
                |push, _stopped| {
                    with_zipvoice_engine(&app, &state, |engine| {
                        engine.synthesize_stream(
                            &text,
                            &profile.reference_text,
                            &pcm,
                            &language,
                            zipvoice_speed,
                            zipvoice_guidance,
                            push,
                        )
                    })
                },
            )?;
            if !completed {
                return Ok(Synthesis {
                    output_path: String::new(),
                });
            }
            crate::clone::write_wav(&out_path, &wav, crate::zipvoice::SR)?;
        } else {
            // Zero-shot cloning with Qwen3-TTS Base, streaming each codec frame as
            // the model generates it. ICL mode additionally passes the reference
            // RVQ codes + transcript so the delivery follows the reference clip.
            let vref = crate::clone::qwen3_voice_ref(&app, &state, &profile, qwen3_icl)?;
            let icl_ref = if qwen3_icl && !vref.codes.is_empty() {
                Some(crate::qwen3tts::IclRef {
                    codes: &vref.codes,
                    ref_t: vref.ref_t,
                    ref_text: &profile.reference_text,
                })
            } else {
                None
            };
            let spk = &vref.spk_emb;
            let (wav, completed) = run_stream(
                &app,
                &state,
                crate::qwen3tts::SR,
                force_mic,
                Some(&text),
                |push, stopped| {
                    crate::state::with_qwen3_engine(&app, &state, |engine| {
                        engine.synthesize_stream(
                            &text,
                            &language,
                            spk,
                            &qwen3_sampling,
                            icl_ref,
                            stopped,
                            push,
                        )
                    })
                },
            )?;
            if !completed {
                return Ok(Synthesis {
                    output_path: String::new(),
                });
            }
            crate::clone::write_wav(&out_path, &wav, crate::qwen3tts::SR)?;
        }
        streamed = true;
    } else {
        crate::tts::synthesize(&text, voice.as_deref(), &language, &out_path)?;
    }

    let out_str = out_path.to_string_lossy().into_owned();
    if let Ok(mut cache) = state.synth_cache.lock() {
        if cache.len() >= 32 {
            if let Some(oldest) = cache.keys().next().cloned() {
                cache.remove(&oldest);
            }
        }
        cache.insert(cache_key, out_str.clone());
    }
    if !streamed {
        play_audio_inner(&app, &state, &out_str, force_mic, Some(&text))?;
    }
    Ok(Synthesis {
        output_path: out_str,
    })
}

/// Decide which output device and gain to use: the 发送 button / send hotkey
/// (`force_mic`) targets `send_device` at unity gain so call participants hear
/// the same level as before. 朗读 / auto-play / previews target `output_device`
/// with the user's local playback volume. An empty device means follow the
/// system default output.
fn playback_route(state: &AppState, force_mic: bool) -> Result<(Option<String>, f32), String> {
    let settings = state
        .settings
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| Settings::default());
    let (device, volume) = if force_mic {
        (settings.send_device, 1.0)
    } else {
        (settings.output_device, settings.playback_volume)
    };
    let device = device.trim().to_string();
    Ok((
        if device.is_empty() {
            None
        } else {
            Some(device)
        },
        volume,
    ))
}

/// Start a live playback stream at `src_rate` and let `produce` push chunks
/// into it (via the provided callback) while they are also accumulated for the
/// final wav. `produce` returns whether synthesis completed (false = aborted by
/// the engine). Returns `(all samples, completed)`. When playback is stopped by
/// the user, synthesis is aborted and `completed` is false.
fn run_stream(
    app: &AppHandle,
    state: &AppState,
    src_rate: u32,
    force_mic: bool,
    text: Option<&str>,
    produce: impl FnOnce(&mut dyn FnMut(&[f32]) -> bool, &Arc<AtomicBool>) -> Result<bool, String>,
) -> Result<(Vec<f32>, bool), String> {
    let (device, volume) = playback_route(state, force_mic)?;
    stop_player(state);
    let (player, sink) = crate::player::play_stream(
        device.as_deref(),
        src_rate,
        volume,
        playback_finished(app.clone()),
    )?;
    let stopped = sink.stopped_flag();
    if let Ok(mut guard) = state.player.lock() {
        *guard = Some(player);
    }
    emit_status_with_text(app, state, "speaking", text);
    let _ = app.emit("synth-streaming", ());

    let mut all: Vec<f32> = Vec::new();
    let result = {
        let mut push = |chunk: &[f32]| -> bool {
            if stopped.load(Ordering::Relaxed) || !sink.push(chunk) {
                return false;
            }
            all.extend_from_slice(chunk);
            true
        };
        produce(&mut push, &stopped)
    };
    match result {
        Ok(completed) => {
            if completed && !stopped.load(Ordering::Relaxed) {
                if all.is_empty() {
                    stop_player(state);
                    return Err("语音合成结果为空".to_string());
                }
                sink.finish();
                Ok((all, true))
            } else {
                stop_player(state);
                Ok((all, false))
            }
        }
        Err(e) => {
            stop_player(state);
            Err(e)
        }
    }
}

pub(crate) fn stop_player(state: &AppState) {
    if let Ok(mut guard) = state.player.lock() {
        if let Some(player) = guard.take() {
            drop(player);
        }
    }
}

pub(crate) fn play_audio_inner(
    app: &AppHandle,
    state: &AppState,
    path: &str,
    force_mic: bool,
    text: Option<&str>,
) -> Result<(), String> {
    stop_player(state);
    let (device, volume) = playback_route(state, force_mic)?;
    let player = crate::player::play_file(
        Path::new(path),
        device.as_deref(),
        volume,
        playback_finished(app.clone()),
    )?;
    if let Ok(mut guard) = state.player.lock() {
        *guard = Some(player);
    }
    emit_status_with_text(app, state, "speaking", text);
    Ok(())
}

/// Completion callback for the playback thread. It must not call status/UI code
/// directly: on macOS those calls dispatch synchronously to the main thread,
/// while the main thread may be inside `stop_player` joining this very thread
/// (the sync `stop_audio` command), which deadlocks the app. Queue the update
/// on the main thread instead so the playback thread can always exit.
fn playback_finished(app: AppHandle) -> impl FnOnce() + Send + 'static {
    move || {
        let app = app.clone();
        let _ = app.clone().run_on_main_thread(move || {
            settle_status(&app, "speaking");
        });
    }
}

#[tauri::command(async)]
pub fn play_audio(app: AppHandle, state: State<'_, AppState>, path: String) -> Result<(), String> {
    play_audio_inner(&app, &state, &path, false, None)
}

#[tauri::command]
pub fn stop_audio(app: AppHandle, state: State<'_, AppState>) {
    stop_player(&state);
    settle_status(&app, "speaking");
}

/// Shortcut helpers used by the settings command and startup registration.
pub(crate) fn parse_shortcut(label: &str, accelerator: &str) -> Result<Shortcut, String> {
    Shortcut::from_str(accelerator).map_err(|e| format!("{label}「{accelerator}」无效: {e}"))
}

/// Register the record and send global shortcuts, rejecting a conflict where both are
/// bound to the same key. On failure the previous shortcuts are restored.
pub(crate) fn register_shortcuts(
    app: &AppHandle,
    state: &AppState,
    new: &Settings,
    old: Option<&Settings>,
) -> Result<(), String> {
    use tauri_plugin_global_shortcut::GlobalShortcutExt;

    let record = parse_shortcut("录制键", &new.hotkey)?;
    let send = if new.send_hotkey.trim().is_empty() {
        None
    } else {
        Some(parse_shortcut("发送键", &new.send_hotkey)?)
    };
    if send == Some(record) {
        return Err("录制键和发送键不能设置为同一个按键".to_string());
    }

    let gs = app.global_shortcut();
    let _ = gs.unregister_all();
    let result = (|| -> Result<(), String> {
        gs.register(record)
            .map_err(|e| format!("录制键「{}」注册失败: {e}", new.hotkey))?;
        if let Some(send) = send {
            gs.register(send)
                .map_err(|e| format!("发送键「{}」注册失败: {e}", new.send_hotkey))?;
        }
        Ok(())
    })();

    if let Err(e) = result {
        let _ = gs.unregister_all();
        if let Some(old) = old {
            if let Ok(r) = Shortcut::from_str(&old.hotkey) {
                let _ = gs.register(r);
            }
            if let Ok(s) = Shortcut::from_str(&old.send_hotkey) {
                let _ = gs.register(s);
            }
        }
        return Err(e);
    }

    if let Ok(mut guard) = state.record_shortcut.lock() {
        *guard = Some(record);
    }
    if let Ok(mut guard) = state.send_shortcut.lock() {
        *guard = send;
    }
    Ok(())
}
