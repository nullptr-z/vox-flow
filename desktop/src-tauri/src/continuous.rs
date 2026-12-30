//! Continuous listening: keeps the microphone open, uses energy-based voice activity
//! detection to split speech into utterances, and emits each utterance for transcription.

use std::collections::VecDeque;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};

const FRAME_MS: f32 = 30.0;
/// Consecutive voiced frames needed to enter the speech state (~120ms).
const START_FRAMES: usize = 4;
/// Trailing silence frames that end an utterance (~840ms).
const END_SILENCE_FRAMES: usize = 28;
/// Audio kept before speech onset so the start of words is not clipped (~240ms).
const PREROLL_FRAMES: usize = 8;
/// Minimum amount of voiced audio for a chunk to be worth transcribing (~300ms).
const MIN_VOICED_FRAMES: usize = 10;
/// Hard cap on a single utterance (~12s), then cut and continue.
const MAX_FRAMES: usize = 400;
/// Trailing audio kept after the last voiced frame (~180ms).
const KEEP_TRAILING_FRAMES: usize = 6;

pub struct Continuous {
    stop_tx: Sender<()>,
    handle: JoinHandle<()>,
}

impl Continuous {
    pub fn stop(self) {
        let _ = self.stop_tx.send(());
        let _ = self.handle.join();
    }
}

struct Vad {
    frame_len: usize,
    noise_floor: f32,
    in_speech: bool,
    consec_voiced: usize,
    preroll: VecDeque<Vec<f32>>,
    current: Vec<f32>,
    total_frames: usize,
    voiced_frames: usize,
    silence_run: usize,
    last_voiced_end: usize,
}

impl Vad {
    fn new(rate: u32) -> Self {
        let frame_len = ((rate as f32 * FRAME_MS / 1000.0).round() as usize).max(1);
        Self {
            frame_len,
            noise_floor: 0.003,
            in_speech: false,
            consec_voiced: 0,
            preroll: VecDeque::with_capacity(PREROLL_FRAMES + START_FRAMES + 1),
            current: Vec::new(),
            total_frames: 0,
            voiced_frames: 0,
            silence_run: 0,
            last_voiced_end: 0,
        }
    }

    /// Feed one frame. Returns `(speech_transition, finished_chunk)`.
    fn feed(&mut self, frame: &[f32]) -> (Option<bool>, Option<Vec<f32>>) {
        let sq: f32 = frame.iter().map(|s| s * s).sum();
        let rms = (sq / frame.len().max(1) as f32).sqrt();
        let threshold = (self.noise_floor * 3.0).max(0.008);
        let voiced = rms > threshold;

        if !self.in_speech {
            if !voiced {
                self.noise_floor = (0.92 * self.noise_floor + 0.08 * rms).clamp(0.001, 0.05);
            }
            self.preroll.push_back(frame.to_vec());
            while self.preroll.len() > PREROLL_FRAMES + START_FRAMES {
                self.preroll.pop_front();
            }
            if voiced {
                self.consec_voiced += 1;
                if self.consec_voiced >= START_FRAMES {
                    self.in_speech = true;
                    self.current.clear();
                    let pre = self.preroll.len();
                    for f in self.preroll.drain(..) {
                        self.current.extend_from_slice(&f);
                    }
                    self.total_frames = pre;
                    self.voiced_frames = self.consec_voiced.min(pre);
                    self.last_voiced_end = pre;
                    self.silence_run = 0;
                    self.consec_voiced = 0;
                    return (Some(true), None);
                }
            } else {
                self.consec_voiced = 0;
            }
            return (None, None);
        }

        self.current.extend_from_slice(frame);
        self.total_frames += 1;
        if voiced {
            self.voiced_frames += 1;
            self.silence_run = 0;
            self.last_voiced_end = self.total_frames;
        } else {
            self.silence_run += 1;
        }

        if self.silence_run >= END_SILENCE_FRAMES || self.total_frames >= MAX_FRAMES {
            let keep_frames = (self.last_voiced_end + KEEP_TRAILING_FRAMES).min(self.total_frames);
            let mut chunk = std::mem::take(&mut self.current);
            chunk.truncate(keep_frames * self.frame_len);
            let emit = self.voiced_frames >= MIN_VOICED_FRAMES && !chunk.is_empty();
            self.in_speech = false;
            self.consec_voiced = 0;
            self.silence_run = 0;
            self.voiced_frames = 0;
            self.total_frames = 0;
            self.last_voiced_end = 0;
            self.preroll.clear();
            return (Some(false), if emit { Some(chunk) } else { None });
        }
        (None, None)
    }
}

/// Start continuous listening.
/// `on_speech(true/false)` fires when speech begins/ends; `on_chunk` receives each utterance.
/// `input_device` selects the microphone; `None` or an empty name uses the system default.
/// `listen_output` captures the current output device instead of the microphone.
pub fn start<F, G>(
    on_chunk: F,
    on_speech: G,
    input_device: Option<String>,
    listen_output: bool,
) -> Result<Continuous, String>
where
    F: Fn(Vec<f32>, u32) + Send + 'static,
    G: Fn(bool) + Send + 'static,
{
    let selected = input_device
        .map(|name| name.trim().to_string())
        .filter(|name| !name.is_empty());
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();

    let handle = std::thread::spawn(move || {
        let (sample_tx, sample_rx) = mpsc::channel::<(Vec<f32>, u32)>();
        let mut output_capture = None;
        let mut mic_stream = None;

        if listen_output {
            if !crate::capture::available() {
                let _ = ready_tx.send(Err(
                    "当前系统暂不支持收录电脑播放的声音（仅 macOS 14.2+ / Windows 支持）"
                        .to_string(),
                ));
                return;
            }
            let tx = sample_tx.clone();
            match crate::capture::start_streaming(move |samples, rate| {
                tx.send((samples, rate)).is_ok()
            }) {
                Ok(capture) => {
                    output_capture = Some(capture);
                    let _ = ready_tx.send(Ok(()));
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            }
        } else {
            let host = cpal::default_host();
            let device = match selected.as_deref() {
                Some(name) => match crate::recorder::find_input_device(&host, name) {
                    Ok(device) => device,
                    Err(e) => {
                        crate::diag::log(&format!("{e}; 回退到系统默认麦克风"));
                        match host.default_input_device() {
                            Some(device) => device,
                            None => {
                                let _ = ready_tx.send(Err("找不到麦克风设备".to_string()));
                                return;
                            }
                        }
                    }
                },
                None => match host.default_input_device() {
                    Some(device) => device,
                    None => {
                        let _ = ready_tx.send(Err("找不到麦克风设备".to_string()));
                        return;
                    }
                },
            };
            let supported = match device.default_input_config() {
                Ok(c) => c,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("读取麦克风配置失败: {e}")));
                    return;
                }
            };
            let rate = supported.sample_rate();
            let channels = supported.channels() as usize;
            let format = supported.sample_format();
            let config: StreamConfig = supported.into();

            let err_fn = |err: cpal::Error| eprintln!("监听流错误: {err}");
            let tx = sample_tx.clone();
            let stream = match format {
                SampleFormat::F32 => {
                    build_input::<f32>(&device, config, channels, tx, rate, err_fn)
                }
                SampleFormat::I16 => {
                    build_input::<i16>(&device, config, channels, tx, rate, err_fn)
                }
                SampleFormat::I32 => {
                    build_input::<i32>(&device, config, channels, tx, rate, err_fn)
                }
                SampleFormat::I8 => build_input::<i8>(&device, config, channels, tx, rate, err_fn),
                SampleFormat::U16 => {
                    build_input::<u16>(&device, config, channels, tx, rate, err_fn)
                }
                SampleFormat::U8 => build_input::<u8>(&device, config, channels, tx, rate, err_fn),
                other => Err(format!("不支持的麦克风采样格式: {other}")),
            };
            let stream = match stream {
                Ok(s) => s,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            if let Err(e) = stream.play() {
                let _ = ready_tx.send(Err(format!("启动监听失败: {e}")));
                return;
            }
            mic_stream = Some(stream);
            let _ = ready_tx.send(Ok(()));
        }

        let mut vad: Option<Vad> = None;
        let mut sample_rate = 0u32;
        let mut pending: Vec<f32> = Vec::new();
        let mut was_active = false;

        loop {
            match sample_rx.recv_timeout(Duration::from_millis(80)) {
                Ok((chunk, rate)) => {
                    if vad.is_none() {
                        vad = Some(Vad::new(rate));
                    }
                    sample_rate = rate;
                    pending.extend_from_slice(&chunk);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            if stop_rx.try_recv().is_ok() {
                break;
            }

            let Some(vad) = vad.as_mut() else { continue };
            let frame_len = vad.frame_len;
            let mut offset = 0;
            while pending.len() - offset >= frame_len {
                let frame = &pending[offset..offset + frame_len];
                let (transition, chunk) = vad.feed(frame);
                offset += frame_len;
                if let Some(active) = transition {
                    was_active = active;
                    on_speech(active);
                }
                if let Some(chunk) = chunk {
                    on_chunk(chunk, sample_rate);
                }
            }
            if offset > 0 {
                pending.drain(..offset);
            }
        }
        if was_active {
            on_speech(false);
        }
        drop(mic_stream);
        drop(output_capture);
    });

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(Continuous { stop_tx, handle }),
        Ok(Err(e)) => {
            let _ = handle.join();
            Err(e)
        }
        Err(_) => Err("监听线程启动失败".to_string()),
    }
}

fn build_input<T>(
    device: &cpal::Device,
    config: StreamConfig,
    channels: usize,
    tx: Sender<(Vec<f32>, u32)>,
    rate: u32,
    err_fn: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<Stream, String>
where
    T: SizedSample + Send + 'static,
    f32: FromSample<T>,
{
    let channels = channels.max(1);
    device
        .build_input_stream(
            config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                if data.is_empty() {
                    return;
                }
                let mut mono: Vec<f32> = Vec::with_capacity(data.len() / channels);
                if channels == 1 {
                    mono.extend(data.iter().map(|&s| f32::from_sample(s)));
                } else {
                    for frame in data.chunks(channels) {
                        let sum: f32 = frame.iter().map(|&s| f32::from_sample(s)).sum();
                        mono.push(sum / frame.len() as f32);
                    }
                }
                let _ = tx.send((mono, rate));
            },
            err_fn,
            None,
        )
        .map_err(|e| format!("创建监听流失败: {e}"))
}
