//! Audio playback through cpal so synthesized speech can be routed to any output
//! device, including virtual microphones (BlackHole on macOS, VB-Cable on Windows).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

pub struct Player {
    stop_tx: Option<Sender<()>>,
    handle: Option<JoinHandle<()>>,
    stopped: Arc<AtomicBool>,
}

impl Player {
    fn halt(&mut self) {
        self.stopped.store(true, Ordering::Relaxed);
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.halt();
    }
}

/// Source of PCM chunks for a streaming [`Player`]. Push mono samples at the
/// stream's source rate with [`push`](Self::push), then call
/// [`finish`](Self::finish) once synthesis is complete.
pub struct StreamSink {
    tx: Sender<StreamCmd>,
    stopped: Arc<AtomicBool>,
}

enum StreamCmd {
    Samples(Vec<f32>),
    Finish,
}

impl StreamSink {
    /// Shared flag set when playback is stopped (the player is dropped).
    pub fn stopped_flag(&self) -> Arc<AtomicBool> {
        self.stopped.clone()
    }

    /// Queue samples for playback. Returns `false` when playback has stopped,
    /// meaning the caller should abort synthesis.
    pub fn push(&self, samples: &[f32]) -> bool {
        if self.stopped.load(Ordering::Relaxed) {
            return false;
        }
        if samples.is_empty() {
            return true;
        }
        self.tx.send(StreamCmd::Samples(samples.to_vec())).is_ok()
    }

    /// Signal that no more samples will be pushed; playback finishes once the
    /// queued audio has played.
    pub fn finish(&self) {
        let _ = self.tx.send(StreamCmd::Finish);
    }
}

struct PlaybackState {
    samples: Vec<f32>,
    pos: usize,
    channels: usize,
    /// Linear gain applied at the output; 1.0 leaves the source untouched.
    volume: f32,
    /// No more samples will be appended; playback completes at the end of the
    /// buffer instead of waiting for more input.
    closed: bool,
    /// Streaming only: playback is held back until enough audio is queued so
    /// brief synthesis stalls do not cause audible dropouts.
    started: bool,
    /// Short gain envelope used to fade across underrun boundaries instead of
    /// cutting the waveform abruptly (which sounds like a click/dropout).
    env: f32,
    last_out: f32,
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| device.to_string())
}

pub fn list_output_devices() -> Vec<String> {
    let host = cpal::default_host();
    let mut names: Vec<String> = Vec::new();
    if let Ok(devices) = host.output_devices() {
        for device in devices {
            let name = device_name(&device);
            if !name.is_empty() && !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

fn find_output_device(host: &cpal::Host, name: &str) -> Result<cpal::Device, String> {
    if let Ok(devices) = host.output_devices() {
        for device in devices {
            if device_name(&device) == name {
                return Ok(device);
            }
        }
    }
    Err(format!("找不到输出设备: {name}"))
}

/// Resolve a configured output device; if it is unavailable (unplugged /
/// renamed), fall back to the system default output.
fn resolve_output_device(host: &cpal::Host, name: Option<&str>) -> Result<cpal::Device, String> {
    if let Some(name) = name.map(str::trim).filter(|n| !n.is_empty()) {
        match find_output_device(host, name) {
            Ok(device) => return Ok(device),
            Err(e) => {
                crate::diag::log(&format!("{e}; 回退到系统默认输出"));
            }
        }
    }
    host.default_output_device()
        .ok_or_else(|| "找不到音频输出设备".to_string())
}

fn sanitize_volume(volume: f32) -> f32 {
    if volume.is_finite() {
        volume.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Play an audio file (wav, etc.) through `device` (or the default output when `None`).
/// `volume` is a linear gain in the 0.0–1.0 range. `on_finished` runs on the
/// playback thread once playback stops or completes.
pub fn play_file(
    path: &Path,
    device: Option<&str>,
    volume: f32,
    on_finished: impl FnOnce() + Send + 'static,
) -> Result<Player, String> {
    let path = path.to_path_buf();
    let device = device.map(str::to_string);
    let volume = sanitize_volume(volume);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();

    let handle = std::thread::spawn(move || {
        let result = (|| -> Result<(), String> {
            let (mut samples, rate) = decode_audio(&path)?;
            if samples.is_empty() {
                return Err("音频为空，无法播放".to_string());
            }
            // Quiet clips (e.g. corpus recordings captured at low system
            // volume, or already-saved ones) should still be audible in preview.
            crate::loudness::boost_quiet(&mut samples);

            let host = cpal::default_host();
            let dev = resolve_output_device(&host, device.as_deref())?;
            let supported = dev
                .default_output_config()
                .map_err(|e| format!("读取输出设备配置失败: {e}"))?;
            let out_rate = supported.sample_rate();
            let channels = supported.channels().max(1) as usize;
            let format = supported.sample_format();
            let config: StreamConfig = supported.into();

            let samples = if rate == out_rate {
                samples
            } else {
                crate::resample::resample_sinc_fast(&samples, rate, out_rate)
            };

            let done = Arc::new(AtomicBool::new(false));
            let state = Arc::new(Mutex::new(PlaybackState {
                samples,
                pos: 0,
                channels,
                volume,
                closed: true,
                started: true,
                env: 1.0,
                last_out: 0.0,
            }));
            let err_fn = |err: cpal::Error| eprintln!("播放流错误: {err}");

            let stream = match format {
                SampleFormat::F32 => {
                    build_stream::<f32>(&dev, config, state, done.clone(), err_fn)?
                }
                SampleFormat::I16 => {
                    build_stream::<i16>(&dev, config, state, done.clone(), err_fn)?
                }
                SampleFormat::I32 => {
                    build_stream::<i32>(&dev, config, state, done.clone(), err_fn)?
                }
                SampleFormat::I8 => build_stream::<i8>(&dev, config, state, done.clone(), err_fn)?,
                SampleFormat::U16 => {
                    build_stream::<u16>(&dev, config, state, done.clone(), err_fn)?
                }
                SampleFormat::U8 => build_stream::<u8>(&dev, config, state, done.clone(), err_fn)?,
                other => return Err(format!("不支持的输出采样格式: {other}")),
            };
            stream.play().map_err(|e| format!("启动播放失败: {e}"))?;
            let _ = ready_tx.send(Ok(()));

            loop {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                match stop_rx.recv_timeout(Duration::from_millis(30)) {
                    Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
            drop(stream);
            Ok(())
        })();

        if let Err(e) = result {
            let _ = ready_tx.send(Err(e));
            return;
        }
        on_finished();
    });

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(Player {
            stop_tx: Some(stop_tx),
            handle: Some(handle),
            stopped: Arc::new(AtomicBool::new(false)),
        }),
        Ok(Err(e)) => {
            let _ = handle.join();
            Err(e)
        }
        Err(_) => {
            let _ = handle.join();
            Err("播放线程启动失败".to_string())
        }
    }
}

/// Start a streaming playback stream. The caller pushes synthesized PCM
/// chunks at `src_rate` into the returned [`StreamSink`]; they are resampled
/// to the output device's rate and played as they arrive, so audio starts
/// before the whole utterance has been synthesized.
/// `volume` is a linear gain in the 0.0–1.0 range. `on_finished` runs on the
/// playback thread once playback completes or stops.
pub fn play_stream(
    device: Option<&str>,
    src_rate: u32,
    volume: f32,
    on_finished: impl FnOnce() + Send + 'static,
) -> Result<(Player, StreamSink), String> {
    let device = device.map(str::to_string);
    let volume = sanitize_volume(volume);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let (cmd_tx, cmd_rx) = mpsc::channel::<StreamCmd>();
    let stopped = Arc::new(AtomicBool::new(false));

    let handle = std::thread::spawn(move || {
        let result = (|| -> Result<(), String> {
            let host = cpal::default_host();
            let dev = resolve_output_device(&host, device.as_deref())?;
            let supported = dev
                .default_output_config()
                .map_err(|e| format!("读取输出设备配置失败: {e}"))?;
            let out_rate = supported.sample_rate();
            let channels = supported.channels().max(1) as usize;
            let format = supported.sample_format();
            let config: StreamConfig = supported.into();

            let done = Arc::new(AtomicBool::new(false));
            let state = Arc::new(Mutex::new(PlaybackState {
                samples: Vec::new(),
                pos: 0,
                channels,
                volume,
                closed: false,
                started: false,
                env: 0.0,
                last_out: 0.0,
            }));
            let err_fn = |err: cpal::Error| eprintln!("播放流错误: {err}");
            let stream = match format {
                SampleFormat::F32 => {
                    build_stream::<f32>(&dev, config, state.clone(), done.clone(), err_fn)?
                }
                SampleFormat::I16 => {
                    build_stream::<i16>(&dev, config, state.clone(), done.clone(), err_fn)?
                }
                SampleFormat::I32 => {
                    build_stream::<i32>(&dev, config, state.clone(), done.clone(), err_fn)?
                }
                SampleFormat::I8 => {
                    build_stream::<i8>(&dev, config, state.clone(), done.clone(), err_fn)?
                }
                SampleFormat::U16 => {
                    build_stream::<u16>(&dev, config, state.clone(), done.clone(), err_fn)?
                }
                SampleFormat::U8 => {
                    build_stream::<u8>(&dev, config, state.clone(), done.clone(), err_fn)?
                }
                other => return Err(format!("不支持的输出采样格式: {other}")),
            };
            stream.play().map_err(|e| format!("启动播放失败: {e}"))?;
            let _ = ready_tx.send(Ok(()));

            let mut resampler = crate::resample::StreamingResampler::new(src_rate, out_rate);
            let mut input_closed = false;
            // Hold playback until ~0.3 s of audio is buffered: the first
            // streaming chunks arrive in a slow ramp (80/160/320/640 ms) and
            // starting immediately would underrun audibly on every gap.
            let prebuffer_frames = out_rate as usize * 3 / 10;

            loop {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                match stop_rx.try_recv() {
                    Ok(()) | Err(mpsc::TryRecvError::Disconnected) => break,
                    Err(mpsc::TryRecvError::Empty) => {}
                }
                if input_closed {
                    // Everything has been queued: wait for the device to drain
                    // the buffer (or for a stop) while the callback plays it.
                    match stop_rx.recv_timeout(Duration::from_millis(20)) {
                        Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                    }
                    continue;
                }
                match cmd_rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(StreamCmd::Samples(chunk)) => {
                        let out = resampler.push(&chunk);
                        if !out.is_empty() {
                            if let Ok(mut st) = state.lock() {
                                st.samples.extend_from_slice(&out);
                                if !st.started && st.samples.len() >= prebuffer_frames {
                                    st.started = true;
                                }
                            }
                        }
                    }
                    Ok(StreamCmd::Finish) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        // Sink finished (or was dropped on abort): flush the
                        // resampler tail and let playback finish on its own.
                        let tail = resampler.finish();
                        if let Ok(mut st) = state.lock() {
                            if !tail.is_empty() {
                                st.samples.extend_from_slice(&tail);
                            }
                            st.closed = true;
                            st.started = true;
                        }
                        input_closed = true;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
            drop(stream);
            Ok(())
        })();

        if let Err(e) = result {
            let _ = ready_tx.send(Err(e));
            return;
        }
        on_finished();
    });

    match ready_rx.recv() {
        Ok(Ok(())) => Ok((
            Player {
                stop_tx: Some(stop_tx),
                handle: Some(handle),
                stopped: stopped.clone(),
            },
            StreamSink {
                tx: cmd_tx,
                stopped,
            },
        )),
        Ok(Err(e)) => {
            let _ = handle.join();
            Err(e)
        }
        Err(_) => {
            let _ = handle.join();
            Err("播放线程启动失败".to_string())
        }
    }
}

fn build_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    state: Arc<Mutex<PlaybackState>>,
    done: Arc<AtomicBool>,
    err_fn: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32> + Send + 'static,
{
    // Gain ramp per output frame (~5 ms at typical device rates) used to fade
    // in/out across underrun boundaries.
    const FADE_FRAMES: f32 = 240.0;
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                let Ok(mut st) = state.lock() else {
                    return;
                };
                let channels = st.channels.max(1);
                let total = st.samples.len();
                let mut pos = st.pos;
                let step = 1.0 / FADE_FRAMES;
                for frame in data.chunks_mut(channels) {
                    let value = if !st.started {
                        0.0
                    } else if pos < total {
                        st.env = (st.env + step).min(1.0);
                        let v = st.samples[pos] * st.env * st.volume;
                        pos += 1;
                        st.last_out = v;
                        v
                    } else if !st.closed {
                        // Underrun while synthesis is still running: fade the
                        // last sample out instead of cutting abruptly.
                        st.env = (st.env - step).max(0.0);
                        st.last_out *= st.env;
                        st.last_out
                    } else {
                        0.0
                    };
                    for out in frame.iter_mut() {
                        *out = T::from_sample(value);
                    }
                }
                st.pos = pos;
                if st.started && st.closed && pos >= total {
                    done.store(true, Ordering::Relaxed);
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| format!("创建播放流失败: {e}"))
}

/// Decode any supported audio file into mono f32 samples and their sample rate.
fn decode_audio(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let file = std::fs::File::open(path).map_err(|e| format!("打开音频文件失败: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("无法识别音频格式: {e}"))?;

    let (track_id, mut decoder) = {
        let track = format
            .default_track(TrackType::Audio)
            .ok_or("音频文件中没有音轨")?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .ok_or("无法读取音频编码参数")?;
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|e| format!("不支持的音频编码: {e}"))?;
        (track.id, decoder)
    };

    let mut mono: Vec<f32> = Vec::new();
    let mut rate: u32 = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(SymphoniaError::IoError(_)) => break,
            Err(e) => return Err(format!("读取音频失败: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let spec = buf.spec();
                rate = spec.rate();
                let channels = spec.channels().count().max(1) as usize;
                let mut interleaved: Vec<f32> = Vec::new();
                buf.copy_to_vec_interleaved(&mut interleaved);
                for frame in interleaved.chunks(channels) {
                    let sum: f32 = frame.iter().sum();
                    mono.push(sum / channels as f32);
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(_)) => break,
            Err(e) => return Err(format!("解码音频失败: {e}")),
        }
    }

    if rate == 0 || mono.is_empty() {
        return Err("未能从音频文件中解码出声音数据".to_string());
    }
    Ok((mono, rate))
}
