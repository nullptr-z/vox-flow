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
}

impl Player {
    fn halt(&mut self) {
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

struct PlaybackState {
    samples: Vec<f32>,
    pos: usize,
    channels: usize,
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

/// Play an audio file (wav, etc.) through `device` (or the default output when `None`).
/// `on_finished` runs on the playback thread once playback stops or completes.
pub fn play_file(
    path: &Path,
    device: Option<&str>,
    on_finished: impl FnOnce() + Send + 'static,
) -> Result<Player, String> {
    let path = path.to_path_buf();
    let device = device.map(str::to_string);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();

    let handle = std::thread::spawn(move || {
        let result = (|| -> Result<(), String> {
            let (samples, rate) = decode_audio(&path)?;
            if samples.is_empty() {
                return Err("音频为空，无法播放".to_string());
            }

            let host = cpal::default_host();
            let dev = match device.as_deref() {
                Some(name) if !name.trim().is_empty() => find_output_device(&host, name)?,
                _ => host
                    .default_output_device()
                    .ok_or_else(|| "找不到音频输出设备".to_string())?,
            };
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
            }));
            let err_fn = |err: cpal::Error| eprintln!("播放流错误: {err}");

            let stream = match format {
                SampleFormat::F32 => build_stream::<f32>(&dev, config, state, done.clone(), err_fn)?,
                SampleFormat::I16 => build_stream::<i16>(&dev, config, state, done.clone(), err_fn)?,
                SampleFormat::I32 => build_stream::<i32>(&dev, config, state, done.clone(), err_fn)?,
                SampleFormat::I8 => build_stream::<i8>(&dev, config, state, done.clone(), err_fn)?,
                SampleFormat::U16 => build_stream::<u16>(&dev, config, state, done.clone(), err_fn)?,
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
                for frame in data.chunks_mut(channels) {
                    let value = if pos < total {
                        pos += 1;
                        st.samples[pos - 1]
                    } else {
                        0.0
                    };
                    for out in frame.iter_mut() {
                        *out = T::from_sample(value);
                    }
                }
                st.pos = pos;
                if pos >= total {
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
