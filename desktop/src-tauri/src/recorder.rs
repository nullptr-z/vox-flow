//! Microphone capture with cpal (macOS CoreAudio / Windows WASAPI).

use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};

pub struct Recording {
    stop_tx: Sender<()>,
    handle: JoinHandle<Result<(Vec<f32>, u32), String>>,
}

impl Recording {
    /// Stop capturing and return mono f32 samples plus their sample rate.
    pub fn stop(self) -> Result<(Vec<f32>, u32), String> {
        let _ = self.stop_tx.send(());
        self.handle
            .join()
            .map_err(|_| "录音线程异常结束".to_string())?
    }
}

/// Name of the system default input device (shown in settings so users know which mic is in use).
pub fn default_input_device_name() -> Option<String> {
    let host = cpal::default_host();
    let device = host.default_input_device()?;
    let name = device_name(&device);
    let name = name.trim();
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

pub(crate) fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| device.to_string())
}

pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let mut names: Vec<String> = Vec::new();
    if let Ok(devices) = host.input_devices() {
        for device in devices {
            let name = device_name(&device);
            if !name.is_empty() && !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

pub(crate) fn find_input_device(host: &cpal::Host, name: &str) -> Result<cpal::Device, String> {
    if let Ok(devices) = host.input_devices() {
        for device in devices {
            if device_name(&device) == name {
                return Ok(device);
            }
        }
    }
    Err(format!("找不到麦克风设备: {name}"))
}

/// Start recording from `input_device`; `None` or an empty name uses the system default microphone.
pub fn start(input_device: Option<&str>) -> Result<Recording, String> {
    let selected = input_device
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();

    let handle = std::thread::spawn(move || -> Result<(Vec<f32>, u32), String> {
        let host = cpal::default_host();
        let device = match selected.as_deref() {
            Some(name) => match find_input_device(&host, name) {
                Ok(device) => device,
                Err(e) => {
                    crate::diag::log(&format!("{e}; 回退到系统默认麦克风"));
                    host.default_input_device()
                        .ok_or("找不到麦克风设备")?
                }
            },
            None => host
                .default_input_device()
                .ok_or("找不到麦克风设备")?,
        };
        let used_name = device_name(&device);
        let supported = device
            .default_input_config()
            .map_err(|e| format!("读取麦克风配置失败: {e}"))?;
        let sample_rate = supported.sample_rate();
        let channels = supported.channels() as usize;
        let format = supported.sample_format();
        let config: StreamConfig = supported.into();
        crate::diag::log(&format!(
            "record start: device={used_name:?} rate={sample_rate} channels={channels} format={format:?} buffer={:?}",
            config.buffer_size
        ));
        let buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
        let err_fn = |err: cpal::Error| eprintln!("录音流错误: {err}");

        let stream = match format {
            SampleFormat::F32 => build_stream::<f32>(&device, config, buffer.clone(), err_fn)?,
            SampleFormat::I16 => build_stream::<i16>(&device, config, buffer.clone(), err_fn)?,
            SampleFormat::I32 => build_stream::<i32>(&device, config, buffer.clone(), err_fn)?,
            SampleFormat::I8 => build_stream::<i8>(&device, config, buffer.clone(), err_fn)?,
            SampleFormat::U16 => build_stream::<u16>(&device, config, buffer.clone(), err_fn)?,
            SampleFormat::U8 => build_stream::<u8>(&device, config, buffer.clone(), err_fn)?,
            other => return Err(format!("不支持的麦克风采样格式: {other}")),
        };
        stream.play().map_err(|e| format!("启动录音失败: {e}"))?;
        let _ = ready_tx.send(Ok(()));
        let _ = stop_rx.recv();
        drop(stream);

        let raw = buffer
            .lock()
            .map_err(|_| "读取录音数据失败".to_string())?
            .clone();
        let mono = if channels > 1 && !raw.is_empty() {
            raw.chunks(channels)
                .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
                .collect()
        } else {
            raw
        };
        crate::diag::log(&format!(
            "record stop: samples={} duration={:.2}s",
            mono.len(),
            mono.len() as f32 / sample_rate as f32
        ));
        Ok((mono, sample_rate))
    });

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(Recording { stop_tx, handle }),
        Ok(Err(e)) => {
            let _ = handle.join();
            Err(e)
        }
        Err(_) => Err("录音线程启动失败".to_string()),
    }
}

fn build_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    buffer: Arc<Mutex<Vec<f32>>>,
    err_fn: impl Fn(cpal::Error) + Send + 'static,
) -> Result<Stream, String>
where
    T: SizedSample + Send + 'static,
    f32: FromSample<T>,
{
    device
        .build_input_stream(
            config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                if let Ok(mut guard) = buffer.lock() {
                    guard.extend(data.iter().map(|&s| f32::from_sample(s)));
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| format!("创建麦克风流失败: {e}"))
}
